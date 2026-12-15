"""Regression tests for attention-TP (G>1) token sampling synchronization and
fail-fast serve-group boundary consistency.

Root cause covered:
When ``attn_tp_size > 1`` (e.g. intra-node TP=8 on HY4-A49B / Kimi-K3) and
``temperature > 0``, every rank in a TP group previously drew independent
random tokens in ``BatchGenWorker._select_tokens`` without broadcasting over
``parallel_manager.attn_tp_group``. Each rank then embedded and cached a
different token on its 1/G attention-head shard, causing pervasive stuttering,
garbled outputs, and cross-rank EOS / repetition divergence that boundary merge
masked via last-writer-wins.
"""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest
import torch

from batchgen.worker.engine.continuous_batching import validate_boundary_payload_alignment
from batchgen.worker.phase_runtime import PhaseRuntime


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER_FILE = REPO_ROOT / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
HYV4_PSM_FILE = (
    REPO_ROOT / "batchgen" / "models" / "hy" / "hy_v4" / "Parallel_Strategy_Manager.py"
)


def _lift_worker_methods(names, namespace):
    tree = ast.parse(WORKER_FILE.read_text(encoding="utf-8"))
    worker_cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
    )
    wanted = set(names)
    methods = {}
    for node in worker_cls.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            mod = ast.Module(body=[node], type_ignores=[])
            ast.fix_missing_locations(mod)
            ns = dict(namespace)
            exec(compile(mod, str(WORKER_FILE), "exec"), ns)
            methods[node.name] = ns[node.name]
    missing = wanted - set(methods)
    assert not missing, f"missing methods on BatchGenWorker: {missing}"
    return methods


def _make_fake_worker(*, rank: int, prefill_tp: int, decode_tp: int, tp_group):
    ns = {"torch": torch, "logging": logging, "Optional": Optional}
    methods = _lift_worker_methods(
        [
            "_decode_attn_tp_size",
            "_prefill_attn_tp_size",
            "_decode_batch_all_greedy",
            "_select_prefill_tokens",
            "_select_decode_tokens",
            "_select_tokens",
            "_select_tokens_resident",
        ],
        ns,
    )
    layout = SimpleNamespace(
        prefill=SimpleNamespace(attention=SimpleNamespace(group_size=prefill_tp)),
        decode=SimpleNamespace(attention=SimpleNamespace(group_size=decode_tp)),
    )
    # Wave 2: the worker reads the per-phase layout from its PhaseRuntime
    # owner (no flat `_server_layout` mirror).
    phase_runtime = PhaseRuntime()
    phase_runtime.update_phase_state(server_layout=layout)
    worker = SimpleNamespace(
        rank=rank,
        _logged_sampling=False,
        _phase_runtime=phase_runtime,
        parallel_manager=SimpleNamespace(attn_tp_group=tp_group),
        _batch_logprobs=None,
    )
    for name, fn in methods.items():
        setattr(worker, name, fn.__get__(worker))
    worker._build_sampling_tensors = lambda seqs: (
        torch.tensor([1.0] * len(seqs)),
        torch.tensor([1.0] * len(seqs)),
        torch.tensor([0] * len(seqs), dtype=torch.long),
    )
    return worker


def test_select_tokens_broadcasts_across_tp_group_and_stages_broadcast_token(monkeypatch):
    import torch.distributed as dist
    import batchgen.ops.sampling as sampling

    sentinel_group = object()
    broadcast_calls = []
    leader_tokens = torch.tensor([[7], [42]], dtype=torch.long)
    follower_tokens = torch.tensor([[3], [99]], dtype=torch.long)

    def fake_broadcast(tensor, src, group=None):
        broadcast_calls.append((src, group, tuple(tensor.shape), tensor.dtype))
        tensor.copy_(leader_tokens)

    monkeypatch.setattr(dist, "broadcast", fake_broadcast)
    monkeypatch.setattr(sampling, "sample_tokens", lambda logits, **kw: follower_tokens.clone())

    staged = []

    class FakeHistory:
        def stage(self, decoded_len, row_logits, tok):
            staged.append((decoded_len, int(tok.item())))

    worker = _make_fake_worker(rank=19, prefill_tp=8, decode_tp=8, tp_group=sentinel_group)
    worker._batch_logprobs = {"u0": FakeHistory(), "u1": FakeHistory()}
    worker._owns_host_kv = lambda seq: True
    worker._is_sequence_completed = lambda seq: False

    seqs = [
        SimpleNamespace(uuid="u0", decoded_length=5, sampling_params={"temperature": 1.0}),
        SimpleNamespace(uuid="u1", decoded_length=6, sampling_params={"temperature": 1.0}),
    ]
    logits = torch.zeros((2, 128), dtype=torch.float32)

    out = worker._select_decode_tokens(logits, seqs)
    assert torch.equal(out, leader_tokens)
    # Rank 19 in TP=8 group [16..23] must receive from global group leader rank 16.
    assert broadcast_calls == [(16, sentinel_group, (2, 1), torch.long)]
    # Logprobs must stage the broadcast-agreed token, not the follower's local draw.
    assert staged == [(5, 7), (6, 42)]


def test_select_tokens_respects_per_phase_tp_size(monkeypatch):
    import torch.distributed as dist

    broadcast_calls = []
    monkeypatch.setattr(
        dist, "broadcast", lambda tensor, src, group=None: broadcast_calls.append((src, group))
    )

    sentinel_group = object()
    # C1 asymmetric layout: prefill is pure DP (G_p=1), decode is TP=4 (G_d=4).
    worker = _make_fake_worker(rank=6, prefill_tp=1, decode_tp=4, tp_group=sentinel_group)
    logits = torch.tensor([[0.1, 0.9], [2.0, 0.0]])

    out_prefill = worker._select_prefill_tokens(logits, None)
    assert torch.equal(out_prefill, torch.tensor([[1], [0]]))
    assert broadcast_calls == []

    out_decode = worker._select_decode_tokens(logits, None)
    assert torch.equal(out_decode, torch.tensor([[1], [0]]))
    assert broadcast_calls == [(4, sentinel_group)]


def test_select_tokens_fails_fast_when_tp_group_missing_for_gt1():
    worker = _make_fake_worker(rank=3, prefill_tp=8, decode_tp=8, tp_group=None)
    logits = torch.tensor([[0.1, 0.9], [2.0, 0.0]])

    with pytest.raises(RuntimeError, match="attn_tp_group"):
        worker._select_decode_tokens(logits, None)


def test_select_tokens_skips_broadcast_on_empty_batch(monkeypatch):
    import torch.distributed as dist

    monkeypatch.setattr(
        dist, "broadcast", lambda *a, **kw: pytest.fail("empty batch must not broadcast")
    )
    worker = _make_fake_worker(rank=0, prefill_tp=8, decode_tp=8, tp_group=object())
    logits = torch.empty((0, 16), dtype=torch.float32)
    out = worker._select_decode_tokens(logits, [])
    assert out.shape == (0, 1)


def test_hyv4_psm_bind_active_attn_tp_sets_group_and_clears_for_tp1():
    tree = ast.parse(HYV4_PSM_FILE.read_text(encoding="utf-8"))
    psm_cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "HyV4ParallelStrategyManager"
    )
    method_nodes = {
        node.name: node for node in psm_cls.body if isinstance(node, ast.FunctionDef)
    }
    assert "_bind_active_attn_tp" in method_nodes

    # Verify both _materialize_phase and phase_enter bind active attn_tp_group.
    for caller in ("_materialize_phase", "phase_enter"):
        calls = [
            c.func.attr
            for c in ast.walk(method_nodes[caller])
            if isinstance(c, ast.Call)
            and isinstance(c.func, ast.Attribute)
            and isinstance(c.func.value, ast.Name)
            and c.func.value.id == "self"
        ]
        assert "_bind_active_attn_tp" in calls, f"{caller} must call _bind_active_attn_tp"

    mod = ast.Module(body=[method_nodes["_bind_active_attn_tp"]], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {}
    exec(compile(mod, str(HYV4_PSM_FILE), "exec"), ns)
    bind_fn = ns["_bind_active_attn_tp"]

    fake_group = object()
    psm = SimpleNamespace(
        _attn_tp_groups={8: fake_group},
        attn_tp_size=1,
        attn_tp_group=None,
    )
    psm._ensure_attn_tp_group = lambda tp_size: psm._attn_tp_groups[tp_size]
    bind = bind_fn.__get__(psm)

    grp = bind(8)
    assert grp is fake_group
    assert psm.attn_tp_size == 8
    assert psm.attn_tp_group is fake_group

    grp1 = bind(1)
    assert grp1 is None
    assert psm.attn_tp_size == 1
    assert psm.attn_tp_group is None


def _make_group_payloads(group_size: int, overrides=None):
    overrides = overrides or {}
    payloads = []
    for r in range(group_size):
        state = {
            "decode_dp_group": 0,
            "host_owned_pages": 10,
            "decoded_length": 128,
            "current_context_length": 256,
            "eos_reached": False,
            "rep_detected": False,
            "completed": False,
        }
        state.update(overrides.get(r, {}))
        payloads.append({
            "free_pages": 100,
            "total_pages": 200,
            "seq_state": {"seq-0": state},
            "candidate_state": {},
        })
    return payloads


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("decoded_length", 129),
        ("current_context_length", 257),
        ("eos_reached", True),
        ("rep_detected", True),
        ("completed", True),
    ],
)
def test_boundary_validator_rejects_tp_rank_state_divergence(field, bad_value):
    G = 4
    # All ranks agree -> valid
    validate_boundary_payload_alignment(["seq-0"], _make_group_payloads(G), group_size=G)
    # Last rank diverges (reproduces the nqa64k-distinct-v1-00157 rank-23 failure mode)
    bad_payloads = _make_group_payloads(G, overrides={G - 1: {field: bad_value}})
    with pytest.raises(RuntimeError, match=f"{field.upper()} diverged across serve-group ranks"):
        validate_boundary_payload_alignment(["seq-0"], bad_payloads, group_size=G)
