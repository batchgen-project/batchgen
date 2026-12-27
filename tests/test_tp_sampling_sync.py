"""Regression tests for attention-TP (G>1) token sampling synchronization and
fail-fast serve-group boundary consistency.

Root cause covered:
When ``attn_tp_size > 1`` and ``temperature > 0``, every rank in a TP group
must broadcast sampled tokens from the group leader over
``parallel_manager.attn_tp_group`` so all ranks embed and cache the same token
and never diverge across EOS / repetition / length state.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from batchgen.worker.engine.continuous_batching import validate_boundary_payload_alignment
from batchgen.worker.sampling_residency import select_tokens


REPO_ROOT = Path(__file__).resolve().parents[1]
HYV4_PSM_FILE = (
    REPO_ROOT / "batchgen" / "models" / "hy" / "hy_v4" / "Parallel_Strategy_Manager.py"
)


def _select_for_phase(
    logits,
    seqs,
    *,
    rank: int,
    prefill_tp: int,
    decode_tp: int,
    tp_group,
    phase: str = "decode",
    batch_logprobs=None,
):
    layout = SimpleNamespace(
        prefill=SimpleNamespace(attention=SimpleNamespace(group_size=prefill_tp)),
        decode=SimpleNamespace(attention=SimpleNamespace(group_size=decode_tp)),
    )
    attn_tp = prefill_tp if phase == "prefill" else decode_tp
    selected, _ = select_tokens(
        logits,
        seqs,
        attn_tp_size=attn_tp,
        rank=rank,
        server_layout=layout,
        parallel_manager=SimpleNamespace(attn_tp_group=tp_group),
        batch_logprobs=batch_logprobs,
        owns_host_kv=lambda seq: True,
        is_sequence_completed=lambda seq: False,
        decode_batch_all_greedy=lambda batch: False,
        build_sampling_tensors=lambda batch: (
            torch.tensor([1.0] * len(batch)),
            torch.tensor([1.0] * len(batch)),
            torch.tensor([0] * len(batch), dtype=torch.long),
        ),
        logged_sampling=True,
    )
    return selected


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

    seqs = [
        SimpleNamespace(uuid="u0", decoded_length=5, sampling_params={"temperature": 1.0}),
        SimpleNamespace(uuid="u1", decoded_length=6, sampling_params={"temperature": 1.0}),
    ]
    logits = torch.zeros((2, 128), dtype=torch.float32)

    out = _select_for_phase(
        logits,
        seqs,
        rank=19,
        prefill_tp=8,
        decode_tp=8,
        tp_group=sentinel_group,
        phase="decode",
        batch_logprobs={"u0": FakeHistory(), "u1": FakeHistory()},
    )
    assert torch.equal(out, leader_tokens)
    # Rank 19 in TP=8 group [16..23] must receive from global group leader rank 16.
    assert broadcast_calls == [(16, sentinel_group, (2, 1), torch.long)]
    # Logprobs must stage the broadcast-agreed token.
    assert staged == [(5, 7), (6, 42)]


def test_select_tokens_respects_per_phase_tp_size(monkeypatch):
    import torch.distributed as dist

    broadcast_calls = []
    monkeypatch.setattr(
        dist, "broadcast", lambda tensor, src, group=None: broadcast_calls.append((src, group))
    )

    sentinel_group = object()
    logits = torch.tensor([[0.1, 0.9], [2.0, 0.0]])

    # C1 asymmetric layout: prefill is pure DP (G_p=1), decode is TP=4 (G_d=4).
    out_prefill = _select_for_phase(
        logits, None, rank=6, prefill_tp=1, decode_tp=4, tp_group=sentinel_group, phase="prefill"
    )
    assert torch.equal(out_prefill, torch.tensor([[1], [0]]))
    assert broadcast_calls == []

    out_decode = _select_for_phase(
        logits, None, rank=6, prefill_tp=1, decode_tp=4, tp_group=sentinel_group, phase="decode"
    )
    assert torch.equal(out_decode, torch.tensor([[1], [0]]))
    assert broadcast_calls == [(4, sentinel_group)]


def test_select_tokens_fails_fast_when_tp_group_missing_for_gt1():
    logits = torch.tensor([[0.1, 0.9], [2.0, 0.0]])

    with pytest.raises(RuntimeError, match="attn_tp_group"):
        _select_for_phase(
            logits, None, rank=3, prefill_tp=8, decode_tp=8, tp_group=None, phase="decode"
        )


def test_select_tokens_skips_broadcast_on_empty_batch(monkeypatch):
    import torch.distributed as dist

    monkeypatch.setattr(
        dist, "broadcast", lambda *a, **kw: pytest.fail("empty batch must not broadcast")
    )
    logits = torch.empty((0, 16), dtype=torch.float32)
    out = _select_for_phase(
        logits, [], rank=0, prefill_tp=8, decode_tp=8, tp_group=object(), phase="decode"
    )
    assert out.shape == (0, 1)


@pytest.mark.skipif(not HYV4_PSM_FILE.exists(), reason="hy_v4 not present on this branch")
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
    validate_boundary_payload_alignment(["seq-0"], _make_group_payloads(G), group_size=G)
    bad_payloads = _make_group_payloads(G, overrides={G - 1: {field: bad_value}})
    with pytest.raises(RuntimeError, match=f"{field.upper()} diverged across serve-group ranks"):
        validate_boundary_payload_alignment(["seq-0"], bad_payloads, group_size=G)
