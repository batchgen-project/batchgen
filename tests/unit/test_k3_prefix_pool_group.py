"""The in-wave prefix pool across one serve group (G>1, Kimi-K3).

At G>1 a sequence is replicated onto all G ranks of its serve group and every
one of them prefills it, so the pool wave must be IDENTICAL on all G ranks: the
page and recurrent-state budgets are reduced to the group MIN, the plan digest
is compared inside the group, and the Host pages a segment lands on are the
group leader's alone (the followers mirror its page table). These tests pin that
split without importing the worker: its methods are compiled straight out of the
module's AST onto a namespace of fakes, so nothing here needs CUDA or NCCL. The
pure prefix-reuse helpers (planner, pool, executor, wave runtime) are the real
ones, so the plans and digests under test are the real ones too.

Ranks are stepped one at a time in this process, so a real rendezvous is
impossible: ``FakeDist`` reduces or gathers the caller's contribution against
peer values the test configures, which is what the collective would produce.
"""

from tests.worker_method_source import attention_group_layout
import ast
import copy
import dataclasses
import hashlib
import inspect
import logging
import math
import sys

import batchgen.decode_dp_group as _dp_group
import types
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Sequence

import pytest

from batchgen.worker.kv_capacity_state import KVCapacityState
from batchgen.worker.phase_runtime import PhaseRuntime
from batchgen.worker.prefill_mirror import mirror_group_host_kv as _mirror_group_host_kv_fn
from batchgen.worker.prefill_state import PrefillRuntimeState
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker.sequence_table import SequenceTable
from batchgen.worker.trajectory_store import TrajectoryStore
from tests.prefill_source import load_prefill
from tests.worker_method_source import worker_shaped_method_node
from tests.worker.worker_fakes import (
    attach_identity,
    attach_prefix_state,
    attach_trajectory_state,
)
import torch
from batchgen.models.wrappers.attention import AttnWrapperBase

from batchgen.prefix_reuse import wave_runtime
from batchgen.prefix_reuse.config import PrefixKVGroupSemantic
from batchgen.prefix_reuse.executor import PoolChunkExecutor
from batchgen.prefix_reuse.pool import PrefillPrefixPool
from batchgen.prefix_reuse.prefill import PrefixCacheSequenceState
from batchgen.prefix_reuse.wave_plan import plan_wave_prefix_sharing


WORKER = Path(__file__).resolve().parents[2] / "batchgen" / "batchgen_worker.py"

PAGE_TOKENS = 4
# Two prompts sharing exactly two blocks, so the wave has ONE pooled segment.
SHARED = list(range(100, 100 + 2 * PAGE_TOKENS))
PROMPTS = [SHARED + [1, 2, 3, 4, 5], SHARED + [6, 7, 8, 9, 10]]
UUIDS = ["a", "b"]
GLOBAL_IDS = [100, 101]

# What the Host geometry says (one 8-wide K/V head over 2 layers) and what the
# K3 PSM says instead (2 local heads of 6-wide K and 4-wide V over 2 layers).
GEOMETRY = SimpleNamespace(
    num_layers=2, num_k_heads=1, k_head_dim=8, kv_dtype=torch.bfloat16,
)
K3_LAYOUT = {
    "num_layers": 2,
    "layer_map": (0, -1, 1),
    "num_kv_heads": 2,
    "k_head_dim": 6,
    "v_head_dim": 4,
}
K3_PAGE_BYTES = 2 * PAGE_TOKENS * 2 * (6 + 4) * 2
TOKEN_CAP = 64


WORKER_TREE = ast.parse(WORKER.read_text())
ENGINE = WORKER.parents[0] / "worker" / "prefill_engine.py"
ENGINE_TREE = ast.parse(ENGINE.read_text())

_MOVED = {
    "_plan_prefill_micro_batches", "_prefill_model_pass_count",
    "_prefill_prefix_pool_enabled", "_pool_prefill_group_safe",
    "_prefill_pool_group", "_prefill_pool_free_state_slots",
    "_next_pool_segment_sid", "_prefix_rank_packing_mode",
    "_prefix_rank_cost_profile_disabled", "_cached_prefix_rank_cost_profile",
    "_materialized_prefix_hits", "_unmaterializable_frontier",
    "_plan_prefill_pool_wave", "_prefill_pool_psm_layout",
    "_prefill_pool_page_dims", "_prefill_pool_page_bytes",
    "_measure_prefill_prefix_kv_budget", "_construct_prefill_pool",
    "_check_pool_plan_identical", "_prefill_pool_layout",
    "_replace_prefix_lookup_hits", "_settle_trajectory_restore_plan",
    "_prefill_pool_segment_host_pages", "_allocate_prefill_pool_host_pages",
    "_materialized_segment_loader", "_prefix_pool_index_key_carrier",
    "_materialized_pool_index_key_layers", "_load_materialized_segments",
    "_pool_probe_debug", "_new_pool_epilogue_tracer",
    "_record_unsharded_epilogue_gather", "_new_pool_kernel_dump_recorder",
    "_pool_pad_poison_enabled", "_new_pool_offload_check_recorder",
    "_finish_prefill_pool_wave",
}

# ``_release_pool_segment_refs`` still lives on KVCapacityEngine and takes a
# DecodePhaseContext; all PrefillEngine methods are driven directly via a real
# PrefillEngine instance loaded from ``tests.prefill_source.load_prefill``.
_CONTEXT_MOVED = {
    "_release_pool_segment_refs",
}


def _worker_class():
    return next(node for node in WORKER_TREE.body
                if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker")


def _worker_method_node(name):
    return next(node for node in _worker_class().body
                if isinstance(node, ast.FunctionDef) and node.name == name)


def _engine_method_node(name):
    klass = next(node for node in ENGINE_TREE.body
                 if isinstance(node, ast.ClassDef) and node.name == "PrefillEngine")
    return next(node for node in klass.body
                if isinstance(node, ast.FunctionDef) and node.name == name)


def _sync_worker_engine(worker, prefill_ns):
    """Create or refresh a real PrefillEngine bound to ``worker``'s state owners."""
    box = getattr(worker, "__prefill_engine_box", None)
    if box is None:
        prefill_state = PrefillRuntimeState()
        kv_state = KVCapacityState()
        phase_runtime = PhaseRuntime()
        seq_table = SequenceTable()
        prefix_reuse = getattr(worker, "_prefix", None)
        if prefix_reuse is None:
            prefix_reuse = PrefixReuseState()
        traj_store = getattr(worker, "_traj", None)
        if traj_store is None:
            traj_store = TrajectoryStore()
        engine = prefill_ns["PrefillEngine"](
            prefill_state=prefill_state,
            kv_state=kv_state,
            prefix_reuse=prefix_reuse,
            traj_store=traj_store,
            seq_table=seq_table,
            phase_runtime=phase_runtime,
        )
        box = (engine, prefill_state, kv_state, phase_runtime, prefix_reuse, traj_store)
        worker.__prefill_engine_box = box
    engine, prefill_state, kv_state, phase_runtime, prefix_reuse, traj_store = box

    # Sync state owners if the test replaced worker._prefix / worker._traj after bind.
    if getattr(worker, "_prefix", None) is not None:
        prefix_reuse = worker._prefix
        engine._prefix_reuse = prefix_reuse
    if getattr(worker, "_traj", None) is not None:
        traj_store = worker._traj
        engine._traj_store = traj_store

    # Sync prefix_reuse config / coordinator fields from fake worker attributes.
    if hasattr(worker, "prefix_cache_runtime_config"):
        prefix_reuse.prefix_cache_runtime_config = worker.prefix_cache_runtime_config
    if hasattr(worker, "prefix_cache_coordinator"):
        prefix_reuse.prefix_cache_coordinator = worker.prefix_cache_coordinator

    # Sync kv_state host view from fake worker attribute.
    if hasattr(worker, "host_paged_kv_worker_view"):
        kv_state.host_paged_kv_worker_view = worker.host_paged_kv_worker_view

    # Sync PrefillRuntimeState fields from fake worker attributes.
    if hasattr(worker, "_prefill_pool_base"):
        prefill_state.pool_base = worker._prefill_pool_base
    if hasattr(worker, "_prefill_pool_page_budget"):
        prefill_state.pool_page_budget = worker._prefill_pool_page_budget
    if hasattr(worker, "_prefill_pool_wave"):
        prefill_state.pool_wave = worker._prefill_pool_wave
    if hasattr(worker, "_prefill_wave_uuids"):
        prefill_state.wave_uuids = worker._prefill_wave_uuids

    # Sync PhaseRuntime prefill debug dict from fake worker attributes.
    debug_vals = getattr(worker, "_phase_prefill_debug", None)
    if debug_vals is None:
        debug_vals = getattr(worker, "_debug_state_values", None)
    phase_runtime.phase_prefill_debug = dict(debug_vals) if debug_vals else {}

    # Build immutable PrefillDeploymentConfig from fake worker attributes.
    cfg = prefill_ns["PrefillDeploymentConfig"](
        huggingface_ckpt_name=getattr(worker, "huggingface_ckpt_name", ""),
        torch_device=getattr(worker, "torch_device", "cpu"),
        enable_prefix_cache=bool(getattr(worker, "enable_prefix_cache", False)),
        enable_prepack=bool(getattr(worker, "enable_prepack", True)),
        prefix_integrity=bool(getattr(worker, "_prefix_integrity", False)),
    )

    rank_ctx = getattr(worker, "rank_ctx", None)
    if rank_ctx is None:
        rank = int(getattr(worker, "rank", 0))
        local_rank = int(getattr(worker, "local_rank", 0))
        world_size = int(getattr(worker, "world_size", 1))
        group_size = int(
            getattr(getattr(worker, "parallel_manager", None), "attn_tp_size", 1)
        )
        rank_ctx = SimpleNamespace(
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            decode_group_size=group_size,
            owns_host_kv=getattr(worker, "_owns_host_kv", lambda _seq: True),
        )

    engine.bind_runtime(
        config=cfg,
        rank_ctx=rank_ctx,
        model=getattr(worker, "model", None),
        parallel_manager=getattr(worker, "parallel_manager", None),
        engine_config=getattr(worker, "engine_config", None),
        global_batch=getattr(worker, "global_batch", None),
    )
    return engine, prefill_state


def _worker_methods(names, globals_=None):
    """Compile worker methods or bind real PrefillEngine / prefill_mirror entrypoints."""
    overrides = dict(globals_ or {})
    prefill_ns = None
    if any(name in _MOVED for name in names):
        prefill_overrides = {}
        for key in ("torch", "dist", "DualHostKVCoordinator", "logging"):
            if key in overrides:
                prefill_overrides[key] = overrides[key]
        prefill_ns = load_prefill(prefill_overrides)

    namespace = {
        "List": List, "Optional": Optional, "Sequence": Sequence,
        "hashlib": hashlib, "logging": logging, "math": math,
        "replace": dataclasses.replace,
        "AttnWrapperBase": AttnWrapperBase,
        "DualHostKVCoordinator": type("DualHostKVCoordinator", (), {}),
        **overrides,
    }
    loaded = {}
    for name in names:
        if name in _MOVED:
            engine_fn = getattr(prefill_ns["PrefillEngine"], name)
            sig = inspect.signature(engine_fn)
            kwonly = {
                p.name for p in sig.parameters.values()
                if p.kind is inspect.Parameter.KEYWORD_ONLY
            }

            def _make_engine_adapter(_name=name, _kwonly=kwonly, _ns=prefill_ns):
                def _adapter(worker, *args, **kwargs):
                    engine, prefill_state = _sync_worker_engine(worker, _ns)
                    if "attn_group_size" in _kwonly and "attn_group_size" not in kwargs:
                        if hasattr(worker, "_prefill_attn_tp_size"):
                            kwargs["attn_group_size"] = worker._prefill_attn_tp_size()
                    if "token_cap" in _kwonly and "token_cap" not in kwargs:
                        if hasattr(worker, "_server_prefill_token_cap"):
                            kwargs["token_cap"] = worker._server_prefill_token_cap()
                    if "host_view_is_dual" in _kwonly and "host_view_is_dual" not in kwargs:
                        if hasattr(worker, "_prefill_host_view_is_dual"):
                            kwargs["host_view_is_dual"] = worker._prefill_host_view_is_dual
                    if "host_views_by_group" in _kwonly and "host_views_by_group" not in kwargs:
                        if hasattr(worker, "_host_views_by_group"):
                            kwargs["host_views_by_group"] = worker._host_views_by_group
                    if "owns_host_kv" in _kwonly and "owns_host_kv" not in kwargs:
                        if hasattr(worker, "_owns_host_kv"):
                            kwargs["owns_host_kv"] = worker._owns_host_kv
                    if "trajectory_commit_requested" in _kwonly and "trajectory_commit_requested" not in kwargs:
                        if hasattr(worker, "_trajectory_commit_requested"):
                            kwargs["trajectory_commit_requested"] = worker._trajectory_commit_requested
                    if "trajectory_tokens" in _kwonly and "trajectory_tokens" not in kwargs:
                        if hasattr(worker, "_trajectory_tokens"):
                            kwargs["trajectory_tokens"] = worker._trajectory_tokens
                    if "materialized_pool_layers" in _kwonly and "materialized_pool_layers" not in kwargs:
                        if hasattr(worker, "_materialized_pool_layers"):
                            kwargs["materialized_pool_layers"] = worker._materialized_pool_layers
                    if "debug_flag_enabled" in _kwonly and "debug_flag_enabled" not in kwargs:
                        if hasattr(worker, "_debug_flag_enabled"):
                            kwargs["debug_flag_enabled"] = worker._debug_flag_enabled
                    result = getattr(engine, _name)(*args, **kwargs)
                    if hasattr(worker, "_prefill_pool_wave"):
                        worker._prefill_pool_wave = prefill_state.pool_wave
                    if hasattr(worker, "_prefill_pool_page_budget"):
                        worker._prefill_pool_page_budget = prefill_state.pool_page_budget
                    if hasattr(worker, "_prefill_pool_base"):
                        worker._prefill_pool_base = prefill_state.pool_base
                    return result

                return _adapter

            loaded[name] = _make_engine_adapter()
            continue

        if name == "_mirror_group_host_kv":
            dist_stub = overrides.get("dist")

            def _mirror_adapter(worker, uuids, prefix_states=None, *, trajectory=False, _dist=dist_stub):
                prefill_state = PrefillRuntimeState()
                prefill_state.pool_wave = getattr(worker, "_prefill_pool_wave", None)
                group_size = (
                    worker._decode_attn_tp_size()
                    if hasattr(worker, "_decode_attn_tp_size")
                    else int(getattr(worker.rank_ctx, "decode_group_size", 1))
                )
                _mirror_group_host_kv_fn(
                    uuids=list(uuids),
                    trajectory=trajectory,
                    rank_ctx=worker.rank_ctx,
                    global_batch=worker.global_batch,
                    host_views=worker._host_views_by_group(),
                    prefill_state=prefill_state,
                    prefix_reuse=worker._prefix,
                    traj_store=worker._traj,
                    prefix_states=prefix_states,
                    group_size=group_size,
                    dist_module=_dist,
                )

            loaded[name] = _mirror_adapter
            continue

        source = WORKER
        if name in _CONTEXT_MOVED:
            node = worker_shaped_method_node(name)
        else:
            node = copy.deepcopy(_worker_method_node(name))
        module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
        scope = dict(namespace)
        exec(compile(module, str(source), "exec"), scope)
        loaded[name] = scope[name]
    return loaded


def _worker_probe_debug_keys():
    """``_POOL_PROBE_DEBUG_KEYS`` as prefill_engine.py declares it.

    The keys are module-level literals in the engine module (their only
    reader) so that a prefill which armed no probe never imports a probe
    module to find that out; the compiled seam methods close over them, so the
    harness has to supply them.
    """
    literals = {
        node.targets[0].id: node.value.value
        for node in ENGINE_TREE.body
        if isinstance(node, ast.Assign) and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }
    assign = next(
        node for node in ENGINE_TREE.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "_POOL_PROBE_DEBUG_KEYS"
    )
    return tuple(literals[element.id] for element in assign.value.elts)


def _bind(worker, methods):
    for name, function in methods.items():
        setattr(worker, name, types.MethodType(function, worker))
    return worker


# --------------------------------------------------------------------------- #
#  Fakes
# --------------------------------------------------------------------------- #


class FakeCuda:
    """Just enough of ``torch.cuda`` for the planner's memory accounting."""

    def __init__(self, free_bytes):
        self.free_bytes = int(free_bytes)

    def synchronize(self, device=None):
        pass

    def empty_cache(self):
        pass

    def mem_get_info(self, device=None):
        return self.free_bytes, 1 << 40

    def memory_reserved(self, device=None):
        return 0

    def memory_allocated(self, device=None):
        return 0

    def reset_peak_memory_stats(self, device=None):
        pass


def _fake_torch(free_bytes):
    return SimpleNamespace(
        empty=torch.empty, tensor=torch.tensor, zeros_like=torch.zeros_like,
        int64=torch.int64, cuda=FakeCuda(free_bytes),
    )


class FakeDist:
    """MIN all-reduce / all-gather against configured peer contributions."""

    ReduceOp = SimpleNamespace(MIN="min", MAX="max")

    def __init__(self, *, peer_budget=None, peer_digest=None, world_size=2):
        self.peer_budget = peer_budget
        self.peer_digest = peer_digest
        self.slots = [None] * world_size
        self.rank = 0
        self.reduced = []
        self.gathered = []
        self.object_calls = 0

    def all_reduce(self, tensor, op=None, group=None):
        assert op == self.ReduceOp.MIN, op
        assert group is not None, "the pool budget must reduce over the group"
        self.reduced.append([int(value) for value in tensor.tolist()])
        if self.peer_budget is not None:
            # The planner reduces [pages, slots, materialization vote]; pool
            # construction reduces a 1-wide [pages] tensor over the same
            # group. A scripted peer that says nothing about the trailing
            # values contributes a value the MIN ignores -- for the vote that
            # is 1, "this peer confirms".
            values = list(self.peer_budget[: tensor.numel()])
            while len(values) < tensor.numel():
                values.append(1)
            peer = torch.tensor(values, dtype=tensor.dtype)
            torch.minimum(tensor, peer, out=tensor)

    def all_gather(self, out, tensor, group=None):
        assert group is not None, "the plan digest must gather over the group"
        self.gathered.append(int(tensor.item()))
        for slot in out:
            slot.copy_(tensor)
        if self.peer_digest is not None:
            out[-1].fill_(int(self.peer_digest))

    def all_gather_object(self, out, payload):
        # Ranks run sequentially, so a slot holds whatever that rank published.
        self.object_calls += 1
        self.slots[self.rank] = payload
        for index, value in enumerate(self.slots):
            out[index] = value


class FakeBackend:
    """One host-KV region of one KV group, shared by every rank of the node."""

    def __init__(self, first_page):
        self.pages = {}
        self.released = []
        self.unregistered = []
        self.next_page = first_page


class FakeView:
    """A worker view: a LOCAL page table over a shared backend region."""

    def __init__(self, backend, rank):
        self.backend = backend
        self.rank = rank
        self.table = {}

    def register_sequences(self, global_ids):
        for global_id in global_ids:
            self.table[global_id] = list(self.backend.pages.get(global_id, ()))

    def allocate_pages_for_sequences(self, seq_token_pairs):
        for global_id, tokens in seq_token_pairs:
            new = [
                self.backend.next_page + offset
                for offset in range(-(-int(tokens) // PAGE_TOKENS))
            ]
            self.backend.next_page += len(new)
            self.backend.pages.setdefault(int(global_id), []).extend(new)
            self.table.setdefault(int(global_id), []).extend(new)

    def build_page_table(self, global_ids):
        return [list(self.table.get(global_id, ())) for global_id in global_ids]

    def set_sequence_pages(self, global_id, page_ids):
        self.table[int(global_id)] = [int(page) for page in page_ids]

    def release_sequence_pages(self, global_ids):
        self.backend.released.append((self.rank, list(global_ids)))
        for global_id in global_ids:
            self.backend.pages.pop(int(global_id), None)
            self.table.pop(int(global_id), None)

    def unregister_sequences(self, global_ids):
        # Local-only: drops this view's record, never the shared pages.
        self.backend.unregistered.append((self.rank, list(global_ids)))
        for global_id in global_ids:
            self.table.pop(int(global_id), None)


class RecordingCoordinator:
    def __init__(self):
        self.released = []

    def release_attachment(self, handle):
        self.released.append(int(handle))


def _seqs():
    return {
        uuid: SimpleNamespace(
            uuid=uuid,
            global_idx=global_id,
            assigned_rank=0,
            decode_dp_group=0,
            prompt_length=len(prompt),
            input_ids=torch.tensor([prompt], dtype=torch.long),
        )
        for uuid, global_id, prompt in zip(UUIDS, GLOBAL_IDS, PROMPTS)
    }


def _stub_heavy_modules(monkeypatch, *, free_state_slots):
    """Serve the imports whose real modules need the compiled engine/CUDA."""
    monkeypatch.setitem(
        sys.modules, "batchgen.kv_cache.host_kv_mananger_config",
        SimpleNamespace(build_gpu_kv_config=lambda *args, **kwargs: GEOMETRY),
    )
    monkeypatch.setitem(
        sys.modules, "batchgen.decode_dp_group",
        SimpleNamespace(
            host_kv_owner_rank=lambda group, size: int(group) * size,
            # The mirror's page-table halves are the real shared helpers.
            host_page_table_payload=_dp_group.host_page_table_payload,
            install_host_page_tables=_dp_group.install_host_page_tables,
            require_serve_group_within_node=(
                _dp_group.require_serve_group_within_node
            ),
        ),
    )
    state_manager = (
        None if free_state_slots is None else SimpleNamespace(
            get_stats=lambda: SimpleNamespace(
                num_free_state_items=int(free_state_slots)
            )
        )
    )
    monkeypatch.setitem(
        sys.modules, "batchgen.models.moonshotai.kimi_linear.wrappers",
        SimpleNamespace(KimiLinearKDAWrapper=SimpleNamespace(
            state_manager=state_manager,
            slot_manager=None if state_manager is None else object(),
        )),
    )


def _plan_worker(
    *, free_pages, fake_dist, attn_tp_size=2, layout=K3_LAYOUT, rank=0,
    token_cap=TOKEN_CAP,
):
    """A fake worker holding only what the pool planner reads."""
    methods = _worker_methods(
        [
            "_plan_prefill_pool_wave",
            "_check_pool_plan_identical",
            "_prefill_pool_layout",
            "_prefill_host_view_is_dual",
            "_prefill_pool_psm_layout",
            "_prefill_pool_page_dims",
            "_prefill_pool_group",
            "_prefill_pool_free_state_slots",
            "_replace_prefix_lookup_hits",
            "_decode_attn_tp_size",
            "_prefill_attn_tp_size",
            "_construct_prefill_pool",
            "_prefill_pool_page_bytes",
            # The executor and the pool are built with the probes of the
            # server's debug state, read ONCE per wave.
            "_pool_pad_poison_enabled",
            "_new_pool_kernel_dump_recorder",
            "_pool_probe_debug",
            # The adopted debug state _trajectory_commit_requested reads.
            "_debug_values",
            # M3 Slice 3 plan input: with the trajectory flag off these
            # return "no hits" and the plan is the pre-Slice-3 one.
            "_materialized_prefix_hits",
            "_unmaterializable_frontier",
            "_trajectory_commit_requested",
            "_owns_host_kv",
            "_debug_flag_enabled",
            # The server's prefill token cap, fixed by its prefill MoE mode.
            "_server_prefill_token_cap",
            "_server_prefill_moe_mode",
            # The plan-time restore decision every return path settles; with
            # no attachment it has nothing to decline.
            "_settle_trajectory_restore_plan",
        ],
        {
            "torch": _fake_torch(free_pages * K3_PAGE_BYTES),
            "_POOL_PROBE_DEBUG_KEYS": _worker_probe_debug_keys(),
            "dist": fake_dist,
            # The pool layout branches on the DSA dual-region coordinator; a
            # single-region model (GPT-OSS, K3) is not an instance of it.
            "DualHostKVCoordinator": type("DualHostKVCoordinator", (), {}),
        },
    )
    parallel_manager = SimpleNamespace(
        attn_tp_size=attn_tp_size,
        attn_tp_group="group" if attn_tp_size > 1 else None,
    )
    if layout is not None:
        parallel_manager.prefill_pool_layout = lambda: dict(layout)
        parallel_manager.supports_group_pool_prefill = lambda: True
    worker = SimpleNamespace(
        _server_layout=attention_group_layout(attn_tp_size),
        torch_device="cpu",
        huggingface_ckpt_name="moonshotai/Kimi-K3",
        parallel_manager=parallel_manager,
        engine_config=SimpleNamespace(Module_Batching_Config=SimpleNamespace(
            prefill_micro_batch_token_cap=token_cap,
            prefill_prefix_pool_workspace_bytes=0,
        )),
        prefix_cache_runtime_config=SimpleNamespace(
            group_specs=(SimpleNamespace(raw_page_tokens=PAGE_TOKENS),),
        ),
        host_paged_kv_worker_view=object(),
        global_batch=SimpleNamespace(get_sequence=_seqs().get),
        prefix_cache_coordinator=RecordingCoordinator(),
        _prefill_pool_base=(0, 0, 0),
        # No trajectory frontier in play: no attachment, no mirrored index.
        # The server's debug state as the wave adopted it: empty, unless a
        # test arms a probe (``_pool_with_debug``).
        _debug_state_values=None,
        _phase_prefill_debug={},
        # The planner reads the cached prefill-phase page budget (pages) and
        # prompts through the trajectory-book contract.
        _prefill_pool_page_budget=free_pages,
        # The wave _begin_prefill_wave resolved, on a streamed server.
        _prefill_wave_uuids=("wave",),
        _server_prefill_moe_mode_resolved=("streamed",),
    )
    attach_identity(
        worker,
        rank=rank, world_size=attn_tp_size, local_world_size=8, local_rank=0,
        decode_group_size=attn_tp_size,
    )
    attach_prefix_state(worker, prefix_sequence_states={})
    attach_trajectory_state(
        worker,
        trajectory_attachments={},
        trajectory_session_groups=None,
    )
    worker._trajectory_tokens = (
        lambda seq, length=None, **_: seq.input_ids[0, :length]
    )
    return _bind(worker, methods)


# --------------------------------------------------------------------------- #
#  (i) The page and state budgets are the group MIN, and the pool is sized
#      from the PSM layout, not from the Host geometry
# --------------------------------------------------------------------------- #


def _pool_with_debug(monkeypatch, debug):
    _stub_heavy_modules(monkeypatch, free_state_slots=32)
    worker = _plan_worker(free_pages=20, fake_dist=FakeDist(peer_budget=[16, 32]))
    if debug is not None:
        worker._debug_state_values = dict(debug)
        worker._phase_prefill_debug = dict(debug)
    wave = worker._plan_prefill_pool_wave(UUIDS, {})
    assert wave is not None
    worker._construct_prefill_pool(wave)
    return wave


def test_the_executor_is_built_without_the_pad_poison_probe(monkeypatch):
    """Production default: no batch asked, so the page table pads with 0."""
    wave = _pool_with_debug(monkeypatch, None)

    assert wave.executor.pad_poison is False


def test_a_batch_can_arm_the_pad_poison_probe(monkeypatch):
    """``debug_state.prefix_pool_pad_poison`` reaches the chunk executor."""
    wave = _pool_with_debug(monkeypatch, {"prefix_pool_pad_poison": True})

    assert wave.executor.pad_poison is True


def test_another_batch_flag_does_not_arm_the_pad_poison_probe(monkeypatch):
    """Only its own flag arms it; an unrelated debug dict leaves it off."""
    wave = _pool_with_debug(monkeypatch, {"prefix_pool_offload_check": True})

    assert wave.executor.pad_poison is False


@pytest.mark.parametrize("mode", ["sync", "nosync"])
def test_a_batch_can_arm_the_kernel_dump_in_either_mode(
    monkeypatch, tmp_path, mode
):
    """``prefix_pool_dump_kernel_args`` reaches the pool, with its dump dir."""
    wave = _pool_with_debug(monkeypatch, {
        "prefix_pool_dump_kernel_args": mode,
        "prefix_pool_dump_dir": str(tmp_path),
    })

    recorder = wave.pool.kernel_dump
    assert recorder is not None
    assert recorder.mode == mode
    assert recorder.rank == 0
    assert recorder.directory == str(tmp_path / "pool_dump_rank0")
    assert recorder.page_tokens == wave.page_tokens
    # Row metadata can name a live member only if the global ids came along.
    assert list(recorder.global_ids) == list(wave.global_ids)


def test_the_kernel_dump_is_off_by_default(monkeypatch):
    assert _pool_with_debug(monkeypatch, None).pool.kernel_dump is None


def test_another_batch_flag_does_not_arm_the_kernel_dump(monkeypatch):
    wave = _pool_with_debug(monkeypatch, {"prefix_pool_pad_poison": True})

    assert wave.pool.kernel_dump is None


def test_a_mistyped_dump_mode_is_refused_by_name_and_the_wave_survives(
    monkeypatch, caplog
):
    """Not silently off, and not fatal either.

    A typo must never read as a clean run, which is why ``parse_dump_mode``
    refuses it rather than returning None. But the refusal is a DIAGNOSTICS
    failure, so it costs the dump and not the prefill: it lands as one
    ``probe_error`` WARNING naming the flag and the bad value, and the wave is
    built with no dump recorder. Observability must not take down what it
    observes.
    """

    with caplog.at_level(logging.WARNING):
        wave = _pool_with_debug(
            monkeypatch, {"prefix_pool_dump_kernel_args": "synch"}
        )

    assert wave.pool.kernel_dump is None
    line = next(
        record.getMessage() for record in caplog.records
        if "PROBE_ERROR" in record.getMessage()
    )
    assert "probe=kernel_dump.setup" in line
    assert "prefix_pool_dump_kernel_args" in line and "'synch'" in line


def test_pool_budget_is_the_group_minimum(monkeypatch):
    _stub_heavy_modules(monkeypatch, free_state_slots=32)
    # This rank could hold 20 pages; the tightest rank of its group only 16.
    fake_dist = FakeDist(peer_budget=[16, 32])
    worker = _plan_worker(free_pages=20, fake_dist=fake_dist)

    wave = worker._plan_prefill_pool_wave(UUIDS, {})

    # [pages, slots, materialization vote]: a wave with no hits still votes
    # "confirmed" (1 -- the rank has nothing to object to) in the one reduce.
    assert fake_dist.reduced == [[20, 32, 1]], (
        "the rank must contribute its own budget"
    )
    assert wave is not None
    assert wave.total_pages == 16
    # The pool is built in the prefill phase; the group's 16 pages are each the
    # PSM's expanded 192/128-style page (320 B here), not the Host latent page.
    worker._construct_prefill_pool(wave)
    assert wave.pool.num_pages == 16
    assert wave.pool.page_bytes == K3_PAGE_BYTES
    assert wave.pool.k.shape == (2, 16, PAGE_TOKENS, 2, 6)
    assert wave.pool.v.shape == (2, 16, PAGE_TOKENS, 2, 4)
    # Every chunk token lives in the pool, so the chunk is capped by the pages
    # left over for the segments those tails read: (16 - 2) // 2 pages.
    assert wave.plan.chunk_tokens == 28 < TOKEN_CAP
    assert len(wave.plan.segments) == 1
    assert wave.plan.segments[0].token_end == len(SHARED)


def test_host_geometry_still_sizes_a_model_without_a_psm_layout(monkeypatch):
    # GPT-OSS/GLM/HY4 declare no custom PSM layout, so the pool stays the Host
    # geometry's while the universal half-pool chunk cap still reserves half
    # the pool pages for shared segments: (20 - 2) // 2 * 4 = 36 < TOKEN_CAP.
    _stub_heavy_modules(monkeypatch, free_state_slots=None)
    fake_dist = FakeDist()
    worker = _plan_worker(
        free_pages=20, fake_dist=fake_dist, attn_tp_size=1, layout=None,
    )
    # The cached budget is already in pool pages; without a PSM layout the
    # page is the Host geometry's.
    host_page_bytes = 2 * PAGE_TOKENS * 1 * (8 + 8) * 2

    wave = worker._plan_prefill_pool_wave(UUIDS, {})

    assert fake_dist.reduced == [] and fake_dist.gathered == []
    assert wave.total_pages == 20
    worker._construct_prefill_pool(wave)
    assert wave.pool.page_bytes == host_page_bytes
    assert wave.pool.num_pages == 20
    assert wave.pool.k.shape[-2:] == (1, 8)
    assert wave.plan.chunk_tokens == 36


# --------------------------------------------------------------------------- #
#  (ii) A plan that is not identical across the group is named, not run
# --------------------------------------------------------------------------- #


def test_diverging_plan_digest_raises(monkeypatch):
    _stub_heavy_modules(monkeypatch, free_state_slots=32)
    fake_dist = FakeDist(peer_budget=[16, 32], peer_digest=1234567)
    worker = _plan_worker(free_pages=20, fake_dist=fake_dist)

    with pytest.raises(RuntimeError, match="diverged inside the serve group"):
        worker._plan_prefill_pool_wave(UUIDS, {})

    assert len(fake_dist.gathered) == 1


def test_identical_plans_pass_the_digest_check(monkeypatch):
    _stub_heavy_modules(monkeypatch, free_state_slots=32)
    fake_dist = FakeDist(peer_budget=[16, 32])
    worker = _plan_worker(free_pages=20, fake_dist=fake_dist)

    assert worker._plan_prefill_pool_wave(UUIDS, {}) is not None
    assert len(fake_dist.gathered) == 1


# --------------------------------------------------------------------------- #
#  (iii) The recurrent-state budget falls back uniformly over the group
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("rank", [0, 1])
def test_too_few_state_slots_drops_the_pool_on_every_rank(monkeypatch, rank):
    # One segment plus two sequences need three slots; the tightest rank of the
    # group has two, so EVERY rank must take the existing path.
    _stub_heavy_modules(monkeypatch, free_state_slots=32 if rank else 2)
    fake_dist = FakeDist(peer_budget=[16, 2])
    worker = _plan_worker(free_pages=20, fake_dist=fake_dist, rank=rank)

    assert worker._plan_prefill_pool_wave(UUIDS, {}) is None
    # A declined plan leaves the lookup states untouched; the CALLER releases
    # the hits for a pool-only model (K3), uniformly across the group.
    # migrated: worker._prefix_sequence_states -> worker._prefix.prefix_sequence_states, same owner object.
    assert worker._prefix.prefix_sequence_states == {}


def test_enough_state_slots_keeps_the_pool(monkeypatch):
    _stub_heavy_modules(monkeypatch, free_state_slots=3)
    worker = _plan_worker(
        free_pages=20, fake_dist=FakeDist(peer_budget=[16, 3]),
    )

    wave = worker._plan_prefill_pool_wave(UUIDS, {})

    assert wave is not None
    assert len(wave.plan.segments) + len(PROMPTS) == 3


def test_a_short_slot_budget_pools_the_segments_it_can_fund(monkeypatch):
    # Two pairs, each sharing its own two-block prefix: two segments plus four
    # sequences need six slots. With five, the wave used to decline outright;
    # it now pools the one segment the spare slot funds and recomputes the
    # other pair's prefix, identically on every rank (group-MIN budget).
    pair_a = list(range(300, 300 + 2 * PAGE_TOKENS))
    pair_b = list(range(600, 600 + 2 * PAGE_TOKENS))
    prompts = [pair_a + [1, 2], pair_a + [3, 4], pair_b + [5, 6], pair_b + [7, 8]]
    uuids = ["w", "x", "y", "z"]
    seqs = {
        uuid: SimpleNamespace(
            uuid=uuid, global_idx=10 + i, assigned_rank=0, decode_dp_group=0,
            prompt_length=len(prompt),
            input_ids=torch.tensor([prompt], dtype=torch.long),
        )
        for i, (uuid, prompt) in enumerate(zip(uuids, prompts))
    }
    _stub_heavy_modules(monkeypatch, free_state_slots=32)
    worker = _plan_worker(free_pages=64, fake_dist=FakeDist(peer_budget=[64, 5]))
    worker.global_batch = SimpleNamespace(get_sequence=seqs.get)

    wave = worker._plan_prefill_pool_wave(uuids, {})

    assert wave is not None
    assert len(wave.plan.segments) == 1
    assert len(wave.plan.segments) + len(prompts) <= 5
    assert wave.plan.saved_tokens == 2 * PAGE_TOKENS


def test_a_model_without_recurrent_state_never_checks_slots(monkeypatch):
    # -1 means "no such state"; the comparison must not fire on it.
    _stub_heavy_modules(monkeypatch, free_state_slots=None)
    worker = _plan_worker(free_pages=20, fake_dist=FakeDist(peer_budget=[16, -1]))

    assert worker._prefill_pool_free_state_slots() == -1
    assert worker._plan_prefill_pool_wave(UUIDS, {}) is not None


# --------------------------------------------------------------------------- #
#  (iv) Segment Host pages: the leader allocates, the followers mirror
# --------------------------------------------------------------------------- #


def _real_wave():
    plan = plan_wave_prefix_sharing(
        PROMPTS, block_tokens=PAGE_TOKENS, pool_pages=8, chunk_tokens=28,
    )
    assert len(plan.segments) == 1
    pool = PrefillPrefixPool(
        num_layers=2, num_pages=16, page_tokens=PAGE_TOKENS, num_kv_heads=2,
        head_dim=6, dtype=torch.bfloat16, device="cpu", v_head_dim=4,
    )
    return wave_runtime.PoolWave(
        plan=plan, prompts=PROMPTS, uuids=list(UUIDS), global_ids=list(GLOBAL_IDS),
        page_tokens=pool.page_tokens, total_pages=pool.num_pages,
        pool=pool, executor=PoolChunkExecutor(plan, PROMPTS, pool),
    )


def _mirror_worker(rank, *, views, wave, fake_dist, states=None):
    methods = _worker_methods(
        [
            "_mirror_group_host_kv",
            "_allocate_prefill_pool_host_pages",
            "_prefill_pool_segment_host_pages",
            "_next_pool_segment_sid",
            "_owns_host_kv",
            "_decode_attn_tp_size",
            "_prefill_attn_tp_size",
        ],
        {"dist": fake_dist},
    )
    worker = SimpleNamespace(
        _server_layout=attention_group_layout(2),
        parallel_manager=SimpleNamespace(attn_tp_size=2),
        global_batch=SimpleNamespace(get_sequence=_seqs().get),
        host_paged_kv_worker_view=views[0],
        _host_views_by_group=lambda: views,
        _prefill_pool_wave=wave,
        # 方案甲: the mirror now carries the per-sequence KDA record arenas;
        # these fakes model a deployment without recurrent state.
        _recurrent_record_mirror_payload=lambda uuids: {},
        _adopt_recurrent_record_mirror=lambda payload: None,
    )
    attach_identity(worker, rank=rank, world_size=2, local_world_size=8,
                    decode_group_size=2)
    attach_prefix_state(
        worker,
        prefix_sequence_states=states if states is not None else {},
        pool_member_sids={},
        pool_sid_members={},
        pool_sid_counter=0,
    )
    attach_trajectory_state(worker)
    return _bind(worker, methods)


def _fresh_states():
    return {
        global_id: PrefixCacheSequenceState(
            lookup_result=None, attached_tokens=len(SHARED),
            compute_cached_tokens=len(SHARED),
        )
        for global_id in GLOBAL_IDS
    }


def test_follower_installs_the_leaders_segment_pages(monkeypatch):
    _stub_heavy_modules(monkeypatch, free_state_slots=32)
    backends = {0: FakeBackend(1000)}
    views_by_rank = {
        rank: {group: FakeView(backend, rank) for group, backend in backends.items()}
        for rank in (0, 1)
    }
    fake_dist = FakeDist(world_size=2)
    waves, workers, states = {}, {}, {}

    for rank in (0, 1):
        fake_dist.rank = rank
        waves[rank] = _real_wave()
        states[rank] = _fresh_states()
        worker = _mirror_worker(
            rank, views=views_by_rank[rank], wave=waves[rank],
            fake_dist=fake_dist, states=dict(states[rank]),
        )
        workers[rank] = worker
        local_states = dict(states[rank])
        if worker._owns_host_kv(_seqs()["a"]):
            worker._allocate_prefill_pool_host_pages(
                views_by_rank[rank], local_states
            )
        worker._mirror_group_host_kv(UUIDS, local_states)
        worker.states = local_states

    leader, follower = waves[0], waves[1]
    # The pseudo sequence ids and their pages are the leader's on both ranks.
    assert leader.segment_sids and follower.segment_sids == leader.segment_sids
    assert follower.segment_host_pages == leader.segment_host_pages
    sid = leader.segment_sids[0]
    assert sid < 0
    assert views_by_rank[1][0].table[sid] == views_by_rank[0][0].table[sid]
    assert len(views_by_rank[0][0].table[sid]) == len(SHARED) // PAGE_TOKENS
    # Nothing was allocated a second time: the follower only set a page table.
    assert views_by_rank[1][0].backend is views_by_rank[0][0].backend
    # migrated: workers[1]._pool_member_sids -> workers[1]._prefix.pool_member_sids, same owner object.
    assert workers[1]._prefix.pool_member_sids == {}
    # The follower also took the leader's chain for each member sequence.
    for global_id in GLOBAL_IDS:
        assert workers[1].states[global_id].shared_page_ids_for_group(0) == tuple(
            leader.segment_host_pages[0][0]
        )


def test_follower_refuses_a_leader_that_planned_no_wave(monkeypatch):
    # A leader without a wave while this rank has one is a plan divergence the
    # digest check cannot see (it ran before the early returns), so name it.
    _stub_heavy_modules(monkeypatch, free_state_slots=32)
    backends = {0: FakeBackend(1000)}
    fake_dist = FakeDist(world_size=2)

    fake_dist.rank = 0
    leader = _mirror_worker(
        0, views={0: FakeView(backends[0], 0)}, wave=None, fake_dist=fake_dist,
    )
    leader._mirror_group_host_kv(UUIDS, _fresh_states())

    fake_dist.rank = 1
    follower = _mirror_worker(
        1, views={0: FakeView(backends[0], 1)}, wave=_real_wave(),
        fake_dist=fake_dist,
    )
    with pytest.raises(RuntimeError, match="planned no prefix pool wave"):
        follower._mirror_group_host_kv(UUIDS, {})


# --------------------------------------------------------------------------- #
#  (v) Commit and release are the leader's; a follower drops local state only
# --------------------------------------------------------------------------- #


def _finish_worker(rank, *, views, wave, states, coordinator):
    methods = _worker_methods(
        [
            "_finish_prefill_pool_wave",
            "_release_pool_segment_refs",
            "_owns_host_kv",
            "_decode_attn_tp_size",
            "_prefill_attn_tp_size",
        ],
    )
    worker = SimpleNamespace(
        _server_layout=attention_group_layout(2),
        parallel_manager=SimpleNamespace(attn_tp_size=2),
        global_batch=SimpleNamespace(get_sequence=_seqs().get),
        prefix_cache_coordinator=coordinator,
        prefix_cache_runtime_config=SimpleNamespace(
            namespace_digest=(1, 2, 3, 4), publish_boundary_tokens=PAGE_TOKENS,
            max_nodes=64,
        ),
        _prefill_pool_wave=wave,
        _host_views_by_group=lambda: views,
    )
    attach_identity(worker, rank=rank, world_size=2, local_world_size=8,
                    decode_group_size=2)
    attach_prefix_state(
        worker,
        prefix_sequence_states=states,
        pool_member_sids={},
        pool_sid_members={},
    )
    return _bind(worker, methods)


@pytest.fixture
def recorded_commit(monkeypatch):
    """Record the coordinator side of the wave finish instead of running it."""
    calls = {"commit": [], "attach": []}
    monkeypatch.setattr(
        wave_runtime, "commit_pool_segments",
        lambda wave, **kwargs: calls["commit"].append(wave) or [7],
    )
    monkeypatch.setattr(
        wave_runtime, "attach_pool_members",
        lambda wave, **kwargs: calls["attach"].append(wave) or {0: 11, 1: 12},
    )
    return calls


def test_leader_commits_the_wave_and_keeps_its_pages(monkeypatch, recorded_commit):
    _stub_heavy_modules(monkeypatch, free_state_slots=32)
    backend = FakeBackend(1000)
    views = {0: FakeView(backend, 0)}
    wave = _real_wave()
    wave.segment_sids = {0: -1}
    wave.segment_host_pages = {0: {0: [1000, 1001]}}
    states = _fresh_states()
    coordinator = RecordingCoordinator()
    worker = _finish_worker(
        0, views=views, wave=wave, states=states, coordinator=coordinator,
    )

    worker._finish_prefill_pool_wave()

    assert recorded_commit["commit"] == [wave] and recorded_commit["attach"] == [wave]
    assert coordinator.released == [7]  # the chain handles the commit pinned
    assert backend.unregistered == [] and backend.released == []
    for index, global_id in enumerate(GLOBAL_IDS):
        assert states[global_id].commit_attachment_handles == (11 + index,)
    assert worker._prefill_pool_wave is None


def test_follower_finish_drops_its_mirror_without_committing(
    monkeypatch, recorded_commit,
):
    _stub_heavy_modules(monkeypatch, free_state_slots=32)
    backend = FakeBackend(1000)
    views = {0: FakeView(backend, 1)}
    views[0].set_sequence_pages(-1, [1000, 1001])
    wave = _real_wave()
    wave.segment_sids = {0: -1}
    wave.segment_host_pages = {0: {0: [1000, 1001]}}
    states = _fresh_states()
    coordinator = RecordingCoordinator()
    worker = _finish_worker(
        1, views=views, wave=wave, states=states, coordinator=coordinator,
    )

    worker._finish_prefill_pool_wave()

    assert recorded_commit == {"commit": [], "attach": []}
    assert coordinator.released == []
    # Local record gone, shared pages untouched.
    assert backend.unregistered == [(1, [-1])]
    assert backend.released == []
    assert views[0].table == {}
    assert worker._prefill_pool_wave is None
    # And a later member release frees nothing: the refcount is the leader's.
    worker._release_pool_segment_refs(GLOBAL_IDS[0])
    assert backend.released == []


def test_leader_release_frees_segment_pages_after_its_last_member(monkeypatch):
    _stub_heavy_modules(monkeypatch, free_state_slots=32)
    backend = FakeBackend(1000)
    views = {0: FakeView(backend, 0)}
    worker = _finish_worker(
        0, views=views, wave=None, states={}, coordinator=RecordingCoordinator(),
    )
    worker._prefix.pool_member_sids = {gid: (-1,) for gid in GLOBAL_IDS}
    worker._prefix.pool_sid_members = {-1: 2}
    view_builds = []
    build_views = worker._host_views_by_group
    worker._host_views_by_group = lambda: view_builds.append(1) or build_views()

    worker._release_pool_segment_refs(GLOBAL_IDS[0])
    assert backend.released == []  # one member still reads the segment
    # Nothing was freed, so the Host views were not even built.
    assert view_builds == []

    worker._release_pool_segment_refs(GLOBAL_IDS[1])
    assert backend.released == [(0, [-1])]
    assert view_builds == [1]


def test_pool_segment_release_takes_the_decode_context_not_the_worker():
    """The release body reads the prefix state and the Host views from the
    context; it has no worker parameter and no rebinding to one."""
    source = (Path(__file__).resolve().parents[2]
              / "batchgen" / "worker" / "kv_capacity_engine.py").read_text()
    engine = next(node for node in ast.parse(source).body
                  if isinstance(node, ast.ClassDef) and node.name == "KVCapacityEngine")
    method = next(node for node in engine.body
                  if isinstance(node, ast.FunctionDef)
                  and node.name == "_release_pool_segment_refs")
    assert [arg.arg for arg in method.args.args] == ["self", "ctx", "global_id"]
    names = {node.id for node in ast.walk(method) if isinstance(node, ast.Name)}
    assert "worker" not in names
    body = ast.unparse(method)
    assert "ctx.sched.prefix.release_pool_segment_refs" in body
    assert "self._host_views_by_group(ctx)" in body


def _release_worker(monkeypatch, *, member_sids, sid_members):
    """A leader holding the given pool bookkeeping, counting Host-view fetches."""
    _stub_heavy_modules(monkeypatch, free_state_slots=32)
    backend = FakeBackend(1000)
    views = {0: FakeView(backend, 0)}
    worker = _finish_worker(
        0, views=views, wave=None, states={}, coordinator=RecordingCoordinator(),
    )
    worker._prefix.pool_member_sids = dict(member_sids)
    worker._prefix.pool_sid_members = dict(sid_members)
    view_builds = []
    build_views = worker._host_views_by_group
    worker._host_views_by_group = lambda: view_builds.append(1) or build_views()
    return worker, backend, view_builds


def test_release_of_a_sequence_without_pool_segments_touches_no_host_view(monkeypatch):
    worker, backend, view_builds = _release_worker(
        monkeypatch, member_sids={}, sid_members={-1: 1},
    )

    worker._release_pool_segment_refs(GLOBAL_IDS[0])

    assert view_builds == []
    assert backend.released == [] and backend.unregistered == []
    assert worker._prefix.pool_sid_members == {-1: 1}


def test_release_frees_several_segments_one_at_a_time(monkeypatch):
    worker, backend, view_builds = _release_worker(
        monkeypatch,
        member_sids={GLOBAL_IDS[0]: (-1, -2)}, sid_members={-1: 1, -2: 1},
    )

    worker._release_pool_segment_refs(GLOBAL_IDS[0])

    assert backend.released == [(0, [-1]), (0, [-2])]
    assert backend.unregistered == [(0, [-1]), (0, [-2])]
    # The Host views are fetched once per freed segment.
    assert view_builds == [1, 1]
    assert worker._prefix.pool_sid_members == {}


def test_release_frees_a_segment_before_a_later_one_fails(monkeypatch):
    # The chain names a segment that has no count. The segment before it has
    # lost its last member and its pages must not be stranded by the failure.
    worker, backend, view_builds = _release_worker(
        monkeypatch,
        member_sids={GLOBAL_IDS[0]: (-1, -2)}, sid_members={-1: 1},
    )

    with pytest.raises(KeyError):
        worker._release_pool_segment_refs(GLOBAL_IDS[0])

    assert backend.released == [(0, [-1])]
    assert backend.unregistered == [(0, [-1])]
    assert view_builds == [1]


def test_release_counts_the_next_segment_only_after_releasing_the_previous(monkeypatch):
    # The counts as each segment's pages go: the segment after it must still
    # be counted, so a release never runs with later segments already dropped.
    worker, backend, view_builds = _release_worker(
        monkeypatch,
        member_sids={GLOBAL_IDS[0]: (-1, -2)}, sid_members={-1: 1, -2: 1},
    )
    view = worker._host_views_by_group()[0]
    view_builds.clear()
    counts_at_release = []
    release_pages = view.release_sequence_pages

    def recording_release(ids):
        counts_at_release.append((list(ids), dict(worker._prefix.pool_sid_members)))
        release_pages(ids)

    view.release_sequence_pages = recording_release

    worker._release_pool_segment_refs(GLOBAL_IDS[0])

    assert counts_at_release == [([-1], {-2: 1}), ([-2], {})]


def test_a_failed_page_release_leaves_the_later_segments_counted(monkeypatch):
    worker, backend, view_builds = _release_worker(
        monkeypatch,
        member_sids={GLOBAL_IDS[0]: (-1, -2)}, sid_members={-1: 1, -2: 1},
    )
    view = worker._host_views_by_group()[0]
    view_builds.clear()

    def failing_release(ids):
        raise RuntimeError("page release failed")

    view.release_sequence_pages = failing_release

    with pytest.raises(RuntimeError, match="page release failed"):
        worker._release_pool_segment_refs(GLOBAL_IDS[0])

    assert worker._prefix.pool_sid_members == {-2: 1}
    assert backend.unregistered == []
    assert view_builds == [1]


def test_every_host_view_releases_a_segment_before_the_next_is_counted(monkeypatch):
    # Two Host regions: both must release and unregister a freed segment while
    # the segment after it is still counted.
    _stub_heavy_modules(monkeypatch, free_state_slots=32)
    views = {0: FakeView(FakeBackend(1000), 0), 1: FakeView(FakeBackend(2000), 0)}
    worker = _finish_worker(
        0, views=views, wave=None, states={}, coordinator=RecordingCoordinator(),
    )
    worker._prefix.pool_member_sids = {GLOBAL_IDS[0]: (-1, -2)}
    worker._prefix.pool_sid_members = {-1: 1, -2: 1}
    events = []

    def record(group, kind, call):
        def wrapped(ids):
            events.append((group, kind, list(ids), dict(worker._prefix.pool_sid_members)))
            call(ids)
        return wrapped

    for group, view in views.items():
        view.release_sequence_pages = record(group, "release", view.release_sequence_pages)
        view.unregister_sequences = record(group, "unregister", view.unregister_sequences)

    worker._release_pool_segment_refs(GLOBAL_IDS[0])

    assert events == [
        (0, "release", [-1], {-2: 1}), (0, "unregister", [-1], {-2: 1}),
        (1, "release", [-1], {-2: 1}), (1, "unregister", [-1], {-2: 1}),
        (0, "release", [-2], {}), (0, "unregister", [-2], {}),
        (1, "release", [-2], {}), (1, "unregister", [-2], {}),
    ]


# --------------------------------------------------------------------------- #
#  (vi) A pool wave runs one model pass per planned chunk
# --------------------------------------------------------------------------- #


def _pass_count_worker(wave, *, enable_prepack=False, micro_batch_size=4):
    methods = _worker_methods(["_prefill_model_pass_count"])
    worker = SimpleNamespace(
        rank=0,
        enable_prepack=enable_prepack,
        engine_config=SimpleNamespace(Module_Batching_Config=SimpleNamespace(
            MoE_prefill_micro_batch_size=micro_batch_size,
        )),
        _prefill_pool_wave=wave,
    )
    return _bind(worker, methods)


def test_pass_count_equals_the_planned_chunk_count():
    wave = _real_wave()
    worker = _pass_count_worker(wave)

    # Not the number of whole prompts: a chunk packs pooled segments and tails.
    assert worker._prefill_model_pass_count([0, 1]) == len(wave.plan.chunks)
    assert len(wave.plan.chunks) >= 2
    assert worker._prefill_model_pass_count([]) == 0


def test_pass_count_without_a_wave_is_unchanged():
    worker = _pass_count_worker(None, micro_batch_size=2)

    assert worker._prefill_model_pass_count([0, 1, 2]) == 2


# --------------------------------------------------------------------------- #
#  (vii) The gate: G>1 only for a PSM that declares a group-safe pool prefill
# --------------------------------------------------------------------------- #


def _gate_worker(
    *, attn_tp_size, semantic=PrefixKVGroupSemantic.FULL_KV, workspace=1 << 20,
    group_safe=None, resident_ep=None, enable_prefix_cache=True, integrity=False,
):
    methods = _worker_methods(
        ["_prefill_prefix_pool_enabled", "_pool_prefill_group_safe",
         "_decode_attn_tp_size",
         "_prefill_attn_tp_size"],
    )
    parallel_manager = SimpleNamespace(attn_tp_size=attn_tp_size)
    if group_safe is not None:
        parallel_manager.supports_group_pool_prefill = lambda: group_safe
    if resident_ep is not None:
        parallel_manager.prefill_uses_resident_ep = lambda: resident_ep
    worker = SimpleNamespace(
        _server_layout=attention_group_layout(attn_tp_size),
        enable_prefix_cache=enable_prefix_cache,
        _prefix_integrity=integrity,
        parallel_manager=parallel_manager,
        engine_config=SimpleNamespace(Module_Batching_Config=SimpleNamespace(
            prefill_prefix_pool_workspace_bytes=workspace,
        )),
        prefix_cache_runtime_config=SimpleNamespace(
            group_specs=(SimpleNamespace(semantic=semantic),),
        ),
    )
    return _bind(worker, methods)


def test_g1_gate_is_unchanged():
    # GPT-OSS at G==1: a planner workspace turns the pool on, none leaves it off.
    assert _gate_worker(attn_tp_size=1)._prefill_prefix_pool_enabled()
    assert not _gate_worker(
        attn_tp_size=1, workspace=0
    )._prefill_prefix_pool_enabled()
    assert not _gate_worker(
        attn_tp_size=1, enable_prefix_cache=False
    )._prefill_prefix_pool_enabled()
    # An MLA-latent model is pool-only, so no workspace is a configuration bug.
    with pytest.raises(RuntimeError, match="needs the prefill prefix pool"):
        _gate_worker(
            attn_tp_size=1, semantic=PrefixKVGroupSemantic.MLA_LATENT, workspace=0,
        )._prefill_prefix_pool_enabled()


def test_g_gt_1_is_refused_unless_the_psm_declares_it():
    for kwargs in ({}, {"group_safe": False}):
        worker = _gate_worker(attn_tp_size=8, **kwargs)
        with pytest.raises(RuntimeError, match="runs per DP rank"):
            worker._prefill_prefix_pool_enabled()


def test_g_gt_1_is_admitted_for_a_group_safe_psm():
    worker = _gate_worker(
        attn_tp_size=8, semantic=PrefixKVGroupSemantic.MLA_LATENT,
        group_safe=True, resident_ep=False,
    )
    assert worker._pool_prefill_group_safe()
    assert worker._prefill_prefix_pool_enabled()


def test_resident_ep_prefill_is_still_refused():
    worker = _gate_worker(
        attn_tp_size=8, semantic=PrefixKVGroupSemantic.MLA_LATENT,
        group_safe=True, resident_ep=True,
    )
    with pytest.raises(RuntimeError, match="joins cross-rank collectives"):
        worker._prefill_prefix_pool_enabled()


# --------------------------------------------------------------------------- #
#  (viii) The wave is planned outside the leader gate, and no collective of
#         the pool sits under a rank-dependent condition
# --------------------------------------------------------------------------- #


def _parents(method):
    parents = {}
    for node in ast.walk(method):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


def test_wave_planning_is_reached_outside_the_leader_gate():
    # Planning now lives in the reservation-time attach on PrefixReuseState:
    # every SERVING rank plans (the G>1 plan is a group collective); only the
    # host-KV leader looks up and attaches.
    prefix_path = (
        Path(__file__).resolve().parents[2]
        / "batchgen"
        / "worker"
        / "prefix_reuse_state.py"
    )
    prefix_tree = ast.parse(prefix_path.read_text(encoding="utf-8"))
    cls = next(
        node
        for node in prefix_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "PrefixReuseState"
    )
    method = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "attach_for_prefill"
    )
    parents = _parents(method)
    calls = [
        node for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "plan_prefill_pool_wave"
    ]
    assert len(calls) == 1
    node = calls[0]
    while node in parents:
        node = parents[node]
        if isinstance(node, ast.If):
            test = ast.unparse(node.test)
            assert "owns_host_kv" not in test, (
                f"the pool wave is planned under {test!r}, so only the serve "
                "group's leader would reach its budget reduction"
            )


def test_pool_collectives_are_not_rank_conditional():
    for name, collective in (
        ("_plan_prefill_pool_wave", "all_reduce"),
        ("_check_pool_plan_identical", "all_gather"),
    ):
        method = _engine_method_node(name)
        parents = _parents(method)
        calls = [
            node for node in ast.walk(method)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == collective
        ]
        assert len(calls) == 1, name
        node = calls[0]
        while node in parents:
            node = parents[node]
            if isinstance(node, ast.If):
                test = ast.unparse(node.test)
                for rank_dependent in (
                    "self.rank", "self._rank", "ctx.rank",
                    "_owns_host_kv", "owns_host_kv", "local_rank",
                ):
                    assert rank_dependent not in test, (
                        f"{name}: {collective} sits under {test!r}"
                    )
