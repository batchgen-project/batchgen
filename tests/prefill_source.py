"""Load ``PrefillEngine`` definitions without the native/CUDA graph.

Compiles ``PrefillDeploymentConfig``, ``PrefillModelStateBinder``,
``AttentionWrapperPrefillModelStateBinder``, ``PrefillEngine``, the probe-key
constants, and module-scope helpers straight out of ``prefill_engine.py``'s
AST so CPU unit tests run directly against the real engine source without
loading native extensions.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import torch
from tqdm import tqdm

from batchgen.lifespan import SeqEvent
from batchgen.phase_lifecycle import AdmitContext
from batchgen.prefill.batch_order import (
    build_prefill_sequence_spans,
    prefill_sequence_spans_to_cu_seqlens,
    prefill_sequence_spans_to_global_seq_ids,
)
from batchgen.prefill.prepack import (
    build_prefill_micro_batches,
    get_prepack_stats,
    prepack_sequences,
)
from batchgen.query_book import (
    QueryBookPoolCapacityError,
    refresh_query_book_entry,
)
from batchgen.sequence import SequenceStatus
from batchgen.worker.kv_capacity_state import KVCapacityState
from batchgen.worker.phase_runtime import PhaseRuntime
from batchgen.worker.prefill import (
    PREFILL_CAP_OVERSIZED_REQUESTS_REJECTED,
    PREFILL_CAP_SCHEDULING_POOL_EMPTY,
    PrefillAdmissionStalled,
    PrefillAdmissionStateDivergence,
    PrefillScheduler,
    PrefillWaveCapRecord,
    prefill_reclaim_target_pages,
    record_prefill_binding_cap,
)
from batchgen.worker.prefill_state import PrefillRuntimeState
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker.sequence_table import SequenceTable
from batchgen.worker.trajectory_store import TrajectoryStore

SOURCE = Path(__file__).resolve().parents[1] / "batchgen/worker/prefill_engine.py"

D7_1_METHODS = {
    "_prefill_model_pass_count",
    "_prefill_prefix_pool_enabled",
    "_pool_prefill_group_safe",
    "_prefill_pool_group",
    "_prefill_pool_free_state_slots",
    "_next_pool_segment_sid",
    "_prefix_rank_packing_mode",
    "_prefix_rank_cost_profile_disabled",
    "_prefill_pool_psm_layout",
    "_prefill_pool_page_dims",
    "_prefill_pool_page_bytes",
    "_prefill_pool_segment_host_pages",
    "_pool_probe_debug",
    "_pool_pad_poison_enabled",
}
D7_2_METHODS = {
    "_cached_prefix_rank_cost_profile",
    "_materialized_prefix_hits",
    "_unmaterializable_frontier",
    "_replace_prefix_lookup_hits",
    "_settle_trajectory_restore_plan",
}
D7_3_METHODS = {
    "_measure_prefill_prefix_kv_budget",
    "_construct_prefill_pool",
    "_check_pool_plan_identical",
    "_prefill_pool_layout",
    "_allocate_prefill_pool_host_pages",
    "_materialized_segment_loader",
    "_prefix_pool_index_key_carrier",
    "_materialized_pool_index_key_layers",
    "_load_materialized_segments",
}
D7_4_METHODS = {
    "_plan_prefill_micro_batches",
    "_plan_prefill_pool_wave",
    "_finish_prefill_pool_wave",
    "_new_pool_epilogue_tracer",
    "_record_unsharded_epilogue_gather",
    "_new_pool_kernel_dump_recorder",
    "_new_pool_offload_check_recorder",
}
D7_5_METHODS = {
    "prefill",
    "_prefill_model_pass",
    "_write_prefill_tokens",
    "_prefill_prepacked_pool",
}
D7_6_METHODS = {
    "prefill_prepacked",
}
DIRECT_METHODS = {
    "_prepare_prefill_batch",
    "_config_prefill_for_batch",
}
COLLECTIVE_METHODS = {
    "_construct_prefill_pool": "all_reduce",
    "_check_pool_plan_identical": "all_gather",
    "_plan_prefill_pool_wave": "all_reduce",
}
METHODS = (
    set(D7_1_METHODS)
    | set(D7_2_METHODS)
    | set(D7_3_METHODS)
    | set(D7_4_METHODS)
    | set(D7_5_METHODS)
    | set(D7_6_METHODS)
)
ALL_DOMAIN_METHODS = METHODS | DIRECT_METHODS
MODULE_FUNCTIONS = {
    "_reentry_history_length",
    "install_prefill_weight_copy_pipeline",
    "install_prefill_prepack_metadata",
}
ENGINE_CLASSES = {
    "PrefillDeploymentConfig",
    "PrefillModelStateBinder",
    "AttentionWrapperPrefillModelStateBinder",
    "PrefillEngine",
}


def engine_class_node():
    return next(
        node
        for node in ast.parse(SOURCE.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "PrefillEngine"
    )


def engine_method_names():
    """Every method name defined on ``PrefillEngine``."""
    return {
        node.name
        for node in engine_class_node().body
        if isinstance(node, ast.FunctionDef)
    }


def method_node(name):
    cls = engine_class_node()
    return copy.deepcopy(
        next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == name
        )
    )


def _module_assigns(tree):
    """Module-scope constants compiled directly from the real source."""
    out = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if not isinstance(target, ast.Name):
                continue
            if (
                isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ) or target.id in {"_POOL_PROBE_DEBUG_KEYS", "native_core_engine"}:
                out.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "_RUNTIME_UNSET":
                out.append(node)
    return out


def _base_namespace(namespace=None):
    ns = dict(namespace or {})
    for name, value in dict(
        __name__=__name__,
        logging=logging,
        math=math,
        torch=torch,
        tqdm=tqdm,
        hashlib=hashlib,
        os=os,
        time=time,
        json=json,
        dataclass=dataclasses.dataclass,
        replace=dataclasses.replace,
        Any=Any,
        Callable=Callable,
        Dict=Dict,
        List=List,
        Optional=Optional,
        Protocol=Protocol,
        Tuple=Tuple,
        SeqEvent=SeqEvent,
        AdmitContext=AdmitContext,
        build_prefill_sequence_spans=build_prefill_sequence_spans,
        prefill_sequence_spans_to_cu_seqlens=prefill_sequence_spans_to_cu_seqlens,
        prefill_sequence_spans_to_global_seq_ids=prefill_sequence_spans_to_global_seq_ids,
        build_prefill_micro_batches=build_prefill_micro_batches,
        get_prepack_stats=get_prepack_stats,
        prepack_sequences=prepack_sequences,
        QueryBookPoolCapacityError=QueryBookPoolCapacityError,
        refresh_query_book_entry=refresh_query_book_entry,
        SequenceStatus=SequenceStatus,
        BATCHGEN_CB_DEBUG=False,
        KVCapacityState=KVCapacityState,
        PhaseRuntime=PhaseRuntime,
        PREFILL_CAP_OVERSIZED_REQUESTS_REJECTED=PREFILL_CAP_OVERSIZED_REQUESTS_REJECTED,
        PREFILL_CAP_SCHEDULING_POOL_EMPTY=PREFILL_CAP_SCHEDULING_POOL_EMPTY,
        PrefillAdmissionStalled=PrefillAdmissionStalled,
        PrefillAdmissionStateDivergence=PrefillAdmissionStateDivergence,
        PrefillScheduler=PrefillScheduler,
        PrefillWaveCapRecord=PrefillWaveCapRecord,
        prefill_reclaim_target_pages=prefill_reclaim_target_pages,
        record_prefill_binding_cap=record_prefill_binding_cap,
        PrefillRuntimeState=PrefillRuntimeState,
        PrefixReuseState=PrefixReuseState,
        SequenceTable=SequenceTable,
        TrajectoryStore=TrajectoryStore,
    ).items():
        ns.setdefault(name, value)
    return ns


def load_prefill(namespace=None):
    """Compile ``PrefillDeploymentConfig``, binders, and ``PrefillEngine`` on CPU."""
    custom_torch = None
    if namespace and "torch" in namespace:
        custom_torch = namespace["torch"]
        base_overrides = {k: v for k, v in namespace.items() if k != "torch"}
    else:
        base_overrides = namespace
    ns = _base_namespace(base_overrides)
    tree = ast.parse(SOURCE.read_text())
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in MODULE_FUNCTIONS:
            nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name in ENGINE_CLASSES:
            nodes.append(node)
    nodes = nodes[:1] + _module_assigns(tree) + nodes[1:]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), ns)
    if custom_torch is not None:
        ns["torch"] = custom_torch
    return ns


def load_prepare_prefill(namespace=None):
    """Load ``PrefillEngine`` (including ``_prepare_prefill_batch``) without CUDA."""
    return load_prefill(namespace)
