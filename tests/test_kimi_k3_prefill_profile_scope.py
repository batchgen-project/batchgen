import ast
import logging
from pathlib import Path
import time
from types import SimpleNamespace
from typing import List
from unittest.mock import Mock, call

import pytest

from tests.worker_method_source import prefill_engine_method_node


def test_k3_prefill_profile_locals_are_defined_in_prepacked_scope():
    # S5b: prefill_prepacked's body moved verbatim to PrefillEngine.
    engine_path = (
        Path(__file__).resolve().parents[1]
        / "batchgen" / "worker" / "prefill_engine.py"
    )
    tree = ast.parse(engine_path.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        for child in node.body
        if isinstance(child, ast.FunctionDef)
        and child.name == "prefill_prepacked"
        for node in [child]
    )

    for name in ("_prefill_profile_enabled", "_prefill_profile_logits"):
        stores = [
            node.lineno
            for node in ast.walk(function)
            if isinstance(node, ast.Name)
            and node.id == name
            and isinstance(node.ctx, ast.Store)
        ]
        loads = [
            node.lineno
            for node in ast.walk(function)
            if isinstance(node, ast.Name)
            and node.id == name
            and isinstance(node.ctx, ast.Load)
        ]
        assert stores, f"{name} has no local initialization"
        assert loads, f"{name} is never consumed"
        assert min(stores) < min(loads), (
            f"{name} is first read at line {min(loads)} before its first "
            f"assignment at line {min(stores)}"
        )


def test_k3_prefill_profile_uses_sequence_debug_in_both_prefill_stages():
    worker_path = (
        Path(__file__).resolve().parents[1] / "batchgen" / "batchgen_worker.py"
    )
    tree = ast.parse(worker_path.read_text())
    worker = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
    )
    functions = {
        node.name: node
        for node in worker.body
        if isinstance(node, ast.FunctionDef)
    }
    # S5b: prefill_prepacked's body moved verbatim to PrefillEngine.
    engine_tree = ast.parse(
        (worker_path.parent / "worker" / "prefill_engine.py").read_text()
    )
    engine = next(
        node
        for node in engine_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "PrefillEngine"
    )
    # S5b/R2: these bodies moved verbatim to PrefillEngine.
    for moved in ("prefill_prepacked", "_config_prefill_for_batch"):
        functions[moved] = next(
            node
            for node in engine.body
            if isinstance(node, ast.FunctionDef) and node.name == moved
        )

    # The invariant is that both prefill stages see ONE debug view for the
    # wave: the server's debug state as the wave adopted it. The wave adopts
    # the state at its start and publishes it; prefill_prepacked and the
    # config stage both read that published view, and neither re-derives it.
    # Pin the chain, not one call site, so the pin keeps guarding the
    # invariant wherever the adoption lives.
    def _reads(function, attr):
        return [
            node
            for node in ast.walk(functions[function])
            if isinstance(node, ast.Attribute)
            and node.attr == attr
            and isinstance(node.ctx, ast.Load)
        ]

    assert _reads("prefill_prepacked", "_phase_prefill_debug"), (
        "prefill_prepacked must read the debug view the wave published"
    )

    # One adoption per wave: _begin_prefill_wave adopts the server state on
    # every rank before any planner reads it, and _desired_phase_key reads
    # that view (refusing a wave that was not begun).
    wave_calls = [
        node
        for node in ast.walk(functions["_begin_prefill_wave"])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_adopt_debug_state"
    ]
    assert wave_calls, (
        "_begin_prefill_wave must adopt the server debug state before any "
        "planner reads it"
    )
    key_reads = [
        node
        for node in ast.walk(functions["_desired_phase_key"])
        if isinstance(node, ast.Attribute)
        and node.attr == "_prefill_wave_debug"
        and isinstance(node.ctx, ast.Load)
    ]
    assert key_reads, (
        "_desired_phase_key must read the wave view _begin_prefill_wave "
        "resolved before it publishes the phase debug view"
    )

    published = [
        node
        for node in ast.walk(functions["_desired_phase_key"])
        if isinstance(node, ast.Attribute)
        and node.attr == "_phase_prefill_debug"
        and isinstance(node.ctx, ast.Store)
    ]
    assert published, (
        "_desired_phase_key must publish the resolved view as "
        "_phase_prefill_debug"
    )

    consumed = [
        node
        for node in ast.walk(functions["_config_prefill_for_batch"])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "phase_prefill_debug"
    ]
    assert consumed, (
        "_config_prefill_for_batch must read the published "
        "_phase_prefill_debug instead of a batch-independent debug dict"
    )


@pytest.mark.parametrize("previous,current", [(None, True), (False, True), (True, False)])
@pytest.mark.parametrize("pending", [False, True])
def test_prefill_config_reads_rebound_flags_and_keeps_slot_callable(previous, current, pending):
    """Drive the actual engine with direct inputs through two re-entry rows."""
    function = prefill_engine_method_node("_config_prefill_for_batch")
    cuda = Mock()
    cuda.is_available.return_value = False
    namespace = {
        "List": List,
        "time": time,
        "logging": logging,
        "torch": SimpleNamespace(cuda=cuda),
        "SequenceStatus": SimpleNamespace(IN_DECODE=1, ON_HOLD=2, PREFILLED=3),
        "SeqEvent": SimpleNamespace(REENTRY_START="reentry"),
        "BATCHGEN_CB_DEBUG": False,
        "_reentry_history_length": Mock(return_value=1),
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), "<prefill-config>", "exec"), namespace)
    phase = {} if previous is None else {"profile": previous, "debug": {"old": True}}
    debug = {"k3_prefill_profile": current}
    trace = []

    def desired_phase_key(phase_name, *, wave_uuids):
        assert phase_name == "prefill"
        assert wave_uuids == ("first", "second")
        trace.append("resolve")
        phase["debug"] = debug
        phase["profile"] = current
        return "prefill-key"

    def read_debug():
        trace.append("read_debug")
        assert phase["debug"] is debug
        return phase["debug"]

    def read_profile():
        trace.append("read_profile")
        return phase["profile"]

    def transition_phase(key):
        assert key == "prefill-key"
        trace.append("transition")
        return True, False

    sequences = {
        uuid: SimpleNamespace(
            uuid=uuid, total_decoded_before_eviction=1, prompt_length=4,
            original_prompt_length=3, original_max_decode_length=10,
            decoded_length=1, kv_token_budget=8,
            rebase_decoded_length=Mock(), log_event=Mock(),
        )
        for uuid in ("first", "second")
    }
    batch = Mock()
    batch.get_sequence.side_effect = sequences.__getitem__
    batch.get_sequences_by_status.return_value = []
    book = Mock()
    book.has_sequence.return_value = True
    book.metadata.return_value = SimpleNamespace(token_length=4)
    install = Mock()
    wait = Mock()
    slot = Mock(side_effect=[20, 21])
    mirror = Mock()
    states = {}

    namespace[function.name](
        None, ["first", "second"], token_cap=16, attn_group_size=1,
        live_phase_key="decode-key",
        pending_kv_append_tasks=[object()] if pending else (),
        phase_k3_prefill_profile=read_profile,
        phase_prefill_debug=read_debug,
        prefix=SimpleNamespace(prefix_sequence_states=states),
        traj=SimpleNamespace(trajectory_book=book, reset_pass_mirror=Mock()), uuid_to_local_map={},
        enable_prefix_cache=False, global_batch=batch, local_rank=0,
        parallel_manager=SimpleNamespace(), query_book={}, rank=0,
        torch_device="cuda:0", world_size=1,
        assign_decode_dp_groups=Mock(),
        bind_local_sequence_to_query_book=Mock(side_effect=[10, 11]),
        check_local_binding_matches_group=Mock(),
        desired_phase_key=desired_phase_key,
        install_prefill_weight_copy_pipeline=install,
        log_phase_memory_ledger=Mock(), log_prefill_entry_hbm=Mock(),
        measure_prefill_prefix_kv_budget=Mock(), mirror_group_host_kv=mirror,
        owns_local_sequence=Mock(return_value=True),
        persistent_phase_enabled=Mock(return_value=False),
        request_phase_instance_reuse=Mock(), sync_prefill_moe_rank_counts=Mock(),
        trajectory_commit_requested=Mock(), trajectory_slot=slot,
        transition_phase=transition_phase, wait_pending_kv_append_tasks=wait,
        set_phase=Mock(),
    )

    assert trace == ["resolve", "read_debug", "read_profile", "transition"]
    install.assert_called_once_with(current)
    assert slot.call_args_list == [call(sequences["first"]), call(sequences["second"])]
    assert book.metadata.call_args_list == [call(20), call(21)]
    assert book.begin_reentry_turn.call_args_list == [
        call(20, prompt_length=4), call(21, prompt_length=4),
    ]
    mirror.assert_called_once_with(["first", "second"], states, trajectory=False)
    if pending:
        wait.assert_called_once_with()
        cuda.synchronize.assert_called_once_with("cuda:0")
    else:
        wait.assert_not_called()
        cuda.synchronize.assert_not_called()


def test_prefill_config_boundary_uses_pure_bound_readers_and_no_worker_parameter():
    engine = prefill_engine_method_node("_config_prefill_for_batch")
    assert [arg.arg for arg in engine.args.args] == ["self", "prefill_uuids"]
    assert not any(
        isinstance(node, ast.Name) and node.id in {"self", "worker"}
        for statement in engine.body for node in ast.walk(statement)
    )
    assert not any(arg.arg.startswith("_") for arg in engine.args.kwonlyargs)
    worker_path = Path(__file__).resolve().parents[1] / "batchgen" / "batchgen_worker.py"
    worker = next(
        node for node in ast.parse(worker_path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
    )
    methods = {node.name: node for node in worker.body if isinstance(node, ast.FunctionDef)}
    caller = methods["_config_prefill_for_batch"]
    engine_call = next(
        node for node in ast.walk(caller)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "engine._config_prefill_for_batch"
    )
    keywords = {kw.arg: ast.unparse(kw.value) for kw in engine_call.keywords}
    assert [ast.unparse(arg) for arg in engine_call.args] == ["prefill_uuids"]
    assert set(keywords) == {arg.arg for arg in engine.args.kwonlyargs}
    for name, reader_name in (
        ("phase_prefill_debug", "_read_phase_prefill_debug"),
        ("phase_k3_prefill_profile", "_read_phase_prefill_profile"),
    ):
        reader = methods[reader_name]
        assert [arg.arg for arg in reader.args.args] == ["self"]
        assert len(reader.body) == 1
        assert ast.unparse(reader.body[0]) == "return self._" + name
        assert keywords[name] == "self." + reader_name
    assert keywords["pending_kv_append_tasks"] == "self._ensure_async_dma().pending_kv_append_tasks"
    assert not any(isinstance(node, ast.Lambda) for node in ast.walk(caller))
    assert not any(isinstance(node, ast.Lambda) for node in ast.walk(engine))
