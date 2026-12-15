import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from batchgen.worker import prefill_engine as prefill_engine_mod, prefill_mirror
from batchgen.worker.phase_runtime import PhaseRuntime
from batchgen.worker.prefill_engine import PrefillDeploymentConfig, PrefillEngine
from batchgen.worker.prefill_state import PrefillRuntimeState
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker.rank_context import RankContext
from batchgen.worker.state.sequence_table import SequenceTable

_PREFILL_ENGINE_PATH = (
    Path(__file__).resolve().parents[1]
    / "batchgen"
    / "worker"
    / "prefill_engine.py"
)


def _prefill_engine_method_node(name: str) -> ast.FunctionDef:
    tree = ast.parse(_PREFILL_ENGINE_PATH.read_text())
    engine = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "PrefillEngine"
    )
    return next(
        node
        for node in engine.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def test_k3_prefill_profile_locals_are_defined_in_prepacked_scope():
    engine_path = (
        Path(__file__).resolve().parents[1]
        / "batchgen" / "worker" / "prefill_engine.py"
    )
    tree = ast.parse(engine_path.read_text())
    function = next(
        child
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "PrefillEngine"
        for child in node.body
        if isinstance(child, ast.FunctionDef)
        and child.name == "prefill_prepacked"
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
        Path(__file__).resolve().parents[1] / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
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
    engine_tree = ast.parse(
        (worker_path.parents[1] / "prefill_engine.py").read_text()
    )
    engine = next(
        node
        for node in engine_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "PrefillEngine"
    )
    for moved in ("prefill_prepacked", "_config_prefill_for_batch", "_phase_prefill_debug"):
        functions[moved] = next(
            node
            for node in engine.body
            if isinstance(node, ast.FunctionDef) and node.name == moved
        )

    # prefill_prepacked reads the published phase debug view through self._phase_prefill_debug().
    prepacked_debug_calls = [
        node
        for node in ast.walk(functions["prefill_prepacked"])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_phase_prefill_debug"
    ]
    assert prepacked_debug_calls, (
        "prefill_prepacked must read the debug view the wave published"
    )
    phase_debug_reads = [
        node
        for node in ast.walk(functions["_phase_prefill_debug"])
        if isinstance(node, ast.Attribute)
        and node.attr == "phase_prefill_debug"
        and isinstance(node.ctx, ast.Load)
    ]
    assert phase_debug_reads, (
        "_phase_prefill_debug must read PhaseRuntime.phase_prefill_debug"
    )

    for entry_name in ("prepare_deployment", "generate"):
        entry_fn = functions[entry_name]
        adopt_calls = [
            node.lineno
            for node in ast.walk(entry_fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_adopt_debug_state"
        ]
        record_calls = [
            node.lineno
            for node in ast.walk(entry_fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "record_wave"
            and any(kw.arg == "wave_debug" for kw in node.keywords)
        ]
        assert adopt_calls, (
            f"{entry_name} must adopt the server debug state before any "
            "planner reads it"
        )
        assert record_calls, (
            f"{entry_name} must record the adopted wave_debug on "
            "PrefillRuntimeState before resolving the phase key"
        )
        assert min(adopt_calls) < min(record_calls), (
            f"{entry_name} must adopt debug state before recording wave_debug"
        )

    key_reads = [
        node
        for node in ast.walk(functions["_desired_phase_key"])
        if isinstance(node, ast.Attribute)
        and node.attr == "wave_debug"
        and isinstance(node.ctx, ast.Load)
    ]
    assert key_reads, (
        "_desired_phase_key must read PrefillRuntimeState.wave_debug "
        "before it publishes the phase debug view"
    )
    published = [
        node
        for node in ast.walk(functions["_desired_phase_key"])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "update_phase_state"
        and any(kw.arg == "phase_prefill_debug" for kw in node.keywords)
    ]
    assert published, (
        "_desired_phase_key must publish the resolved view to "
        "PhaseRuntime.phase_prefill_debug"
    )

    consumed = [
        node
        for node in ast.walk(functions["_config_prefill_for_batch"])
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "phase_prefill_debug")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "_phase_prefill_debug")
        )
    ]
    assert consumed, (
        "_config_prefill_for_batch must read the published "
        "phase_prefill_debug instead of a batch-independent debug dict"
    )


@pytest.mark.parametrize("previous,current", [(None, True), (False, True), (True, False)])
@pytest.mark.parametrize("pending", [False, True])
def test_prefill_config_reads_rebound_flags_and_keeps_slot_callable(
    monkeypatch, previous, current, pending
):
    """Drive the real PrefillEngine._config_prefill_for_batch with direct owners."""
    import torch as _real_torch

    cuda = Mock()
    cuda.is_available.return_value = False
    monkeypatch.setattr(
        prefill_engine_mod,
        "torch",
        SimpleNamespace(
            cuda=cuda,
            int32=_real_torch.int32,
            int64=_real_torch.int64,
            dtype=_real_torch.dtype,
            Tensor=_real_torch.Tensor,
        ),
    )
    monkeypatch.setattr(
        prefill_engine_mod,
        "SequenceStatus",
        SimpleNamespace(IN_DECODE=1, ON_HOLD=2, PREFILLED=3),
    )
    monkeypatch.setattr(
        prefill_engine_mod,
        "SeqEvent",
        SimpleNamespace(REENTRY_START="reentry"),
    )
    monkeypatch.setattr(prefill_engine_mod, "BATCHGEN_CB_DEBUG", False)
    monkeypatch.setattr(
        prefill_engine_mod, "_reentry_history_length", Mock(return_value=1)
    )

    phase_rt = PhaseRuntime()
    phase_rt.update_phase_state(
        live_phase_key="decode-key",
        phase_prefill_profile=previous,
        phase_prefill_debug={"old": True} if previous is not None else {},
    )
    debug = {"k3_prefill_profile": current}
    trace = []

    def desired_phase_key(phase_name, *, wave_uuids):
        assert phase_name == "prefill"
        assert wave_uuids == ("first", "second")
        trace.append("resolve")
        phase_rt.update_phase_state(
            phase_prefill_debug=debug,
            phase_prefill_profile=current,
        )
        return "prefill-key"

    def read_debug():
        trace.append("read_debug")
        assert phase_rt.phase_prefill_debug == debug
        return phase_rt.phase_prefill_debug

    def read_profile():
        trace.append("read_profile")
        return phase_rt.phase_prefill_profile

    def transition_phase(key):
        assert key == "prefill-key"
        trace.append("transition")
        return True, False

    sequences = {
        uuid: SimpleNamespace(
            uuid=uuid,
            total_decoded_before_eviction=1,
            prompt_length=4,
            original_prompt_length=3,
            original_max_decode_length=10,
            decoded_length=1,
            kv_token_budget=8,
            rebase_decoded_length=Mock(),
            log_event=Mock(),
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
    monkeypatch.setattr(prefill_mirror, "mirror_group_host_kv", mirror)
    monkeypatch.setattr(prefill_engine_mod, "bind_query_book_slot", Mock(side_effect=[10, 11]))

    prefix_reuse = PrefixReuseState(rank=0, world_size=1)
    traj_store = SimpleNamespace(trajectory_book=book, reset_pass_mirror=Mock())
    engine = PrefillEngine(
        config=PrefillDeploymentConfig(
            enable_prefix_cache=False,
            torch_device="cuda:0",
        ),
        prefill_state=PrefillRuntimeState(),
        prefix_reuse=prefix_reuse,
        traj_store=traj_store,
        seq_table=SequenceTable(),
        phase_runtime=phase_rt,
        rank_ctx=RankContext(
            rank=0, world_size=1, local_rank=0, local_world_size=1, decode_group_size=1
        ),
        global_batch=batch,
        parallel_manager=SimpleNamespace(),
        query_book={},
    )

    dma = SimpleNamespace(pending_kv_append_tasks=[object()] if pending else ())
    engine.bind_runtime(
        async_dma=dma, kv_engine=SimpleNamespace(_wait_pending_kv_append_tasks=wait), obs=Mock(),
    )
    engine._config_prefill_for_batch(
        ["first", "second"],
        token_cap=16,
        attn_group_size=1,
        decode_ctx=None,
        phase_prefill_profile=read_profile,
        phase_prefill_debug=read_debug,
        assign_decode_dp_groups=Mock(),
        check_local_binding_matches_group=Mock(),
        desired_phase_key=desired_phase_key,
        install_prefill_weight_copy_pipeline=install,
        owns_local_sequence=Mock(return_value=True),
        persistent_phase_enabled=Mock(return_value=False),
        request_phase_instance_reuse=Mock(),
        trajectory_commit_requested=Mock(),
        trajectory_slot=slot,
        transition_phase=transition_phase,
        set_phase=Mock(),
    )

    assert trace == ["resolve", "read_debug", "read_profile", "transition"]
    install.assert_called_once_with(current)
    assert slot.call_args_list == [call(sequences["first"]), call(sequences["second"])]
    assert book.metadata.call_args_list == [call(20), call(21)]
    assert book.begin_reentry_turn.call_args_list == [
        call(20, prompt_length=4),
        call(21, prompt_length=4),
    ]
    mirror.assert_not_called()  # A single-rank group needs no mirror.
    if pending:
        wait.assert_called_once_with(None, async_dma=dma)
        cuda.synchronize.assert_called_once_with("cuda:0")
    else:
        wait.assert_not_called()
        cuda.synchronize.assert_not_called()


def test_prefill_config_boundary_uses_generic_profile_param_and_no_worker_parameter():
    engine = _prefill_engine_method_node("_config_prefill_for_batch")
    assert [arg.arg for arg in engine.args.args] == ["self", "prefill_uuids"]
    assert not any(
        isinstance(node, ast.Name) and node.id == "worker"
        for statement in engine.body
        for node in ast.walk(statement)
    )
    kwonly = {arg.arg for arg in engine.args.kwonlyargs}
    assert not any(name.startswith("_") for name in kwonly)
    assert "phase_prefill_profile" in kwonly
    assert "phase_k3_prefill_profile" not in kwonly
    assert not any(isinstance(node, ast.Lambda) for node in ast.walk(engine))
