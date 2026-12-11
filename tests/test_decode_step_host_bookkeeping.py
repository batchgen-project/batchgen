"""The decode step's host bookkeeping must stay batched and skip retired rows.

Every item here was per-step host work that produced nothing new:

* a ``global_idx -> entry`` dict rebuilt over the whole batch inside
  ``_ensure_host_kv_append_capacity``, now a lookup on SequenceBatch's
  maintained gid index;
* one ``.item()`` per row twice over plus one pybind trajectory append per row,
  now a single ``tolist()`` and one batched append;
* a second resolution of the same rows through ``_local_to_uuid_map`` +
  ``get_sequence`` to build the host-KV append metadata;
* a per-row scan for per-request debug flags that returns None whenever no
  sequence carries any.

The trap in the batched append is the completed-row skip: a retired row must
not receive a token in the trajectory book, so the skip has to be explicit at
the call site rather than inherited from the batched helper.

batchgen_worker imports the whole engine (triton, CUDA extensions), so these
are static checks on the method bodies, like the host-KV append drain test
next to this one.
"""
import ast
import inspect
import textwrap
from pathlib import Path

from batchgen.worker import decode_engine
from batchgen.worker.admission.intake import IntakePolicy
from batchgen.worker.trajectory_store import TrajectoryStore
from tests.kv_capacity_source import method_node as kv_method_node

WORKER = Path(__file__).resolve().parents[1] / "batchgen" / "batchgen_worker.py"
ENGINE = Path(__file__).resolve().parents[1] / "batchgen" / "worker" / "decode_engine.py"
SOURCE = WORKER.read_text()
TREE = ast.parse(SOURCE)


def _worker_method(name):
    cls = next(
        n for n in TREE.body
        if isinstance(n, ast.ClassDef) and n.name == "BatchGenWorker"
    )
    return next(
        n for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == name
    )


def _calls(node, func_src):
    return [n for n in ast.walk(node)
            if isinstance(n, ast.Call) and ast.unparse(n.func) == func_src]


def _names(node, name):
    return [n for n in ast.walk(node)
            if isinstance(n, ast.Name) and n.id == name]


def _attributes(node, attr):
    return [n for n in ast.walk(node) if isinstance(n, ast.Attribute)
            and n.attr == attr]


def _assign_to(node, target):
    return [n for n in ast.walk(node) if isinstance(n, ast.Assign)
            and [ast.unparse(t) for t in n.targets] == [target]]


# ---------------------------------------------------------------- gid index

def test_host_kv_append_capacity_uses_the_maintained_gid_index():
    fn = kv_method_node("_ensure_host_kv_append_capacity")
    assert not [n for n in ast.walk(fn) if isinstance(n, ast.DictComp)], (
        "the per-step gid dict rebuild is back"
    )
    assert len(_calls(fn, "ctx.sched.pool.get_sequence_by_global_idx")) == 1


def test_decode_step_resolves_host_kv_metadata_from_batch_sequences():
    # batch_sequences is resolved once per step for the forward; re-resolving
    # the same rows for the host-KV append metadata was pure duplication.
    # Slice 3 moved the KV metadata producer to KVCapacityEngine.install_decode_kv_append_callbacks.
    kv_engine = Path(__file__).resolve().parents[1] / "batchgen" / "worker" / "kv_capacity_engine.py"
    kv_tree = ast.parse(kv_engine.read_text())
    fn = next(
        n for n in ast.walk(kv_tree)
        if isinstance(n, ast.FunctionDef) and n.name == "install_decode_kv_append_callbacks"
    )
    assert len(_assign_to(fn, "_kv_seq_ids")) == 1
    loop = next(
        n for n in ast.walk(fn)
        if isinstance(n, ast.For) and any(_names(n, "_kv_seq_ids"))
    )
    assert ast.unparse(loop.iter) == "batch_sequences"
    assert ast.unparse(loop.target) == "seq"
    assert not _attributes(loop, "_local_to_uuid_map")
    assert not _calls(loop, "self.global_batch.get_sequence")


# -------------------------------------------------- batched trajectory append

def _readback_helper():
    tree = ast.parse(ENGINE.read_text())
    return next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "complete_decode_step_readback"
    )


def test_decode_step_reads_the_sampled_tokens_once_per_step():
    fn = _readback_helper()
    assert len(_calls(fn, "new_tokens_pinned[:bs].reshape(-1).tolist")) == 1
    # No per-row readback of the sampled tokens survives in the step loop.
    assert not _calls(fn, "new_tokens_cpu[i].item")
    assert not _names(fn, "new_tokens_cpu")


def test_decode_step_appends_trajectory_tokens_in_one_batched_call():
    fn = _readback_helper()
    batched = _calls(fn, "append_trajectory_tokens")
    assert len(batched) == 1, "the decode step must append once per step"
    assert not _calls(fn, "self._append_trajectory_token"), (
        "a per-row trajectory append is back in the decode step"
    )


def test_decode_step_decides_each_row_once_and_keeps_the_completed_row_skip():
    fn = _readback_helper()
    completed = _calls(fn, "is_sequence_completed")
    assert len(completed) == 1, (
        "the completion predicate must be evaluated once per row, in the "
        "row-active mask"
    )

    mask = _assign_to(fn, "row_active")
    assert len(mask) == 1
    value = mask[0].value
    assert isinstance(value, ast.ListComp)
    assert isinstance(value.elt, ast.UnaryOp)
    assert isinstance(value.elt.op, ast.Not)
    assert ast.unparse(value.elt.operand) == "is_sequence_completed(seq)"
    assert ast.unparse(value.generators[0].iter) == "batch_sequences"


def test_the_batched_append_receives_only_the_live_rows():
    fn = _readback_helper()
    call = _calls(fn, "append_trajectory_tokens")[0]
    mask = _assign_to(fn, "row_active")[0]
    assert mask.lineno < call.lineno, (
        "rows must be classified before any token is appended"
    )
    assert len(call.args) == 2
    for argument in call.args:
        assert isinstance(argument, ast.ListComp), (
            "the append must be filtered at the call site, not inside the "
            "helper"
        )
        condition = argument.generators[0].ifs
        assert [ast.unparse(test) for test in condition] == ["live"]
        assert "row_active" in ast.unparse(argument.generators[0].iter)


def test_the_per_row_update_loop_still_skips_retired_rows():
    fn = _readback_helper()
    loop = next(
        n for n in ast.walk(fn)
        if isinstance(n, ast.For)
        and ast.unparse(n.iter) == "enumerate(zip(batch, batch_sequences))"
    )
    guard = loop.body[0]
    assert isinstance(guard, ast.If)
    assert ast.unparse(guard.test) == "not row_active[i]"
    assert isinstance(guard.body[0], ast.Continue)


def test_the_batched_helper_does_not_decide_which_rows_are_live():
    # The helper takes the rows it must append to; if it ever grew a
    # completion check of its own, the skip would live in two places.
    decode_fn = ast.parse(
        inspect.getsource(decode_engine.append_decode_trajectory_tokens)
    )
    assert not _calls(decode_fn, "is_sequence_completed")
    assert not _calls(decode_fn, "is_sequence_completed_for_round")
    assert len(_calls(decode_fn, "deps.traj_store.append_tokens_for_batch")) == 1

    store_fn = ast.parse(
        textwrap.dedent(inspect.getsource(TrajectoryStore.append_tokens_for_batch))
    )
    assert not _calls(store_fn, "is_sequence_completed")
    assert len(_calls(store_fn, "self.append_tokens")) == 1


# ------------------------------------------------------------- debug scanning

def test_reading_the_debug_state_on_a_step_scans_no_sequence():
    # The server's debug state is adopted once per phase entry; a decode step
    # reads the adopted value back, per row, with no loop over the batch.
    fn = _worker_method("_debug_values")
    assert not [n for n in ast.walk(fn) if isinstance(n, (ast.For, ast.While))]
    (returned,) = [n for n in ast.walk(fn) if isinstance(n, ast.Return)]
    assert ast.unparse(returned.value) == "self._debug_state_values"


def test_admission_gives_a_sequence_no_debug_flags():
    fn = ast.parse(
        textwrap.dedent(inspect.getsource(IntakePolicy.admit_sequences_from_message))
    )
    assert "batchgen_debug" not in ast.unparse(fn)


# ----------------------------------------------- tracked dead per-step write

def test_the_dsa_step_state_write_stays_and_names_its_tracking_record():
    # The index_topk branch is unreachable today only because the engine
    # config projection drops the field. Deleting it here would delete the
    # surface that record's fix lands on, so both the write and the pointer
    # to the record must survive (now owned by batchgen/models/wrappers/attention.py).
    attn_src = (Path(__file__).resolve().parents[1] / "batchgen" / "models" / "wrappers" / "attention.py").read_text()
    attn_tree = ast.parse(attn_src)
    fn = next(
        n for n in ast.walk(attn_tree)
        if isinstance(n, ast.FunctionDef) and n.name == "reset_sparse_decode_step_state"
    )
    body = ast.get_source_segment(attn_src, fn)
    assert "batchgen-glm52-index-topk-config-projection-loss" in body
    guard = next(n for n in ast.walk(fn) if isinstance(n, ast.If))
    assert ast.unparse(guard.test) == "index_topk is not None"
    assert _attributes(guard, "_dsa_short_count")
