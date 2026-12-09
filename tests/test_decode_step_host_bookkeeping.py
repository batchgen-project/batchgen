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
from pathlib import Path

from tests.worker_method_source import delegated_method_names, worker_shaped_method_node

WORKER = Path(__file__).resolve().parents[1] / "batchgen" / "batchgen_worker.py"
ENGINE = Path(__file__).resolve().parents[1] / "batchgen" / "worker" / "decode_engine.py"
SOURCE = WORKER.read_text()
TREE = ast.parse(SOURCE)


def _method(name):
    if name == "decoding_continuous":
        cls = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == "BatchGenWorker")
        return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_run_decoupled_gpu_decode")
    # S10c: a delegated method resolves to its engine body (worker shape).
    if name in delegated_method_names():
        return worker_shaped_method_node(name)
    return next(n for n in ast.walk(TREE)
                if isinstance(n, ast.FunctionDef) and n.name == name)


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
    fn = _method("_ensure_host_kv_append_capacity")
    assert not [n for n in ast.walk(fn) if isinstance(n, ast.DictComp)], (
        "the per-step gid dict rebuild is back"
    )
    assert len(_calls(fn, "self.global_batch.get_sequence_by_global_idx")) == 1


def test_decode_step_resolves_host_kv_metadata_from_batch_sequences():
    # batch_sequences is resolved once per step for the forward; re-resolving
    # the same rows for the host-KV append metadata was pure duplication.
    # S4b: the KV metadata producer moved to the worker binder method.
    fn = _method("_install_decode_kv_append_callbacks")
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
    tree = ast.parse((ENGINE.parent / "deferred_readback.py").read_text())
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                and n.name == "read_tokens_and_counts")


def test_decode_step_reads_the_sampled_tokens_once_per_step():
    fn = _readback_helper()
    assert len(_calls(fn, "self._buffers[slot][:bs].reshape(-1).tolist")) == 1
    assert not _attributes(fn, "item")
    finish = _method("_finish_deferred_decode_step")
    assert len(_calls(finish, "ring.read_tokens_and_counts")) == 1
    assert len(_calls(finish, "self._consume_deferred_decode_tokens")) == 1


def test_decode_step_appends_trajectory_tokens_in_one_batched_call():
    fn = _method("_consume_deferred_decode_tokens")
    batched = _calls(fn, "self._append_trajectory_tokens")
    assert len(batched) == 1
    assert not _calls(fn, "self._append_trajectory_token")
    # One batch per accepted column; vanilla has exactly one column.
    loop = next(n for n in ast.walk(fn) if isinstance(n, ast.For)
                and ast.unparse(n.target) == "column")
    assert ast.unparse(loop.iter) == "range(max(clamped, default=0))"
    assert batched[0] in list(ast.walk(loop))


def test_decode_step_decides_each_row_once_and_keeps_the_completed_row_skip():
    fn = _method("_begin_deferred_decode_step")
    assert len(_calls(fn, "self._is_sequence_completed")) == 1
    (mask,) = _assign_to(fn, "row_active")
    assert isinstance(mask.value, ast.ListComp)
    assert ast.unparse(mask.value.elt) == "not self._is_sequence_completed(seq)"
    assert ast.unparse(mask.value.generators[0].iter) == "batch_sequences"
    consume = _method("_consume_deferred_decode_tokens")
    assert _attributes(consume, "row_active")


def test_the_batched_append_receives_only_the_live_rows():
    fn = _method("_consume_deferred_decode_tokens")
    (call,) = _calls(fn, "self._append_trajectory_tokens")
    (rows,) = _assign_to(fn, "rows")
    assert rows.lineno < call.lineno
    assert ast.unparse(rows.value.generators[0].ifs[0]) == (
        "column < clamped[i] and (committed or not self._is_sequence_completed(seq))"
    )
    assert len(call.args) == 2
    for argument in call.args:
        assert isinstance(argument, ast.ListComp)
        assert ast.unparse(argument.generators[0].iter) == "rows"


def test_the_per_row_update_loop_still_skips_retired_rows():
    from types import SimpleNamespace
    from batchgen.sequence import SequenceEntry
    from tests.worker_method_source import load_worker_methods

    def clamp(ctx, seq, tokens, count):
        return count, False, None

    consume = load_worker_methods(["_consume_deferred_decode_tokens"], {
        "CompletionHandler": SimpleNamespace(clamp_accepted_tokens_for_sequence=clamp),
    })["_consume_deferred_decode_tokens"]
    for width in (1, 3):
        live = SequenceEntry("live", global_idx=0, prompt_length=8, max_decode_length=10)
        retired = SequenceEntry("retired", global_idx=1, prompt_length=8, max_decode_length=10)
        appended, updates = [], []
        worker = SimpleNamespace(
            _make_completion_context=lambda: None,
            _is_sequence_completed=lambda seq, retired=retired: seq is retired,
            _append_trajectory_tokens=lambda rows, tokens, appended=appended: appended.append((rows, tokens)),
            _apply_decode_row_token=lambda seq, token, row, iteration, updates=updates: updates.append((seq, token)),
        )
        step = SimpleNamespace(batch_sequences=[live, retired], row_active=[True, False],
                               advanced=False, local_iteration=1)
        consume(worker, step, [[10, 11, 12][:width], [20, 21, 22][:width]], [width, width])
        assert appended == [([live], [token]) for token in [10, 11, 12][:width]]
        assert updates == [(live, token) for token in [10, 11, 12][:width]]
        assert (live.decoded_length, retired.decoded_length) == (width, 0)
        assert step.accepted_counts == (width, 0)


def test_the_batched_helper_does_not_decide_which_rows_are_live():
    # The helper takes the rows it must append to; if it ever grew a
    # completion check of its own, the skip would live in two places.
    fn = _method("_append_trajectory_tokens")
    assert not _calls(fn, "self._is_sequence_completed")
    # S3.5 migration: the helper now appends through the TrajectoryStore
    # delegate (self._traj.append_tokens), not the raw QueryBook attribute.
    # migrated: self._trajectory_book.append_tokens -> self._traj.append_tokens, same owner object.
    assert len(_calls(fn, "self._traj.append_tokens")) == 1


# ------------------------------------------------------------- debug scanning

def test_reading_the_debug_state_on_a_step_scans_no_sequence():
    # The server's debug state is adopted once per phase entry; a decode step
    # reads the adopted value back, per row, with no loop over the batch.
    fn = _method("_debug_values")
    assert not [n for n in ast.walk(fn) if isinstance(n, (ast.For, ast.While))]
    (returned,) = [n for n in ast.walk(fn) if isinstance(n, ast.Return)]
    assert ast.unparse(returned.value) == "self._debug_state_values"


def test_admission_gives_a_sequence_no_debug_flags():
    fn = _method("_admit_sequences_from_message")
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
