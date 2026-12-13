"""Regression: the "Pool batch group completed" summary must cover one group.

The pool worker restarts its prefill/decode/wall timers when an idle
admission starts a new batch group, but global_batch keeps every completed
sequence. The summary used to sum tokens over the whole global_batch, so after
the second Batch every tok/s figure divided cumulative tokens by one group's
time (a two-Batch run reported both Batches' tokens and ~2x decode tok/s).

batchgen_worker imports the whole engine, so the admission and totals methods
are compiled in isolation and generate() is checked statically.
"""
import ast
import copy
import logging
import time
from pathlib import Path

import numpy as np
import torch

from batchgen.sequence import SequenceBatch, SequenceEntry
from tests.worker.worker_fakes import attach_prefix_state

WORKER = Path(__file__).resolve().parents[1] / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
TREE = ast.parse(WORKER.read_text())


def _method(name):
    return next(n for n in ast.walk(TREE)
                if isinstance(n, ast.FunctionDef) and n.name == name)


class _Worker:
    rank = 1
    world_size = 1
    max_input_length = 1 << 20

    def __init__(self):
        self.global_batch = SequenceBatch()
        self._group_uuids = set()
        # S3.5: admission clears the prefix drain latch on the state owner.
        attach_prefix_state(self)

    def _bind_admitted_prompts(self, uuids, prompt_ids):
        for u, token_ids in zip(uuids, prompt_ids):
            seq = self.global_batch.get_sequence(u)
            seq.prompt_length = int(token_ids.numel())

    def _update_config_after_tokenization(self):
        pass

    def _assign_admitted_sequences_to_ranks(self, uuids):
        pass

    def _assign_decode_dp_groups(self, uuids):
        pass

    def _build_local_query_book_for_admitted(self, uuids):
        pass


namespace = {
    "SequenceEntry": SequenceEntry,
    "logging": logging,
    "np": np,
    "torch": torch,
    "time": time,
}
exec(compile(ast.fix_missing_locations(ast.Module(
    body=[copy.deepcopy(_method("_admit_sequences_from_message")),
          copy.deepcopy(_method("_admitted_prompt_ids")),
          copy.deepcopy(_method("_group_token_totals"))],
    type_ignores=[])), str(WORKER), "exec"), namespace)
_Worker._admit_sequences_from_message = namespace["_admit_sequences_from_message"]
_Worker._group_token_totals = namespace["_group_token_totals"]


def _admit(worker, batch_id, prompt_lengths):
    worker._admit_sequences_from_message({"entries": [
        {"request_id": f"{batch_id}-{i}",
         "input_ids": np.zeros(length, dtype=np.int32), "batch_id": batch_id,
         "max_tokens": 64}
        for i, length in enumerate(prompt_lengths)]})


def _decode(worker, decoded):
    for seq in worker.global_batch:
        if seq.decoded_length == 0:
            seq.decoded_length = decoded


def test_totals_cover_only_the_current_batch_group():
    worker = _Worker()
    _admit(worker, "b1", [100, 200, 300])
    _decode(worker, decoded=50)
    assert worker._group_token_totals() == (3, 600, 150)

    # Idle admission starts a new group; b1 stays in global_batch.
    worker._group_uuids = set()
    _admit(worker, "b2", [10, 20])
    # A mid-flight admission joins the running group.
    _admit(worker, "b3", [40])
    _decode(worker, decoded=7)
    assert len(worker.global_batch) == 6
    assert worker._group_token_totals() == (3, 70, 21)


def test_rejected_sequences_are_not_counted():
    worker = _Worker()
    _admit(worker, "b1", [10, 20])
    worker.global_batch.remove_sequence("b1-1")
    assert worker._group_token_totals() == (1, 10, 0)


def test_generate_starts_a_new_group_before_each_idle_admission():
    # The idle wait hands every queue message to the worker's one dispatcher;
    # for an admission, the new group must exist BEFORE its sequences are
    # admitted into it.
    fn = _method("generate")
    dispatches = 0
    for node in ast.walk(fn):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for prev, stmt in zip(body, body[1:]):
            test = getattr(stmt, "test", None)
            if not (isinstance(stmt, ast.If) and isinstance(test, ast.Call)
                    and isinstance(test.func, ast.Attribute)
                    and test.func.attr == "_take_queue_message"):
                continue
            dispatches += 1
            message = ast.unparse(test.args[0])
            assert ast.unparse(prev) == (
                f"if {message}.get('type') == 'admit':\n    self._group_uuids = set()"
            ), ast.unparse(prev)
    assert dispatches == 2  # rank-0 and non-rank-0 idle-wait branches


def test_summaries_use_group_totals():
    src = ast.unparse(_method("generate"))
    assert src.count("self._group_token_totals()") == 2
    assert "sum(s.prompt_length for s in self.global_batch)" not in src
