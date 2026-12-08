"""Serving admission reconciles retained draft rows without replaying history."""
from __future__ import annotations

from dataclasses import replace

from batchgen.speculative.algorithms.draft_kv import (
    DraftKVCacheStore, MLADraftKVCacheStore,
)

MODULE_CONTRACT = {
    "purpose": "Provision draft storage at retired membership boundaries while retaining live rows.",
    "state_lifetime": "process",
    "owned_mutable_state": ("ServingDraftKVCacheStore._records", "ServingMLADraftKVCacheStore._prepared"),
    "allowed_collaborators": ("batchgen.speculative.algorithms.draft_kv",),
}


class ServingDraftKVCacheStore(DraftKVCacheStore):
    def prepare_rows(self, capacities, *, token_budget=None):
        if not set(self._records) <= capacities.keys():
            raise RuntimeError("evict departing draft rows before admission")
        if self._capacity is not None and len(capacities) > self._capacity:
            raise ValueError("draft admission exceeds reserved row count")
        if any(type(n) is not int or not 0 < n <= self.max_tokens for n in capacities.values()):
            raise ValueError("draft row capacity must fit the model context")
        capacities = {sid: max(n, self._records[sid].k.shape[1]) if sid in self._records else n
                      for sid, n in capacities.items()}
        if token_budget is not None and sum(capacities.values()) > token_budget:
            raise ValueError("draft admission exceeds the jointly planned token budget")
        # Stage replacements before publishing any of them. Existing cursors
        # and committed KV survive page extensions; only storage grows.
        replacements = {}
        for sid, record in self._records.items():
            capacity = capacities[sid]
            previous = record.k.shape[1]
            if capacity > previous:
                shape = (record.k.shape[0], capacity, *record.k.shape[2:])
                k, v = record.k.new_zeros(shape), record.v.new_zeros(shape)
                k[:, :previous].copy_(record.k)
                v[:, :previous].copy_(record.v)
                replacements[sid] = replace(record, k=k, v=v)
        self._records.update(replacements)
        self._row_capacities = capacities
        self._token_budget = token_budget


class ServingMLADraftKVCacheStore(MLADraftKVCacheStore):
    def prepare_rows(self, capacities, *, token_budget=None):
        if not set(self._records) <= capacities.keys():
            raise RuntimeError("evict departing MLA rows before admission")
        if self._capacity is not None and len(capacities) > self._capacity:
            raise ValueError("MLA admission exceeds reserved rows")
        if any(type(n) is not int or n < 1 for n in capacities.values()):
            raise ValueError("MLA row lengths must be positive")
        # Fixed-window rings were charged and allocated at startup. Rebinding
        # cannot reset their absolute ends, retained floors or rollback tail.
        self._prepared = set(capacities)


def serving_draft_cache(cache):
    """Transfer the unprovisioned provider geometry to a serving lifecycle."""
    if type(cache) is DraftKVCacheStore:
        return ServingDraftKVCacheStore(max_tokens=cache.max_tokens)
    if type(cache) is MLADraftKVCacheStore:
        return ServingMLADraftKVCacheStore(cache.window, rollback_tokens=cache.rollback_tokens)
    raise TypeError(f"unsupported serving draft cache: {type(cache).__name__}")
