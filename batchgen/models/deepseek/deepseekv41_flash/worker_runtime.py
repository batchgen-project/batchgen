"""V4.1 phase lifecycle, packed worker inputs and transactional decode."""

from __future__ import annotations

import itertools
import operator
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from batchgen.contracts.phase_state import materialized_prefix_host_pages
from batchgen.contracts.spec_algorithm import CapturedHiddenStates
from batchgen.models.wrappers.attention import AttnWrapperBase

from .decode_cuda_graph import decode_widths
from .serving_csa2 import CSA2Batch, prewarm_packed_v4
from .serving_ep8 import prewarm_ep8, rebind_tp_stream, release_ep8
from .serving_fp4_moe import prewarm_sm90_prefill_deepgemm
from .serving_kv import PagedKV, SidePages, tail_page_for_length

MODULE_CONTRACT = {
    "purpose": "Bind worker page leases and stage graph and speculative KV publication.",
    "state_lifetime": ("phase", "round"),
    "owned_mutable_state": (
        "WorkerRuntime.host",
        "WorkerRuntime.pool",
        "WorkerRuntime.primary",
        "WorkerRuntime._step_lengths",
        "WorkerRuntime._global_rows",
        "WorkerRuntime._spec_verify_counts",
        "WorkerRuntime._bound",
        "WorkerRuntime._table_key",
        "WorkerRuntime._slots",
        "WorkerRuntime._remote_cpu",
        "WorkerRuntime._pending",
        "WorkerRuntime._suspended",
    ),
    "allowed_collaborators": (
        "batchgen.contracts.spec_algorithm",
        "batchgen.contracts.phase_state",
        "batchgen.models.wrappers.attention",
        "batchgen.models.deepseek.deepseekv41_flash.decode_cuda_graph",
        "batchgen.models.deepseek.deepseekv41_flash.serving_csa2",
        "batchgen.models.deepseek.deepseekv41_flash.serving_ep8",
        "batchgen.models.deepseek.deepseekv41_flash.serving_fp4_moe",
        "batchgen.models.deepseek.deepseekv41_flash.serving_kv",
    ),
}


def _device_rows(data, device):
    rows = torch.as_tensor(data, dtype=torch.long, device="cpu")
    if device.type == "cuda":
        rows = rows.pin_memory()
    return rows.to(device, non_blocking=True)


def _retired_width():
    raise RuntimeError("cannot draft with a retired V4.1 decode phase")


def _prefill_leases(host, ps, rows, sids, counts, starts, offsets, cols):
    """Pseudo-sequences contain only their own pages. Tails include ancestors."""
    p = host.page_size
    segments = {} if rows is None else {
        item.ref: i for i, item in enumerate(rows.items) if item.kind == "segment"
    }
    tables = host.view.build_page_table(sids)
    destinations, sources, parents, restore = [], [], [], []
    written, prior = set(), set()
    restored_chains = set()
    for i, (row, start, n, offset) in enumerate(zip(tables, starts, counts, offsets, strict=True)):
        if start < 0 or start % p or offset not in (0, start):
            raise ValueError("V4.1 prefix boundaries must be page aligned")
        size = (n + p - 1) // p
        suffix = list(row[offset // p:offset // p + size])
        if (len(set(suffix)) != size or written.intersection(suffix)
                or any(page < 0 or page >= host.count for page in suffix)):
            raise ValueError("missing or shared V4.1 prefill pages")
        written.update(suffix)
        destinations.append([-1] * (start // p) + suffix + [-1] * (cols - start // p - size))
        source, parent = [], -1
        if start:
            item = rows.items[i]
            refs = item.prefix_segments
            if refs and refs[-1] in segments:
                parent = segments[refs[-1]]
                ancestor = rows.items[parent]
                if (parent >= i or ancestor.token_end != start
                        or ancestor.prefix_segments != refs[:-1]):
                    raise ValueError("invalid V4.1 same-chunk prefix chain")
            elif not refs or tuple(refs) not in restored_chains:
                segment_sids = ps.prefill_pool_segment_sids
                if refs and all(ref in segment_sids for ref in refs):
                    chain = host.view.build_page_table([segment_sids[ref] for ref in refs])
                    source = [page for pages in chain for page in pages]
                elif item.kind == "tail":
                    source = list(row[:start // p])
                else:
                    source = materialized_prefix_host_pages(ps.prefill_pool, refs)
                if len(source) * p != start:
                    raise ValueError("incomplete V4.1 prefix host table")
                prior.update(source)
                restored_chains.add(tuple(refs))
        restore.append(len(source) * p)
        sources.append(source + [-1] * (cols - len(source)))
        parents.append(parent)
    if prior.intersection(written):
        raise ValueError("shared writable V4.1 prefix page")
    return destinations, sources, parents, restore


class _Verification:
    """Keep deltas private until the scheduler clamps acceptance at EOS/budget."""

    def __init__(self, owner, batch, rows, logits, taps, capture):
        self.owner = owner
        self.batch, self.rows, self.capture = batch, rows, capture
        self.logits = logits.view(len(batch.starts), batch.width, -1)[:rows]
        self.captured_hidden_states = CapturedHiddenStates(
            {
                i: t.view(len(batch.starts), batch.width, -1)[:rows]
                for i, t in taps.items()
            },
            capture_spec=taps.capture_spec,
        )

    def commit(self, counts):
        if self.owner._pending is not self:
            raise RuntimeError("V4.1 verify has already been resolved")
        if (
            counts.shape != (self.rows,) or counts.device != self.batch.starts.device
            or counts.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("expected one device acceptance count per sequence")
        if (self.capture is not None and self.rows
                and self.owner.rank % self.owner.layout.attention.group_size == 0):
            # Stage the offload before publishing pages. A failed writer must
            # leave a transaction the scheduler can still abort.
            torch._assert_async(
                ((counts >= 0) & (counts <= self.batch.widths[:self.rows])).all(),
                "accepted prefix exceeds bounded CSA2 interval",
            )
            rejected = self.batch.lanes >= counts[:, None]
            for i, raw in self.batch.window.items():
                payload = raw[:self.rows].masked_fill(rejected[..., None], 0)
                self.capture(i, payload.view(torch.float8_e4m3fn).unsqueeze(2), None)
        self.batch.commit(F.pad(counts, (0, len(self.batch.starts) - self.rows)))
        self.owner._pending = None

    def abort(self):
        if self.owner._pending is not self:
            raise RuntimeError("V4.1 verify has already been resolved")
        self.batch.abort()
        self.owner._pending = None


class WorkerRuntime:
    def _init_runtime(self):
        self._suspended = False
        self.host = self.primary = self.pool = None
        self._pending = self._step_lengths = self._global_rows = None
        self._table_key = self._slots = self._remote_cpu = self._spec_verify_counts = None
        self._bound = {}

    def attach_host(self, host):
        if self.host is not None and self.host is not host:
            raise RuntimeError("cannot replace a held V4.1 host pool")
        self.host = host

    def suspend(self):
        self.on_decode_round_cleanup()
        self._suspended = True
        if self.layout.phase == "prefill":
            # Binding may have failed between the attention and expert passes.
            for module in (self.layers[0].attn, self.layers[0].ffn):
                copies = getattr(module, "copies", None)
                if copies is not None:
                    copies.suspend()
        if self.expert_store is not None:
            self.expert_store.suspend()
        if self.pool is not None:
            self.pool.suspend()
        if torch.cuda.is_available() and self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()

    def resume(self):
        if self.layout.phase == "prefill":
            self.layers[0].attn.copies.resume()
            self.layers[0].ffn.copies.resume()
        if self.expert_store is not None:
            self.expert_store.resume()
        if self.pool is not None:
            self.pool.resume()
        self._suspended = False

    def close(self):
        self.suspend()
        if self.graphs is not None:
            self.graphs.close()
            if self.device.type == "cuda":
                release_ep8(self.comm)
        if self.draft is not None and self.draft.head is not None:
            self.draft.head.parallel_width = _retired_width
        for block in self.layers:
            if block.engram is not None:
                block.engram.table.close()

    def admit(self, ctx):
        if len(set(ctx.uuids)) != len(ctx.uuids):
            raise ValueError("duplicate V4.1 admission UUID")
        if self.layout.phase == "decode":
            rows = ctx.local_indices
            if (
                rows is None or len(rows) > min(len(ctx.uuids), self.max_num_seq)
                or len(set(rows)) != len(rows)
                or any(type(i) is not int or i < 0 for i in rows)
            ):
                raise ValueError("invalid V4.1 decode admission rows")
            # Admission precedes native page allocation. The first actual
            # forward sees final global sequence IDs and rebuilt page tables.
            self._table_key = None

    def set_num_tokens_per_rank(self, n):
        if type(n) is not int or n < 0:
            raise ValueError("invalid synchronized EP8 width")
        self._global_rows = n
        self._table_key = None

    def parallel_width(self):
        if self._spec_verify_counts is not None:
            _, rows = self._spec_verify_counts
            if rows is not None:
                return rows
        if self._global_rows is None:
            raise RuntimeError("V4.1 requires the worker's synchronized EP8 batch maximum")
        return self._global_rows

    def draft_parallel_width(self):
        if self._suspended:
            raise RuntimeError("cannot draft with suspended V4.1 experts")
        rows = self.parallel_width()
        if not 0 < rows <= self.max_num_seq:
            raise ValueError("invalid V4.1 EP8 draft batch")
        return self.graphs.bucketing.get_padded_size(rows)

    def on_decode_step_metadata(self, cache_seqlens, index_topk):
        if self.layout.phase != "decode" or index_topk not in (None, self.config.index_topk):
            raise ValueError("unexpected V4.1 decode metadata")
        if (
            cache_seqlens.ndim != 1 or cache_seqlens.device != self.device
            or cache_seqlens.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("expected device integer cache lengths")
        self._step_lengths = cache_seqlens

    def on_decode_step_empty(self):
        # The worker still calls forward with [0, 1]. Dispatch exactly once.
        self._step_lengths = torch.empty(0, dtype=torch.long, device=self.device)
        self._bound.clear()
        self._table_key = None

    def on_decode_round_cleanup(self):
        if self._pending is not None:
            self._pending.abort()
        self._step_lengths = self._global_rows = self._spec_verify_counts = None
        self._table_key = self._slots = None
        self._bound.clear()

    def seal(self):
        self.graphs.seal()

    @torch.no_grad()
    def prewarm_decode_graphs(self, gpu_manager, decode_buckets=None):
        if self.layout.phase != "decode" or self.host is None or self._suspended:
            raise RuntimeError("V4.1 prewarm requires attached decode pools")
        widths = decode_widths(self.max_num_seq, decode_buckets)
        primary = getattr(gpu_manager, "primary", gpu_manager)
        if self.pool is not None:
            if self.primary is not primary or tuple(self.graphs.bucketing.bucket_sizes) != widths:
                raise RuntimeError("cannot change captured V4.1 KV pools or graph shapes")
            return widths
        self.pool = PagedKV(
            self.config, primary, self.host, self.max_num_seq, self.max_length, self.device
        )
        self.primary = primary
        old_width = self._global_rows
        try:
            self._global_rows = 1
            if self.device.type == "cuda":
                c = self.config
                # TP reductions see flattened queries, including bucket padding.
                shapes = sorted({
                    b * q for b in widths for q in range(1, c.dspark_block_size + 2)
                })
                prewarm_ep8(
                    self.comm, self.device, shapes[-1], c.hidden_size,
                    max(c.num_experts_per_tok, c.dspark_num_experts_per_tok),
                    tp_size=self.layout.attention.group_size, graph_widths=shapes,
                    vocab_size=c.vocab_size,
                )
                if self.pool.v4_ptrs is not None:
                    zero = torch.zeros(1, dtype=torch.long, device=self.device)
                    table = getattr(self.pool, "table", None)
                    max_cols = table.size(1) if isinstance(table, torch.Tensor) else 1
                    # Warm Triton's ==1, generic i32, and div16 specialization buckets.
                    for warm_cols in sorted({1, min(2, max_cols), min(16, max_cols)}):
                        self.pool._restore_v4_fused(
                            zero, zero, columns=warm_cols, compressed=True
                        )
                    prewarm_packed_v4(self.device, self.config)
                if torch.cuda.get_device_capability(self.device)[0] == 9:
                    prewarm_sm90_prefill_deepgemm(self.device)
                    # Tune SM90 Humming W4A8 MoE once before graph capture and readiness.
                    # DraftWeights.experts holds weights. The bound FFNs live on head.mtp.
                    head = getattr(self.draft, "head", None)
                    for layer in (*getattr(self, "layers", ()), *getattr(head, "mtp", ())):
                        ffn = getattr(layer, "ffn", None)
                        mod = getattr(ffn, "module", ffn)
                        backend = getattr(mod, "backend", None)
                        prewarm = getattr(backend, "prewarm_humming", None)
                        if callable(prewarm):
                            prewarm(max(widths))
                    # Exercise real TP projection shapes before capture. Zero
                    # widths and slot zero are the graph's inactive inputs.
                    with torch.no_grad():
                        for width in widths:
                            zeros = torch.zeros(width, dtype=torch.long, device=self.device)
                            self._graph_forward(zeros, zeros, zeros, zeros.bool())
            self.draft.prewarm(self.embed_tokens, self.lm_head, buckets=widths)
            self.graphs.capture(widths, self._graph_forward)
            if self.layout.attention.group_size > 1:
                rebind_tp_stream(self.comm)
        except BaseException:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                release_ep8(self.comm)
            self.pool.suspend()
            self.primary = self.pool = None
            raise
        finally:
            self._global_rows = old_width
        return widths

    @property
    def has_captured_verify_graphs(self):
        return self.graphs is not None and self.graphs.verify_manager is not None

    def release_verify_graphs(self):
        if self._pending is not None:
            self._pending.abort()
        if self.graphs is not None:
            self.graphs.release_verify()

    @torch.no_grad()
    def prewarm_verify_graphs(
        self, *, primary, auxiliary, max_seqlen, width, max_batch, capture_spec=None,
    ):
        if (
            self.layout.phase != "decode" or self.pool is None or self._suspended
            or primary is not self.primary or auxiliary is not None
        ):
            raise RuntimeError("V4.1 verify requires the captured decode KV pool")
        if (
            type(width) is not int or not 1 <= width <= self.config.dspark_block_size + 1
            or type(max_batch) is not int or max_batch < 1
            or type(max_seqlen) is not int or max_seqlen < width
            or capture_spec not in (None, self.capture_spec)
        ):
            raise ValueError(
                f"invalid V4.1 verify geometry or capture spec: "
                f"width={width} (max={self.config.dspark_block_size + 1}), "
                f"max_batch={max_batch} (max_num_seq={self.max_num_seq}), "
                f"max_seqlen={max_seqlen} (max_length={self.max_length}), "
                f"capture_spec={capture_spec!r} vs {self.capture_spec!r}"
            )
        if self.has_captured_verify_graphs:
            if max(self.graphs.verifiers) != width:
                raise RuntimeError("cannot change captured V4.1 verify width")
            return True
        try:
            self.graphs.capture_verify(width, self._verify_graph_forward, self.capture_spec)
        finally:
            if self.layout.attention.group_size > 1:
                rebind_tp_stream(self.comm)
        return True

    def _bind_rows(self, sids, positions):
        if self.pool is None or self._pending is not None or self._suspended:
            raise RuntimeError("V4.1 requires captured decode and resolved verification")
        key = (sids, self.primary.get_page_table_version())
        if key == self._table_key:
            return self._slots
        bound = {sid: i + 1 for i, sid in enumerate(sids)}
        if len(bound) != len(sids) or len(sids) > self.max_num_seq:
            raise ValueError("invalid V4.1 active sequence IDs")
        pool = self.pool
        slots = self._slots
        if slots is None or len(slots) != len(sids):
            slots = torch.arange(1, len(sids) + 1, device=self.device)
        if sids:
            host = self.host.view.build_page_table(list(sids))
            lengths = np.fromiter(map(len, host), dtype=np.intp)
            if len(host) != len(sids) or not lengths.all():
                raise ValueError("invalid V4.1 host page leases")
            ends = lengths.cumsum()
            try:
                pages = map(operator.index, itertools.chain.from_iterable(host))
                flat = np.fromiter(pages, dtype=np.intp, count=ends[-1])
            except (TypeError, OverflowError) as exc:
                raise ValueError("invalid V4.1 host page leases") from exc
            if flat.min() < 0 or flat.max() >= self.host.count:
                raise ValueError("invalid V4.1 host page leases")
            shared = np.bincount(flat)[flat] > 1
            cols = pool.table.size(1)
            rectangular = (lengths == cols).all()
            has_shared = shared.any()
            if not rectangular or has_shared:
                row_ids = np.repeat(np.arange(len(host)), lengths)
                columns = np.arange(flat.size) - (ends - lengths)[row_ids]
            # Every shared page must end before the first writable byte,
            # including when another row owns it as an ancestor.
            if has_shared:
                pairs = row_ids[shared] * self.host.count + flat[shared]
                if np.unique(pairs).size != pairs.size:
                    raise ValueError("invalid V4.1 host page leases")
                shared_ends = np.maximum.reduceat(
                    np.where(shared, columns + 1, 0), ends - lengths
                ) * pool.page_size
                torch._assert_async(
                    ((positions < 0) | (positions >= _device_rows(shared_ends, self.device))).all(),
                    "shared writable V4.1 host page",
                )
            native = self.primary.get_cuda_graph_page_table()
            order = self.primary.page_table_slot_order
            local = native[:len(sids), :cols]
            if tuple(order) != sids:
                mapping = {sid: i for i, sid in enumerate(order)}
                idx = _device_rows([mapping[s] for s in sids], self.device)
                local = native[:, :cols].index_select(0, idx)
            # Graph slots are consecutive after the private padding row.
            rows = slice(1, len(sids) + 1)
            remote = self._remote_cpu
            if (
                remote is None
                or remote.shape[0] < len(sids)
                or remote.shape[1] != cols
                or remote.dtype != pool.host_table.dtype
            ):
                remote = torch.empty(
                    (max(self.max_num_seq, len(sids)), cols),
                    dtype=pool.host_table.dtype,
                    device="cpu",
                    pin_memory=self.device.type == "cuda",
                )
                self._remote_cpu = remote
            remote_view = remote[:len(sids)]
            target = remote_view.numpy()
            if rectangular:
                target[:] = flat.reshape(target.shape)
            else:
                target.fill(-1)
                keep = columns < cols
                target[row_ids[keep], columns[keep]] = flat[keep]
            # A recycled page may still carry its previous owner's length.
            # Reset only newly leased, uncommitted pages. Retain the state
            # of a frozen row even when its graph slot changes.
            previous = _device_rows([self._bound.get(sid, 0) for sid in sids], self.device)
            old = pool.table.index_select(0, previous)
            begin = torch.arange(cols, device=self.device) * pool.page_size
            pool.host_table[rows].copy_(remote_view, non_blocking=True)
            unused = ((local >= 0) & (pool.host_table[rows] >= 0)
                      & (old != local) & (begin >= positions[:, None]))
            pool.pages.lengths.index_fill_(
                0, local.long().masked_fill(~unused, pool.num_pages).flatten(), 0,
            )
            pool.table[rows].copy_(local)
            fresh = [i for i, sid in enumerate(sids) if sid not in self._bound]
            if fresh:
                index = _device_rows(fresh, self.device)
                pool.restore(
                    slots.index_select(0, index), positions.index_select(0, index),
                    columns=min(cols, max(len(host[i]) for i in fresh)),
                )
            moved = [
                i for i, sid in enumerate(sids)
                if sid in self._bound and self._bound[sid] != i + 1
            ]
            if moved and getattr(pool, "v4_window", None) is not None:
                index = _device_rows(moved, self.device)
                pool.restore_v4_window(
                    slots.index_select(0, index), positions.index_select(0, index),
                    columns=min(cols, max(len(host[i]) for i in moved)),
                )
        self._slots, self._table_key, self._bound = slots, key, bound
        return slots

    def _interval(self, slots, positions, widths, width, *, verify=False):
        pool = self.pool
        table = pool.table.index_select(0, slots)
        remote = pool.host_table.index_select(0, slots)
        torch._assert_async(
            ((widths >= 0) & (widths <= width)).all(), "invalid V4.1 write widths"
        )
        live = widths > 0
        last = tail_page_for_length(table, positions.masked_fill(~live, 0), pool.page_size)
        torch._assert_async(
            (last < pool.num_pages).all(), "missing tail GPU page for V4.1",
        )
        expected = pool.pages.lengths.index_select(0, last.masked_fill(last < 0, pool.num_pages))
        expected.masked_fill_(last < 0, 0)
        # At page boundaries the preceding page stays full even after a
        # successful commit. Check the target to detect replay or frozen rows.
        target = tail_page_for_length(table, (positions + 1).masked_fill(~live, 0), pool.page_size)
        seen = pool.pages.lengths.index_select(0, target.masked_fill(~live, pool.num_pages))
        expected = torch.where((positions % pool.page_size == 0) & (seen > positions),
                               seen, expected)
        # Ordinary decode can keep completed rows at frozen positions.
        # Verify already marks those rows with a zero write width.
        allowed = positions == expected if verify else positions <= expected
        torch._assert_async((~live | allowed).all(), "non-contiguous V4.1 decode prefix")
        active = live & (positions == expected)
        starts = positions.masked_fill(~active, 0)
        widths = widths.masked_fill(~active, 0)
        return CSA2Batch(
            self.config, starts, widths, width, self.max_length, table, pool.pages,
            pool.window, remote, self.host, window_ptrs=pool.window_ptrs,
            publish_host=self.rank % self.layout.attention.group_size == 0,
            slots=slots,
        )

    def _graph_forward(self, input_ids, positions, slots, active):
        # Graph manager synchronizes before warmup and capture. Capture may
        # use a different stream. Replay executes no Python callbacks.
        if self.layout.attention.group_size > 1:
            rebind_tp_stream(self.comm)
        batch = self._interval(slots, positions, active.long(), 1)
        logits, _ = self._network(input_ids.masked_fill(batch.widths == 0, 0), [batch])
        batch.commit(batch.widths)
        out = {"logits": logits}
        if batch.publish_host:
            out["window"] = batch.decode_window(positions, active)
        return out

    def _verify_graph_forward(self, input_ids, positions, slots, widths):
        if self.layout.attention.group_size > 1:
            rebind_tp_stream(self.comm)
        batch = self._interval(slots, positions, widths, input_ids.size(1), verify=True)
        ids = input_ids.masked_fill(batch.lanes >= batch.widths[:, None], 0)
        logits, taps = self._network(ids.flatten(), [batch])
        # Candidate sets are scratch, never part of the accepted prefix.
        batch.indices = batch.candidates = None
        return batch, logits, taps

    def _decode(self, input_ids, positions, ps):
        sids = tuple(ps.cur_batch)
        ids = input_ids.reshape(-1).long()
        lengths = self._step_lengths
        if lengths is None or lengths.shape != ids.shape or len(sids) != len(ids):
            raise ValueError("V4.1 decode requires one metadata row per sequence")
        if positions is None:
            positions = lengths - 1
        positions = positions.reshape(-1).long()
        if positions.shape != ids.shape or positions.device != self.device:
            raise ValueError("V4.1 decode requires device position IDs")
        slots = self._bind_rows(sids, positions)
        n = len(ids)
        result = self.graphs.replay(
            self.parallel_width(), input_ids=ids, slots=slots,
            positions=positions, active=positions >= 0,
        )
        if (n and ps.kv_append_callback is not None
                and self.rank % self.layout.attention.group_size == 0):
            # Borrowed graph outputs will be overwritten by the next replay.
            staging = result["window"].transpose(0, 1).clone(memory_format=torch.contiguous_format)
            payloads = staging.view(torch.float8_e4m3fn).view(len(staging), n, 1, 1, -1)
            append = ps.kv_append_callback
            for i, payload in enumerate(payloads.unbind(0)):
                append(i, payload, None)
        return SimpleNamespace(logits=result["logits"].unsqueeze(1))

    @torch.no_grad()
    def verify_forward(
        self, *, input_ids, prefix_lengths, valid_token_widths, capture_layer_indices,
        capture_spec=None, sequence_ids=None, kv_capture=None,
    ):
        if (
            self.layout.phase != "decode" or input_ids.ndim != 2
            or input_ids.device != self.device or input_ids.dtype not in (torch.int32, torch.long)
        ):
            raise ValueError("V4.1 verify expects decode IDs [B,K+1]")
        if (
            tuple(capture_layer_indices) != self.capture_spec.target_layer_ids
            or capture_spec not in (None, self.capture_spec)
        ):
            raise ValueError("DSpark requires ordered pre-layer HC mean taps")
        n, width = input_ids.shape
        if not 1 <= width <= self.config.dspark_block_size + 1:
            raise ValueError("V4.1 verification width exceeds DSpark capacity")
        if any(
            t.shape != (n,) or t.device != self.device or t.dtype not in (torch.int32, torch.long)
            for t in (prefix_lengths, valid_token_widths)
        ):
            raise ValueError("V4.1 verify requires device prefix and width per row")
        if sequence_ids is None:
            sequence_ids = AttnWrapperBase.current_phase_state().cur_batch
        if len(sequence_ids) != n:
            raise ValueError("V4.1 verification sequence count mismatch")
        starts = prefix_lengths.long()
        torch._assert_async((starts >= 0).all(), "negative V4.1 verify prefix")
        slots = self._bind_rows(tuple(sequence_ids), starts)
        size = self.parallel_width()
        if self._spec_verify_counts is not None:
            counts, rows = self._spec_verify_counts
            if rows is None:
                if any(count % width for count in counts):
                    raise ValueError("inconsistent V4.1 EP8 verification widths")
                size = max(counts, default=0) // width
        if not n <= size <= self.max_num_seq or size == 0:
            raise ValueError("invalid V4.1 EP8 verification batch")
        if self.device.type == "cuda":
            batch, logits, taps = self.graphs.replay_verify(
                size, input_ids=input_ids.long(), positions=starts, slots=slots,
                widths=valid_token_widths.long(),
            )
        else:
            # CPU reference fixtures exercise the identical transaction body.
            pad = size - n
            batch, logits, taps = self._verify_graph_forward(
                F.pad(input_ids.long(), (0, 0, 0, pad)), F.pad(starts, (0, pad)),
                F.pad(slots, (0, pad)), F.pad(valid_token_widths.long(), (0, pad)),
            )
        self._pending = _Verification(self, batch, n, logits, taps, kv_capture)
        return self._pending

    def _prefill(self, ids, tail_rows, counts, ps, images, token_types, layer_probe):
        if self.layout.phase != "prefill" or self.host is None:
            raise RuntimeError("packed prefill requires the V4.1 host pool")
        sids = list(ps.cur_batch)
        if (
            not counts or len(counts) != len(sids) or sum(counts) != ids.numel()
            or any(n < 1 or n > self.max_length for n in counts)
        ):
            raise ValueError(
                f"V4.1 packed lengths disagree with input IDs: "
                f"counts={counts} sids={len(sids)} ids={ids.numel()} max_length={self.max_length}"
            )
        rows = getattr(ps, "prefill_pool_batch", None)
        p = self.host.page_size
        record = self.config.head_dim + self.config.head_dim // 32
        layers = self.config.num_hidden_layers
        if rows is None:
            if getattr(ps, "prefill_prefix_materialization", None) is not None:
                raise ValueError("V4.1 prefix hits require the prefill pool")
            starts = offsets = [0] * len(sids)
            cols = (max(counts) + p - 1) // p
            runs, num_pages = [], 0
            for n in counts:
                size = (n + p - 1) // p
                runs.append(list(range(num_pages, num_pages + size)) + [0] * (cols - size))
                num_pages += size
            table = _device_rows(runs, self.device)
            # Offload consumes the packed projection, so layers can reuse one window.
            scratch = torch.empty((num_pages * p, record), dtype=torch.uint8, device=self.device)
            window = [scratch] * layers
        else:
            if ([item.tokens for item in rows.items] != counts
                    or any(item.token_end > self.max_length for item in rows.items)):
                raise ValueError("invalid V4.1 pool row lengths")
            starts = [item.token_start for item in rows.items]
            offsets = ps.prefill_pool_row_starts
            table = rows.page_table
            k = ps.prefill_pool.k
            if (k.dtype != torch.float8_e4m3fn or k.shape != (layers, k.size(1), p, 1, record)
                    or not k.is_contiguous()):
                raise ValueError("invalid V4.1 prefill K pool")
            window = list(k.view(torch.uint8).flatten(1, 3).unbind())
            cpu_table = getattr(rows, "page_table_cpu", None)
            num_pages = k.size(1) if cpu_table is None else int(cpu_table.max()) + 1
            if num_pages > k.size(1):
                raise ValueError("invalid V4.1 pool page")
        dest, src, parents, restore = _prefill_leases(
            self.host, ps, rows, sids, counts, starts, offsets, table.size(1),
        )
        pages = SidePages.empty(self.config, p, num_pages + 1, self.device)
        if any(restore):
            # Siblings read the same physical segment pages. Restore their
            # shared chain once, without copying padding for the other rows.
            rows_to_restore = [i for i, length in enumerate(restore) if length]
            prefix_table = table.index_select(0, _device_rows(rows_to_restore, self.device))
            pages.restore_pages(
                self.host, _device_rows([src[i] for i in rows_to_restore], self.device), prefix_table,
                _device_rows([restore[i] for i in rows_to_restore], self.device),
            )

        def offload(layer, raw):
            AttnWrapperBase.retire_pending_prefill_offloads_before_layer(layer)
            for sid, start, chunk in zip(sids, offsets, raw.reshape(-1, record).split(counts), strict=True):
                payload = chunk.view(torch.float8_e4m3fn).view(1, len(chunk), 1, record)
                task = self.host.view.async_offload_layer_kv_range_to_host(
                    layer_idx=layer, sequence_ids=[sid], k_tensor=payload, v_tensor=None,
                    raw_start_positions=[start], token_counts=[len(chunk)],
                )
                AttnWrapperBase.pin_prefill_offload_tensor(payload, layer)
                AttnWrapperBase.track_prefill_offload_task(task, layer)

        batch = CSA2Batch.packed(
            self.config, starts, counts, table, pages, window,
            _device_rows(dest, self.device), self.host, offload, parents=parents,
        )
        if tail_rows is None:
            tail_rows = torch.empty(0, dtype=torch.long, device=self.device)
        if tail_rows.ndim != 1 or tail_rows.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected a vector of packed logit rows")
        logits, _ = self._network(
            ids.reshape(-1).long(), [batch],
            tail_rows=tail_rows.to(self.device, torch.long, non_blocking=True),
            images=images, token_types=token_types, layer_probe=layer_probe,
        )
        batch.commit(batch.widths)
        return logits

    @torch.no_grad()
    def run_prefill_model_pass(
        self, input_ids, tail_rows, *, layer_probe=None, images=None,
        multimodal_inputs=None, token_types=None,
    ):
        ps = AttnWrapperBase.current_phase_state()
        if images is not None and multimodal_inputs is not None:
            raise ValueError("supply one source of image spans")
        if images is None:
            images = multimodal_inputs
        if token_types is not None:
            token_types = token_types.reshape(-1)
        return self._prefill(
            input_ids, tail_rows, list(ps.prepack_seq_lengths), ps, images, token_types, layer_probe
        )

    @torch.no_grad()
    def forward(
        self, input_ids, attention_mask=None, position_ids=None, use_cache=False, *,
        images=None, multimodal_inputs=None, token_types=None,
    ):
        ps = AttnWrapperBase.current_phase_state()
        if self.layout.phase == "decode":
            if any(x is not None for x in (images, multimodal_inputs, token_types)):
                raise ValueError("V4.1 images are prefill-only")
            positions = ps.position_ids if position_ids is None else position_ids
            return self._decode(input_ids, positions, ps)
        if attention_mask is None or attention_mask.shape != input_ids.shape or input_ids.ndim != 2:
            raise ValueError("padded V4.1 prefill requires a matching attention mask")
        if images is not None and multimodal_inputs is not None:
            raise ValueError("supply one source of image spans")
        if images is None:
            images = multimodal_inputs
        mask = attention_mask.bool()
        # This padded API has no host row lengths. The worker's normal packed
        # path passes lengths explicitly and does not need a device readback.
        lengths = mask.sum(-1)
        counts = lengths.cpu().tolist()
        if token_types is not None:
            token_types = token_types.to(self.device, non_blocking=True)[mask]
        logits = self._prefill(
            input_ids[mask], lengths.cumsum(0) - 1, counts, ps, images, token_types, None
        )
        return SimpleNamespace(logits=logits.unsqueeze(1))
