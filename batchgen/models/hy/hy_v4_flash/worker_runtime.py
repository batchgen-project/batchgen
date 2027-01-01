"""Worker-facing Flash prefill, decode and sequence-state handoff."""
from functools import partial
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from batchgen.models.wrappers.attention import AttnWrapperBase
from .decode_cuda_graph import DECODE_REGIMES, FlashVerifySegment, HyV4FlashCudaGraphAdapter
from .layers import project_lm_head
from .serving_dfly import HyV4FlashDflySpec, required_group_pages
from .host_prefix import FlashHostPages
from .serving_attn import kv_storage_layout
from .serving_compressed_indexer import PackedIndexPlan
from .wrappers import PagedFlashBatch


def _ceil(n, d):
    return (n + d - 1) // d


def _device_rows(rows, device):
    """Copy host control metadata without a blocking CPU-to-GPU transfer."""
    host = torch.as_tensor(rows, dtype=torch.int32, device="cpu")
    if device.type == "cuda":
        host = host.pin_memory()
    return host.to(device, non_blocking=True)


class FlashWorkerModel(nn.Module):
    def __init__(self, manager, phase):
        super().__init__()
        self.owner = manager
        self.phase = phase
        self.network = phase.model
        self.config = phase.config
        self.device = phase.device
        basic_cfg = getattr(getattr(manager, "engine_config", None), "Basic_Config", None)
        kv_dtype_name = getattr(basic_cfg, "kv_dtype", None) or "bfloat16"
        self.kv_width, self.kv_dtype = kv_storage_layout(self.config, kv_dtype_name)
        self._verify_graphs = {}
        self._pending_verify = None
        self.bound = {}
        self.shared_group_pages = {}
        self.widths = ()
        self.kv_manager = None
        self.seq_lengths = None
        self._boundary_dirty = True
        self._synced_max_n = None
        self._boundary_max_seqlen = 0
        self._steps_since_boundary = 0
        # Each 4-slot pinned ring has its own counter (reuse distance = 4 steps).
        # Safety relies on the decode loop's per-step sampled-token readback and
        # [KV_APPEND_DRAIN], which bound CPU run-ahead to <= 1 step.
        self._slots_ring = 0
        self._map_ring = 0
        self._hpage_ring = 0
        self._slots_pin = None
        self._invalidate_step_caches()

    def get_cuda_graph_adapter(self):
        return HyV4FlashCudaGraphAdapter()

    def _ensure_meta_buffers(self, cap):
        if self._slots_pin is not None and self._slots_pin.size(1) >= cap:
            return
        pin = self.device.type == "cuda"
        self._slots_pin = torch.empty((4, cap), dtype=torch.int64, pin_memory=pin)
        self._slots_dev = torch.empty(cap, dtype=torch.int64, device=self.device)
        self._map_pin = torch.empty((4, cap), dtype=torch.int64, pin_memory=pin)
        self._map_dev = torch.empty(cap, dtype=torch.int64, device=self.device)
        self._hpage_pin = torch.empty((4, cap), dtype=torch.int32, pin_memory=pin)
        self._hpage_dev = torch.empty(cap, dtype=torch.int32, device=self.device)
        self._idx_dev = torch.arange(cap, dtype=torch.int64, device=self.device)
        self._invalidate_step_caches()

    def _invalidate_step_caches(self):
        self._cached_slots_key = None
        self._cached_map_key = None
        self._cached_hpage_key = None
        self._cached_host_table_sids = None
        self._cached_host_table = None
        for seq in self.bound.values():
            seq.checked_host_cap = None

    def mark_decode_boundary(self, max_n=None):
        """Force a single Gloo shape/seqlen sync on the next decode step."""
        self._boundary_dirty = True
        if max_n is not None:
            self._synced_max_n = int(max_n)
        else:
            self._synced_max_n = None
        self._steps_since_boundary = 0
        self._invalidate_step_caches()

    @property
    def model(self):
        return self.network.model

    def _host(self):
        view = self.owner.core_engine.host_paged_kv_worker_view
        if self.owner.host_pages is None:
            layers = [i for i, kind in enumerate(self.config.layer_types)
                      if kind == "deepseek_sparse_attention"]
            pages = view.get_stats().num_total_pages
            page_tokens = self.owner.engine_config.Host_Paged_KV_Config.page_size
            if pages <= 0 or page_tokens <= 0:
                raise ValueError("Flash requires positive host KV capacity and page size")
            # MLA has no V region. Each layer owns all its contiguous K pages.
            # Page 0 exists even when the host budget fits only one page.
            stride = view.k_page_ptr(1, 0) - view.k_page_ptr(0, 0)
            expected = pages * page_tokens * self.kv_width * self.kv_dtype.itemsize
            if stride != expected:
                raise ValueError(f"Invalid host MLA layer stride {stride}, expected {expected} bytes")
            memfd_identity = (
                self.owner.engine_config.Basic_Config.flash_host_pages_memfd_identity
                or getattr(self.owner.core_engine, "flash_host_pages_memfd_identity", None)
            )
            self.owner.host_pages = FlashHostPages.create(
                pages, page_tokens, layers, self.owner.world_size, self.owner.rank,
                memfd_identity=memfd_identity)
        if self.device.type == "cuda" and not hasattr(self.owner.host_pages, "address"):
            self.owner.host_pages.map_device(self.device)
        return view, self.owner.host_pages

    def bind_decode_pool(self, gpu_manager, widths):
        primary = getattr(gpu_manager, "primary", gpu_manager)
        if primary is None:
            raise ValueError("Flash graph prewarm requires the worker's primary MLA pool")
        kv = [primary.get_layer_kv_cache(i)[0] for i in range(self.config.num_hidden_layers)]
        signature = tuple((k.data_ptr(), tuple(k.shape), k.dtype, k.device) for k in kv)
        if self.widths:
            if self.widths != widths or self.pool_signature != signature:
                raise ValueError("Flash decode cache addresses or captured buckets have changed")
            self.kv_manager = primary
            return
        if self.owner._sealed:
            raise RuntimeError("Flash refuses graph capture after readiness")
        if self.owner.world_size > 1:
            dist = torch.distributed
            if not dist.is_initialized() or dist.get_world_size() != self.owner.world_size:
                raise RuntimeError("Flash decode requires the planned distributed world before prewarm")
            self.decode_gloo = dist.new_group(backend="gloo")
            self.step_maxima = torch.empty(2, dtype=torch.int64, device="cpu")
        _, host = self._host()
        if kv[0].dtype != self.kv_dtype or (host is not None and kv[0].size(1) != host.page_tokens):
            raise ValueError("Flash decode KV pool disagrees with host MLA geometry")
        cap = widths[-1]
        table = primary.get_cuda_graph_page_table_storage()
        page_size = int(primary.config.page_size_tokens)
        group_cols = _ceil(table.size(1) * page_size, 256)
        # Prefix-shared sequences share immutable full 256-token group pages;
        # +3*cap covers private tails, non-256-aligned prefix branch points,
        # and one growth page per active decode slot.
        pages = _ceil(kv[0].size(0) * page_size, 256) + 3 * cap
        state = PagedFlashBatch(self.config, kv, pages, cap, self.device)
        state.host_arena = self.owner.host_pages
        state.decode_kv_staging = torch.empty(
            (self.config.num_hidden_layers, cap, self.kv_width),
            dtype=self.kv_dtype, device=self.device,
        )
        self._ensure_meta_buffers(cap)
        self.group_table = torch.zeros((cap, group_cols), dtype=torch.int32, device=self.device)
        self.seq_lengths = torch.zeros(cap, dtype=torch.int32, device=self.device)
        self.free_pages = list(reversed(range(pages)))
        examples = {}
        for width in widths:
            zeros = torch.zeros(width, device=self.device, dtype=torch.int32)
            examples[width] = dict(
                input_ids=zeros.long(), host_pages=torch.full_like(zeros, -1), positions=torch.full_like(zeros, -1),
                slots=torch.full_like(zeros, -1), state_slots=torch.full_like(zeros, -1),
                block_table=zeros.new_zeros(width, table.size(1)),
                group_table=zeros.new_zeros(width, group_cols), kv_slots=torch.full_like(zeros, -1),
                stage_kv_slots=torch.full_like(zeros, -1))
        if self.owner.engine_config.Basic_Config.enable_cuda_graphs:
            self.owner.prewarm_decode(self.phase, state, examples)
        else:
            with torch.inference_mode():
                for inputs in examples.values():
                    for regime in DECODE_REGIMES:
                        state.decode(self.phase, regime=regime, **inputs)
        self.pool_signature, self.widths, self.kv_manager = signature, widths, primary
        self.state = self.owner._decode_state = state

    def _allocate_groups(self, seq, length):
        count = _ceil(length // 4, 64)
        need = count - len(seq.pages)
        if need <= 0:
            return
        if need > len(self.free_pages) or count > self.group_table.size(1):
            raise ValueError("Flash compressed pool capacity exhausted")
        new = [self.free_pages.pop() for _ in range(need)]
        self.group_table[seq.slot, len(seq.pages):count].copy_(
            _device_rows(new, self.device), non_blocking=True)
        seq.pages.extend(new)
        seq.shared_keys.extend([None] * need)

    def _allocate_restored_groups(self, seq, host_pages, length, page_tokens):
        """Allocate compressed group pages for a restored sequence, sharing full immutable prefix pages."""
        count = _ceil(length // 4, 64)
        if count > self.group_table.size(1):
            raise ValueError("Flash compressed pool capacity exhausted")
        if count == 0:
            return []
        if page_tokens > 0 and 256 % page_tokens == 0:
            span = 256 // page_tokens
            full_groups = min(length // 256, len(host_pages) // span)
        else:
            span = 0
            full_groups = 0
        # Atomic capacity pre-check before mutating free_pages or shared refcounts.
        keys = [tuple(int(p) for p in host_pages[g * span:(g + 1) * span]) for g in range(full_groups)]
        new_shared = set()
        for key in keys:
            if key not in self.shared_group_pages:
                new_shared.add(key)
        need_new = len(new_shared) + (count - full_groups)
        if need_new > len(self.free_pages):
            raise ValueError("Flash compressed pool capacity exhausted")
        restore_gpages = []
        for key in keys:
            entry = self.shared_group_pages.get(key)
            if entry is not None:
                entry[1] += 1
                seq.pages.append(entry[0])
                seq.shared_keys.append(key)
                restore_gpages.append(-1)
            else:
                dev_gp = self.free_pages.pop()
                self.shared_group_pages[key] = [dev_gp, 1]
                seq.pages.append(dev_gp)
                seq.shared_keys.append(key)
                restore_gpages.append(dev_gp)
        for _ in range(full_groups, count):
            dev_gp = self.free_pages.pop()
            seq.pages.append(dev_gp)
            seq.shared_keys.append(None)
            restore_gpages.append(dev_gp)
        self.group_table[seq.slot, :count].copy_(
            _device_rows(seq.pages, self.device), non_blocking=True)
        return restore_gpages

    def _release_seq_pages(self, seq):
        for dev_gp, key in zip(seq.pages, seq.shared_keys, strict=True):
            if key is None:
                self.free_pages.append(dev_gp)
            else:
                entry = self.shared_group_pages[key]
                entry[1] -= 1
                if entry[1] == 0:
                    del self.shared_group_pages[key]
                    self.free_pages.append(dev_gp)

    def start_admission(self):
        self.finish_phase()
        self.mark_decode_boundary(None)

    def retire_decode_rows(self, active_sids):
        """Release slots and compressed pages for sequences removed at a boundary."""
        active = set(active_sids)
        dropped = [sid for sid in list(self.bound) if sid not in active]
        if not dropped:
            return
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        self._drop_rows(dropped)

    def _drop_rows(self, dropped):
        for sid in dropped:
            seq = self.bound.pop(sid)
            self._release_seq_pages(seq)
        self._invalidate_step_caches()

    def restore_decode_rows(self, sids, positions):
        """Restore the accepted host prefix once, at the admission boundary."""
        fresh = [(i, sid) for i, sid in enumerate(sids) if sid not in self.bound]
        if not fresh:
            return
        self._invalidate_step_caches()
        view, host = self._host()
        free_slots = sorted(set(range(self.widths[-1])) - {s.slot for s in self.bound.values()})
        if len(fresh) > len(free_slots):
            raise ValueError("Flash admission exceeds the decode slot capacity")
        host_tables = view.build_page_table([sid for _, sid in fresh])
        if self.seq_lengths is None or len(self.seq_lengths) < self.widths[-1]:
            self.seq_lengths = torch.zeros(self.widths[-1], dtype=torch.int32, device=self.device)
        # Replace even a zero delta on slot reuse. Graphs retain this tensor's address.
        deltas = [int(host.mrope_position_delta[pages[0]]) if positions[row] else 0
                  for (row, _), pages in zip(fresh, host_tables, strict=True)]
        self.state.mrope_position_delta[free_slots[:len(fresh)]] = torch.tensor(
            deltas, dtype=torch.int32, device=self.device)
        if self.device.type == "cuda" and hasattr(host, "address"):
            fresh_host_tables = []
            fresh_group_tables = []
            fresh_lengths = []
            fresh_slots = []
            for slot, (row, sid), pages in zip(free_slots, fresh, host_tables):
                length = int(positions[row])
                seq = SimpleNamespace(slot=slot, start=length, reservation=length,
                                      length=self.seq_lengths[slot], pages=[], shared_keys=[])
                restore_gpages = self._allocate_restored_groups(seq, pages, length, host.page_tokens)
                self.seq_lengths[slot] = length
                self.bound[sid] = seq
                fresh_host_tables.append(pages)
                fresh_group_tables.append(restore_gpages)
                fresh_lengths.append(length)
                fresh_slots.append(slot)
            host.restore_batch_cuda(
                self.state, fresh_host_tables, fresh_group_tables,
                fresh_lengths, fresh_slots, self.device,
            )
        else:
            for slot, (row, sid), pages in zip(free_slots, fresh, host_tables):
                length = int(positions[row])
                seq = SimpleNamespace(slot=slot, start=length, reservation=length,
                                      length=self.seq_lengths[slot], pages=[], shared_keys=[])
                saved = host.load(pages, length) if length else None
                self._allocate_restored_groups(seq, pages, length, host.page_tokens)
                if saved is not None:
                    self.state.restore(slot, seq.pages, saved)
                else:
                    self.state.history.restore(slot, [])
                self.seq_lengths[slot] = length
                self.bound[sid] = seq

    def finish_phase(self):
        if self.phase.layout.phase == "prefill":
            self.phase.release_stream_buffers()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            return
        if not self.bound:
            return
        # Commit D2H writes before pages or slots can be recycled. This runs
        # at round cleanup / admission / suspend, never on a steady decode step.
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        for seq in self.bound.values():
            self._release_seq_pages(seq)
        self.bound.clear()
        self.mark_decode_boundary(None)

    def _decode_shape(self, n, max_seqlen):
        if type(max_seqlen) is not int or max_seqlen < 0:
            raise ValueError("Flash decode requires the worker's nonnegative CPU max_seqlen")
        if self.owner.world_size > 1:
            if self._boundary_dirty or self._synced_max_n is None:
                # Sync once per scheduling boundary across all ranks (never per step).
                self.step_maxima[0] = n
                self.step_maxima[1] = max_seqlen
                torch.distributed.all_reduce(self.step_maxima, op=torch.distributed.ReduceOp.MAX,
                                             group=self.decode_gloo)
                synced_n, synced_max_seqlen = self.step_maxima.tolist()
                self._synced_max_n = int(synced_n)
                self._boundary_max_seqlen = int(synced_max_seqlen)
                self._steps_since_boundary = 0
                self._boundary_dirty = False
            elif n > self._synced_max_n:
                raise RuntimeError(
                    f"Flash local batch {n} exceeded boundary-synced max {self._synced_max_n}"
                )
            synthesized_max = self._boundary_max_seqlen + self._steps_since_boundary
            if max_seqlen > synthesized_max:
                raise RuntimeError(
                    f"Flash local max_seqlen {max_seqlen} exceeded boundary-synced max {synthesized_max}"
                )
            n = self._synced_max_n
            max_seqlen = synthesized_max
            self._steps_since_boundary += 1
        for width in self.widths:
            if n <= width:
                return width, "sparse" if max_seqlen > self.config.index_topk else "dense"
        raise ValueError("Flash step is larger than the captured decode capacity")

    def _decode(self, ids, positions, sids, max_seqlen):
        if not self.widths:
            raise RuntimeError("Flash decode was not prewarmed")
        n = len(ids)
        width, regime = self._decode_shape(n, max_seqlen)
        inputs, pending = self.prepare_decode_step(ids, positions, sids, width)
        if self.owner.engine_config.Basic_Config.enable_cuda_graphs:
            out = self.owner.graphs.replay(regime=regime, **inputs)
        else:
            out = self.state.decode(self.phase, regime=regime, **inputs)
        self.finish_decode_step(*pending)
        return out[:n].unsqueeze(1)

    def prepare_decode_step(self, ids, positions, sids, width):
        if len(ids) != len(sids) or any(sid not in self.bound for sid in sids):
            raise RuntimeError("Flash decode received a sequence without restored admission state")
        n = len(ids)
        self._ensure_meta_buffers(self.widths[-1])
        pad = width - n
        rows = [self.bound[s] for s in sids]
        view, host = self._host()
        sids_key = tuple(sids)
        if not n:
            host_table = []
        elif (self._cached_host_table_sids == sids_key
              and self._cached_host_table is not None
              and not any(
                  (seq.reservation % host.page_tokens == 0 or seq.reservation // host.page_tokens >= len(pages))
                  and getattr(seq, "checked_host_cap", None) != seq.reservation
                  for seq, pages in zip(rows, self._cached_host_table, strict=True)
              )):
            host_table = self._cached_host_table
        else:
            host_table = view.build_page_table(sids)
            self._cached_host_table_sids = sids_key
            self._cached_host_table = host_table
            for seq, pages in zip(rows, host_table, strict=True):
                cap_tokens = len(pages) * host.page_tokens
                seq.checked_host_cap = seq.reservation if seq.reservation >= cap_tokens else None
        host_pages = []
        for seq, pages in zip(rows, host_table, strict=True):
            max_tokens = len(pages) * host.page_tokens
            if max_tokens > 0:
                self._allocate_groups(seq, min(seq.reservation + 1, max_tokens))
            page_idx = seq.reservation // host.page_tokens
            host_pages.append(pages[page_idx] if page_idx < len(pages) else -1)
        slots_tuple = tuple(s.slot for s in rows)
        if slots_tuple != self._cached_slots_key:
            if n:
                ring = self._slots_ring & 3
                self._slots_ring += 1
                self._slots_pin[ring, :n].copy_(torch.as_tensor(slots_tuple, dtype=torch.int64))
                self._slots_dev[:n].copy_(self._slots_pin[ring, :n], non_blocking=True)
            self._cached_slots_key = slots_tuple
        slots = self._slots_dev[:n]
        pg = self.kv_manager
        max_cols = pg.get_cuda_graph_page_table_storage().size(1)
        if n:
            table = pg.get_cuda_graph_page_table()
            mapping = pg._gpu_page_table_manager.seq_id_to_slot
            map_tuple = tuple(mapping[s] for s in sids)
            if map_tuple != self._cached_map_key:
                ring = self._map_ring & 3
                self._map_ring += 1
                self._map_pin[ring, :n].copy_(torch.as_tensor(map_tuple, dtype=torch.int64))
                self._map_dev[:n].copy_(self._map_pin[ring, :n], non_blocking=True)
                self._cached_map_key = map_tuple
            block = table.index_select(0, self._map_dev[:n])
        else:
            block = torch.empty((0, max_cols), device=self.device, dtype=torch.int32)
        hpage_tuple = tuple(host_pages)
        if hpage_tuple != self._cached_hpage_key:
            if n:
                ring = self._hpage_ring & 3
                self._hpage_ring += 1
                self._hpage_pin[ring, :n].copy_(torch.as_tensor(hpage_tuple, dtype=torch.int32))
                self._hpage_dev[:n].copy_(self._hpage_pin[ring, :n], non_blocking=True)
            self._cached_hpage_key = hpage_tuple
        position = positions.reshape(-1).int()
        idx = self._idx_dev[:n]
        page_size = pg.config.page_size_tokens
        physical = block[idx, position.long() // page_size] * page_size + position % page_size
        # Completed rows remain in the batch until the next page boundary with
        # frozen position_ids ([COMPLETED_ROW_SKIP]). Mask them on GPU so they
        # neither mutate KV/indexer/host state nor advance past host capacity.
        expected = self.seq_lengths[slots]
        live = (position >= expected) & (position >= 0)
        eff_pos = torch.where(live, position, -1)
        eff_slots = torch.where(live, idx.int(), -1)
        eff_state_slots = torch.where(live, slots.int(), -1)
        eff_kv_slots = torch.where(live, physical.int(), -1)
        eff_host_pages = torch.where(live, self._hpage_dev[:n], -1)
        inputs = dict(
            host_pages=F.pad(eff_host_pages, (0, pad), value=-1),
            input_ids=F.pad(ids, (0, pad)), positions=F.pad(eff_pos, (0, pad), value=-1),
            slots=F.pad(eff_slots, (0, pad), value=-1),
            state_slots=F.pad(eff_state_slots, (0, pad), value=-1),
            block_table=F.pad(block, (0, 0, 0, pad)),
            group_table=F.pad(self.group_table[slots], (0, 0, 0, pad)),
            kv_slots=F.pad(eff_kv_slots, (0, pad), value=-1),
            stage_kv_slots=F.pad(physical.int(), (0, pad), value=-1))
        return inputs, (n, slots, live, position, expected, rows, host_table, host, physical)

    def finish_decode_step(self, n, slots, live, position, expected, rows, host_table, host, physical):
        if n:
            # seq.length is a view of this device counter. The CPU cursor
            # only reserves capacity until the next retirement boundary.
            self.seq_lengths[slots] = torch.where(live, position + 1, expected)
            for seq, pages in zip(rows, host_table, strict=True):
                if seq.reservation < len(pages) * host.page_tokens:
                    seq.reservation += 1
            callback = AttnWrapperBase.current_phase_state().kv_append_callback
            if callback is not None:
                staging = getattr(self.state, "decode_kv_staging", None)
                if staging is not None:
                    step_kv = staging[:, :n].clone()
                    for i in range(self.config.num_hidden_layers):
                        callback(i, step_kv[i].reshape(n, 1, 1, -1), None)
                else:
                    for i, cache in enumerate(self.state.kv_stores):
                        callback(i, cache.view(-1, self.kv_width)[physical.long()]
                                 .reshape(n, 1, 1, -1), None)
        elif self.bound:
            self.retire_decode_rows(())

    def empty_prefill(self, rows_per_rank):
        # Other DP groups still execute every resident MoE collective.
        from .serving_moe import latent_moe
        empty = torch.empty(0, self.config.hidden_size, dtype=torch.bfloat16, device=self.device)
        tp = self.phase.layout.attention.group_size
        for i, layer in enumerate(self.model.layers):
            if not layer.dense:
                latent_moe(layer.mlp, empty, ep_group=self.phase.ep_group, tp_group=self.phase.tp_group,
                           tp_size=tp, tp_rank=self.owner.rank % tp, expert_start=self.phase.expert_start,
                           rows_per_rank=rows_per_rank, experts=SimpleNamespace(**self.phase.experts[i]))

    def run_prefill_model_pass(self, input_ids, tail_rows, *, layer_probe=None,
                               multimodal_inputs=None, token_types=None):
        ps = AttnWrapperBase.current_phase_state()
        return self._prefill(input_ids, tail_rows, list(ps.prepack_seq_lengths), ps.prepack_cu_seqlens,
                             ps.prefill_pool_batch, ps, layer_probe, multimodal_inputs, token_types)

    def _prefill(self, input_ids, tail_rows, counts, cu, rows, ps, layer_probe=None,
                 multimodal_inputs=None, token_types=None):
        sids = list(ps.cur_batch)
        if sum(counts) != input_ids.numel() or len(counts) != len(sids):
            raise ValueError("Packed Flash metadata disagrees with the token batch")
        view, host = self._host()
        if rows is None and getattr(ps, "prefill_prefix_materialization", None) is not None:
            raise ValueError("hy_v4_flash prefix hits require the MLA prefix pool")
        starts = [item.token_start for item in rows.items] if rows is not None else [0]*len(sids)
        ends = [start+n for start, n in zip(starts, counts)]
        group_pages, next_page = [], 0
        for end in ends:
            count = _ceil(end//4, 64)
            group_pages.append(list(range(next_page, next_page + count)))
            next_page += count
        if rows is None:
            cols = _ceil(max(counts), host.page_tokens)
            # Fresh packed MLA pages are consumed and offloaded layer by layer.
            # Compact rows into independent page runs so short prompts never
            # reserve the longest prompt's physical capacity.
            runs, next_kv = [], 0
            for n in counts:
                size = _ceil(n, host.page_tokens)
                runs.append(list(range(next_kv, next_kv + size)) + [0] * (cols - size))
                next_kv += size
            table = _device_rows(runs, self.device)
            scratch = torch.empty((next_kv, host.page_tokens, 1, self.kv_width),
                                  dtype=self.kv_dtype, device=self.device)
            kv = [scratch] * self.config.num_hidden_layers
        else:
            table = rows.page_table
            kv = list(ps.prefill_pool.k)
        if kv[0].dtype != self.kv_dtype or kv[0].size(1) != host.page_tokens:
            raise ValueError("Flash prefill KV pool disagrees with host MLA geometry")
        state = PagedFlashBatch(self.config, kv, next_page, len(sids), self.device)
        in_chunk_segments = {}
        if rows is not None:
            for idx, item in enumerate(rows.items):
                if item.kind == "segment":
                    in_chunk_segments[item.ref] = (idx, item.token_start, item.token_end)
        host_tables = view.build_page_table(sids)
        restore_sources, restore_gpages, restore_lengths, restore_slots = [], [], [], []
        read_group_sources = [None] * len(sids) if in_chunk_segments else None
        row_chunk_ancs = [()] * len(sids)
        for i, start in enumerate(starts):
            if not start:
                continue
            ancestors = rows.items[i].prefix_segments
            prior_ancs = tuple(ref for ref in ancestors if ref not in in_chunk_segments)
            chunk_ancs = tuple(ref for ref in ancestors if ref in in_chunk_segments)
            if chunk_ancs:
                if prior_ancs + chunk_ancs != ancestors:
                    raise ValueError("Same-chunk prefix ancestors must follow prior-chunk ancestors")
                prior_len = in_chunk_segments[chunk_ancs[0]][1]
                cur = prior_len
                spans = []
                if prior_len > 0:
                    if prior_len % 4:
                        raise ValueError("Same-chunk prefix boundary must be 4-token group aligned")
                    spans.append((0, prior_len // 4, in_chunk_segments[chunk_ancs[0]][0]))
                for ref in chunk_ancs:
                    seg_row, seg_s, seg_e = in_chunk_segments[ref]
                    if seg_s != cur or seg_s % 4 or seg_e % 4:
                        raise ValueError("Non-contiguous or unaligned same-chunk prefix segment span")
                    spans.append((seg_s // 4, seg_e // 4, seg_row))
                    cur = seg_e
                if cur != start:
                    raise ValueError(f"Same-chunk prefix ancestors ended at {cur}, expected {start}")
                spans.append((start // 4, ends[i] // 4, i))
                read_group_sources[i] = spans
                row_chunk_ancs[i] = chunk_ancs
                # Prior-chunk prefix groups [0..prior_len//4) are restored once on
                # the shallowest in-chunk ancestor (chunk_ancs[0]) and read from it.
                continue
            segments = ps.prefill_pool_segment_sids
            if all(ref in segments for ref in prior_ancs):
                chain = view.build_page_table([segments[ref] for ref in prior_ancs])
                source = [p for pages in chain for p in pages]
            elif rows.items[i].kind == "tail":
                # A member's host table starts with its retained prefix.
                source = host_tables[i]
            else:
                from batchgen.models.wrappers.phase_state import materialized_prefix_host_pages
                source = materialized_prefix_host_pages(ps.prefill_pool, prior_ancs)
            if self.device.type == "cuda" and hasattr(host, "address"):
                restore_sources.append(source)
                restore_gpages.append(group_pages[i])
                restore_lengths.append(start)
                restore_slots.append(i)
            else:
                state.restore(i, group_pages[i], host.load(source, start))
        if restore_slots:
            host.restore_batch_cuda(
                state, restore_sources, restore_gpages,
                restore_lengths, restore_slots, self.device,
            )
        from_host = None
        if in_chunk_segments:
            from_host = list(input_ids.detach().cpu().split(counts))
            end_history = {}
            topo_order = sorted(range(len(sids)), key=lambda r: len(rows.items[r].prefix_segments))
            for r in topo_order:
                if row_chunk_ancs[r]:
                    parent_row = in_chunk_segments[row_chunk_ancs[r][-1]][0]
                    state.history.restore(r, end_history[parent_row])
                if rows.items[r].kind == "segment":
                    end_history[r] = torch.cat((state.history.host[r], from_host[r][-2:]))[-2:]
        plan = PackedIndexPlan(range(len(sids)), starts, counts, group_pages, self.device,
                               read_group_sources=read_group_sources)
        page_size = kv[0].size(1)
        physical = table[plan.slots.long(), plan.positions.long()//page_size] * page_size + plan.positions%page_size
        tp = self.phase.layout.attention.group_size
        ntp = self.owner._rows_per_rank if self.phase.layout.moe.group_size > 1 else _ceil(len(input_ids), tp)
        if tail_rows is None:
            tail_rows = torch.empty(0, dtype=torch.long, device=self.device)
        offsets = ps.prefill_pool_row_starts if rows is not None else [0]*len(sids)
        leader = self.owner.rank % tp == 0

        def offload(layer, cache):
            AttnWrapperBase.retire_pending_prefill_offloads_before_layer(layer)
            packed = cache.view(-1, self.kv_width)[physical.long()]
            for i, chunk in enumerate(packed.split(counts)):
                payload = chunk.view(1, counts[i], 1, -1)
                task = view.async_offload_layer_kv_range_to_host(
                    layer_idx=layer, sequence_ids=[sids[i]], k_tensor=payload, v_tensor=None,
                    raw_start_positions=[offsets[i]], token_counts=[counts[i]])
                AttnWrapperBase.pin_prefill_offload_tensor(payload, layer)
                AttnWrapperBase.track_prefill_offload_task(task, layer)

        logits = state.prefill(self.phase, plan, input_ids, table, physical, rows_per_rank=ntp,
                               logit_rows=tail_rows, offload=offload if leader else None,
                               dense_cu_seqlens=cu if rows is None else None,
                               max_fresh_length=max(counts) if rows is None else None, layer_probe=layer_probe,
                               multimodal_inputs=multimodal_inputs, token_types=token_types,
                               **getattr(self, "_flash_prefill_capture", {}))
        if self.owner.rank % tp == 0:
            for i, pages in enumerate(host_tables):
                payload = None if multimodal_inputs is None else multimodal_inputs[i]
                host.mrope_position_delta[pages[0]] = 0 if payload is None else payload["mrope_position_delta"]
            if from_host is None:
                from_host = list(input_ids.detach().cpu().split(counts))
            if self.device.type == "cuda" and hasattr(host, "address"):
                host.store_prefill_batch_cuda(
                    state, host_tables, group_pages, starts, ends, offsets, from_host, self.device,
                )
            else:
                for i, ids in enumerate(from_host):
                    state.history.commit(i, ids)
                    saved = state.checkpoint(i, ends[i], group_pages[i])
                    host.store(host_tables[i], starts[i], ids, saved, destination_start=offsets[i])
        if tp > 1:
            # Every rank in the next chunk must see the leader's published prefix.
            torch.distributed.barrier(group=self.phase.tp_group)
        return logits

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False,
                multimodal_inputs=None, token_types=None):
        ps = AttnWrapperBase.current_phase_state()
        if self.phase.layout.phase != "decode":
            if attention_mask is None or attention_mask.shape != input_ids.shape:
                raise ValueError("Flash padded prefill requires a matching attention mask")
            mask = attention_mask.bool()
            lengths = mask.sum(1, dtype=torch.int32)
            counts = lengths.cpu().tolist()
            if any(n <= 0 for n in counts):
                raise ValueError("Flash padded prefill received an empty prompt")
            cu = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
            logits = self._prefill(input_ids[mask], cu[1:].long()-1, counts, cu, None, ps,
                                   multimodal_inputs=multimodal_inputs,
                                   token_types=None if token_types is None else token_types[mask])
            return SimpleNamespace(logits=logits.unsqueeze(1))
        logits = self._decode(input_ids.reshape(-1).long(), ps.position_ids, list(ps.cur_batch), ps.max_seqlen)
        return SimpleNamespace(logits=logits)

    @property
    def embed_tokens(self):
        return self.model.embed_tokens

    def lm_head(self, hidden):
        return project_lm_head(self.network.lm_head, hidden, enable_fp32=True)

    def greedy_lm_head(self, hidden):
        return self.lm_head(hidden).argmax(-1)

    has_linear_attention_state = False

    @property
    def dfly_config(self):
        return self.config.dfly_config

    @property
    def dfly_state_dict(self):
        return self.owner.config.parameter_server.dfly_state_dict

    def get_spec_target_interface(self):
        HyV4FlashDflySpec.validate_config(self.config)
        if self.kv_dtype not in (torch.bfloat16, torch.uint8):
            raise ValueError("Flash DFly requires BF16 or fp8_ds_mla primary KV")
        return self

    @property
    def has_captured_verify_graphs(self):
        return bool(self._verify_graphs)

    def release_verify_graphs(self):
        self._pending_verify = None
        self._verify_graphs.clear()

    @torch.inference_mode()
    def prewarm_verify_graphs(self, *, primary, auxiliary, max_seqlen, width, max_batch, capture_spec):
        if (not 1 <= width <= 6 or tuple(capture_spec.target_layer_ids) != (41,)
                or primary is not self.kv_manager or primary.config.page_size_tokens != 64
                or self.kv_dtype not in (torch.bfloat16, torch.uint8) or not self.widths):
            raise ValueError("Invalid Flash DFly verify geometry or unbound decode pool")
        if self.state.host_arena.page_tokens != 64:
            raise ValueError("Flash DFly requires 64-token host pages")
        if self.kv_dtype == torch.uint8 and self.device.type == "cuda":
            from batchgen_kernels.triton.sm120_sparse_mla import gather_unpack_fp8_ds_mla
            gather_unpack_fp8_ds_mla(
                self.state.kv_stores[0],
                torch.full((1, 1), -1, dtype=torch.int64, device=self.device),
            )
        self._verify_regime = "sparse" if max_seqlen > self.config.index_topk else "dense"
        cols = primary.get_cuda_graph_page_table_storage().size(1)

        def examples(batch):
            row = torch.zeros(batch, device=self.device, dtype=torch.int32)
            ids = row.new_zeros((batch, 6), dtype=torch.long)
            return dict(input_ids=ids, prev_lens=row, slots=row - 1, state_slots=row - 1,
                        block_table=row.new_zeros((batch, cols)),
                        group_table=row.new_zeros((batch, self.group_table.size(1))),
                        kv_slots=torch.full_like(ids, -1, dtype=torch.int32))

        def warm_commit(inputs, view):
            # No live slots. Compile the masked writes before readiness, outside capture.
            leader = self.owner.rank % self.phase.layout.attention.group_size == 0
            self.state.commit_speculative_verify(
                inputs["prev_lens"], input_ids=inputs["input_ids"], view=view, slots=inputs["slots"],
                group_table=inputs["group_table"], host_arena=self.state.host_arena if leader else None,
                host_page_table=inputs["block_table"])

        self._verify_graphs = HyV4FlashCudaGraphAdapter.capture_verify_ladder(
            self, self.widths, examples, partial(self.state.verify, self.phase, regime=self._verify_regime),
            capture=self.owner.engine_config.Basic_Config.enable_cuda_graphs, warm_commit=warm_commit)
        return self.has_captured_verify_graphs

    def bind_speculative_rows(self, sids, lengths):
        # Slot reuse and restore are ordered after the previous commit on the same stream.
        active = set(sids)
        self._drop_rows([sid for sid in self.bound if sid not in active])
        self.restore_decode_rows(sids, lengths)
        for sid, length in zip(sids, lengths, strict=True):
            self.bound[sid].reservation = length

    def _verify_inputs(self, ids, sids, lengths, valid, primary, bucket):
        n, width = ids.shape
        pad = bucket - n
        rows = [self.bound[sid] for sid in sids]
        view, host = self._host()
        tables = view.build_page_table(sids) if n else []
        cols = primary.get_cuda_graph_page_table_storage().size(1)
        # The host table is slot-indexed and may extend independently of
        # GPU pages. Reuse it while the batch and its page leases are stable.
        key = tuple((seq.slot, tuple(pages)) for seq, pages in zip(rows, tables, strict=True))
        if getattr(self, "_verify_host_key", None) != key:
            max_rows = self.widths[-1]
            host_cpu = getattr(self, "_verify_host_table_cpu", None)
            if host_cpu is None or host_cpu.shape != (max_rows, cols):
                pin = self.device.type == "cuda"
                host_cpu = torch.empty((max_rows, cols), dtype=torch.int32, pin_memory=pin)
                self._verify_host_table_cpu = host_cpu
                self._verify_host_table = torch.empty((max_rows, cols), dtype=torch.int32, device=self.device)
            host_cpu.fill_(-1)
            for slot, pages in key:
                m = min(cols, len(pages))
                if m:
                    host_cpu[slot, :m] = torch.as_tensor(pages[:m], dtype=torch.int32)
            self._verify_host_table.copy_(host_cpu, non_blocking=True)
            self._verify_state_slots = _device_rows([seq.slot for seq in rows], self.device)
            self._verify_host_key = key
        for seq, pages in zip(rows, tables, strict=True):
            capacity = min(cols, len(pages)) * 64
            end = min(seq.reservation + 6, capacity)
            need = required_group_pages(seq.reservation, verify_width=6)
            if need > len(seq.pages):
                self._allocate_groups(seq, end)
            seq.reservation = end
        state_slots = self._verify_state_slots
        if n:
            block = primary.get_cuda_graph_page_table().index_select(
                0, primary.page_table_slot_index_tensor.long()).int()
        else:
            block = state_slots.new_empty((0, cols))
        torch._assert_async(((valid == 0) | (self.seq_lengths[state_slots.long()] == lengths)).all(),
                            "Flash DFly prefix differs from committed state")
        steps = torch.arange(6, device=self.device)
        pos = lengths[:, None] + steps
        live = steps < valid[:, None]
        torch._assert_async(((valid >= 0) & (valid <= width)).all(), "Invalid Flash write widths")
        pages = block.gather(1, torch.where(live, pos // 64, 0).long())
        torch._assert_async(((pages >= 0) | ~live).all(), "Missing Flash verify KV page")
        physical = torch.where(live, pages * 64 + pos % 64, -1).int()
        slots = torch.arange(n, dtype=torch.int32, device=self.device)
        inputs = dict(input_ids=F.pad(ids.long(), (0, 6-width, 0, pad)),
                      prev_lens=F.pad(lengths.int(), (0, pad)),
                      slots=F.pad(slots, (0, pad), value=-1),
                      state_slots=F.pad(state_slots, (0, pad), value=-1),
                      block_table=F.pad(block, (0, 0, 0, pad)),
                      group_table=F.pad(self.group_table[state_slots.long()], (0, 0, 0, pad)),
                      kv_slots=F.pad(physical, (0, 0, 0, pad), value=-1))
        return inputs, host, self._verify_host_table

    @torch.inference_mode()
    def verify_forward(self, *, input_ids, capture_layer_indices, prefix_lengths, valid_token_widths,
                       sequence_ids, verify_context, kv_capture, capture_collapse_ihc):
        if self._pending_verify is not None:
            raise RuntimeError("Previous Flash verify transaction is still pending")
        n, width = input_ids.shape
        if (tuple(capture_layer_indices) != (41,) or not 1 <= width <= 6
                or verify_context.primary is not self.kv_manager):
            raise ValueError("Invalid Flash DFly verify request")
        # Spec control supplies the global row maximum before EP collectives.
        _, maximum = getattr(self, "_spec_verify_counts", ((), None))
        bucket = next((b for b in self.widths if b >= max(n, maximum or 0)), None)
        if bucket is None:
            raise ValueError("Flash verify exceeds decode capacity")
        inputs, host, host_table = self._verify_inputs(
            input_ids, sequence_ids, prefix_lengths, valid_token_widths, verify_context.primary, bucket)
        if self.owner.engine_config.Basic_Config.enable_cuda_graphs:
            result = FlashVerifySegment.replay(self._verify_graphs[bucket], bucket, inputs)
        else:
            result = self.state.verify(self.phase, regime=self._verify_regime, **inputs)
        logits, taps, selections, view = result

        def active(tensor):
            return tensor.unflatten(0, (bucket, 6))[:n, :width]

        hidden = taps[41]
        if capture_collapse_ihc:
            hidden = self.model.hc_head(hidden)
        verify_context.last_topk.update({i: active(x) for i, x in selections.items()})
        # Retirement can lag the next replay. Preserve each layer's MLA payload.
        physical = inputs["kv_slots"][:n, :width].clamp_min(0).long()
        for i, cache in enumerate(self.state.kv_stores):
            kv_capture(i, cache.view(-1, 1, self.kv_width)[physical])
        token = object()
        self._pending_verify = (token, inputs, view, host, host_table, valid_token_widths)
        return SimpleNamespace(logits=active(logits), captured_hidden_states={41: active(hidden)},
                               commit=partial(self.commit_speculative_verify, token=token),
                               abort=partial(self._abort_verify, token))

    def _abort_verify(self, token):
        if self._pending_verify is not None and self._pending_verify[0] is token:
            self._pending_verify = None

    @torch.inference_mode()
    def commit_speculative_verify(self, accepted_counts, *, token=None):
        if self._pending_verify is None or (token is not None and token is not self._pending_verify[0]):
            raise RuntimeError("No matching Flash verify transaction")
        _, inputs, view, host, table, valid = self._pending_verify
        if accepted_counts.shape != valid.shape:
            raise ValueError("Flash acceptance must contain one count per row")
        torch._assert_async((accepted_counts <= valid).all(), "Acceptance exceeds Flash verify writes")
        n = len(valid)
        counts = F.pad(accepted_counts, (0, len(view.slots) - n))
        leader = self.owner.rank % self.phase.layout.attention.group_size == 0
        self.state.commit_speculative_verify(
            counts, input_ids=inputs["input_ids"], view=view, slots=inputs["slots"],
            group_table=inputs["group_table"], host_arena=host if leader else None, host_page_table=table)
        slots = view.slots[:n]
        self.seq_lengths[slots] = (view.prev_lens[:n] + accepted_counts).int()
        self._pending_verify = None
