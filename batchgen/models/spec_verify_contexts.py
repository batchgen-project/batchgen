"""Model-owned serving verification metadata and bounded provisional KV writes."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from batchgen.contracts.kv_profile import FP8_DS_MLA_BYTES_PER_TOKEN
from batchgen.contracts.spec_algorithm import CapturedHiddenStates, CaptureSpec
from batchgen.models.glm.glm5.releases import speculative_model_algorithms
from batchgen.models.model_identifiers import is_deepseek_v41_flash


def bind_gpt_verify_context(*args, **kwargs):
    from batchgen.models.openai.gpt_oss_120b.verify_context import (
        bind_gpt_verify_context as _bind_gpt_verify_context,
    )
    return _bind_gpt_verify_context(*args, **kwargs)


def current_gpt_verify_context():
    from batchgen.models.openai.gpt_oss_120b.verify_context import (
        current_gpt_verify_context as _current_gpt_verify_context,
    )
    return _current_gpt_verify_context()

MODULE_CONTRACT = {
    "purpose": "Bind synchronized verify counts and bounded primary and auxiliary paged KV writes.",
    "state_lifetime": "phase",
    "owned_mutable_state": (
        "ServingVerifyContexts.last_topk",
        "ServingVerifyContexts.selection_history",
        "ServingVerifyContexts.committed_topk",
    ),
    "allowed_collaborators": (
        "batchgen.models.glm.glm5.releases",
        "batchgen.models.model_identifiers",
        "batchgen.models.openai.gpt_oss_120b.verify_context",
        "batchgen.contracts.kv_profile",
        "batchgen.contracts.spec_algorithm",
        "batchgen.models.moonshotai.kimi_linear.layer_body",
        "batchgen.models.glm.glm5.spec_seam",
        "batchgen.models.hy.hy_v4_flash.serving_dfly",
        "batchgen.models.hy.hy_v4.serving_attn",
        "batchgen.models.hy.hy_v4.serving_indexer",
        "batchgen.speculative.algorithms.mtp",
        "batchgen.kv_cache.gpu_paged_kv_manager",
        "batchgen_kernels.triton.sm120_sparse_mla",
    ),
}


def bind_serving_spec_counts(*, manager, counts, device, host_counts=None,
                             width=None, max_group_rows=None):
    """Bind a host-known token layout without a device scalar readback."""
    if width is not None:
        if type(width) is not int or width <= 0:
            raise ValueError("verify width must be a positive int")
        if any(c % width != 0 for c in counts):
            raise ValueError("rank token counts must be exact multiples of verify width")
    rows = max_group_rows if max_group_rows is not None else (
        max(counts, default=0) // width if width is not None else None)
    if rows is not None and hasattr(manager, "set_spec_verify_group_rows"):
        manager.set_spec_verify_group_rows(rows)
    model = getattr(manager, "model", None)
    if model is not None:
        # The model seam and parallel manager share this model, not their KDA
        # storage manager. Preserve unrounded host counts for legacy callers
        # that do not pass width; replay supplies the active transaction width.
        # Replace both fields on every binding so an earlier width cannot leak.
        model._spec_verify_counts = (tuple(counts), rows)
    group_size = getattr(manager, "attn_tp_size", 1)
    if hasattr(manager, "set_num_tokens_per_rank"):
        manager.set_num_tokens_per_rank((max(counts, default=0) + group_size - 1) // group_size)
    if hasattr(manager, "set_rank_token_counts"):
        # Managers consuming host verdicts retain their CPU source; device
        # padding masks receive counts on the execution device.
        target = "cpu" if getattr(manager, "rank_token_counts_on_cpu", False) else device
        host = torch.tensor(counts, dtype=torch.int64) if host_counts is None else host_counts
        manager.set_rank_token_counts(host.to(target, non_blocking=True))


class BoundedVerifyWriter:
    """One row identity, prefix and device width shared by every target layer."""
    def __init__(self, view, primary, auxiliary, capture):
        self.view, self.primary, self.auxiliary = view, primary, auxiliary
        self.capture = capture

    def capture_only(self, layer, k, v=None, scales=None, *, auxiliary=False):
        """Offload graph-written KV without writing the paged pools again."""
        self.capture(self.view, layer=layer, k=k, v=v, scales=scales, auxiliary=auxiliary)

    def write(self, layer, k, v=None, scales=None, *, auxiliary=False):
        manager = self.auxiliary if auxiliary else self.primary
        if manager is None:
            raise ValueError("auxiliary verify write requires an auxiliary pool")
        b, width = len(self.view.plan.batch_key), self.view.draft_k + 1
        k = k.reshape(b, width, *k.shape[-2:]).contiguous()
        v = None if v is None else v.reshape(b, width, *v.shape[-2:]).contiguous()
        scales = None if scales is None else scales.reshape(b, width).contiguous()
        slots = manager.page_table_slot_index_tensor
        manager.update_layer_decode_tokens(
            k, v, layer, slots, self.view.state.cache_seqlens,
            valid_token_widths=self.view.write_widths, scale_tensor=scales,
        )
        self.capture(self.view, layer=layer, k=k, v=v, scales=scales, auxiliary=auxiliary)

    def capture_graph(self, layer, k, v=None, scales=None, *, auxiliary=False):
        """Retain replay snapshots already written with the same per-row mask."""
        b, width = len(self.view.plan.batch_key), self.view.draft_k + 1
        if k.shape[:2] != (b, width) or (scales is not None and scales.shape != (b, width)):
            raise ValueError("HY4 graph KV capture must preserve [B, W] row order")
        self.capture(self.view, layer=layer, k=k, v=v, scales=scales, auxiliary=auxiliary)


@dataclass(frozen=True)
class _CausalSelectionHistory:
    length: int
    topk_width: int

    def slice(self, first: int, width: int) -> torch.Tensor:
        valid_rows = max(0, min(width, self.length - first))
        row_pos = torch.arange(first, first + valid_rows, dtype=torch.int32)[:, None]
        keys = torch.arange(self.topk_width, dtype=torch.int32)[None, :]
        return torch.where(keys <= row_pos, keys, -1)


class ServingVerifyContexts:
    def __init__(self, *, model, model_name, primary, auxiliary, capture, max_seqlen,
                 native_resources=None, interface=None, collapse_ihc=True):
        self.model, self.model_name = model, model_name
        self._dspark = is_deepseek_v41_flash(model_name)
        self.primary, self.auxiliary = primary, auxiliary
        self.capture, self.max_seqlen = capture, max_seqlen
        self.last_topk = {}
        self.native_resources = native_resources
        self.collapse_ihc = collapse_ihc
        self.interface = interface
        self.flash_spec = None
        self._flash_lengths = None
        if model_name.lower().rsplit("/", 1)[-1] in ("hy_v4_flash", "hy4-flash", "hy4-flash-fp8"):
            from batchgen.models.hy.hy_v4_flash.serving_dfly import HyV4FlashDflySpec

            dtype = primary.config.kv_dtype
            if dtype not in ("bf16", "bfloat16", torch.bfloat16, "fp8_ds_mla", "uint8", torch.uint8):
                raise ValueError(f"DFly requires BF16 or fp8_ds_mla target KV, got kv_dtype={dtype!r}")
            if dtype in ("fp8_ds_mla", "uint8", torch.uint8):
                k_head_dim = getattr(primary.config, "k_head_dim", None)
                if k_head_dim is not None and k_head_dim != FP8_DS_MLA_BYTES_PER_TOKEN:
                    raise ValueError(
                        f"DFly fp8_ds_mla target KV requires k_head_dim={FP8_DS_MLA_BYTES_PER_TOKEN}, "
                        f"got {k_head_dim!r}"
                    )
            self.flash_spec = HyV4FlashDflySpec.from_config(model.config)
        self.kda_state_manager = None
        if model_name.lower().rsplit("/", 1)[-1] in ("kimi-k3.1", "kimi-k3.1-pro"):
            if interface is None:
                raise ValueError("Kimi serving verification requires the runtime-reserved target interface")
            self.interface = interface
            self.kda_state_manager = self.interface.kda_state_manager
        self.selection_history = {}
        self.committed_topk = {}
        self._target_kv_query = None
        self._target_kv_tables = {}
        self._target_kv_buffers = {}
        self._target_kv_shared_buf = None

    def bind_rows(self, entries, lengths, device, *, retain_selection_history=True):
        self.last_topk.clear()
        self.selection_history.clear()
        self.committed_topk.clear()
        self._target_kv_query = None
        self._target_kv_tables.clear()
        self._target_kv_buffers.clear()
        if self._dspark:
            # DSpark consumes hidden history only. CSA2 owns its own index.
            return
        config = self.model.config
        dfly = getattr(config, "dfly_config", {})
        layers = tuple(dfly.get("dfly_target_index_layer", ()))
        if self.flash_spec is not None:
            self._flash_lengths = tuple(lengths)
        elif (self.model_name.lower().rsplit("/", 1)[-1] in speculative_model_algorithms()
                  and getattr(self.model, "mtp_head", None) is not None):
            layers = (77,)
        topk_width = getattr(config, "index_topk", 2048)
        for layer in layers:
            histories, last = [], []
            for entry, length in zip(entries, lengths):
                selection = entry.selections.get(layer)
                if selection is None:
                    if self.flash_spec is not None or length > topk_width:
                        raise ValueError("sparse target prefill omitted native draft index selection")
                    keys = torch.arange(topk_width, dtype=torch.int32)
                    last.append(torch.where(keys < length, keys, -1))
                    if retain_selection_history:
                        histories.append(_CausalSelectionHistory(length, topk_width))
                else:
                    if selection.ndim != 2 or not selection.shape[0] or not selection.shape[1]:
                        raise ValueError("sparse target selection must be a nonempty 2D tensor")
                    if retain_selection_history:
                        if selection.shape[0] < length:
                            raise ValueError("sparse target selection history is shorter than sequence length")
                        last.append(selection[length - 1])
                        histories.append(selection if selection.shape[0] == length else selection[:length])
                    else:
                        if selection.shape[0] != 1 and selection.shape[0] < length:
                            raise ValueError("sparse target selection is shorter than sequence length")
                        last.append(selection[-1] if selection.shape[0] == 1 else selection[length - 1])
            if retain_selection_history:
                self.selection_history[layer] = tuple(histories)
            self.committed_topk[layer] = (torch.stack(last).to(device) if last else
                torch.empty((0, topk_width), dtype=torch.int32, device=device))

    def selected(self, view, positions, layer):
        batch, width = positions.shape
        if hasattr(view, "prefill_start"):
            if layer not in self.selection_history:
                raise RuntimeError("prefill selection replay requires retain_selection_history")
            first = max(0, view.prefill_start - 1)
            rows = []
            for history in self.selection_history[layer]:
                tile = (history.slice(first, width) if isinstance(history, _CausalSelectionHistory)
                        else history[first:first + width])
                if tile.shape[0] < width:
                    tile = torch.nn.functional.pad(tile, (0, 0, 0, width - tile.shape[0]), value=-1)
                rows.append(tile)
            if rows:
                return torch.stack(rows).to(positions.device)
            return self.committed_topk[layer][:, None].expand(0, width, -1)
        recent = self.committed_topk[layer]
        result = recent[:, None].expand(batch, width, recent.shape[-1])
        key = "target" if layer == 77 and "target" in self.last_topk else layer
        if key in self.last_topk:
            verified = self.last_topk[key].reshape(batch, view.draft_k + 1, recent.shape[-1])
            offset = positions - view.state.cache_seqlens[:, None] - 1
            rows = torch.arange(batch, device=positions.device)[:, None]
            replay = verified[rows, offset.clamp(min=0, max=verified.shape[1] - 1).long()]
            result = torch.where((offset >= 0)[..., None], replay, result)
        return result

    def accepted_selections(self, view, counts, *, latest_only=False):
        batch, width = len(view.plan.batch_key), view.draft_k + 1
        selections = {}
        for layer in self.committed_topk:
            if batch == 0:
                out_width = 1 if latest_only else width
                selections[layer] = self.committed_topk[layer].new_empty((0, out_width, self.committed_topk[layer].shape[-1]))
                continue
            key = "target" if layer == 77 and "target" in self.last_topk else layer
            values = self.last_topk[key].reshape(batch, width, self.last_topk[key].shape[-1])
            rows = torch.arange(batch, device=counts.device)
            selected = values[rows, (counts - 1).clamp_min(0).long()]
            self.committed_topk[layer] = torch.where(counts[:, None] > 0, selected, self.committed_topk[layer])
            selections[layer] = self.committed_topk[layer][:, None, :] if latest_only else values
        return selections

    def mtp_context(self, *, positions, context, metadata):
        from batchgen.models.glm.glm5.spec_seam import Glm5VerifyContext
        if metadata["mtp_layer_idx"] != 78 or metadata["index_share_for_mtp_iteration"] is not True:
            raise ValueError("native GLM MTP must use layer 78 and target index sharing")
        manager = self.native_resources.manager
        batch, width = positions.shape
        view = metadata["view"]
        slots = self.native_resources.slot_indices(view.state.batch_key)
        widths = (view.state.cache_seqlens - positions[:, 0]).clamp(min=0, max=width)
        if hasattr(view, "write_widths"):
            widths = torch.minimum(torch.full_like(widths, width),
                                   (view.state.remaining_budget + view.state.cache_seqlens - positions[:, 0]).clamp_min(0))
            widths = torch.where(view.state.row_finished_mask, 0, widths)
        self.native_resources.validate_append(view.state.batch_key, width, widths)
        captured = {}
        def write(layer, k, v=None, scales=None, auxiliary=False):
            if layer != 78 or auxiliary:
                raise ValueError("native MTP may write only primary layer 78")
            k = k.reshape(batch, width, *k.shape[-2:]).contiguous()
            manager.update_layer_decode_tokens(k, None, 78, slots,
                                              context.lengths.to(torch.int32), valid_token_widths=widths)
            captured["k"] = k
        result = Glm5VerifyContext.build(
            cache_seqlens=context.lengths.to(torch.int32) + width,
            tokens_per_sequence=width, primary_slot_indices=slots, aux_slot_indices=slots,
            primary_manager=manager, aux_manager=None, max_seqlen=manager.config.max_model_len,
            valid_token_widths=widths, kv_writer=write,
        )
        result.position_ids = positions.reshape(-1, 1).clamp(max=self.max_seqlen - 1).to(torch.int64)
        result.topk_indices = self.selected(view, positions, 77).flatten(0, 1)
        def read():
            if batch == 0:
                dim = self.model.config.kv_lora_rank + self.model.config.qk_rope_head_dim
                return torch.empty((0, width, 1, dim), dtype=torch.bfloat16,
                                   device=positions.device), None
            return captured["k"], None
        return result, read

    def target_kv(self, view, *, kv_layer, index_layer, query_positions):
        from batchgen.speculative.algorithms.mtp import DflyPagedTargetKV, DflyTargetKV
        config = self.model.config
        if self.flash_spec is not None and (kv_layer, index_layer) not in zip(
            self.flash_spec.target_kv_layers, self.flash_spec.target_index_layers
        ):
            raise ValueError("DFly requested an undeclared Flash target layer pair")
        # The five drafter layers share one query block and page-table row
        # binding. Retain sources with the cache so tensor identities cannot
        # be recycled, and rebuild on the very next proposal.
        if self._target_kv_query is not query_positions:
            self._target_kv_query = query_positions
            self._target_kv_tables = {}
            self._target_kv_slots = self._slots(
                self.primary, query_positions.shape[0], query_positions.device,
            ).long()
        selected = self.selected(view, query_positions, index_layer)
        # DFly shares the committed target selection across its query block.
        # Keep exactly that sparse context, never expand the model context length.
        torch._assert_async((selected == selected[:, :1]).all(),
                            "DFly query block must share its target index selection")
        blocked, _, table = self.primary.get_layer_kv_with_page_table(kv_layer)
        table_key = id(table)
        if table_key not in self._target_kv_tables:
            self._target_kv_tables[table_key] = (table, table.index_select(0, self._target_kv_slots))
        table = self._target_kv_tables[table_key][1]
        page_size = self.primary.config.page_size_tokens
        packed_fp8 = blocked.dtype == torch.uint8
        if packed_fp8:
            if self.flash_spec is None:
                raise ValueError("DFly packed fp8_ds_mla target KV requires HY4-Flash")
            if (blocked.shape[-1] != FP8_DS_MLA_BYTES_PER_TOKEN
                    or (config.kv_lora_rank, config.qk_rope_head_dim) != (512, 64)):
                raise ValueError(
                    f"Expected packed fp8_ds_mla KV [..., {FP8_DS_MLA_BYTES_PER_TOKEN}] for 512+64 MLA, "
                    f"got {tuple(blocked.shape)}"
                )
            out_width = config.kv_lora_rank + config.qk_rope_head_dim
            out_dtype = torch.bfloat16
        else:
            out_width = blocked.shape[-1]
            out_dtype = blocked.dtype
        if (
            blocked.is_cuda
            and out_dtype == torch.bfloat16
            and (config.kv_lora_rank, config.qk_rope_head_dim) == (512, 64)
            and out_width == 576
        ):
            keys_sorted = selected[:, 0].to(torch.int32).sort(dim=-1, descending=True).values
            valid = (keys_sorted >= 0) & (keys_sorted < view.state.cache_seqlens[:, None])
            unique = valid.clone()
            unique[:, 1:] &= keys_sorted[:, 1:] != keys_sorted[:, :-1]
            compact_keys = torch.where(unique, keys_sorted, -1).sort(dim=-1, descending=True).values
            torch._assert_async(
                ((compact_keys < 0) | (compact_keys <= query_positions[:, :1])).all(),
                "DFly target keys must precede query positions",
            )
            valid_lengths = (compact_keys >= 0).sum(dim=-1, dtype=torch.int32)
            safe = compact_keys.clamp_min(0).long()
            pages = table.gather(1, safe // page_size).long()
            torch._assert_async(
                (((pages >= 0) & (pages < blocked.shape[0])) | (compact_keys < 0)).all(),
                "selected target KV page is not resident",
            )
            slots = torch.where(compact_keys >= 0, pages * page_size + safe % page_size, -1).to(torch.int32)
            b, topk = slots.shape
            buf = self._target_kv_shared_buf
            if (
                buf is None
                or buf.device != blocked.device
                or buf.dtype != out_dtype
                or buf.shape[0] < b
                or buf.shape[1] < topk
                or buf.shape[2] != out_width
            ):
                new_b = max(b, buf.shape[0] if buf is not None else 0)
                new_k = max(topk, buf.shape[1] if buf is not None else 0)
                with torch.inference_mode(False):
                    buf = torch.empty((new_b, new_k, out_width), dtype=out_dtype, device=blocked.device)
                self._target_kv_shared_buf = buf
            return DflyPagedTargetKV(
                kv_cache=blocked,
                slots=slots,
                valid_lengths=valid_lengths,
                packed_fp8=packed_fp8,
                workspace=buf[:b, :topk],
            )
        keys = selected[:, 0].long().sort(dim=-1).values
        unique = torch.ones_like(keys, dtype=torch.bool)
        unique[:, 1:] = keys[:, 1:] != keys[:, :-1]
        valid = unique & (keys >= 0) & (keys < view.state.cache_seqlens[:, None])
        safe = torch.where(valid, keys, 0)
        pages = table.gather(1, safe // page_size).long()
        torch._assert_async((((pages >= 0) & (pages < blocked.shape[0])) | ~valid).all(),
                            "selected target KV page is not resident")
        shape = (*keys.shape, out_width)
        buffer_key = (kv_layer, index_layer)
        values = self._target_kv_buffers.get(buffer_key)
        if values is None or values.shape != shape or values.dtype != out_dtype:
            # One workspace per draft layer/cohort; the next proposal reuses
            # it only after every draft layer has consumed the current block.
            with torch.inference_mode(False):
                values = torch.empty(shape, dtype=out_dtype, device=blocked.device)
            self._target_kv_buffers[buffer_key] = values
        if packed_fp8:
            slots = torch.where(valid, pages * page_size + safe % page_size, -1)
            if blocked.is_cuda:
                from batchgen_kernels.triton.sm120_sparse_mla import gather_unpack_fp8_ds_mla

                gather_unpack_fp8_ds_mla(blocked, slots, out=values)
            else:
                flat = blocked.reshape(-1, FP8_DS_MLA_BYTES_PER_TOKEN)
                safe_slots = torch.where(valid, slots, 0).reshape(-1)
                gathered = flat.index_select(0, safe_slots)
                codes = gathered[:, :512].contiguous().view(torch.float8_e4m3fn).float().reshape(-1, 4, 128)
                scales = gathered[:, 512:528].contiguous().view(torch.float32)
                out_flat = values.view(-1, out_width)
                out_flat[:, :512].copy_((codes * scales.unsqueeze(-1)).to(torch.bfloat16).reshape(-1, 512))
                out_flat[:, 512:].copy_(gathered[:, 528:].contiguous().view(torch.bfloat16))
                values.masked_fill_(~valid[..., None], 0)
        else:
            indices = torch.where(valid, pages * page_size + safe % page_size, 0)
            torch.index_select(blocked.view(-1, blocked.shape[-1]), 0, indices.reshape(-1),
                               out=values.view(-1, blocked.shape[-1]))
            values.masked_fill_(~valid[..., None], 0)
        latent, rope = values.split((config.kv_lora_rank, config.qk_rope_head_dim), -1)
        mask = valid[:, None] & (keys[:, None] <= query_positions[..., None])
        return DflyTargetKV(latent, rope, mask)


    def _slots(self, manager, batch, device):
        if batch == 0:
            return torch.empty((0,), dtype=torch.int32, device=device)
        slots = manager.page_table_slot_index_tensor
        if slots is None or slots.shape != (batch,):
            raise ValueError("verify requires one prepared page-table slot per sequence")
        return slots

    def metadata(self, view, ids):
        b = len(view.plan.batch_key)
        writer = BoundedVerifyWriter(view, self.primary, self.auxiliary, self.capture)
        name = self.model_name.lower().rsplit("/", 1)[-1]
        if self._dspark:
            return dict(sequence_ids=view.plan.batch_key,
                        prefix_lengths=view.state.cache_seqlens,
                        valid_token_widths=view.write_widths,
                        kv_capture=writer.capture_only)
        if self.flash_spec is not None:
            if ids.shape != (b, view.draft_k + 1) or not 1 <= ids.shape[1] <= self.flash_spec.verify_width:
                raise ValueError("invalid Flash DFly verify shape")
            sids = view.plan.batch_key
            # bind_rows supplies CPU lengths. The first launch plan after
            # admission supplies the matching sequence IDs for host restore.
            if self._flash_lengths is not None:
                if len(self._flash_lengths) != b:
                    raise ValueError("Flash admission and verify batch sizes differ")
                self.model.bind_speculative_rows(sids, self._flash_lengths)
                self._flash_lengths = None
            return dict(prefix_lengths=view.state.cache_seqlens,
                        valid_token_widths=view.write_widths, sequence_ids=sids,
                        verify_context=self, kv_capture=writer.capture_graph,
                        capture_collapse_ihc=self.collapse_ihc)
        if name == "gpt-oss-120b":
            return {"verify_context": writer}
        if name in speculative_model_algorithms():
            return dict(
                cache_seqlens=view.state.cache_seqlens + ids.shape[1],
                primary_slot_indices=self._slots(self.primary, b, ids.device),
                aux_slot_indices=self._slots(self.auxiliary, b, ids.device),
                primary_manager=self.primary, aux_manager=self.auxiliary,
                max_seqlen=self.max_seqlen, valid_token_widths=view.write_widths,
                kv_writer=writer.write, topk_callback=self._save_topk,
            )
        if name in ("hy4-a49b", "hy4", "hy4-fp8"):
            if ids.is_cuda:
                from batchgen.models.hy.hy_v4.serving_attn import (
                    HyV4VerifyGraphContext,
                )

                return dict(prefix_lengths=view.state.cache_seqlens,
                            valid_token_widths=view.write_widths,
                            verify_context=HyV4VerifyGraphContext(
                                self.primary, self.auxiliary, self._hy_max_active_seqlen(view),
                                writer.capture_graph, self.last_topk,
                            ), capture_collapse_ihc=self.collapse_ihc)
            return dict(prefix_lengths=view.state.cache_seqlens,
                        valid_token_widths=view.write_widths,
                        attention_contexts=self._hy_contexts(view, writer),
                        capture_collapse_ihc=self.collapse_ihc)
        if name in ("kimi-k3.1", "kimi-k3.1-pro"):
            manager = self.kda_state_manager
            slots = manager.prepare_decode_step(view.plan.batch_key)
            mla = {}
            primary_slots_long = self._slots(self.primary, b, ids.device).long()
            aux_slots_long = self._slots(self.auxiliary, b, ids.device).long()
            num_valid_sequences = torch.full((1,), ids.shape[0], dtype=torch.int32, device=ids.device)
            primary_tables, aux_tables = {}, {}
            for layer in self.model.model.layers:
                if layer.is_linear_attn:
                    continue
                idx = layer.layer_idx
                k, _, table = self.primary.get_layer_kv_with_page_table(idx)
                aux, _, atable = self.auxiliary.get_layer_kv_with_scoring_page_table(idx)
                # Retain the source tensors as well as the gathered rows so
                # identities cannot be recycled within this metadata call.
                if id(table) not in primary_tables:
                    primary_tables[id(table)] = (table, table.index_select(0, primary_slots_long))
                if id(atable) not in aux_tables:
                    aux_tables[id(atable)] = (atable, atable.index_select(0, aux_slots_long))
                mla[idx] = dict(
                    start_positions=view.state.cache_seqlens,
                    page_table=primary_tables[id(table)][1],
                    aux_page_table=aux_tables[id(atable)][1],
                    num_valid_sequences=num_valid_sequences,
                    page_size_tokens=self.primary.config.page_size_tokens,
                    blocked_k=k, aux_blocked_k=aux,
                    aux_page_size=self.auxiliary.config.page_size_tokens,
                    max_seqlen=self.max_seqlen, valid_token_widths=view.write_widths,
                    kv_writer=writer.write, writer_capture=writer.capture_only,
                )
            return dict(slot_indices=slots,
                        checkpoint_budget_bytes=self.interface.checkpoint_budget_bytes,
                        mla_verify_inputs=mla,
                        valid_token_widths=view.write_widths)
        raise ValueError(f"no serving speculative target: {self.model_name}")

    def _save_topk(self, indices):
        self.last_topk["target"] = None if indices is None else indices.to(torch.int32)

    def _hy_contexts(self, view, writer):
        from batchgen.models.hy.hy_v4.serving_attn import (
            HyV4VerifyAttentionContext,
            verify_causal_lengths,
        )

        width = view.draft_k + 1
        positions = verify_causal_lengths(view.state.cache_seqlens, width) - 1
        result = []
        slots = self._slots(self.primary, len(view.plan.batch_key), view.state.cache_seqlens.device).long()
        cached_tables = {}
        for idx, layer in enumerate(self.model.model.layers):
            k, _, table = self.primary.get_layer_kv_with_page_table(idx)
            key = (id(table), width)
            if key not in cached_tables:
                cached_tables[key] = (table, table.index_select(0, slots).repeat_interleave(width, 0))
            attn = getattr(layer.self_attn, "module", layer.self_attn)
            def write(k, positions, layer_idx=idx):
                # HY MLA exposes compressed KV as [B * W, latent + rope].
                # The paged writer requires an explicit singleton KV head.
                writer.write(layer_idx, k.reshape(len(view.plan.batch_key), width, 1, k.shape[-1]))
            select = None
            if self.model.config.indexer_types[idx] == "full":
                def select(q, hidden, cos, sin, lengths, layer_idx=idx, module=attn):
                    return self._hy_select(view, writer, layer_idx, module, q, hidden, cos, sin, lengths,
                                           positions=positions)
            result.append(HyV4VerifyAttentionContext(
                k, cached_tables[key][1],
                write, select, getattr(layer.self_attn, "tp_comm", None),
            ))
        return result

    def _hy_max_active_seqlen(self, view):
        """Bound every unretired verify span using only host-owned metadata."""
        offload = getattr(self.capture, "__self__", None)
        positions = getattr(offload, "positions", None)
        pending = getattr(offload, "pending", None)
        batch = view.plan.batch_key
        if (positions is None or pending is None
                or any(sid not in positions for sid in batch)):
            return self.max_seqlen
        # begin() precedes target metadata, so pending normally includes this
        # step already. Sum actual widths: pipelined steps may use different K.
        advance = sum(plan.draft_k + 1 for plan, _, _ in pending.values())
        if view.plan.step_id not in pending:
            advance += view.draft_k + 1
        bound = max((positions[sid] for sid in batch), default=0) + advance
        page = self.auxiliary.config.page_size_tokens
        return min(self.max_seqlen, ((bound + page - 1) // page) * page)

    def _hy_select(self, view, writer, idx, module, q, hidden, cos, sin, lengths, *, positions=None):
        from batchgen.models.hy.hy_v4.serving_indexer import (
            dense_causal_topk,
            ensure_rotary_tables,
            score_decode_long_rows,
            write_decode_index_keys_fp8,
        )

        aux, _, table = self.auxiliary.get_layer_kv_with_scoring_page_table(idx)
        slots = self._slots(self.auxiliary, len(view.plan.batch_key), hidden.device).repeat_interleave(view.draft_k + 1)
        host_max_seqlen = self._hy_max_active_seqlen(view)
        # Finished queries still have distinct rotary positions beyond their
        # committed prefix, even though both paged writes are suppressed.
        cos_table, sin_table = ensure_rotary_tables(
            module.rotary_emb, self.max_seqlen + view.draft_k + 1, hidden.device,
        )
        # Quantize through the released fused operator; -1 slots suppress its
        # store. The sole actual store below uses the per-sequence width mask.
        fp8, scales = write_decode_index_keys_fp8(
            module.indexer, hidden, cos_cache=cos_table, sin_cache=sin_table,
            positions=(lengths - 1).clamp_min(0) if positions is None else positions, aux_blocked_k=aux,
            aux_page_table=table, slot_indices=torch.full_like(slots, -1),
            page_size=self.auxiliary.config.page_size_tokens,
        )
        writer.write(idx, fp8.reshape(hidden.shape[0], 1, 1, fp8.shape[-1]), scales=scales, auxiliary=True)
        index_topk = self.model.config.index_topk
        if host_max_seqlen <= index_topk:
            # The physical transform already selects this dense causal prefix
            # for short rows. Keep keys/scales above for later long-context steps.
            topk = dense_causal_topk(lengths, index_topk)
        else:
            # Preserve HY's per-head dynamic Q quantization and gate scale fold.
            topk = score_decode_long_rows(
                module.indexer, hidden, q, cos, sin,
                aux_blocked_k=aux, aux_page_table=table, aux_slots=slots,
                cache_seqlens=lengths, index_topk=index_topk,
                max_seqlen=host_max_seqlen,
                page_size=self.auxiliary.config.page_size_tokens,
            ).to(torch.int32)
        self.last_topk[idx] = topk
        return topk


class NativePagedDraftCache:
    """Single layer-78 paged owner; cursors make rejected tails unreachable."""
    def __init__(self, *, model, max_rows, max_tokens, device):
        self.model, self.max_rows, self.max_tokens = model, max_rows, max_tokens
        self.device = torch.device(device)
        self.manager = None
        with torch.inference_mode(False):
            self._lengths = torch.zeros(max_rows, dtype=torch.int64, device=self.device)
        self._rows = {}
        self._capacities = {}
        self._cursor_metadata = {}

    def configure_capacity(self, tokens):
        from batchgen.kv_cache.gpu_paged_kv_manager import (
            GPUPagedKVCacheManager,
            GPUPagedKVConfig,
        )
        if self.manager is not None:
            return
        page = 64
        config = GPUPagedKVConfig(
            num_layers=1, num_pages=(tokens + page - 1) // page, page_size_tokens=page,
            num_k_heads=1, k_head_dim=self.model.config.kv_lora_rank + self.model.config.qk_rope_head_dim,
            num_v_heads=0, v_head_dim=0, kv_dtype=torch.bfloat16,
            logical_to_physical_layer=tuple([-1] * 78 + [0]),
            cuda_graph_max_pages_per_sequence=(self.max_tokens + page - 1) // page,
            cuda_graph_max_slots=self.max_rows, max_model_len=self.max_tokens,
        )
        self.manager = GPUPagedKVCacheManager(config=config, device=self.device)
        self.manager.initialize()

    def prepare_rows(self, capacities, *, token_budget=None):
        if self.manager is None:
            raise RuntimeError("joint KV capacity must be configured before native admission")
        if not self._rows.keys() <= capacities.keys():
            raise RuntimeError("retire departing native draft rows before admission")
        if len(capacities) > self.max_rows:
            raise ValueError("native draft admission exceeds row capacity")
        if any(type(n) is not int or not 0 < n <= self.max_tokens for n in capacities.values()):
            raise ValueError("native draft row capacity must fit the model context")
        capacities = {sid: max(n, self._capacities.get(sid, 0)) for sid, n in capacities.items()}
        if token_budget is not None and sum((n + 63) // 64 * 64 for n in capacities.values()) > token_budget:
            raise ValueError("native draft admission exceeds the jointly planned token budget")
        if capacities:
            self.manager.allocate_pages_for_sequences(tuple(capacities), list(capacities.values()))
            self.manager.rebuild_page_table(tuple(capacities))
        else:
            self.manager.clear_page_table()
        self._capacities = dict(capacities)
        self._cursor_metadata.clear()
        self.bind_slots(tuple(capacities))

    def bind_slots(self, ids):
        """Stage identity-based slots at the retired membership boundary."""
        slots = {sid: slot for slot, sid in enumerate(self._capacities)}
        self._bound_ids = tuple(ids)
        self._bound_slots = torch.tensor([slots[sid] for sid in ids], dtype=torch.int32, device=self.device)

    def slot_indices(self, ids):
        if tuple(ids) != self._bound_ids:
            raise ValueError("bind native draft slots before forwarding a different row order")
        return self._bound_slots

    def allocate(self, ids, *geometry):
        if len(set(ids)) != len(ids) or any(sid in self._rows for sid in ids):
            raise ValueError("native draft row is already allocated")
        if any(sid not in self._capacities for sid in ids):
            raise ValueError("native draft rows must be provisioned before allocation")
        free = [row for row in range(self.max_rows) if row not in self._rows.values()]
        self._rows.update(zip(ids, free))
        self._cursor_metadata.clear()
        indices, _ = self._cursors(ids)
        self._lengths.index_fill_(0, indices, 0)

    def _cursors(self, ids):
        """Cache host-owned row mapping and capacity at membership boundaries."""
        key = tuple(ids)
        if key not in self._cursor_metadata:
            self._cursor_metadata[key] = (
                torch.tensor([self._rows[sid] for sid in ids], dtype=torch.int64, device=self.device),
                torch.tensor([self._capacities[sid] for sid in ids], dtype=torch.int64, device=self.device),
            )
        return self._cursor_metadata[key]

    def lengths(self, ids, layer_idx=0):
        indices, _ = self._cursors(ids)
        return self._lengths.index_select(0, indices)

    def slice_rows(self, ids, layer_idx=0):
        from types import SimpleNamespace
        return SimpleNamespace(lengths=self.lengths(ids))

    def validate_append(self, ids, width, counts=None):
        if counts is not None:
            if counts.shape != (len(ids),) or counts.dtype not in (torch.int32, torch.int64) or counts.device != self.device:
                raise ValueError("native draft append counts must be device integer [B]")
            torch._assert_async(((counts >= 0) & (counts <= width)).all(),
                                "native draft append counts must lie in [0, width]")
        indices, capacities = self._cursors(ids)
        lengths = self._lengths.index_select(0, indices) + (width if counts is None else counts)
        torch._assert_async((lengths <= capacities).all(), "native draft row exceeds admitted page capacity")
        return lengths

    def append(self, ids, layer_idx, k, v=None, *, counts=None):
        lengths = self.validate_append(ids, k.shape[1], counts)
        indices, _ = self._cursors(ids)
        self._lengths.index_copy_(0, indices, lengths)

    def rollback(self, ids, accepted_counts):
        if accepted_counts.shape != (len(ids),) or accepted_counts.dtype not in (torch.int32, torch.int64) or accepted_counts.device != self.device:
            raise ValueError("native rollback counts must be device integer [B]")
        current = self.lengths(ids)
        torch._assert_async(((accepted_counts >= 0) & (accepted_counts <= current)).all(),
                            "native rollback must truncate a written tail")
        indices, _ = self._cursors(ids)
        self._lengths.index_copy_(0, indices, accepted_counts.to(torch.int64))

    def evict(self, ids):
        if ids:
            self.manager.free_pages_for_sequences(ids)
        for sid in ids:
            del self._rows[sid]
            del self._capacities[sid]
        self._cursor_metadata.clear()

    @property
    def reserved_bytes(self):
        if self.manager is None:
            return 0
        tensor_attrs = (
            "_k_cache", "_v_cache", "_k_scale_cache", "_v_scale_cache", "_scale_cache",
            "_cuda_graph_table", "_slot_index_tensor", "_slot_to_seq_id_tensor",
            "_slot_index_storage", "_slot_to_seq_id_storage", "_buffer",
        )
        tensors = []
        for owner in (self.manager, getattr(self.manager, "_gpu_page_table_manager", None)):
            if owner is None:
                continue
            for attr in tensor_attrs:
                value = getattr(owner, attr, None)
                if isinstance(value, torch.Tensor):
                    tensors.append(value)
        return sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}.values())

    def stats(self):
        return dict(num_sequences=len(self._rows), allocated_bytes=self.reserved_bytes,
                    logical_lengths=self.lengths(tuple(self._rows)))


def create_native_spec_resources(*, settings, model, max_rows, max_cache_tokens, device):
    """Defer page allocation until the target and draft token budget is resolved."""
    if settings.algorithm != "mtp":
        return None, 0
    return NativePagedDraftCache(model=model, max_rows=max_rows,
                                max_tokens=max_cache_tokens, device=device), 0


@contextmanager
def capture_prefill_hidden(model, layer_indices, *, gather_hidden=None, num_input_rows=None,
                           streamed_sp8=False, collapse_ihc=True):
    """Capture the requested layer streams during the existing prefill forward."""
    spec = layer_indices if isinstance(layer_indices, CaptureSpec) else CaptureSpec(tuple(layer_indices))
    layer_indices = spec.target_layer_ids
    if spec.stream_kind == "attn_res":
        from batchgen.models.moonshotai.kimi_linear.layer_body import (
            capture_kimi_hidden,
            validate_hidden_capture,
        )

        validate_hidden_capture(len(model.model.layers), layer_indices, capture_spec=spec)
        if not getattr(model.model, "use_attn_residuals", False):
            raise ValueError("attn_res prefill capture requires Block AttnRes")
    captures = CapturedHiddenStates(capture_spec=spec)
    captures.selections = {}
    if getattr(model.config, "model_type", None) == "hy_v4_flash":
        from batchgen.models.hy.hy_v4_flash.serving_dfly import HyV4FlashDflySpec

        flash = HyV4FlashDflySpec.from_config(model.config)
        if layer_indices != (flash.anchor_layer,):
            raise ValueError("Flash DFly requires its configured anchor layer")
        if hasattr(model, "_flash_prefill_capture"):
            raise RuntimeError("nested Flash prefill capture")

        def hidden_callback(layer, carrier):
            if spec.hidden_width is not None and carrier.shape[-1] != spec.hidden_width:
                raise ValueError("prefill hidden width differs from capture spec")
            hidden = model.model.hc_head(carrier) if collapse_ihc else carrier
            captures[layer] = hidden.detach().clone()

        def selection_callback(layer, topk):
            if layer in flash.target_index_layers:
                # The packed Flash indexer already uses sequence-local positions.
                captures.selections[layer] = (topk.detach().clone(), None, None)

        model._flash_prefill_capture = dict(capture_layer_indices=layer_indices,
                                            hidden_callback=hidden_callback,
                                            selection_callback=selection_callback)
        try:
            yield captures
            if set(captures) != set(layer_indices) or set(captures.selections) != set(flash.target_index_layers):
                raise RuntimeError("Flash prefill omitted a DFly hidden or selection tap")
        finally:
            del model._flash_prefill_capture
        return
    handles = []
    selection_callbacks = []
    try:
        dfly = getattr(model.config, "dfly_config", {})
        selection_layers = tuple(dfly.get("dfly_target_index_layer", ()))
        for index in sorted(set(layer_indices) | set(selection_layers)):
            if spec.stream_kind == "pre_layer_hc_mean":
                # The block publishes the pre-layer HC mean alongside its
                # shifted residual and mixing weights, without DSA selections.
                def capture_mean(module, args, output, layer=index):
                    hidden = output[0]
                    if hidden.ndim != 2 or hidden.shape[-1] != spec.hidden_width:
                        raise ValueError("expected a [T, hidden_width] pre-layer HC mean")
                    captures[layer] = hidden.detach().clone()
                handles.append(model.model.layers[index].register_forward_hook(capture_mean))
                continue
            wrapper = model.model.layers[index].self_attn
            previous = getattr(wrapper, "_prefill_selection_callback", None)
            selection_callbacks.append((wrapper, previous))
            def capture_selection(topk, pool, starts, layer=index):
                captures.selections[layer] = (
                    topk.detach().clone(),
                    None if pool is None else pool.key_slots.detach().clone(),
                    (pool.causal_starts if pool is not None else starts),
                )
            wrapper._prefill_selection_callback = capture_selection
            def capture(module, args, kwargs, output, layer=index):
                hidden = output[0] if isinstance(output, tuple) else output
                if layer in layer_indices:
                    if spec.stream_kind == "attn_res":
                        if not isinstance(output, tuple) or len(output) != 2:
                            raise ValueError("Kimi prefill must publish its residual bank")
                        hidden = capture_kimi_hidden(hidden, output[1], next_layer=model.model.layers[layer + 1],
                                                     stream_kind=spec.stream_kind)
                    if spec.hidden_width is not None and hidden.shape[-1] != spec.hidden_width:
                        raise ValueError("prefill hidden width differs from capture spec")
                    if collapse_ihc and hidden.ndim >= 3 and hidden.shape[-2] == 4 and hasattr(model.model, "hc_head"):
                        hidden = model.model.hc_head(hidden.reshape(-1, 4, hidden.shape[-1]))
                    if (streamed_sp8 and hidden.ndim == 3 and hidden.shape[0] == 1
                            and hidden.shape[1] != num_input_rows):
                        if gather_hidden is None:
                            raise ValueError("streamed SP8 capture requires a layer-row gather")
                        hidden = gather_hidden(hidden, num_input_rows)
                    captures[layer] = hidden.detach().clone()
                wrapper = module.self_attn
                selected = kwargs.get("indexer_selection")
                if selected is not None:
                    topk = selected.indices
                    pool = getattr(selected, "pool_ctx", None)
                    starts = getattr(selected, "causal_starts", None)
                else:
                    topk = getattr(type(wrapper), "_dsa_prefill_prev_topk_indices", None)
                    pool = getattr(type(wrapper), "_dsa_prefill_pool", None)
                    starts = getattr(type(wrapper), "_dsa_prefill_causal_starts", None)
                if topk is not None:
                    captures.selections[layer] = (
                        topk.detach().clone(),
                        None if pool is None else pool.key_slots.detach().clone(),
                        (pool.causal_starts if pool is not None else starts),
                    )
            handles.append(model.model.layers[index].register_forward_hook(capture, with_kwargs=True))
        yield captures
        if set(captures) != set(layer_indices):
            raise RuntimeError("prefill did not execute every requested target layer")
    finally:
        for wrapper, previous in selection_callbacks:
            if previous is None:
                del wrapper._prefill_selection_callback
            else:
                wrapper._prefill_selection_callback = previous
        for handle in handles:
            handle.remove()
