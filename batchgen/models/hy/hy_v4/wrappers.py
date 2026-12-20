"""HY4 A49B wrapper draft for the eager text reference.

The worker phase and weight keys follow the shared wrapper bases (C1, K15).
For resident weights, load the eager model with ``weights.load_eager_state``
first. On full indexer layers, bind its deferred indexer tensors to a
``HyV4IndexerProjections`` and attach it to the loaded attention module.
Streamed weights use the core engine's module-key leases. Serving attention
offloads prompt KV to host and extends the worker's paged cache in decode.
"""

import types
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from batchgen.models.hy.hy_v4.config import HyV4Config
from batchgen.models.hy.hy_v4.fp8_moe import native_linear
from batchgen.models.hy.hy_v4.model import (
    HyV4HCPre,
    HyV4IndexerProjections,
    HyV4IndexerSelection,
    HyV4MLA,
    HyV4MoE,
    clamped_swiglu,
    hy4_layer_body,
    indexer_scores,
)
from batchgen.models.hy.hy_v4.weight_map import attention_module_type
from batchgen.models.wrappers import AttnWrapperBase, ExpertWrapperBase

HY4_IHC_TRITON_TODO = "triton iHC kernels are pending the HY4 kernel plan"

_EXPERT_WEIGHT_NAMES = ("gate_proj.weight", "up_proj.weight", "down_proj.weight")


def _mask_unselected(attention_mask, indices):
    # Scatter into a spare column for -1 so padding never re-enables key 0.
    keys = attention_mask.size(1)
    selected = torch.zeros(
        (attention_mask.size(0), keys + 1), device=indices.device, dtype=torch.bool,
    )
    selected.scatter_(1, indices.masked_fill(indices == -1, keys).long(), True)
    attention_mask.masked_fill_(~selected[:, :keys], -torch.inf)


def _validate_reference_config(config: HyV4Config) -> None:
    if config.model_type != "hy_v4_vl":
        raise ValueError(f"HyV4 wrapper: unsupported model_type={config.model_type!r}")
    if not config.enable_ihc:
        raise ValueError("HyV4 wrapper requires enable_ihc=True")
    if config.hc_mult != 4:
        raise ValueError(f"HyV4 wrapper requires hc_mult=4, got {config.hc_mult!r}")
    if config.quantization not in ("bf16", "fp8"):
        raise ValueError(f"HyV4 wrapper: unsupported quantization={config.quantization!r}")
    if config.phase not in (None, "prefill", "decode"):
        raise ValueError(f"HyV4 wrapper: unsupported phase={config.phase!r}")


def _validate_weight_source(core_engine, persistent: bool) -> None:
    if not persistent and not all(
        callable(getattr(core_engine, method, None))
        for method in ("get_weights", "free_weights_buffer_async")
    ):
        raise ValueError(
            "HyV4 streamed weights require core_engine.get_weights and "
            "core_engine.free_weights_buffer_async"
        )


def _materialize_pool_segment_index_keys(
    self, *, index_keys: torch.Tensor, slots: torch.Tensor
) -> int:
    """Worker seam: write materialized index keys into this full layer's pool row."""
    ps = self.phase_state
    pool = ps.prefill_pool
    if pool is None or ps.prefill_pool_batch is None:
        raise RuntimeError(
            f"HyV4 full layer {self.layer_idx} was asked to materialize index keys "
            "outside a prefix-pool wave"
        )
    indexer_row = (pool.indexer_row or {}).get(self.layer_idx)
    if pool.indexer is None or indexer_row is None:
        raise RuntimeError(
            f"HyV4 full layer {self.layer_idx} has no prefix-pool indexer row "
            "to materialize into"
        )
    total_tokens = int(index_keys.shape[0])
    if int(slots.numel()) != total_tokens:
        raise ValueError(
            f"HyV4 full layer {self.layer_idx}: materializing {total_tokens} "
            f"index key(s) into {int(slots.numel())} pool slot(s)"
        )
    row = pool.indexer[indexer_row]
    width = int(row.shape[-1])
    if int(index_keys.shape[-1]) != width:
        raise ValueError(
            f"HyV4 full layer {self.layer_idx}: expected index key width {width}, "
            f"got {int(index_keys.shape[-1])}"
        )
    row.view(-1, width)[slots] = index_keys.to(row.dtype)
    return total_tokens


class HyV4AttnWrapper(AttnWrapperBase):
    """Eager attention over either replay inputs or engine-owned KV pages."""

    def __init__(
        self,
        module: HyV4MLA,
        layer_idx: int,
        core_engine,
        engine_config,
        model_config: HyV4Config,
        persistent: bool = True,
        weight_dequant_scale: Optional[Dict[str, torch.Tensor]] = None,
        *,
        ihc_backend: str = "eager",
    ):
        _validate_reference_config(model_config)
        if ihc_backend == "triton":
            raise NotImplementedError(
                f"HyV4 iHC triton backend is not implemented: {HY4_IHC_TRITON_TODO}"
            )
        if ihc_backend != "eager":
            raise ValueError(f"HyV4 wrapper: unsupported ihc_backend={ihc_backend!r}")
        if model_config._attn_implementation != "eager":
            raise NotImplementedError(
                "HyV4 attention backend "
                f"_attn_implementation={model_config._attn_implementation!r} "
                "is not implemented"
            )
        for name, expected in (
            ("attention_type", "mla"),
            ("gated_mla", True),
            ("gating_type", "elementwise"),
            ("learnable_sink", True),
            ("mrope_interleaved", True),
            ("rope_type", "default"),
        ):
            actual = getattr(model_config, name)
            if actual != expected:
                raise ValueError(f"HyV4 attention requires {name}={expected!r}, got {actual!r}")
        model_config.validate()
        rope_dim = model_config.qk_rope_head_dim
        if not 0 < rope_dim <= model_config.index_head_dim or rope_dim % 2:
            raise ValueError("HyV4 qk_rope_head_dim must be positive, even and <= index_head_dim")
        if not 0 <= layer_idx < model_config.num_hidden_layers:
            raise ValueError(f"HyV4 attention: invalid layer_idx={layer_idx!r}")
        if weight_dequant_scale:
            raise NotImplementedError("HyV4 attention weight_dequant_scale is not implemented")
        _validate_weight_source(core_engine, persistent)
        if not isinstance(module, HyV4MLA) or module.rotary_emb is None:
            raise ValueError("HyV4 attention requires a HyV4MLA module with rotary_emb bound")
        indexer = getattr(module, "indexer", None)
        indexer_type = model_config.indexer_types[layer_idx]
        if indexer_type == "full" and not isinstance(indexer, HyV4IndexerProjections):
            raise ValueError("HyV4 indexer_types='full' requires bound HyV4IndexerProjections")
        if indexer_type == "shared" and indexer is not None:
            raise ValueError("HyV4 indexer_types='shared' requires no local indexer")
        super().__init__(module, layer_idx, core_engine, engine_config, model_config,
                         persistent, weight_dequant_scale)
        # Follow GLM-5's skeleton split. The norms and indexer stay resident.
        self._streamed_names = frozenset(
            name for name, _ in module.named_parameters()
            if not name.startswith("indexer.")
            and name not in ("q_a_layernorm.weight", "kv_a_layernorm.weight")
        )
        self.module_type = attention_module_type(model_config, layer_idx)
        self.module_key = f"{self.module_type}_{layer_idx}"
        if self.module_type == "attn_fp8":
            module.o_proj.native = module.linear_gate.native = True
        self.serving_fast_path = False
        self.indexer_rope_permuted = False
        if indexer_type == "full":
            # Expose index-key materialization ONLY on full-indexer layers so
            # PrefillEngine._materialized_pool_index_key_layers discovers the
            # exact 21 physical aux layers in pool-row order.
            self.materialize_pool_segment_index_keys = types.MethodType(
                _materialize_pool_segment_index_keys, self
            )

    def project_indexer(
        self, hidden_states: torch.Tensor, position_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project the normalized query latent and rotate the indexer tails."""
        indexer = getattr(self.module, "indexer", None)
        if indexer is None:
            raise ValueError("HyV4 indexer_types='shared' has no local projections")
        cos, sin = self.module.rotary_emb(position_ids)
        q_latent = self.module.q_a_layernorm(self.module.q_a_proj(hidden_states))
        return indexer(q_latent, hidden_states, cos, sin)

    def _forward_eager(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        *,
        decode: bool,
        indexer_selection: Optional[HyV4IndexerSelection],
        prefill_length: Optional[int] = None,
    ) -> Tuple[torch.Tensor, None, None]:
        tokens = hidden_states.size(1)
        if position_ids is None:
            position_ids = torch.arange(tokens, device=hidden_states.device)
        else:
            position_ids = position_ids.reshape(-1)
            if position_ids.numel() != tokens:
                raise ValueError("HyV4 eager position_ids must cover the complete context")
        causal = torch.ones((tokens, tokens), device=hidden_states.device,
                            dtype=torch.bool).tril_()
        if attention_mask is None:
            attention_mask = hidden_states.new_zeros(())
        if attention_mask.ndim > 4 or any(size != 1 for size in attention_mask.shape[:-2]):
            raise ValueError("HyV4 eager attention requires a mask shared by all heads")
        attention_mask = attention_mask.reshape(attention_mask.shape[-2:])
        if not attention_mask.is_floating_point():
            causal = causal & attention_mask.bool()
            attention_mask = hidden_states.new_zeros(())
        attention_mask = attention_mask.broadcast_to(causal.shape).masked_fill(~causal, -torch.inf)

        start = tokens - 1 if decode else 0
        full = self.model_config.indexer_types[self.layer_idx] == "full"
        if full:
            q, k, head_weights = self.project_indexer(hidden_states[0], position_ids)
            indices = indexer_scores(
                q[start:], k, head_weights[start:],
                valid_keys=~attention_mask[start:].isneginf(),
                topk=self.model_config.index_topk,
            )
            if prefill_length is not None:
                self._offload_prefill_kv(self.phase_state.host_paged_kv_worker_view_aux,
                                         k[None, :, None, :], prefill_length)
        else:
            if indexer_selection is None or indexer_selection.indices is None:
                raise ValueError("HyV4 shared indexer requires the preceding full layer's selection")
            indices = indexer_selection.indices
            if indices.shape != (tokens - start, self.model_config.index_topk):
                raise ValueError("HyV4 shared indexer selection does not match the query rows")

        _mask_unselected(attention_mask[start:], indices)

        mla_kwargs = {}
        if prefill_length is not None:
            def store_kv(latent, rope):
                self._offload_prefill_kv(
                    self.phase_state.host_paged_kv_worker_view,
                    torch.cat((latent, rope), dim=-1).unsqueeze(2), prefill_length,
                )

            mla_kwargs["store_kv"] = store_kv

        # Eager MLA appends the sink before softmax and gates the heads before o_proj.
        output, _, _ = self.module(hidden_states, attention_mask=attention_mask,
                                   position_ids=position_ids, **mla_kwargs)
        if full and indexer_selection is not None:
            indexer_selection.indices = indices
        return (output[:, -1:] if decode else output), None, None

    def _forward_prefill(
        self, hidden_states: torch.Tensor, *, attention_mask=None, position_ids=None,
        indexer_selection=None,
    ) -> Tuple[torch.Tensor, None, None]:
        ps = self.phase_state
        if ps.prepack_mode and self.serving_fast_path:
            return self._forward_prefill_prepacked(
                hidden_states, position_ids=position_ids, indexer_selection=indexer_selection,
            )
        prefill_length = None
        if ps.host_paged_kv_worker_view is not None:
            prefill_length = self.serving_prefill_length(hidden_states.size(1))
            if self.model_config.indexer_types[self.layer_idx] == "full":
                aux = ps.host_paged_kv_worker_view_aux
                if aux is None or getattr(aux, "is_page_split", False):
                    raise NotImplementedError(
                        "HyV4 non-prepacked eager paged prefill requires a plain "
                        "auxiliary host KV view; use prepacked prefill for page-split FP8 aux KV"
                    )
            AttnWrapperBase.retire_pending_prefill_offloads_before_layer(self.layer_idx)
        return self._forward_eager(
            hidden_states, attention_mask, position_ids, decode=False,
            indexer_selection=indexer_selection, prefill_length=prefill_length,
        )

    def _forward_prefill_prepacked(
        self,
        hidden_states: torch.Tensor,
        *,
        position_ids: Optional[torch.Tensor] = None,
        indexer_selection: Optional[HyV4IndexerSelection] = None,
    ) -> Tuple[torch.Tensor, None, None]:
        from batchgen.models.hy.hy_v4.serving_attn import (
            prefill_dense_varlen_mla,
            prefill_sparse_mla,
            project_mla_2d,
        )
        from batchgen.models.hy.hy_v4.serving_indexer import (
            build_packed_causal_bounds,
            ensure_rotary_tables,
            prefill_index_keys_and_topk,
        )

        hidden_2d = hidden_states.reshape(-1, hidden_states.size(-1))
        total_tokens = hidden_2d.shape[0]
        if total_tokens == 0:
            return hidden_states, None, None

        ps = self.phase_state
        if ps.prefill_pool_batch is not None:
            return self._forward_prefill_pooled(
                hidden_states,
                hidden_2d,
                position_ids=position_ids,
                indexer_selection=indexer_selection,
            )

        cu_seqlens = ps.prepack_cu_seqlens.to(
            device=hidden_2d.device, dtype=torch.int32
        ).contiguous()
        max_seqlen = int(ps.prepack_max_seqlen)
        seq_lengths = ps.prepack_seq_lengths
        if seq_lengths is None or len(seq_lengths) != int(ps.prepack_num_sequences):
            seq_lengths = cu_seqlens.diff().tolist()
        seq_lengths = [int(x) for x in seq_lengths]

        if position_ids is None:
            position_ids = ps.position_ids
        positions = position_ids.reshape(-1).to(device=hidden_2d.device)

        attn = self.module
        cos_cache, sin_cache = ensure_rotary_tables(
            attn.rotary_emb, max(max_seqlen + 16, 65536), hidden_2d.device
        )
        cos = cos_cache.index_select(0, positions.long())
        sin = sin_cache.index_select(0, positions.long())
        q_a_norm, q_nope, q_rope, new_kv = project_mla_2d(attn, hidden_2d, cos, sin)

        if ps.host_paged_kv_worker_view is not None:
            AttnWrapperBase.retire_pending_prefill_offloads_before_layer(self.layer_idx)
            seq_ids = list(ps.cur_batch or [])
            start_idx = 0
            for seq_id, seq_len in zip(seq_ids, seq_lengths, strict=True):
                end_idx = start_idx + seq_len
                if seq_len > 0:
                    seq_kv = new_kv[start_idx:end_idx].unsqueeze(0).unsqueeze(2).contiguous()
                    task = ps.host_paged_kv_worker_view.async_offload_layer_kv_to_host(
                        layer_idx=self.layer_idx,
                        sequence_ids=[seq_id],
                        k_tensor=seq_kv,
                        v_tensor=None,
                        sequence_lengths=[seq_len],
                    )
                    AttnWrapperBase.pin_prefill_offload_tensor(seq_kv, self.layer_idx)
                    AttnWrapperBase.track_prefill_offload_task(task, self.layer_idx)
                start_idx = end_idx

        full = self.model_config.indexer_types[self.layer_idx] == "full"
        use_sparse = max_seqlen > self.model_config.index_topk
        if full:
            causal_starts, causal_ends, causal_lengths = build_packed_causal_bounds(
                cu_seqlens, positions
            )
            k_fp8, k_scales, topk = prefill_index_keys_and_topk(
                attn.indexer,
                q_a_norm,
                hidden_2d,
                cos,
                sin,
                causal_starts=causal_starts,
                causal_ends=causal_ends,
                causal_lengths=causal_lengths,
                max_seqlen=max_seqlen,
                index_topk=self.model_config.index_topk,
                compute_topk=use_sparse,
            )
            aux_view = ps.host_paged_kv_worker_view_aux
            if aux_view is not None:
                if not getattr(aux_view, "is_page_split", False):
                    raise RuntimeError(
                        f"HyV4 packed prefill layer {self.layer_idx}: auxiliary host KV "
                        "must use page-split FP8 profile"
                    )
                k_fp8_3d = k_fp8.unsqueeze(1).contiguous()
                k_scales_1d = k_scales.reshape(-1).contiguous()
                task = aux_view.async_offload_packed_layer_kv_to_host(
                    layer_idx=self.layer_idx,
                    sequence_ids=list(ps.cur_batch or []),
                    k_tensor=k_fp8_3d,
                    v_tensor=None,
                    sequence_lengths=seq_lengths,
                    scale_tensor=k_scales_1d,
                )
                AttnWrapperBase.pin_prefill_offload_tensor(k_fp8_3d, self.layer_idx)
                AttnWrapperBase.pin_prefill_offload_tensor(k_scales_1d, self.layer_idx)
                AttnWrapperBase.track_prefill_offload_task(task, self.layer_idx)
            if indexer_selection is not None:
                indexer_selection.indices = topk
                indexer_selection.causal_starts = causal_starts
                indexer_selection.causal_lengths = causal_lengths
        else:
            if use_sparse:
                if (
                    indexer_selection is None
                    or indexer_selection.indices is None
                    or indexer_selection.causal_lengths is None
                ):
                    raise ValueError(
                        "HyV4 shared indexer packed prefill requires preceding full layer selection"
                    )
                topk = indexer_selection.indices
                causal_lengths = indexer_selection.causal_lengths
            else:
                topk = None
                causal_lengths = None

        if use_sparse:
            out = prefill_sparse_mla(
                attn, hidden_2d, q_nope, q_rope, new_kv, topk, causal_lengths
            )
        else:
            out = prefill_dense_varlen_mla(
                attn, hidden_2d, q_nope, q_rope, new_kv, cu_seqlens, max_seqlen,
                flashinfer_plan=(ps.flashinfer_plans or {}).get("dense_mla"),
            )
        return out.view_as(hidden_states), None, None

    def _forward_prefill_pooled(
        self,
        hidden_states: torch.Tensor,
        hidden_2d: torch.Tensor,
        *,
        position_ids: Optional[torch.Tensor] = None,
        indexer_selection: Optional[HyV4IndexerSelection] = None,
    ) -> Tuple[torch.Tensor, None, None]:
        from batchgen.models.hy.hy_v4.serving_attn import (
            prefill_sparse_mla,
            project_mla_2d,
        )
        from batchgen.models.hy.hy_v4.serving_indexer import (
            build_hy4_pool_prefill,
            ensure_rotary_tables,
            prefill_pooled_index_keys_and_topk,
        )

        ps = self.phase_state
        pool = ps.prefill_pool
        pool_batch = ps.prefill_pool_batch
        if pool is None or pool_batch is None:
            raise RuntimeError(
                f"HyV4 pooled prefill layer {self.layer_idx} requires an active prefix pool"
            )
        if position_ids is None:
            position_ids = ps.position_ids
        positions = position_ids.reshape(-1).to(device=hidden_2d.device)

        pool_ctx = indexer_selection.pool_ctx if indexer_selection is not None else None
        if pool_ctx is None:
            pool_ctx = build_hy4_pool_prefill(
                page_table=pool_batch.page_table,
                cache_seqlens=pool_batch.cache_seqlens,
                cu_seqlens_q=pool_batch.cu_seqlens_q,
                position_ids=positions,
                slots=pool_batch.slots,
                page_tokens=int(pool.page_tokens),
                max_cache_seqlen=int(pool_batch.max_cache_seqlen),
            )
            if indexer_selection is not None:
                indexer_selection.pool_ctx = pool_ctx

        attn = self.module
        cos_cache, sin_cache = ensure_rotary_tables(
            attn.rotary_emb,
            max(pool_ctx.max_cache_seqlen + 16, 65536),
            hidden_2d.device,
        )
        cos = cos_cache.index_select(0, positions.long())
        sin = sin_cache.index_select(0, positions.long())
        q_a_norm, q_nope, q_rope, new_kv = project_mla_2d(attn, hidden_2d, cos, sin)

        latent_flat = pool.k[self.layer_idx].view(-1, new_kv.shape[-1])
        latent_flat[pool_ctx.slots] = new_kv.to(latent_flat.dtype)

        full = self.model_config.indexer_types[self.layer_idx] == "full"
        k_perm = None
        if full:
            indexer_row = (pool.indexer_row or {}).get(self.layer_idx)
            if pool.indexer is None or indexer_row is None:
                raise RuntimeError(
                    f"HyV4 full layer {self.layer_idx} has no prefix-pool indexer row"
                )
            indexer_flat = pool.indexer[indexer_row].view(
                -1, self.model_config.index_head_dim
            )
            k_perm, topk = prefill_pooled_index_keys_and_topk(
                attn.indexer,
                q_a_norm,
                hidden_2d,
                cos,
                sin,
                indexer_flat=indexer_flat,
                pool_ctx=pool_ctx,
                index_topk=self.model_config.index_topk,
            )
            if indexer_selection is not None:
                indexer_selection.indices = topk
                indexer_selection.causal_starts = pool_ctx.causal_starts
                indexer_selection.causal_lengths = pool_ctx.causal_lengths
                indexer_selection.pool_ctx = pool_ctx
        else:
            if (
                indexer_selection is None
                or indexer_selection.indices is None
                or indexer_selection.causal_lengths is None
            ):
                raise ValueError(
                    "HyV4 shared indexer pooled prefill requires preceding full layer selection"
                )
            topk = indexer_selection.indices

        self._offload_prefill_pool_rows(new_kv, k_perm)
        del q_a_norm, cos, sin, new_kv, k_perm
        out = prefill_sparse_mla(
            attn, hidden_2d, q_nope, q_rope, latent_flat, topk, pool_ctx.causal_lengths
        )
        del q_nope, q_rope
        return out.view_as(hidden_states), None, None

    def _offload_prefill_pool_rows(
        self,
        new_kv: torch.Tensor,
        k_perm: Optional[torch.Tensor],
    ) -> None:
        """Offload pooled chunk rows to their Host KV destinations at row starts."""
        ps = self.phase_state
        primary_view = ps.host_paged_kv_worker_view
        aux_view = ps.host_paged_kv_worker_view_aux if k_perm is not None else None
        if primary_view is None and aux_view is None:
            return
        AttnWrapperBase.retire_pending_prefill_offloads_before_layer(self.layer_idx)
        pool_batch = ps.prefill_pool_batch
        bounds = pool_batch.row_bounds
        starts = ps.prefill_pool_row_starts
        sequence_ids = list(ps.cur_batch or [])
        num_rows = len(bounds) - 1
        if len(sequence_ids) != num_rows or len(starts) != num_rows:
            raise RuntimeError(
                f"HyV4 pooled KV offload metadata mismatch on layer {self.layer_idx}: "
                f"rows={num_rows}, seq_ids={len(sequence_ids)}, starts={len(starts)}"
            )
        recorder = ps.prefill_pool_offload_recorder
        items = pool_batch.items if recorder is not None else ()
        if aux_view is not None and not getattr(aux_view, "is_page_split", False):
            raise RuntimeError(
                f"HyV4 pooled prefill layer {self.layer_idx}: auxiliary host KV "
                "must use page-split FP8 profile"
            )
        quantize_fn = None
        if aux_view is not None:
            from batchgen_kernels.attention.dsa.indexer_k_quant import (
                quantize_indexer_k_fp8,
            )

            quantize_fn = quantize_indexer_k_fp8

        for row, (start, end) in enumerate(zip(bounds, bounds[1:])):
            count = int(end - start)
            if count <= 0:
                continue
            seq_id = sequence_ids[row]
            raw_start = int(starts[row])
            if primary_view is not None:
                row_kv = new_kv[start:end].view(1, count, 1, new_kv.shape[-1]).contiguous()
                if recorder is not None:
                    recorder.record_row(
                        view=primary_view,
                        layer_idx=self.layer_idx,
                        row=row,
                        kind=items[row].kind,
                        host_sid=seq_id,
                        dest_start_tokens=raw_start,
                        token_count=count,
                        source=row_kv,
                    )
                task = primary_view.async_offload_layer_kv_range_to_host(
                    layer_idx=self.layer_idx,
                    sequence_ids=[seq_id],
                    k_tensor=row_kv,
                    v_tensor=None,
                    raw_start_positions=[raw_start],
                    token_counts=[count],
                )
                AttnWrapperBase.pin_prefill_offload_tensor(row_kv, self.layer_idx)
                AttnWrapperBase.track_prefill_offload_task(task, self.layer_idx)
            if aux_view is not None:
                row_k_fp8, row_scales = quantize_fn(k_perm[start:end].contiguous())
                row_k_fp8 = row_k_fp8.view(1, count, 1, k_perm.shape[-1]).contiguous()
                row_scales = row_scales.reshape(1, count).contiguous()
                aux_task = aux_view.async_offload_layer_kv_range_to_host(
                    layer_idx=self.layer_idx,
                    sequence_ids=[seq_id],
                    k_tensor=row_k_fp8,
                    v_tensor=None,
                    raw_start_positions=[raw_start],
                    token_counts=[count],
                    scale_tensor=row_scales,
                )
                AttnWrapperBase.pin_prefill_offload_tensor(row_k_fp8, self.layer_idx)
                AttnWrapperBase.pin_prefill_offload_tensor(row_scales, self.layer_idx)
                AttnWrapperBase.track_prefill_offload_task(aux_task, self.layer_idx)

    def materialize_pool_segment(self, *, latent: torch.Tensor, slots: torch.Tensor) -> int:
        """Worker seam: write one materialized MLA latent slab into this layer's pool row."""
        ps = self.phase_state
        pool = ps.prefill_pool
        if pool is None or ps.prefill_pool_batch is None:
            raise RuntimeError(
                f"HyV4 layer {self.layer_idx} was asked to materialize latent "
                "outside a prefix-pool wave"
            )
        total_tokens = int(latent.shape[0])
        if int(slots.numel()) != total_tokens:
            raise ValueError(
                f"HyV4 layer {self.layer_idx}: materializing {total_tokens} latent "
                f"token(s) into {int(slots.numel())} pool slot(s)"
            )
        row = pool.k[self.layer_idx]
        width = int(row.shape[-1])
        if int(latent.shape[-1]) != width:
            raise ValueError(
                f"HyV4 layer {self.layer_idx}: expected latent width {width}, "
                f"got {int(latent.shape[-1])}"
            )
        row.view(-1, width)[slots] = latent.to(row.dtype)
        return total_tokens

    def serving_prefill_length(self, tokens):
        ps = self.phase_state
        if ps.cur_batch is None or len(ps.cur_batch) != 1:
            raise NotImplementedError("HyV4 paged prefill requires one bound sequence ID")
        mask = ps.attention_mask
        if mask is None or mask.device.type != "cpu" or mask.shape != (1, tokens):
            raise NotImplementedError("HyV4 paged prefill requires the worker's CPU padding mask")
        length = int(mask.count_nonzero())
        if length == 0 or not mask[0, :length].all():
            raise NotImplementedError("HyV4 paged prefill requires a nonempty right-padded prompt")
        return length

    def _offload_prefill_kv(self, view, keys, length):
        # Host pages are authoritative (C6). Decode admission stages them
        # into the GPU manager before any layer reads them.
        keys = keys[:, :length].contiguous()
        task = view.async_offload_layer_kv_to_host(
            layer_idx=self.layer_idx, sequence_ids=self.phase_state.cur_batch,
            k_tensor=keys, v_tensor=None, sequence_lengths=[length],
        )
        AttnWrapperBase.pin_prefill_offload_tensor(keys, self.layer_idx)
        AttnWrapperBase.track_prefill_offload_task(task, self.layer_idx)

    def _forward_decode(
        self, hidden_states: torch.Tensor, *, past_hidden_states=None,
        attention_mask=None, position_ids=None,
        indexer_selection=None,
    ) -> Tuple[torch.Tensor, None, None]:
        # The replay takes the previous normalized per-layer attention inputs.
        if hidden_states.size(1) != 1 or past_hidden_states is None:
            raise ValueError(
                "HyV4 eager decode requires one new token and explicit past_hidden_states"
            )
        context = torch.cat([past_hidden_states, hidden_states], dim=1)
        return self._forward_eager(
            context, attention_mask, position_ids, decode=True,
            indexer_selection=indexer_selection,
        )

    @property
    def uses_paged_decode(self):
        ps = self.phase_state
        return ps.phase == "decode" and ps.gpu_paged_kv_manager is not None

    def _paged_kv_view(self, manager, new_keys, max_seqlen):
        """Expose cache rows in current batch order, independent of physical pages."""
        if manager is None:
            raise NotImplementedError("HyV4 paged decode requires an auxiliary GPU KV manager")
        pages, values, table = manager.get_layer_kv_with_page_table(self.layer_idx)
        page_size = manager.config.page_size_tokens
        if (values is not None or pages.ndim != 4
                or pages.shape[1:] != (page_size, 1, new_keys.size(-1))
                or pages.dtype != new_keys.dtype or pages.device != new_keys.device
                or not pages.is_contiguous()):
            raise NotImplementedError(
                "HyV4 paged decode requires contiguous matching-dtype K-only pages "
                f"of shape [pages, {page_size}, 1, {new_keys.size(-1)}], got "
                f"{tuple(pages.shape)} with dtype={pages.dtype}"
            )
        if (table is None or table.ndim != 2 or table.device != pages.device
                or table.dtype not in (torch.int32, torch.int64)):
            raise NotImplementedError("HyV4 paged decode requires a page table on the cache device")
        if table.size(1) * page_size < max_seqlen:
            raise ValueError("HyV4 paged decode page table does not cover max_seqlen")
        # The worker normally rebuilds both tables in cur_batch order. Use
        # the manager's slot map if rows are stored in a different order.
        page_table_manager = manager._gpu_page_table_manager
        cur_batch = self.phase_state.cur_batch
        if list(cur_batch) != page_table_manager.slot_to_seq_id:
            slot_map = page_table_manager.seq_id_to_slot
            slots = torch.tensor(
                [slot_map[seq_id] for seq_id in cur_batch], device="cpu", dtype=torch.long,
            )
            table = table.index_select(0, slots.to(table.device, non_blocking=True))
        return pages.view(-1, new_keys.size(-1)), table, page_size

    @staticmethod
    def _append_and_gather(kv_view, new_keys, cache_seqlens, valid_keys, token_indices):
        cache, table, page_size = kv_view
        write_positions = cache_seqlens.long() - 1
        write_pages = table.gather(1, (write_positions // page_size).unsqueeze(1))
        write_slots = write_pages.squeeze(1).long() * page_size + write_positions % page_size
        cache.index_copy_(0, write_slots, new_keys[:, 0, 0])

        pages = table.index_select(1, token_indices // page_size).long()
        slots = pages * page_size + token_indices % page_size
        # Padded columns can reference -1 or a page reserved for a future
        # token. Redirect them and zero their contents before attention.
        slots = slots.masked_fill(~valid_keys, 0)
        keys = cache.index_select(0, slots.flatten()).view(*slots.shape, cache.size(1))
        return keys.masked_fill_(~valid_keys.unsqueeze(-1), 0)

    def _forward_paged_decode(
        self, hidden_states, *, attention_mask=None, position_ids=None,
        indexer_selection=None, past_hidden_states=None,
    ) -> Tuple[torch.Tensor, None, None]:
        if past_hidden_states is not None or attention_mask is not None:
            raise NotImplementedError(
                "HyV4 paged decode does not accept past_hidden_states or attention_mask"
            )
        batch_size = hidden_states.size(0)
        if batch_size == 0:
            return hidden_states, None, None

        ps = self.phase_state
        lengths = ps.cache_seqlens
        max_seqlen = ps.max_seqlen
        positions = ps.position_ids if position_ids is None else position_ids
        if (lengths is None or lengths.shape != (batch_size,)
                or lengths.device != hidden_states.device
                or positions is None or positions.shape != (batch_size, 1)
                or positions.device != hidden_states.device
                or not isinstance(max_seqlen, int) or max_seqlen < 1
                or ps.cur_batch is None or len(ps.cur_batch) != batch_size):
            raise NotImplementedError("HyV4 paged decode requires bound per-step KV metadata")

        if self.serving_fast_path:
            return self._forward_paged_decode_fast(
                hidden_states,
                lengths=lengths,
                max_seqlen=max_seqlen,
                positions=positions,
                indexer_selection=indexer_selection,
            )

        attn = self.module
        hidden_rows = hidden_states[:, 0]
        cos, sin = attn.rotary_emb(positions[:, 0])
        q = attn.project_query(hidden_states, cos[:, None, None], sin[:, None, None])
        new_kv = torch.cat(
            attn.project_kv(hidden_states, cos[:, None, None], sin[:, None, None]), dim=-1,
        ).unsqueeze(2)
        primary = self._paged_kv_view(ps.gpu_paged_kv_manager, new_kv, max_seqlen)
        token_indices = torch.arange(max_seqlen, device=hidden_states.device)
        valid_keys = token_indices < lengths[:, None]
        full = self.model_config.indexer_types[self.layer_idx] == "full"
        if full:
            q_index, k_index, weights = self.project_indexer(hidden_rows, positions[:, 0])
            new_index = k_index[:, None, None, :]
            auxiliary = self._paged_kv_view(ps.gpu_paged_kv_manager_aux, new_index, max_seqlen)
            index_keys = self._append_and_gather(
                auxiliary, new_index, lengths, valid_keys, token_indices,
            )
            indices = torch.cat([
                indexer_scores(
                    q_row.unsqueeze(0), keys, weight_row.unsqueeze(0),
                    valid_keys=valid.unsqueeze(0), topk=self.model_config.index_topk,
                )
                for q_row, keys, weight_row, valid in zip(q_index, index_keys, weights, valid_keys)
            ])
        else:
            indices = None if indexer_selection is None else indexer_selection.indices
            if indices is None or indices.shape != (batch_size, self.model_config.index_topk):
                raise ValueError("HyV4 shared indexer requires the preceding full layer's selection")

        kv = self._append_and_gather(primary, new_kv, lengths, valid_keys, token_indices)
        latent, rope = kv.split((self.model_config.kv_lora_rank, attn.qk_rope_head_dim), dim=-1)
        mask = hidden_states.new_zeros(valid_keys.shape).masked_fill_(~valid_keys, -torch.inf)
        _mask_unselected(mask, indices)
        output = attn.attend(hidden_states, q, latent, rope, mask[:, None, None, :])
        if ps.kv_append_callback is not None:
            ps.kv_append_callback(self.layer_idx, new_kv, None)
        if full:
            if ps.kv_append_callback_aux is not None:
                ps.kv_append_callback_aux(self.layer_idx, new_index, None)
            if indexer_selection is not None:
                indexer_selection.indices = indices
        return output, None, None

    def _align_page_table(self, manager, table: torch.Tensor) -> torch.Tensor:
        page_table_manager = manager._gpu_page_table_manager
        cur_batch = self.phase_state.cur_batch
        if list(cur_batch) != page_table_manager.slot_to_seq_id:
            slot_map = page_table_manager.seq_id_to_slot
            slots = torch.tensor(
                [slot_map[seq_id] for seq_id in cur_batch],
                device="cpu",
                dtype=torch.long,
            )
            table = table.index_select(0, slots.to(table.device, non_blocking=True))
        return table.to(torch.int32).contiguous()

    def _forward_paged_decode_fast(
        self,
        hidden_states: torch.Tensor,
        *,
        lengths: torch.Tensor,
        max_seqlen: int,
        positions: torch.Tensor,
        indexer_selection: Optional[HyV4IndexerSelection],
    ) -> Tuple[torch.Tensor, None, None]:
        from batchgen.models.hy.hy_v4.serving_attn import (
            decode_dense_mla,
            decode_sparse_mla,
            project_mla_2d,
        )
        from batchgen.models.hy.hy_v4.serving_indexer import (
            batch_aux_slot_indices,
            ensure_rotary_tables,
            score_decode_long_rows,
            write_decode_index_keys_fp8,
        )
        from batchgen_kernels.attention.dsa.indexer_k_quant import (
            cache_is_page_split,
        )

        attn = self.module
        hidden_2d = hidden_states[:, 0]
        pos_1d = positions[:, 0]
        cos_cache, sin_cache = ensure_rotary_tables(
            attn.rotary_emb, max(int(max_seqlen) + 16, 65536), hidden_2d.device
        )
        cos = cos_cache.index_select(0, pos_1d.long())
        sin = sin_cache.index_select(0, pos_1d.long())

        ps = self.phase_state
        primary_mgr = ps.gpu_paged_kv_manager
        q_a_norm, q_nope, q_rope, new_kv = project_mla_2d(attn, hidden_2d, cos, sin)
        k_tensor = new_kv.unsqueeze(1).unsqueeze(2)
        primary_mgr.update_layer_decode_new_token(
            k_tensor=k_tensor,
            v_tensor=None,
            sequence_lengths=pos_1d.to(dtype=torch.int32, device=k_tensor.device),
            layer_idx=self.layer_idx,
            batch_slice=None,
        )
        blocked_k, _, raw_table = primary_mgr.get_layer_kv_with_page_table(
            self.layer_idx
        )
        block_table = self._align_page_table(primary_mgr, raw_table)
        seqlens_i32 = lengths.to(dtype=torch.int32, device=hidden_2d.device).contiguous()

        full = self.model_config.indexer_types[self.layer_idx] == "full"
        use_sparse = int(max_seqlen) > self.model_config.index_topk
        index_k_fp8 = None
        index_scales = None
        indices = None
        if full:
            aux_mgr = ps.gpu_paged_kv_manager_aux
            if aux_mgr is None:
                raise NotImplementedError("HyV4 paged decode requires an auxiliary GPU KV manager")
            aux_blocked_k, _, aux_page_table = aux_mgr.get_layer_kv_with_page_table(
                self.layer_idx
            )
            if not cache_is_page_split(aux_blocked_k, self.model_config.index_head_dim):
                raise RuntimeError(
                    f"HyV4 fast decode layer {self.layer_idx}: auxiliary GPU KV must use "
                    "page-split FP8 format"
                )
            aux_slots = batch_aux_slot_indices(ps.cur_batch, aux_mgr, aux_page_table.device)
            index_k_fp8, index_scales = write_decode_index_keys_fp8(
                attn.indexer,
                hidden_2d,
                cos_cache=cos_cache,
                sin_cache=sin_cache,
                positions=pos_1d,
                aux_blocked_k=aux_blocked_k,
                aux_page_table=aux_page_table,
                slot_indices=aux_slots,
                page_size=int(aux_mgr.config.page_size_tokens),
            )
            if use_sparse:
                indices = score_decode_long_rows(
                    attn.indexer,
                    hidden_2d,
                    q_a_norm,
                    cos,
                    sin,
                    cache_seqlens=seqlens_i32,
                    max_seqlen=int(max_seqlen),
                    aux_blocked_k=aux_blocked_k,
                    aux_page_table=aux_page_table,
                    aux_slots=aux_slots,
                    page_size=int(aux_mgr.config.page_size_tokens),
                    index_topk=self.model_config.index_topk,
                )
                if indexer_selection is not None:
                    indexer_selection.indices = indices
        elif use_sparse:
            indices = None if indexer_selection is None else indexer_selection.indices
            if indices is None or indices.shape != (hidden_2d.shape[0], self.model_config.index_topk):
                raise ValueError("HyV4 shared indexer requires the preceding full layer's selection")

        if use_sparse:
            cached_phys = None if (full or indexer_selection is None) else indexer_selection.physical_indices
            cached_lens = None if (full or indexer_selection is None) else indexer_selection.valid_lengths
            if full:
                output_2d, phys_idx, valid_lens = decode_sparse_mla(
                    attn,
                    hidden_2d,
                    q_nope,
                    q_rope,
                    blocked_k,
                    block_table,
                    seqlens_i32,
                    indices,
                    page_size=int(primary_mgr.config.page_size_tokens),
                    return_physical=True,
                )
                if indexer_selection is not None:
                    indexer_selection.physical_indices = phys_idx
                    indexer_selection.valid_lengths = valid_lens
            else:
                output_2d = decode_sparse_mla(
                    attn,
                    hidden_2d,
                    q_nope,
                    q_rope,
                    blocked_k,
                    block_table,
                    seqlens_i32,
                    indices,
                    page_size=int(primary_mgr.config.page_size_tokens),
                    physical_indices=cached_phys,
                    valid_lengths=cached_lens,
                )
        else:
            from batchgen.ops.attention.mla.paged_decode import decode_schedule

            schedule = None if indexer_selection is None else indexer_selection.dense_schedule
            if schedule is None:
                schedule = decode_schedule(seqlens_i32, attn.num_heads)
                if indexer_selection is not None:
                    indexer_selection.dense_schedule = schedule
            output_2d = decode_dense_mla(
                attn,
                hidden_2d,
                q_nope,
                q_rope,
                blocked_k,
                block_table,
                seqlens_i32,
                schedule=schedule,
                flashinfer_plan=(ps.flashinfer_plans or {}).get("dense_mla_decode"),
            )

        if ps.kv_append_callback is not None:
            ps.kv_append_callback(self.layer_idx, k_tensor, None)
        if full and ps.kv_append_callback_aux is not None:
            ps.kv_append_callback_aux(
                self.layer_idx,
                index_k_fp8.view(hidden_2d.shape[0], 1, 1, -1).contiguous(),
                None,
                index_scales.reshape(-1).contiguous(),
            )
        return output_2d.unsqueeze(1), None, None

    def require_eager_layout(self):
        if self.phase_state.prepack_mode and not self.serving_fast_path:
            raise NotImplementedError("HyV4 packed prefill is not implemented")

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, None, None]:
        self.require_eager_layout()
        phase = self.phase_state.phase
        if phase == "prefill":
            phase_forward = self._forward_prefill
        elif self.uses_paged_decode:
            phase_forward = self._forward_paged_decode
        elif phase == "decode":
            phase_forward = self._forward_decode
        else:
            raise ValueError(f"HyV4 attention: unsupported phase={phase!r}")
        if self.uses_paged_decode:
            if hidden_states.ndim != 3 or hidden_states.size(1) != 1:
                raise NotImplementedError("HyV4 paged decode requires one token per batch row")
        elif hidden_states.ndim != 3 or hidden_states.size(0) != 1 or hidden_states.size(1) == 0:
            raise ValueError("HyV4 eager attention requires hidden_states shaped [1, tokens, hidden]")
        if self.persistent:
            return phase_forward(hidden_states, **kwargs)

        weights = self.load_weights(self.module_key)
        original = {}
        try:
            if weights.keys() != self._streamed_names:
                raise ValueError(f"HyV4 streamed {self.module_key} weights must provide "
                                 f"exactly {sorted(self._streamed_names)}")
            original = {name: self.module.get_parameter(name).data for name in weights}
            self.apply_weights(weights)
            if self.module_type == "attn_fp8":
                from .fp8_moe import prepare_fp8_linear_ue8m0

                prepare_fp8_linear_ue8m0(self.module.o_proj)
                prepare_fp8_linear_ue8m0(self.module.linear_gate)
            return phase_forward(hidden_states, **kwargs)
        finally:
            for name, tensor in original.items():
                self.module.get_parameter(name).data = tensor
            self._applied_param_keys = None
            if self.model_config.quantization == "fp8":
                # Absorbed views belong to the current transfer lease.
                self.module._w_uk = self.module._w_uv_t = None
            # The eager ops above enqueue their last reads on the current
            # stream, which the core uses to record its release event.
            self.core_engine.free_weights_buffer_async(self.module_key)

    @torch.no_grad()
    def forward_layer(
        self,
        hidden_states: torch.Tensor,
        *,
        hc_attn_pre: HyV4HCPre,
        hc_mlp_pre: HyV4HCPre,
        input_layernorm: nn.Module,
        post_attention_layernorm: nn.Module,
        mlp_fn: Callable[[torch.Tensor], torch.Tensor],
        **attention_kwargs,
    ) -> torch.Tensor:
        """Carry [tokens, 4, hidden] through iHC around both sub-blocks."""
        cfg = self.model_config
        if hidden_states.ndim == 3 and hidden_states.shape[1:] != (cfg.hc_mult, cfg.hidden_size):
            raise ValueError("HyV4 iHC residual must be shaped [tokens, hc_mult, hidden_size]")

        def attn_fn(reduced: torch.Tensor) -> torch.Tensor:
            token_axis = 1 if self.uses_paged_decode else 0
            output, _, _ = self(hidden_states=reduced.unsqueeze(token_axis), **attention_kwargs)
            return output.squeeze(token_axis)

        return hy4_layer_body(
            hidden_states=hidden_states,
            hc_attn_pre=hc_attn_pre,
            hc_mlp_pre=hc_mlp_pre,
            input_layernorm=input_layernorm,
            post_attention_layernorm=post_attention_layernorm,
            attn_fn=attn_fn,
            mlp_fn=mlp_fn,
            hc_mult=cfg.hc_mult,
            hidden_size=cfg.hidden_size,
        )


class HyV4ExpertWrapper(ExpertWrapperBase):
    """Single-expert eager reference for a routed or shared expert (C3)."""

    def __init__(
        self,
        module: Optional[HyV4MoE],
        layer_idx: int,
        expert_idx: int,
        core_engine,
        engine_config,
        model_config: HyV4Config,
        persistent: bool = False,
        weight_dequant_scale: Optional[Dict[str, torch.Tensor]] = None,
        is_fp8: bool = False,
    ):
        _validate_reference_config(model_config)
        if model_config.hidden_act != "silu":
            raise ValueError(f"HyV4 expert: unsupported hidden_act={model_config.hidden_act!r}")
        if not model_config.first_k_dense_replace <= layer_idx < model_config.num_hidden_layers:
            raise ValueError(f"HyV4 expert requires an MoE layer, got layer_idx={layer_idx!r}")
        if not -1 <= expert_idx < model_config.n_routed_experts:
            raise ValueError(f"HyV4 expert: invalid expert_idx={expert_idx!r}")
        if expert_idx == -1 and model_config.n_shared_experts <= 0:
            raise ValueError("HyV4 expert_idx=-1 requires n_shared_experts > 0")
        if expert_idx >= 0 and not (model_config.swiglu_limit and model_config.swiglu_limit > 0):
            raise ValueError("HyV4 routed expert requires swiglu_limit > 0")
        self.routed_fp8 = expert_idx >= 0 and model_config.quantization == "fp8"
        if is_fp8 and not self.routed_fp8:
            raise ValueError("HY4 FP8 expert flag conflicts with checkpoint precision")
        if weight_dequant_scale:
            raise ValueError("HY4 expert scales must be loaded with their parent weights")
        _validate_weight_source(core_engine, persistent)
        if persistent and not isinstance(module, HyV4MoE):
            raise ValueError("HyV4 persistent expert requires a loaded HyV4MoE module")
        super().__init__(module, layer_idx, expert_idx, core_engine, engine_config,
                         model_config, persistent)

    def _resident_weights(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        moe = self.module
        if self.expert_idx == -1:
            return (moe.shared_gate_proj.weight, moe.shared_up_proj.weight,
                    moe.shared_down_proj.weight)
        gate, up = moe.experts_gate_up[self.expert_idx].chunk(2, dim=0)
        return gate, up, moe.experts_down[self.expert_idx]

    def _forward_impl(self, hidden_states, gate_weight, up_weight, down_weight):
        gate = F.linear(hidden_states, gate_weight)
        up = F.linear(hidden_states, up_weight)
        if self.expert_idx == -1:
            activated = (F.silu(gate.float()) * up.float()).to(gate.dtype)
        else:
            activated = clamped_swiglu(gate, up, self.model_config.swiglu_limit)
        return F.linear(activated, down_weight)

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor, out=None, x_fp8=None, x_scale=None) -> torch.Tensor:
        if out is not None or x_fp8 is not None or x_scale is not None:
            raise ValueError("HyV4 eager expert does not support out, x_fp8 or x_scale")
        if self.routed_fp8:
            if self.persistent:
                weights = dict(self.module.experts[self.expert_idx].named_parameters())
            else:
                weights = self.load_weights(self.module_key)
            try:
                def project(name, x):
                    from batchgen_kernels.ue8m0 import uses_ue8m0

                    weight = weights[f"{name}.weight"]
                    scale = weights[f"{name}.weight_scale_inv"]
                    if uses_ue8m0(weight.device):
                        from .fp8_moe import requantize_block_fp8_to_ue8m0

                        weight, scale = requantize_block_fp8_to_ue8m0(weight, scale)
                    return native_linear(x, types.SimpleNamespace(
                        weight=weight,
                        weight_scale_inv=scale,
                    ))

                gate = project("gate_proj", hidden_states)
                up = project("up_proj", hidden_states)
                return project("down_proj", clamped_swiglu(gate, up, self.model_config.swiglu_limit))
            finally:
                if not self.persistent:
                    self.core_engine.free_weights_buffer_async(self.module_key)
        if self.persistent:
            return self._forward_impl(hidden_states, *self._resident_weights())

        weights = self.load_weights(self.module_key)
        try:
            return self._forward_impl(hidden_states, *(weights[name] for name in _EXPERT_WEIGHT_NAMES))
        finally:
            # All three projections consume the lease on the current stream.
            self.core_engine.free_weights_buffer_async(self.module_key)
