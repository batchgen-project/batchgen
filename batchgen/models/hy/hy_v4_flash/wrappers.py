"""Packed Flash decoder forward over phase-owned layer weights and sequence state."""
from dataclasses import dataclass, replace
from functools import partial

import torch

from batchgen.contracts.kv_profile import FP8_DS_MLA_BYTES_PER_TOKEN

from .fused_ops import fused_ihc_post_and_pre_rmsnorm, fused_ihc_pre_rmsnorm
from .layers import hy4_hc_post, project_lm_head
from .serving_attn import attention, prepare_dense_tiles
from .serving_dfly import (
    CompressedIndexerVerifyTransaction, EngramVerifyTransaction, HostPagesVerifyCommitter,
    HyV4FlashDflySpec,
)
from .serving_engram import packed_hash, update_carrier
from .serving_moe import latent_moe
from .serving_swa import swa_rows


def _ihc_pre(carrier, hc, norm, use_fused):
    if use_fused:
        return fused_ihc_pre_rmsnorm(
            carrier, hc.hc_fn.weight, hc.hc_scale, hc.hc_base, norm.weight,
            magnitude=hc.magnitude, hc_eps=hc.hc_eps,
            ihc_norm_eps=hc.layernorm_epsilon, rms_eps=norm.variance_epsilon,
        )
    x, gate = hc(carrier)
    return norm(x), gate


def _ihc_post_and_pre(sub_out, carrier, prev_gate, hc, norm, use_fused):
    if use_fused:
        return fused_ihc_post_and_pre_rmsnorm(
            sub_out, carrier, prev_gate, hc.hc_fn.weight, hc.hc_scale, hc.hc_base, norm.weight,
            magnitude=hc.magnitude, hc_eps=hc.hc_eps,
            ihc_norm_eps=hc.layernorm_epsilon, rms_eps=norm.variance_epsilon,
        )
    carrier.copy_(hy4_hc_post(sub_out, carrier, prev_gate))
    x, gate = hc(carrier)
    return norm(x), gate


def forward_packed(model, input_ids, positions, slots, block_table, kv_slots, *,
                   predecessors, external, kv_stores, index_rows, embeddings, moe_weights,
                   decode, dense_cu_seqlens=None, max_fresh_length=None, dense_bounds=None,
                   logit_rows=None, offload=None, layer_probe=None, dense_dsa_cached=None, kv_staging=None,
                   stage_kv_slots=None, capture_layer_indices=(), hidden_callback=None, selection_callback=None):
    """moe_weights(layer) is a context manager leasing the expert shard for this phase."""
    if capture_layer_indices and hidden_callback is None:
        raise ValueError("Layer capture requires a hidden callback")
    selection_layers = (model.config.dfly_config["dfly_target_index_layer"]
                        if selection_callback is not None else ())
    carrier = model.model.embed_tokens(input_ids)[:, None].expand(-1, 4, -1).contiguous()
    live_mask = positions >= 0 if decode else None
    use_fused_ihc = carrier.is_cuda and carrier.dtype in (torch.bfloat16, torch.float16) and len(carrier) > 0
    # Hoist step-invariant rotary tables (two unique rope_thetas: DSA vs SWA)
    # and SWA physical row maps across all 42 layers.
    if dense_cu_seqlens is not None:
        if decode or max_fresh_length is None:
            raise ValueError("Dense prefill requires fresh sequence lengths")
        if dense_bounds is None:
            dense_bounds = dense_cu_seqlens.tolist()
    swa_dense_tiles = dsa_dense_tiles = None
    rotary_dsa = None
    rotary_swa = None
    for layer in model.model.layers:
        if layer.self_attn.compressed_indexer is not None:
            if rotary_dsa is None:
                rotary_dsa = layer.self_attn.rotary_emb(positions)
                dsa_dense_tiles = prepare_dense_tiles(
                    layer.self_attn, dense_cu_seqlens, max_fresh_length, dense_bounds, carrier,
                )
        elif rotary_swa is None:
            rotary_swa = layer.self_attn.rotary_emb(positions)
            swa_dense_tiles = prepare_dense_tiles(
                layer.self_attn, dense_cu_seqlens, max_fresh_length, dense_bounds, carrier,
            )
        if rotary_dsa is not None and rotary_swa is not None:
            break
    swa_cached = None
    if rotary_swa is not None and len(kv_stores) and swa_dense_tiles is None:
        swa_cached = swa_rows(positions, slots, block_table, kv_stores[0].size(1))
    pending_out = None
    pending_gate = None
    for i, layer in enumerate(model.model.layers):
        eng = layer.engram_layer
        if eng is not None:
            if pending_out is not None:
                carrier = hy4_hc_post(pending_out, carrier, pending_gate)
                pending_out = pending_gate = None
            hashes = packed_hash(input_ids, predecessors, external, eng.mapped_vocab,
                                 eng.multipliers, eng.primes, eng.pad_id, eng.skip_ids)
            carrier = update_carrier(eng, carrier, hashes, *embeddings[i])
        if pending_out is not None:
            x, gate = _ihc_post_and_pre(
                pending_out, carrier, pending_gate,
                layer.hc_attn_layer, layer.input_layernorm, use_fused_ihc,
            )
            pending_out = pending_gate = None
        else:
            x, gate = _ihc_pre(carrier, layer.hc_attn_layer, layer.input_layernorm, use_fused_ihc)
        is_dsa = layer.self_attn.compressed_indexer is not None
        out = attention(layer.self_attn, x, positions, slots, block_table,
                        kv_slots, kv_stores[i], decode=decode, index_rows=index_rows.get(i),
                        dense_tiles=dsa_dense_tiles if is_dsa else swa_dense_tiles,
                        rotary_pair=rotary_dsa if is_dsa else rotary_swa,
                        swa_cached=None if is_dsa else swa_cached,
                        dense_dsa_cached=dense_dsa_cached if is_dsa else None,
                        kv_staging_row=None if kv_staging is None else kv_staging[i, :len(input_ids)],
                        stage_kv_slots=stage_kv_slots,
                        selection_callback=partial(selection_callback, i) if i in selection_layers else None)
        if offload is not None:
            offload(i, kv_stores[i])
        x, gate = _ihc_post_and_pre(
            out, carrier, gate,
            layer.hc_mlp_layer, layer.post_attention_layernorm, use_fused_ihc,
        )
        if layer.dense:
            out = layer.mlp.post_fc2_norm(layer.mlp(x))
        else:
            with moe_weights(i) as kwargs:
                out = latent_moe(layer.mlp, x, live_mask=live_mask, **kwargs)
        if layer_probe is not None or i in capture_layer_indices:
            carrier = hy4_hc_post(out, carrier, gate)
            if i in capture_layer_indices:
                hidden_callback(i, carrier if i + 1 == len(model.model.layers) else carrier.clone())
            if layer_probe is not None:
                layer_probe(i, layer, None)
        else:
            pending_out, pending_gate = out, gate
    if pending_out is not None:
        carrier = hy4_hc_post(pending_out, carrier, pending_gate)
    if logit_rows is not None and not logit_rows.numel():
        return None
    if logit_rows is not None:
        carrier = carrier[logit_rows]
    hidden = model.model.norm(model.model.hc_head(carrier))
    return project_lm_head(model.lm_head, hidden, enable_fp32=True)


@dataclass(frozen=True)
class FlashPrefixState:
    length: int
    raw_ids: torch.Tensor
    # Per-layer groups in logical order, independent of the source page allocation.
    groups: dict
    tails: dict


class PagedFlashBatch:
    """Persistent per-rank state. Both phases bind the worker's current MLA pages."""

    def __init__(self, config, kv_stores, group_pages, slots, device):
        from .serving_compressed_indexer import CompressedPool
        from .serving_engram import TokenHistory
        from .weight_map import DSA

        widths = {torch.bfloat16: config.compressed_kv_dim, torch.uint8: FP8_DS_MLA_BYTES_PER_TOKEN}
        if (len(kv_stores) != config.num_hidden_layers or any(
                x.ndim not in (3, 4) or (x.ndim == 4 and x.size(2) != 1)
                or x.shape[-1] != widths.get(x.dtype) or x.dtype != kv_stores[0].dtype
                or not x.is_contiguous() for x in kv_stores)):
            raise ValueError("Invalid Flash MLA pool shape or precision")
        self.kv_stores = kv_stores
        self.pools = {i: CompressedPool(group_pages, slots, device)
                      for i, kind in enumerate(config.layer_types) if kind == DSA}
        self.history = TokenHistory(slots, config.pad_token_id, device)

    def _prefix_pages(self, slot, length, pages):
        if type(length) is not int or length < 0 or not 0 <= slot < len(self.history.host):
            raise ValueError("Invalid Flash prefix slot or token length")
        count = length // 4
        used = tuple(pages[:(count + 63) // 64])
        if (len(used) != (count + 63) // 64 or len(set(used)) != len(used)
                or any(type(p) is not int or not 0 <= p < len(pool.data)
                       for pool in self.pools.values() for p in used)):
            raise ValueError("Invalid compressed prefix page table")
        return [(page, min(64, count - i * 64)) for i, page in enumerate(used)]

    def checkpoint(self, slot, length, group_pages):
        """Export the current accepted boundary. The caller owns the corresponding MLA pages."""
        pages = self._prefix_pages(slot, length, group_pages)
        groups, tails = {}, {}
        for i, pool in self.pools.items():
            pool.publish_pages([p for p, _ in pages])
            tails[i] = pool.tail.checkpoint(slot)
            records = torch.empty((length // 4, 132), dtype=torch.uint8)
            for j, (page, n) in enumerate(pages):
                dst = records[64*j:64*j+n]
                src = pool.host[page]
                dst[:, :128].copy_(src[:128*n].view(n, 128))
                dst[:, 128:].copy_(src[8192:8192+4*n].view(n, 4))
            groups[i] = records
        return FlashPrefixState(length, self.history.host[slot].clone(), groups, tails)

    def restore(self, slot, group_pages, saved):
        """Import host sequence state into a possibly different slot and physical allocation."""
        pages = self._prefix_pages(slot, saved.length, group_pages)
        if (saved.raw_ids.device.type != "cpu" or saved.raw_ids.dtype != torch.int64
                or saved.raw_ids.shape != (2,) or saved.groups.keys() != self.pools.keys()
                or saved.tails.keys() != self.pools.keys()):
            raise ValueError("Invalid Flash prefix history or layer set")
        for i, pool in self.pools.items():
            data, tail = saved.groups[i], saved.tails[i]
            if (data.device.type != "cpu" or data.dtype != torch.uint8
                    or data.shape != (saved.length // 4, 132) or tail.device.type != "cpu"
                    or tail.dtype != torch.float32 or tail.shape != pool.tail.host[:, slot].shape):
                raise ValueError(f"Invalid Flash prefix tensors for DSA layer {i}")
        self.history.restore(slot, saved.raw_ids)
        for i, pool in self.pools.items():
            pool.tail.restore(slot, saved.tails[i])
            for j, (page, n) in enumerate(pages):
                src = saved.groups[i][64*j:64*j+n]
                dst = pool.host[page]
                dst[:128*n].view(n, 128).copy_(src[:, :128])
                dst[8192:8192+4*n].view(n, 4).copy_(src[:, 128:])
                # Boundary copy completes before this pinned staging page may be reused.
                pool.data[page, :128*n].copy_(dst[:128*n])
                pool.data[page, 8192:8192+4*n].copy_(dst[8192:8192+4*n])

    def prefill(self, phase, plan, input_ids, block_table, kv_slots, *, rows_per_rank,
                logit_rows=None, dense_cu_seqlens=None, max_fresh_length=None, offload=None, layer_probe=None,
                capture_layer_indices=(), hidden_callback=None, selection_callback=None):
        if phase.layout.phase != "prefill":
            raise ValueError("Packed prefill requires a prefill phase")
        bounds = [0, *(end for _, end, _, _ in plan.sequences)] if dense_cu_seqlens is not None else None
        rows = {i: plan.bind(pool) for i, pool in self.pools.items()}
        return phase.forward(input_ids, positions=plan.positions, slots=plan.slots,
                             predecessors=plan.predecessors(input_ids, self.history), external=plan.external,
                             kv_stores=self.kv_stores, index_rows=rows, kv_slots=kv_slots,
                             block_table=block_table, rows_per_rank=rows_per_rank, logit_rows=logit_rows,
                             dense_bounds=bounds, dense_cu_seqlens=dense_cu_seqlens,
                             max_fresh_length=max_fresh_length, offload=offload, layer_probe=layer_probe,
                             capture_layer_indices=capture_layer_indices, hidden_callback=hidden_callback,
                             selection_callback=selection_callback)

    def decode(self, phase, *, input_ids, positions, slots, block_table, group_table, kv_slots, regime,
               state_slots=None, host_pages=None, stage_kv_slots=None):
        if phase.layout.phase != "decode":
            raise ValueError("Paged decode requires a decode phase")
        state_slots = slots if state_slots is None else state_slots
        predecessor = self.history.device[state_slots.clamp_min(0).long()].flip(1)
        from .serving_compressed_indexer import prepare_decode_index
        sample_cache = next(iter(self.pools.values())).data.view(-1, 64, 1, 132) if self.pools else None
        dense_rows, scorer = prepare_decode_index(regime, positions, slots, group_table, sample_cache=sample_cache)
        dense_dsa_cached = None
        if dense_rows is not None:
            page_size = self.kv_stores[0].size(1)
            pages = block_table[slots.clamp_min(0).long()[:, None], dense_rows.clamp_min(0).long() // page_size]
            physical = torch.where(dense_rows >= 0, pages * page_size + dense_rows % page_size, -1).int()
            lengths = (physical >= 0).sum(-1, dtype=torch.int32)
            dense_dsa_cached = (physical, lengths)
        rows = {i: pool.bind_decode(positions, slots, group_table, state_slots, dense_rows, scorer)
                for i, pool in self.pools.items()}
        # All DP groups replay the same globally selected bucket.
        tp = phase.layout.attention.group_size
        logits = phase.forward(input_ids, positions=positions, slots=slots, predecessors=predecessor,
                             external=torch.ones_like(predecessor, dtype=torch.bool), kv_stores=self.kv_stores,
                             index_rows=rows, kv_slots=kv_slots, block_table=block_table,
                             rows_per_rank=(len(input_ids) + tp - 1) // tp,
                             dense_dsa_cached=dense_dsa_cached,
                             kv_staging=getattr(self, "decode_kv_staging", None),
                             stage_kv_slots=stage_kv_slots)
        if host_pages is not None:
            self.host_arena.commit_decode(self, input_ids, positions, state_slots, host_pages, group_table,
                                          phase.rank % tp == 0)
        return logits

    def verify(self, phase, *, input_ids, prev_lens, slots, state_slots, block_table, group_table,
               kv_slots, regime):
        """Score six causal inputs per row. Only tentative MLA slots are writable."""
        from .serving_compressed_indexer import prepare_decode_index

        if (phase.layout.phase != "decode" or self.kv_stores[0].dtype != torch.bfloat16
                or input_ids.shape != (len(prev_lens), 6) or kv_slots.shape != input_ids.shape):
            raise ValueError("Flash verify requires BF16 KV and six decode inputs per row")
        steps = torch.arange(6, device=input_ids.device)
        positions = torch.where(kv_slots >= 0, prev_lens[:, None] + steps, -1).flatten().int()
        flat_slots = torch.where(kv_slots >= 0, slots[:, None], -1).flatten().int()
        preds = EngramVerifyTransaction.build_block_predecessors(
            self.history.device, input_ids, slot_indices=state_slots, newest_first=True).reshape(-1, 2)
        external = torch.stack((steps == 0, steps < 2), 1).repeat(len(prev_lens), 1)
        # Score committed groups via the decode kernels. Newly completed groups
        # live only in the layer snapshot until the acceptance decision.
        score_positions = positions if regime == "dense" else torch.minimum(
            positions, prev_lens.int().repeat_interleave(6))
        layers = HyV4FlashDflySpec.dsa_layer_indices
        cache = self.pools[layers[0]].data.view(-1, 64, 1, 132)
        dense, scorer = prepare_decode_index(regime, score_positions, flat_slots, group_table, cache)
        views, hidden, selections = {}, {}, {}
        rows = {i: self.pools[i].bind_verify(positions, prev_lens, state_slots, dense, scorer,
                                           partial(views.__setitem__, i)) for i in layers}
        tp = phase.layout.attention.group_size
        logits = phase.forward(
            input_ids.flatten(), positions=positions, slots=flat_slots, predecessors=preds,
            external=external, kv_stores=self.kv_stores, index_rows=rows, kv_slots=kv_slots.flatten(),
            block_table=block_table, rows_per_rank=(input_ids.numel() + tp - 1) // tp,
            capture_layer_indices=(HyV4FlashDflySpec.anchor_layer,), hidden_callback=hidden.__setitem__,
            selection_callback=selections.__setitem__)
        view = replace(views[layers[0]], **{
            name: torch.cat([getattr(views[i], name) for i in layers])
            for name in ("raw_keys", "prior_tail", "keys", "scales")})
        return logits, hidden, selections, view

    def commit_speculative_verify(self, accepted_counts, *, input_ids, view, slots, group_table,
                                  host_arena, host_page_table):
        """Publish the accepted prefix using the original history for both host and device."""
        CompressedIndexerVerifyTransaction.commit_accepted(
            view, accepted_counts, self.pools, group_table, page_rows=slots)
        if host_arena is not None:  # Only the attention TP leader owns the page write lease.
            HostPagesVerifyCommitter.plan_and_commit_accepted(
                host_arena, view.slots, view.prev_lens, accepted_counts, host_page_table=host_page_table,
                history_buf=self.history.device, verify_token_ids=input_ids, view=view)
        EngramVerifyTransaction.commit_accepted(
            self.history.device, input_ids, accepted_counts, slot_indices=view.slots)
