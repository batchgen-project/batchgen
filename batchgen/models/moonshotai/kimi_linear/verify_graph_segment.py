"""Capturable Kimi verification body with transaction-independent static inputs."""
from __future__ import annotations

import torch

from batchgen.cuda_graph.graph_manager import TensorSpec
from .block_residual import num_block_residual_columns
from .dsa_decode import dsa_verify_multi_token
from .layer_body import (KimiLayerBodyOps, capture_kimi_hidden,
                         run_kimi_block_residual_layer_body, run_kimi_layer_body)
from .spec_kda_validation import FusedVerifyValidation
from .whole_model_cuda_graph_segments import KimiLinearWholeModelSegment

MODULE_CONTRACT = {
    "purpose": "Capture verify attention and resident MoE without writing live recurrent state.",
    "state_lifetime": "phase",
    "owned_mutable_state": ("KimiVerifyGraphSegment.contexts", "KimiVerifyGraphSegment.banks"),
    "allowed_collaborators": (
        "batchgen.cuda_graph.graph_manager", "batchgen.models.moonshotai.kimi_linear.block_residual",
        "batchgen.models.moonshotai.kimi_linear.dsa_decode",
        "batchgen.models.moonshotai.kimi_linear.layer_body",
        "batchgen.models.moonshotai.kimi_linear.spec_kda_validation",
        "batchgen.models.moonshotai.kimi_linear.whole_model_cuda_graph_segments",
    ),
}


class KimiVerifyGraphSegment:
    def __init__(self, runner, context_factory):
        self.runner = runner
        self.context_factory = context_factory
        self.contexts, self.banks, self.maps, self.captures = {}, {}, {}, {}
        self.device = runner.device
        self.tp_size, self.tp_rank = runner.tp_size, runner.tp_rank

    def get_static_input_specs(self, bucket_size):
        r = self.runner
        return {"inputs_embeds": TensorSpec(("batch_size", r.width, r.hidden_size), r.dtype)}

    def setup_static_buffers(self, bucket_size):
        r, b = self.runner, bucket_size
        if b in self.contexts:
            return
        metadata = {}
        shared = {}
        for layer, inputs in r.metadata.items():
            row = dict(inputs)
            row.pop("writer_capture", None)
            for key in ("start_positions", "valid_token_widths", "page_table", "aux_page_table"):
                source = inputs[key]
                identity = (key, source.untyped_storage()._cdata, source.shape[1:], source.dtype)
                if identity not in shared:
                    shared[identity] = source.new_zeros((b, *source.shape[1:]))
                row[key] = shared[identity]
            row["num_valid_sequences"] = r.num_valid_sequences
            row["kv_writer"] = None
            metadata[layer] = row
        slots = torch.full((b,), r.scratch_slot, dtype=torch.int64, device=r.device)
        ctx = self.context_factory(r.owner, r.owner.kda_state_manager, slots, b, r.width,
                                   "checkpoint", metadata, dsa_verify_multi_token,
                                   torch.zeros(b, dtype=torch.int32, device=r.device), lease=False)
        ctx.require_fused = True
        ctx._fused_work = tuple(t[:b] for t in r.work)
        ctx._fused_pool_geometry = tuple((p[0].shape, p.dtype, p.device) for p in r.pools)
        ctx._clamped_slots = ctx.slots
        ctx._work_slots = torch.full((b,), -1, dtype=torch.int32, device=r.device)
        ctx._validation = FusedVerifyValidation(ctx.workspace, r.pools, b, r.width)
        ctx._validation.check_sources(ctx._fused_work)
        self.contexts[b] = ctx
        # Reuse the decode driver's balanced TP maps, with flattened verify rows.
        self.maps[b] = KimiLinearWholeModelSegment._make_bucket_maps(self, b * r.width)
        model = r.owner.model.model
        columns = (num_block_residual_columns(len(model.layers), model.config.attn_res_block_size)
                   if model.use_attn_residuals else 0)
        self.banks[b] = torch.empty((b * r.width, columns, r.hidden_size), dtype=r.dtype, device=r.device)
        self.captures[b] = {i: torch.empty((b, r.width, r.hidden_size), dtype=r.dtype, device=r.device)
                            for i in r.capture_spec.target_layer_ids}

    def prepare(self, bucket, context):
        r, batch = self.runner, context.batch
        ctx = self.contexts[bucket]
        torch._assert_async(
            ((context.slots >= -1) & (context.slots < r.pools[0].shape[1])).all(),
            "verify state slot out of range (-1 is padding)")
        ctx.slots.fill_(r.scratch_slot)
        ctx.slots[:batch].copy_(context.slots)
        # Inactive transaction rows may use -1; never use it as index_select input.
        ctx.slots[:batch].clamp_(min=0)
        ctx._work_slots.fill_(-1)
        ctx._work_slots[:batch].copy_(torch.where(
            context.slots >= 0, r.work_rows[:batch], -1))
        ctx.valid_token_widths.zero_()
        if context.valid_token_widths is None:
            ctx.valid_token_widths[:batch].fill_(context.width)
        else:
            ctx.valid_token_widths[:batch].copy_(context.valid_token_widths.clamp(max=context.width))
        r.num_valid_sequences.fill_(batch)
        copied = set()
        for layer, inputs in ctx.mla_inputs.items():
            live = context.mla_inputs[layer]
            for key in ("start_positions", "valid_token_widths", "page_table", "aux_page_table"):
                target = inputs[key]
                if id(target) in copied:
                    continue
                copied.add(id(target))
                target.zero_()
                if key == "valid_token_widths":
                    if live.get(key) is None:
                        target[:batch].fill_(context.width)
                    else:
                        target[:batch].copy_(live[key].clamp(max=context.width))
                else:
                    source = live[key]
                    if target.ndim == 2:
                        target[:batch, :source.shape[1]].copy_(source)
                    else:
                        target[:batch].copy_(source)

    def forward(self, *, inputs_embeds):
        r, model = self.runner, self.runner.owner.model.model
        b, width, hidden = inputs_embeds.shape
        ctx, maps = self.contexts[b], self.maps[b]
        valid = r.work_rows[:b] < r.num_valid_sequences
        states = inputs_embeds * valid[:, None, None].to(inputs_embeds.dtype)
        selector = (r.num_valid_sequences * width).long()
        padded_map = maps.padded_indices.index_select(0, selector).squeeze(0)
        padded_valid = maps.padded_valid.index_select(0, selector).squeeze(0)[:, None]
        original = maps.original_indices.index_select(0, selector).squeeze(0)
        original_valid = maps.original_valid.index_select(0, selector).squeeze(0)[:, None]
        local_count = maps.local_counts.index_select(0, selector)
        bank = self.banks[b][:, :0]

        def append_boundary(prefix, active):
            column = active.shape[1]
            self.banks[b][:, column].copy_(prefix)
            return self.banks[b][:, :column + 1]

        def attention(layer, normed):
            if layer.is_linear_attn:
                return ctx.attention(layer, normed), {}
            attn = getattr(layer.self_attn, "module", layer.self_attn)
            step = dsa_verify_multi_token(attn, normed, layer_idx=layer.layer_idx,
                                         **ctx.mla_inputs[layer.layer_idx])
            pos = r.kv_positions[layer.layer_idx]
            r.attention_staging[pos, :b].copy_(step.attn_output)
            for dest, source in zip(r.staging, (step.k_tensor, step.index_k_fp8, step.index_scales)):
                dest[pos, :b].copy_(source)
            return step.attn_output, {}

        def ffn(layer, normed):
            moe = r.moe_segments.get(layer.layer_idx)
            if moe is None:
                return layer._run_ffn(normed)
            padded = normed.reshape(b * width, hidden).index_select(0, padded_map)
            padded = torch.where(padded_valid, padded, 0)
            local = padded.narrow(0, r.tp_rank * maps.local_bucket, maps.local_bucket)
            result = moe.forward(padded=padded, local=local, num_valid_tokens=local_count)["moe_output"]
            result = torch.where(original_valid, result.index_select(0, original), 0)
            return result.view(b, width, hidden)

        for layer in model.layers:
            ops = KimiLayerBodyOps(attn=lambda x, layer=layer: attention(layer, x),
                                   ffn=lambda x, layer=layer: ffn(layer, x))
            if model.use_attn_residuals:
                ops.append_boundary = append_boundary
                output = run_kimi_block_residual_layer_body(
                    layer=layer, ops=ops, hidden_states=states, block_residual=bank)
                bank = output["block_residual"]
            else:
                output = run_kimi_layer_body(layer=layer, ops=ops, hidden_states=states)
            states = output["hidden"]
            if layer.layer_idx in self.captures[b]:
                capture_kimi_hidden(states, bank if model.use_attn_residuals else None,
                                    next_layer=(model.layers[layer.layer_idx + 1]
                                                if r.capture_spec.stream_kind == "attn_res" else None),
                                    stream_kind=r.capture_spec.stream_kind,
                                    buffer=self.captures[b][layer.layer_idx])
        if model.use_attn_residuals:
            states = model._apply_output_attn_res(states.reshape(-1, hidden), bank).view(b, width, hidden)
        result = {"hidden_states": model.norm(states) * valid[:, None, None].to(states.dtype)}
        for layer, tensor in self.captures[b].items():
            result[f"hidden_layer_{layer}"] = tensor
        return result
