"""Model-entry attention planning and device-only fixed-schedule refresh."""

import torch

from batchgen.attention.gqa import flashinfer_gqa as fi
from batchgen.models.wrappers import AttnWrapperBase, phase_state

MODULE_CONTRACT = {
    "purpose": "Prepare shared attention plans before model layer loops, preserving device-only verify lengths.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.attention.gqa.flashinfer_gqa", "batchgen.models.wrappers",
        "batchgen.models.wrappers.phase_state",
        "batchgen.attention.mla.flashinfer_decode",
        "batchgen.kv_cache.gpu_paged_kv_manager",
    ),
}


def _cu(lengths):
    values = torch.as_tensor(lengths, dtype=torch.int32, device="cpu")
    return torch.cat((values.new_zeros(1), values.cumsum(0, dtype=torch.int32)))


def prepare_gqa(model, *, device, dtype, batch, query_length, verify_context=None):
    """Prepare one plan per window at the model entry, never at an attention layer."""
    if not fi.is_blackwell() or not model.layers or batch * query_length == 0:
        return
    first = model.layers[0].self_attn
    if not isinstance(first, AttnWrapperBase):
        return
    ps = AttnWrapperBase.current_phase_state()
    previous = ps.flashinfer_plans or {}
    windows = {layer.self_attn.sliding_window for layer in model.layers}
    common = dict(device=device, dtype=dtype, num_q_heads=first.num_heads,
                  num_kv_heads=first.num_kv_heads, softmax_scale=first.scale)
    plans = {}
    if ps.phase == "prefill":
        if not ps.prepack_mode:
            lengths = [query_length] * batch
        else:
            lengths = ps.prepack_seq_lengths
            if lengths is None:
                raise ValueError("Blackwell prefill requires CPU sequence lengths")
        qo = _cu(lengths)
        materialization = ps.prefill_prefix_materialization
        if ps.prefill_pool_batch is not None:
            pool_batch = ps.prefill_pool_batch
            qo = torch.tensor(pool_batch.row_bounds, dtype=torch.int32)
            for window in windows:
                plans[window] = fi.prepare_paged(
                    qo, pool_batch.page_table_cpu, pool_batch.cache_seqlens_cpu,
                    page_size=ps.prefill_pool.page_tokens, head_dim=first.head_dim,
                    sliding_window=window, previous=previous.get(window), **common,
                )
        elif materialization is None:
            for window in windows:
                plans[window] = fi.prepare_ragged(
                    qo, qo, head_dim_qk=first.head_dim, sliding_window=window,
                    previous=previous.get(window), **common,
                )
        else:
            manager = materialization.manager
            table = manager.export_cpu_page_table(ps.cur_batch)
            for window in windows:
                plans[window] = fi.prepare_paged(
                    qo, table, torch.tensor(ps.prepack_full_seq_lengths, dtype=torch.int32),
                    page_size=manager.config.page_size_tokens, head_dim=first.head_dim,
                    sliding_window=window, previous=previous.get(window), **common,
                )
    else:
        manager = ps.gpu_paged_kv_manager if verify_context is None else verify_context.primary
        batch_key = ps.cur_batch if verify_context is None else verify_context.view.plan.batch_key
        table = manager.get_active_page_table(batch_key)
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if table.shape[0] != batch or table.device != device:
            raise ValueError("Blackwell decode page table must match the batch and attention device")
        if verify_context is None:
            live_lengths = ps.cache_seqlens
        else:
            view = verify_context.view
            live_lengths = view.state.cache_seqlens + query_length
        if (live_lengths is None or live_lengths.shape != (batch,)
                or live_lengths.device != device or live_lengths.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Blackwell decode requires integer cache lengths on the attention device")
        # One query per causal row also covers clamped speculative budget tails.
        offsets = torch.arange(1, query_length + 1, dtype=torch.int32, device=device)
        live_lengths = live_lengths[:, None] - query_length + offsets
        if verify_context is not None:
            if (view.write_widths.shape != (batch,) or view.write_widths.device != device
                    or view.write_widths.dtype not in (torch.int32, torch.int64)):
                raise ValueError("Blackwell verify requires integer write widths on the attention device")
            live_lengths = torch.minimum(live_lengths, (view.state.cache_seqlens + view.write_widths)[:, None])
            live_lengths = torch.where(view.write_widths[:, None] > 0, live_lengths, 0)
        live_table = table.repeat_interleave(query_length, 0)
        geometry = dict(page_size=manager.config.page_size_tokens, head_dim=first.head_dim,
                        query_shape=(batch, query_length), **common)
        missing = []
        for window in windows:
            signature = fi.paged_signature(
                num_queries=batch * query_length, num_rows=batch * query_length,
                max_pages=live_table.shape[1], sliding_window=window, **geometry,
            )
            plan = previous.get(window)
            if plan is not None and plan.matches_paged(signature, fixed_schedule=True):
                plans[window] = plan
            else:
                missing.append(window)
        if missing:
            # Host metadata is needed only when the geometry needs a new plan.
            table_cpu = manager.export_cpu_page_table(batch_key).repeat_interleave(query_length, 0)
            if table_cpu.shape != live_table.shape:
                raise ValueError("CPU and device page-table capacities must match")
            offsets_cpu = torch.arange(1, query_length + 1, dtype=torch.int32)
            if verify_context is None:
                if ps.cache_seqlens_cpu is None:
                    raise ValueError("Blackwell decode requires CPU cache lengths when preparing a new plan")
                lengths = torch.tensor(ps.cache_seqlens_cpu, dtype=torch.int32)[:, None] - query_length + offsets_cpu
            else:
                lengths = torch.tensor(view.plan.ctx_upper, dtype=torch.int32)[:, None] + offsets_cpu
                budget = torch.tensor(view.plan.kv_token_budgets, dtype=torch.int32)
                lengths = torch.minimum(lengths, budget[:, None])
            qo = torch.arange(batch * query_length + 1, dtype=torch.int32)
        for window in missing:
            plans[window] = fi.prepare_paged(
                qo, table_cpu, lengths.flatten(), sliding_window=window,
                fixed_schedule=True, **geometry,
            )
        for window in windows:
            plans[window].refresh_paged(live_table, live_lengths.flatten())
    phase_state.bind_step(AttnWrapperBase, flashinfer_plans=plans)


def prepare_mla_prefill(model, *, device, dtype):
    """Prepare the asymmetric dense ragged plan shared by all packed MLA layers."""
    if not fi.is_blackwell() or not model.layers:
        return
    first = model.layers[0].self_attn
    if not isinstance(first, AttnWrapperBase):
        return
    ps = first.phase_state
    if ps.phase != "prefill" or not ps.prepack_mode or ps.prefill_pool_batch is not None:
        return
    if ps.prepack_max_seqlen > model.config.index_topk:
        return
    if ps.prepack_seq_lengths is None:
        raise ValueError("Blackwell MLA prefill requires CPU sequence lengths")
    attn = first.module
    qo = _cu(ps.prepack_seq_lengths)
    plan = fi.prepare_ragged(
        qo, qo, num_q_heads=attn.num_heads, num_kv_heads=attn.num_heads,
        head_dim_qk=attn.qk_nope_head_dim + attn.qk_rope_head_dim,
        head_dim_vo=attn.v_head_dim, softmax_scale=float(attn.softmax_scale),
        dtype=dtype, device=device, previous=(ps.flashinfer_plans or {}).get("dense_mla"),
    )
    phase_state.bind_step(AttnWrapperBase, flashinfer_plans={"dense_mla": plan})


def prepare_decode_graph_plans(attentions, *, batch, max_pages, page_size, device, cache):
    """Create at most one capacity plan per window/bucket before graph capture.

    Single-query rows with split KV disabled have a fixed schedule. Replay
    refreshes only device page metadata, so neither planning nor host copies
    are captured. The graph owner retains every bucket's wrapper and buffers.
    """
    if not fi.is_blackwell():
        return {}
    if batch in cache:
        return cache[batch]
    plans = {}
    table = torch.zeros((batch, max_pages), dtype=torch.int32)
    lengths = torch.full((batch,), max_pages * page_size, dtype=torch.int32)
    qo = torch.arange(batch + 1, dtype=torch.int32)
    for attn in attentions:
        window = attn.sliding_window
        if window in plans:
            continue
        plans[window] = fi.prepare_paged(
            qo, table, lengths, page_size=page_size, num_q_heads=attn.num_heads,
            num_kv_heads=attn.num_kv_heads, head_dim=attn.head_dim,
            dtype=torch.bfloat16, device=device, softmax_scale=attn.scale,
            sliding_window=window,
            fixed_schedule=True,
        )
    cache[batch] = plans
    return plans


def prepare_mla_decode(model, *, device, dtype):
    """Prepare dense MLA LSE once from the step's exact host lengths."""
    if not fi.is_blackwell() or not model.layers:
        return
    first = model.layers[0].self_attn
    if not isinstance(first, AttnWrapperBase):
        return
    ps = first.phase_state
    if ps.phase != "decode" or not ps.cur_batch or ps.max_seqlen > model.config.index_topk:
        return
    if ps.cache_seqlens_cpu is None:
        raise ValueError("Blackwell MLA decode requires CPU cache lengths at the step boundary")
    from batchgen.attention.mla.flashinfer_decode import prepare_mla_decode as prepare

    attn = first.module
    manager = ps.gpu_paged_kv_manager
    plan = prepare(
        manager.export_cpu_page_table(ps.cur_batch), torch.tensor(ps.cache_seqlens_cpu, dtype=torch.int32),
        page_size=manager.config.page_size_tokens, num_heads=attn.num_heads,
        head_dim_ckv=attn.config.kv_lora_rank, head_dim_kpe=attn.qk_rope_head_dim,
        dtype=dtype, device=device, softmax_scale=float(attn.softmax_scale),
        previous=(ps.flashinfer_plans or {}).get("dense_mla_decode"),
    )
    phase_state.bind_step(AttnWrapperBase, flashinfer_plans={"dense_mla_decode": plan})
