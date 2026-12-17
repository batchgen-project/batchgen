"""Flash MLA projections, absorbed attention and dense prefill."""
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from .layers import apply_rope_interleaved


def _project(x, projection, out=None):
    """Run a serving projection at its bound precision."""
    if not isinstance(projection, torch.nn.Linear) and callable(projection):
        res = projection(x)
        if out is not None:
            out.copy_(res)
            return out
        return res
    weight = projection.weight
    if weight.dtype == torch.float8_e4m3fn:
        raise ValueError("HY4 FP8 projection is missing weight_scale_inv")
    if out is None:
        return F.linear(x, weight)
    return torch.matmul(x, weight.t(), out=out)


def bind_absorbed_kv_weights(module) -> None:
    """Pre-split ``kv_b_proj.weight`` into contiguous ``(w_uk, w_uv)`` for cuBLAS bmm."""
    w = module.kv_b_proj.weight.data
    h_local = module.num_heads
    nope = module.qk_nope_head_dim
    v_dim = module.v_head_dim
    lora = module.config.kv_lora_rank
    view = w.view(h_local, nope + v_dim, lora)
    module._w_uk = view[:, :nope, :].contiguous()
    module._w_uv_t = view[:, nope:, :].transpose(1, 2).contiguous()  # [H_local, lora, v_dim]


def _reduce_tp(module, tensor: torch.Tensor, tp_comm=None) -> torch.Tensor:
    tp_size = int(getattr(module, "attn_tp_size", 1))
    if tp_size > 1:
        if tp_comm is not None:
            from torch.distributed import ReduceOp

            with tp_comm.change_state(enable=True):
                tp_comm.all_reduce(tensor, op=ReduceOp.SUM)
        else:
            import torch.distributed as dist

            dist.all_reduce(tensor, group=module.attn_tp_group)
    return tensor


def project_mla_2d(
    module,
    hidden_2d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project 2-D ``[N, H]`` tokens to ``(q_a_norm, q_nope, q_rope, new_kv_576)``."""
    return _project_mla_from_raw(
        module, hidden_2d, F.linear(hidden_2d, module.q_a_proj.weight),
        F.linear(hidden_2d, module.kv_a_proj_with_mqa.weight), cos, sin,
    )


def _project_mla_from_raw(module, hidden_2d, q_a_raw, kv_a_raw, cos, sin):
    n = hidden_2d.shape[0]
    q_a_norm = module.q_a_layernorm(q_a_raw)
    q = module.q_b_proj(q_a_norm).view(
        n, module.num_heads, module.q_head_dim
    )
    q_nope = q[:, :, : module.qk_nope_head_dim]
    q_rope_in = q[:, :, module.qk_nope_head_dim :]

    kv_lora = module.config.kv_lora_rank
    half_rope = module.qk_rope_head_dim // 2
    if (
        hidden_2d.is_cuda
        and hidden_2d.dtype in (torch.bfloat16, torch.float16)
        and (kv_lora & (kv_lora - 1)) == 0
        and (half_rope & (half_rope - 1)) == 0
    ):
        from .fused_ops import (
            fused_interleaved_rope_q_and_kv,
        )

        q_rope, new_kv = fused_interleaved_rope_q_and_kv(
            q_rope_in,
            kv_a_raw,
            module.kv_a_layernorm.weight,
            cos,
            sin,
            module.kv_a_layernorm.variance_epsilon,
        )
        return q_a_norm, q_nope, q_rope, new_kv

    q_rope = apply_rope_interleaved(
        q_rope_in.transpose(0, 1), cos, sin
    ).transpose(0, 1).contiguous()
    kv_a, k_rope = torch.split(
        kv_a_raw,
        [kv_lora, module.qk_rope_head_dim],
        dim=-1,
    )
    c_kv = module.kv_a_layernorm(kv_a)
    k_rope = apply_rope_interleaved(k_rope.unsqueeze(0), cos, sin).squeeze(0)
    new_kv = torch.cat((c_kv, k_rope), dim=-1).contiguous()
    return q_a_norm, q_nope, q_rope, new_kv


def absorb_q(module, q_nope: torch.Tensor) -> torch.Tensor:
    """``q_nope [N, H_local, 192]`` -> ``q_absorbed [N, H_local, 512]``."""
    w_uk = getattr(module, "_w_uk", None)
    if w_uk is None:
        bind_absorbed_kv_weights(module)
        w_uk = module._w_uk
    # [H_local, N, 192] @ [H_local, 192, 512] -> [H_local, N, 512] -> [N, H_local, 512]
    return torch.bmm(q_nope.transpose(0, 1), w_uk).transpose(0, 1).contiguous()


def finish_absorbed_with_sink(
    module,
    o_latent: torch.Tensor,
    lse: Optional[torch.Tensor],
    hidden_2d: torch.Tensor,
    *,
    gate_logits=None,
    tp_comm=None,
    tp_allreduce_fn=None,
    out_buf=None,
    sink_applied: bool = False,
) -> torch.Tensor:
    """Out-absorb ``o_latent``, apply FP32 learnable sink + sigmoid gate, ``o_proj``, TP reduce.

    Args:
        o_latent: ``[N, 1, H_local, 512]`` or ``[N, H_local, 512]`` absorbed MLA output.
        lse: natural-log softmax LSE from FlashMLA or FA3, shaped ``[N, H_local, 1]``,
            ``[N, H_local]``, or ``[H_local, N]`` (caller normalizes to ``[N, H_local]``).
            May be ``None`` only when ``sink_applied=True`` (kernel applied sink natively).
        hidden_2d: ``[N, hidden]`` pre-attention normalized hidden states.
        gate_logits: optional precomputed linear-gate projection, before sigmoid.
        tp_allreduce_fn: optional callable reducing and returning the output tensor.
        out_buf: optional ``[N, hidden]`` projection destination, used without a copy.
        sink_applied: True when the attention kernel already applied ``learnable_sink_param``.
    """
    n = hidden_2d.shape[0]
    h_local = module.num_heads
    if o_latent.ndim == 4:
        o_latent = o_latent.squeeze(1)
    w_uv_t = getattr(module, "_w_uv_t", None)
    if w_uv_t is None:
        bind_absorbed_kv_weights(module)
        w_uv_t = module._w_uv_t

    # [H_local, N, 512] @ [H_local, 512, 256] -> [N, H_local, 256]
    o_v = torch.bmm(o_latent.transpose(0, 1), w_uv_t).transpose(0, 1)
    del o_latent

    if gate_logits is None:
        if getattr(module, "linear_gate", None) is None:
            raise ValueError("HY4 attention requires linear_gate or precomputed gate_logits")
        gate_logits = _project(hidden_2d, module.linear_gate)
    if sink_applied:
        if o_v.is_cuda and o_v.dtype in (torch.bfloat16, torch.float16):
            from .fused_ops import fused_sigmoid_gate

            gated = fused_sigmoid_gate(o_v, gate_logits)
        else:
            gate = torch.sigmoid(gate_logits.float()).view(n, h_local, module.v_head_dim)
            gated = (o_v.float() * gate).to(hidden_2d.dtype).reshape(n, h_local * module.v_head_dim)
            del gate
        del o_v, gate_logits
    else:
        if lse is None:
            raise ValueError("HY4 attention requires LSE when sink_applied=False")
        lse_nh = _normalize_lse_nh(lse, n, h_local)
        if o_v.is_cuda and o_v.dtype in (torch.bfloat16, torch.float16):
            from .fused_ops import fused_sink_sigmoid_gate

            gated = fused_sink_sigmoid_gate(
                o_v, lse_nh, module.learnable_sink_param, gate_logits
            )
        else:
            sink = module.learnable_sink_param.float().view(1, h_local, 1)
            sink_scale = torch.sigmoid(lse_nh.unsqueeze(-1) - sink)
            gate = torch.sigmoid(gate_logits.float()).view(
                n, h_local, module.v_head_dim
            )
            gated = (o_v.float() * sink_scale * gate).to(hidden_2d.dtype).reshape(
                n, h_local * module.v_head_dim
            )
        del o_v, gate_logits, lse_nh
    if out_buf is None:
        out = _project(gated, module.o_proj)
    else:
        expected = (n, module.o_proj.weight.shape[0])
        if (out_buf.shape != expected or out_buf.dtype != gated.dtype
                or out_buf.device != gated.device):
            raise ValueError("HY4 attention out_buf has incompatible shape, dtype or device")
        out = _project(gated, module.o_proj, out=out_buf)
    del gated
    if tp_allreduce_fn is not None:
        return tp_allreduce_fn(out)
    return _reduce_tp(module, out, tp_comm=tp_comm)


def _normalize_lse_nh(
    lse: torch.Tensor, n: int, h_local: int, *, layout: str = "nh"
) -> torch.Tensor:
    """Normalize FlashMLA / FA3 natural-log LSE to FP32 ``[N, H_local]``.

    ``layout`` disambiguates 2-D ``[N, H_local]`` vs ``[H_local, N]`` when
    ``n == h_local`` (e.g. ``B = H_local = 8`` under TP=8): FA3 varlen returns
    ``[H_local, total_q]`` (``layout="hn"``), whereas FlashMLA / FA3 kvcache
    return 3-D ``[B, H_local, 1]`` (or ``[B, 1, H_local]``).
    """
    t = lse.float()
    if t.ndim == 3:
        if t.shape == (n, h_local, 1):
            return t.squeeze(-1)
        if t.shape == (n, 1, h_local):
            return t.squeeze(1)
    if t.ndim == 2:
        if layout == "hn":
            if t.shape == (h_local, n):
                return t.transpose(0, 1)
        elif layout == "nh":
            if t.shape == (n, h_local):
                return t
        else:
            raise ValueError(f"HY4 serving attention: unknown LSE layout {layout!r}")
    raise ValueError(
        f"HY4 serving attention: unexpected LSE shape {tuple(lse.shape)} "
        f"for N={n}, H_local={h_local}, layout={layout!r}"
    )


def finish_dense_with_sink(
    module,
    o_v: torch.Tensor,
    lse: torch.Tensor,
    hidden_2d: torch.Tensor,
    *,
    lse_layout: str = "hn",
    tp_comm=None,
) -> torch.Tensor:
    """Apply FP32 learnable sink + pre-``o_proj`` sigmoid gate on uncompressed ``o_v [N, H_local, 256]``."""
    n = hidden_2d.shape[0]
    h_local = module.num_heads
    lse_nh = _normalize_lse_nh(lse, n, h_local, layout=lse_layout)
    gate_logits = _project(hidden_2d, module.linear_gate)
    if o_v.is_cuda and o_v.dtype in (torch.bfloat16, torch.float16):
        from .fused_ops import fused_sink_sigmoid_gate

        gated = fused_sink_sigmoid_gate(
            o_v, lse_nh, module.learnable_sink_param, gate_logits
        )
    else:
        sink = module.learnable_sink_param.float().view(1, h_local, 1)
        sink_scale = torch.sigmoid(lse_nh.unsqueeze(-1) - sink)
        gate = torch.sigmoid(gate_logits.float()).view(
            n, h_local, module.v_head_dim
        )
        gated = (o_v.float() * sink_scale * gate).to(hidden_2d.dtype).reshape(
            n, h_local * module.v_head_dim
        )
    del o_v, gate_logits, lse_nh
    out = _project(gated, module.o_proj)
    del gated
    return _reduce_tp(module, out, tp_comm=tp_comm)


def prefill_dense_varlen_mla(
    module,
    hidden_2d: torch.Tensor,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    new_kv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    *,
    sliding_window: Optional[int] = None,
    flashinfer_plan=None,
) -> torch.Tensor:
    """Packed causal prefill via FlashInfer (including SWA) or full-context FA3."""
    from batchgen.ops.attention.gqa.flashinfer_gqa import (
        is_blackwell,
        prepare_ragged,
        ragged_attention,
    )

    blackwell = is_blackwell()
    if not blackwell and sliding_window is not None and max_seqlen > sliding_window:
        raise ValueError("HY4 dense FA3 prefill cannot enforce sliding_window")

    t = hidden_2d.shape[0]
    h_local = module.num_heads
    lora = module.config.kv_lora_rank
    c_kv, k_rope = torch.split(new_kv, [lora, module.qk_rope_head_dim], dim=-1)
    kv_b = F.linear(c_kv, module.kv_b_proj.weight).view(
        t, h_local, module.qk_nope_head_dim + module.v_head_dim
    )
    k_nope, v = torch.split(kv_b, [module.qk_nope_head_dim, module.v_head_dim], dim=-1)
    q = torch.cat((q_nope, q_rope), dim=-1).contiguous()
    k = torch.cat(
        (k_nope, k_rope.unsqueeze(1).expand(t, h_local, module.qk_rope_head_dim)),
        dim=-1,
    ).contiguous()
    v = v.contiguous()
    if blackwell:
        if flashinfer_plan is None:
            cu_cpu = cu_seqlens.detach().cpu().to(torch.int32)
            flashinfer_plan = prepare_ragged(
                cu_cpu,
                cu_cpu,
                num_q_heads=h_local,
                num_kv_heads=h_local,
                head_dim_qk=q.shape[-1],
                head_dim_vo=v.shape[-1],
                dtype=q.dtype,
                device=q.device,
                softmax_scale=float(module.softmax_scale),
                sliding_window=sliding_window,
            )
        out, lse = ragged_attention(
            q, k, v, flashinfer_plan=flashinfer_plan,
            softmax_scale=float(module.softmax_scale), sliding_window=sliding_window, return_lse=True,
        )
    else:
        from flash_attn_interface import _flash_attn_forward

        out, lse, *_ = _flash_attn_forward(
            q=q,
            k=k,
            v=v,
            k_new=None,
            v_new=None,
            qv=None,
            out=None,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            cu_seqlens_k_new=None,
            seqused_q=None,
            seqused_k=None,
            max_seqlen_q=int(max_seqlen),
            max_seqlen_k=int(max_seqlen),
            page_table=None,
            kv_batch_idx=None,
            leftpad_k=None,
            rotary_cos=None,
            rotary_sin=None,
            seqlens_rotary=None,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            softmax_scale=float(module.softmax_scale),
            causal=True,
        )
    return finish_dense_with_sink(module, out, lse, hidden_2d)
