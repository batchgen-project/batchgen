"""Tensor-only chain acceptance with FP32 rejection probabilities."""

from __future__ import annotations

import torch

from batchgen.contracts.spec_algorithm import SpecAcceptResult

MODULE_CONTRACT = {
    "purpose": "Accept speculative chains and clamp EOS, budget and finished rows on device.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": ("batchgen.contracts.spec_algorithm",),
}


def assert_valid_logits(logits, active_mask=None):
    """Reject corrupt active rows on device, allowing finite/-inf mixtures."""
    if logits.numel() == 0:
        return
    active = (
        torch.ones(logits.shape[:-1], dtype=torch.bool, device=logits.device)
        if active_mask is None else active_mask
    )
    torch._assert_async(
        (~(active & torch.isnan(logits).any(dim=-1))).all(),
        "active logits contain NaN",
    )
    torch._assert_async(
        (~(active & torch.isposinf(logits).any(dim=-1))).all(),
        "active logits contain +inf",
    )
    torch._assert_async(
        (~(active & (~torch.isfinite(logits)).all(dim=-1))).all(),
        "active logits must contain at least one finite value",
    )


def _validate_chain(draft_tokens, targets, row_finished_mask, remaining_budget):
    if draft_tokens.ndim != 2 or draft_tokens.dtype != torch.int64:
        raise ValueError("draft_tokens must be int64 [B, K]")
    b, k = draft_tokens.shape
    if (
        targets.ndim != 3
        or targets.shape[:2] != (b, k + 1)
        or targets.shape[2] == 0
    ):
        raise ValueError("target scores must have shape [B, K+1, vocab]")
    if not targets.is_floating_point():
        raise ValueError("target scores must be floating point")
    if row_finished_mask.shape != (b,) or row_finished_mask.dtype != torch.bool:
        raise ValueError("row_finished_mask must be bool [B]")
    if remaining_budget.shape != (b,) or remaining_budget.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("remaining_budget must be an integer [B] tensor")
    if any(
        t.device != draft_tokens.device
        for t in (targets, row_finished_mask, remaining_budget)
    ):
        raise ValueError("all acceptance tensors must share a device")
    torch._assert_async(
        ((draft_tokens >= 0) & (draft_tokens < targets.shape[2])).all(),
        "invalid draft token",
    )
    torch._assert_async(
        (remaining_budget >= 0).all(), "negative remaining budget"
    )


def eos_matches(tokens, eos_token_ids, eos_enabled=None):
    """Compare resident IDs or host integer constants without a blocking H2D copy."""
    if isinstance(eos_token_ids, torch.Tensor):
        if (
            eos_token_ids.dtype != torch.int64
            or eos_token_ids.device != tokens.device
        ):
            raise ValueError("EOS tensor must be int64 on the token device")
        torch._assert_async((eos_token_ids >= 0).all(), "negative EOS token")
        matches = (tokens[..., None] == eos_token_ids.reshape(-1)).any(dim=-1)
        return matches if eos_enabled is None else matches & eos_enabled[:, None]
    ids = () if eos_token_ids is None else eos_token_ids
    if type(ids) is int:
        ids = (ids,)
    if not isinstance(ids, (tuple, list)) or any(
        type(t) is not int or t < 0 for t in ids
    ):
        raise ValueError("EOS IDs must be non-negative integers")
    matches = torch.zeros_like(tokens, dtype=torch.bool)
    for token in ids:
        matches = matches | (tokens == token)
    return matches if eos_enabled is None else matches & eos_enabled[:, None]


def clamp_chain(
    tokens, counts, *, row_finished_mask, remaining_budget, eos_token_ids=None, eos_enabled=None
):
    """Clamp a dense chain; padded tokens are always -1 and counts are int64."""
    positions = torch.arange(tokens.shape[1], device=tokens.device)[None, :]
    counts = torch.minimum(counts, remaining_budget.to(torch.int64))
    counts = torch.where(row_finished_mask, 0, counts)
    if eos_token_ids is not None:
        matches = eos_matches(tokens, eos_token_ids, eos_enabled)
        first_eos = torch.where(matches, positions + 1, tokens.shape[1]).amin(
            dim=1
        )
        counts = torch.minimum(counts, first_eos)
    return SpecAcceptResult(
        torch.where(positions < counts[:, None], tokens, -1), counts
    )


def greedy_chain_accept(
    draft_tokens,
    target_logits,
    *,
    row_finished_mask,
    remaining_budget,
    eos_token_ids=None,
    eos_enabled=None,
) -> SpecAcceptResult:
    """Accept the matching prefix and one target token, including when K is zero."""
    _validate_chain(
        draft_tokens, target_logits, row_finished_mask, remaining_budget
    )
    positions = torch.arange(target_logits.shape[1], device=target_logits.device)[None, :]
    active = (~row_finished_mask)[:, None] & (
        positions < remaining_budget.to(torch.int64)[:, None]
    )
    assert_valid_logits(target_logits, active_mask=active)
    target_tokens = target_logits.argmax(dim=-1)
    prefix = (
        (draft_tokens == target_tokens[:, :-1]).to(torch.int64).cumprod(dim=1)
    )
    counts = prefix.sum(dim=1) + 1
    # Every accepted draft equals the corresponding target token. Keeping the
    # complete target row also makes the full-acceptance bonus index valid.
    return clamp_chain(
        target_tokens,
        counts,
        row_finished_mask=row_finished_mask,
        remaining_budget=remaining_budget,
        eos_token_ids=eos_token_ids,
        eos_enabled=eos_enabled,
    )


def _normalize_probs(probs):
    probs = probs.to(torch.float32)
    torch._assert_async(
        (torch.isfinite(probs) & (probs >= 0)).all(), "invalid probability"
    )
    mass = probs.sum(dim=-1, keepdim=True)
    torch._assert_async(
        ((mass > 0) & torch.isfinite(mass)).all(), "invalid probability mass"
    )
    return probs / mass


def stochastic_chain_accept(
    draft_tokens,
    draft_probs,
    target_probs,
    *,
    uniform_samples,
    row_finished_mask,
    remaining_budget,
    eos_token_ids=None,
    eos_enabled=None,
) -> SpecAcceptResult:
    """Leviathan/Chen rejection sampling with one residual/bonus draw per row.

    Probabilities are [B, K, V] and [B, K+1, V], normalized in FP32.
    uniform_samples is [B, K+1]: K independent acceptance draws followed by
    an independent categorical draw. Draft tokens must have been drawn from
    draft_probs. At the first rejection j, draw from (p_j-q_j)+; after full
    acceptance draw from p_K. Only the selected residual is normalized;
    accepted positions with a zero-mass residual are never sampled.
    """
    _validate_chain(
        draft_tokens, target_probs, row_finished_mask, remaining_budget
    )
    b, k = draft_tokens.shape
    if (
        draft_probs.shape != (b, k, target_probs.shape[2])
        or not draft_probs.is_floating_point()
    ):
        raise ValueError("draft_probs must be floating point [B, K, vocab]")
    if (
        uniform_samples.shape != (b, k + 1)
        or not uniform_samples.is_floating_point()
    ):
        raise ValueError("uniform_samples must be floating point [B, K+1]")
    if any(
        t.device != draft_tokens.device for t in (draft_probs, uniform_samples)
    ):
        raise ValueError("sampling tensors must share a device")
    torch._assert_async(
        ((uniform_samples >= 0) & (uniform_samples < 1)).all(),
        "uniform draws must be in [0, 1)",
    )
    p, q = _normalize_probs(target_probs), _normalize_probs(draft_probs)
    q_token = q.gather(2, draft_tokens[..., None]).squeeze(-1)
    p_token = p[:, :-1].gather(2, draft_tokens[..., None]).squeeze(-1)
    torch._assert_async(
        (q_token > 0).all(), "draft token has zero proposal probability"
    )
    accepted = uniform_samples[:, :k] < (p_token / q_token).clamp_max(1)
    prefix_len = accepted.to(torch.int64).cumprod(dim=1).sum(dim=1)
    row = torch.arange(b, device=draft_tokens.device)
    padded_q = torch.cat((q, torch.zeros_like(p[:, :1])), dim=1)
    residual = (p[row, prefix_len] - padded_q[row, prefix_len]).clamp_min(0)
    mass = residual.sum(dim=-1, keepdim=True)
    torch._assert_async(
        (mass > 0).all(), "selected residual has zero probability mass"
    )
    cdf = (residual / mass).cumsum(dim=-1)
    # Scale the draw by the actual final CDF to absorb FP32 summation rounding.
    draw = uniform_samples[:, -1:] * cdf[:, -1:]
    bonus = (cdf <= draw).sum(dim=-1).clamp_max(p.shape[-1] - 1)
    tokens = torch.cat(
        (
            draft_tokens,
            torch.zeros((b, 1), dtype=torch.int64, device=draft_tokens.device),
        ),
        dim=1,
    )
    tokens = tokens.scatter(1, prefix_len[:, None], bonus[:, None])
    return clamp_chain(
        tokens,
        prefix_len + 1,
        row_finished_mask=row_finished_mask,
        remaining_budget=remaining_budget,
        eos_token_ids=eos_token_ids,
        eos_enabled=eos_enabled,
    )
