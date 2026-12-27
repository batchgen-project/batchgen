"""Token sampling utilities for batch inference.

Supports per-sequence sampling parameters via [B] tensors for temperature,
top_p, and top_k. Scalar params are auto-broadcast for backward compatibility.
"""

import logging
import math
from dataclasses import dataclass, field
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

MODULE_CONTRACT = {
	"purpose": "Resolve request sampling parameters and compute filtered FP32 token distributions.",
	"state_lifetime": "process",
	"owned_mutable_state": ("SAMPLED_DRAW_SYNC_FREE",),
	"allowed_collaborators": ("batchgen.ops.moe.routing",),
}

MAX_SAMPLING_TOP_K = (1 << 63) - 1


def resolve_request_sampling_params(sequences):
	"""Validate request values and return host lists in sequence order.

	Only absent/None fields use defaults; zero top-p keeps the top token.
	Nonpositive top-k disables filtering, and positive values fit int64.
	This resolver uses no tensor operations or device readbacks.
	"""
	temperatures, top_ps, top_ks = [], [], []
	for seq in sequences:
		p = getattr(seq, "sampling_params", None) or {}
		raw_t, raw_p, raw_k = p.get("temperature"), p.get("top_p"), p.get("top_k")
		try:
			if raw_t is not None and (isinstance(raw_t, bool) or not isinstance(raw_t, (int, float))):
				raise ValueError("temperature must be a number")
			if raw_p is not None and (isinstance(raw_p, bool) or not isinstance(raw_p, (int, float))):
				raise ValueError("top_p must be a number")
			if raw_k is not None and type(raw_k) is not int:
				raise ValueError("top_k must be an integer")
			t = 0.0 if raw_t is None else float(raw_t)
			tp = 1.0 if raw_p is None else float(raw_p)
			if not math.isfinite(t) or t < 0.0 or not math.isfinite(tp) or not 0.0 <= tp <= 1.0:
				raise ValueError("temperature or top_p is outside its range")
		except (TypeError, ValueError, OverflowError) as exc:
			raise ValueError("invalid per-request sampling parameters") from exc
		temperatures.append(t)
		top_ps.append(tp)
		top_ks.append(0 if raw_k is None or raw_k <= 0 else min(raw_k, MAX_SAMPLING_TOP_K))
	return temperatures, top_ps, top_ks


class SamplingResidencyError(RuntimeError):
	"""Base class for resident-sampling-tensor failures."""


class SamplingResidencyShapeError(SamplingResidencyError):
	"""The decode batch, its sequences and the logits disagree on row count."""


class SamplingResidencyRowError(SamplingResidencyError):
	"""A decode row did not resolve to a sequence.

	``batch`` and ``_local_to_uuid_map`` disagree. Before residency this
	resolved to an empty parameter dict and therefore to temperature 0, which
	silently forced that row to greedy decoding.
	"""


class SamplingResidencyStaleError(SamplingResidencyError):
	"""A resident value no longer matches the value its sequence carries."""


class SamplingRowIndexError(SamplingResidencyError):
	"""A mixed greedy/sampling batch lacks valid per-batch row index tensors.

	The host-decided path in ``sample_tokens`` splits a mixed batch with
	device index tensors built once per row-set change, never with a
	per-step boolean mask (whose ``nonzero`` blocks the host until the device
	catches up). A mixed batch that reaches it without those tensors -- or
	with tensors that do not partition the batch -- has no correct sync-free
	answer, so it is refused rather than silently falling back to the mask.
	"""


@dataclass(frozen=True)
class SamplingHostDecisions:
	"""Branch decisions ``sample_tokens`` would otherwise read back from device.

	Every field is derived from the parameter values supplied to the sampler.
	Floating parameters are retained in FP32, independently of logits dtype.

	``greedy_rows`` / ``sampling_rows`` are the ascending row ids of the two
	halves of the split, i.e. exactly the rows ``greedy_mask`` /
	``sampling_mask`` would select, in the order boolean indexing would
	gather them. They partition ``range(n)``.

	``greedy_index`` / ``sampling_index`` are the same row ids as int64 device
	tensors. They are only needed -- and only required -- when the batch is
	**mixed** (``any_greedy and any_sampling``): a uniform batch needs no
	split at all. They are built once per row-set change (by
	``DecodeSamplingResidency`` through pinned staging, or by
	``attach_row_index`` off the step path), never per step. They are excluded
	from equality so two decisions compare by their host values only.
	"""

	n: int
	any_greedy: bool
	any_sampling: bool
	max_top_k: int
	needs_top_p: bool
	greedy_rows: Tuple[int, ...] = ()
	sampling_rows: Tuple[int, ...] = ()
	greedy_index: Optional[torch.Tensor] = field(default=None, compare=False, repr=False)
	sampling_index: Optional[torch.Tensor] = field(default=None, compare=False, repr=False)

	@property
	def mixed(self) -> bool:
		"""True iff the batch has both greedy and sampled rows."""
		return self.any_greedy and self.any_sampling


# --------------------------------------------------------------------------
# The one-sample draw on the host-decided (decode step) path
# --------------------------------------------------------------------------
#
# True: the sampled rows are drawn with `_draw_one_per_row` below, which
# launches the same kernels as `torch.multinomial(probs, 1)` without its two
# device->host validity readbacks. False: `torch.multinomial` exactly as
# before (byte-identical behaviour, including its RuntimeError on an invalid
# distribution). Read at call time, so it can be flipped on the module. Only
# the host-decided path consults it; the reference path (`host_decisions`
# None) syncs on `bad_rows.any()` anyway and keeps `torch.multinomial` as
# the oracle the switch is tested against.
SAMPLED_DRAW_SYNC_FREE = True


def _draw_one_per_row(probs: torch.Tensor) -> torch.Tensor:
	"""`torch.multinomial(probs, 1)` minus its host syncs; token-identical.

	For `n_sample == 1` ATen's multinomial is itself the exponential race
	(Gumbel-max with the exp applied): it checks
	`((max < inf) & (min >= 0)).item()` and `(sum(1) == 0).sum().item()` --
	two cudaStreamSynchronize per call -- and then runs exactly

	    q = empty_like(self).exponential_(1, gen)
	    div_out(q, self, q)
	    argmax_out(result, q, -1, keepdim=True)

	The draw keeps the same allocation shape, dtype
	and layout, the same default generator, and a single `exponential_` over
	`probs.numel()` elements -- so the Philox (CUDA) / mt19937 (CPU) stream
	consumed, the values drawn, and the generator state left behind are the
	ones `torch.multinomial` would produce. Nothing else in `sample_tokens`
	touches the RNG, so the surrounding order is unchanged too.

	It does NOT validate. On an invalid row the race returns garbage silently
	(argmax picks the first NaN; an all-zero row yields token 0; an +inf entry
	always wins; negative entries never do), so the caller must route every
	row multinomial would have rejected to its fallback BEFORE trusting the
	draw -- see `_invalid_draw_rows`.
	"""
	q = torch.empty_like(probs).exponential_(1)
	if (
		probs.is_cuda
		and probs.dtype == torch.float32
		and probs.is_contiguous()
		and probs.ndim == 2
		and probs.shape[0] >= 320
		and probs.shape[1] > 0
	):
		from batchgen.ops.moe import routing

		has_fn = getattr(routing, "has_sampling_div_argmax", None)
		if has_fn is not None and has_fn():
			return routing.sampling_div_argmax_cuda(probs, q)
	torch.div(probs, q, out=q)
	return q.argmax(dim=-1, keepdim=True)


def _invalid_draw_rows(probs: torch.Tensor, bad_rows: torch.Tensor) -> torch.Tensor:
	"""Per-row form of multinomial's validity check, on device, no readback.

	`torch.multinomial` refuses a distribution with a NaN, an inf, a negative
	entry, or a zero row sum. Per row, that is exactly
	`~((min >= 0) & (max < inf) & (max > 0))`: `aminmax` propagates NaN, so
	both comparisons are False on a NaN row; and once every entry is finite
	and non-negative the row sum is zero iff the max is zero (a sum of
	non-negative floats cannot round to 0 unless every term is 0). One fused
	pass replaces multinomial's separate global max, min and row sum.

	`bad_rows` (NaN or sum < 1e-10) already covers NaN and zero sum, and a
	softmax output cannot hold inf or negatives, so for today's caller the
	result equals `bad_rows`. The full check is kept anyway so that the draw
	can never silently consume a distribution multinomial would have raised
	on: such a row now takes the deterministic greedy fallback and is counted
	in `bad_row_counter` (drained and reported by the caller), instead of
	raising -- raising is the one thing that needs a sync.
	"""
	row_min, row_max = torch.aminmax(probs, dim=-1)
	valid = (row_min >= 0) & (row_max < float("inf")) & (row_max > 0)
	return bad_rows | ~valid


# --------------------------------------------------------------------------
# The greedy/sampling row split
# --------------------------------------------------------------------------
#
# `sample_tokens` handles greedy and sampled rows separately. How the two
# halves are gathered and written back is the only thing that differs between
# the reference path and the host-decided decode step path, so it lives in
# these three small objects:
#
# * `_MaskSplit` -- reference path. The split is decided on device from the
#   cast temperatures. Every boolean-mask gather/scatter is an implicit
#   `nonzero`, i.e. a cudaStreamSynchronize; acceptable off the step path, and
#   kept as the oracle the other two are tested against.
# * `_WholeSplit` -- host-decided, uniform batch. Only one half exists and it
#   is the whole batch, so there is nothing to gather.
# * `_IndexSplit` -- host-decided, mixed batch. Gathers and scatters with int64
#   row-index tensors that were built on device once per row-set change
#   (`SamplingHostDecisions.greedy_index` / `.sampling_index`). index_select /
#   index_copy_ take their sizes from tensor metadata, so neither syncs.
#
# Boolean indexing gathers rows in ascending row order; the index tensors hold
# the same rows in the same ascending order, so all three produce
# element-identical half-batches.


class _MaskSplit:
	__slots__ = ("greedy_mask", "sampling_mask")

	def __init__(self, greedy_mask: torch.Tensor):
		self.greedy_mask = greedy_mask
		self.sampling_mask = ~greedy_mask

	def greedy(self, t: torch.Tensor) -> torch.Tensor:
		return t[self.greedy_mask]

	def sampling(self, t: torch.Tensor) -> torch.Tensor:
		return t[self.sampling_mask]

	def write_greedy(self, out: torch.Tensor, values: torch.Tensor) -> None:
		out[self.greedy_mask] = values

	def write_sampling(self, out: torch.Tensor, values: torch.Tensor) -> None:
		out[self.sampling_mask] = values


class _WholeSplit:
	__slots__ = ()

	def greedy(self, t: torch.Tensor) -> torch.Tensor:
		return t

	def sampling(self, t: torch.Tensor) -> torch.Tensor:
		return t

	def write_greedy(self, out: torch.Tensor, values: torch.Tensor) -> None:
		out.copy_(values)

	def write_sampling(self, out: torch.Tensor, values: torch.Tensor) -> None:
		out.copy_(values)


class _IndexSplit:
	__slots__ = ("greedy_index", "sampling_index")

	def __init__(self, greedy_index: torch.Tensor, sampling_index: torch.Tensor):
		self.greedy_index = greedy_index
		self.sampling_index = sampling_index

	def greedy(self, t: torch.Tensor) -> torch.Tensor:
		return t.index_select(0, self.greedy_index)

	def sampling(self, t: torch.Tensor) -> torch.Tensor:
		return t.index_select(0, self.sampling_index)

	def write_greedy(self, out: torch.Tensor, values: torch.Tensor) -> None:
		out.index_copy_(0, self.greedy_index, values)

	def write_sampling(self, out: torch.Tensor, values: torch.Tensor) -> None:
		out.index_copy_(0, self.sampling_index, values)


_WHOLE_SPLIT = _WholeSplit()


def _host_split(
	decisions: SamplingHostDecisions, rows: int, device: torch.device
) -> Union[_WholeSplit, _IndexSplit]:
	"""The row split for a host-decided batch; fail-loud, never a mask fallback.

	Every check reads tensor metadata only (shape, dtype, device), so none of
	them touches the device.
	"""
	if not decisions.mixed:
		return _WHOLE_SPLIT
	gi = decisions.greedy_index
	si = decisions.sampling_index
	if gi is None or si is None:
		raise SamplingRowIndexError(
			f"mixed greedy/sampling batch of {rows} rows "
			f"({len(decisions.greedy_rows)} greedy, {len(decisions.sampling_rows)} "
			"sampled) reached sample_tokens without its row-index tensors; build "
			"them once per row-set change (DecodeSamplingResidency, or "
			"attach_row_index off the step path)"
		)
	for name, index, host_rows in (
		("greedy_index", gi, decisions.greedy_rows),
		("sampling_index", si, decisions.sampling_rows),
	):
		if index.dim() != 1 or index.dtype != torch.int64 or index.device != device:
			raise SamplingRowIndexError(
				f"{name} must be a 1-D int64 tensor on {device}, got "
				f"shape={tuple(index.shape)} dtype={index.dtype} device={index.device}"
			)
		if index.numel() != len(host_rows):
			raise SamplingRowIndexError(
				f"{name} holds {index.numel()} rows, the host decision lists "
				f"{len(host_rows)}"
			)
	if gi.numel() + si.numel() != rows:
		raise SamplingRowIndexError(
			f"greedy ({gi.numel()}) + sampled ({si.numel()}) rows do not "
			f"partition the {rows}-row batch"
		)
	return _IndexSplit(gi, si)


def greedy_decode(logits: torch.Tensor) -> torch.Tensor:
	"""
	Greedily decode the next token from logits.

	Args:
		logits: Tensor of shape [batch_size, vocab_size] containing the logits

	Returns:
		Tensor of shape [batch_size, 1] containing the indices of the selected tokens
	"""
	return torch.argmax(logits.float(), dim=-1, keepdim=True)


def compute_filtered_sampling_probs(
	logits: torch.Tensor,
	temperature: torch.Tensor,
	top_p: torch.Tensor,
	top_k: torch.Tensor,
	*,
	apply_top_k: bool = True,
	apply_top_p: bool = True,
) -> torch.Tensor:
	"""Build FP32 sampling probabilities without reading tensors on the host.

	Accept [B,V] or [B,M,V] logits and [B] parameters. A single stable sort
	breaks ties by vocabulary ID, applies top-k, then applies nucleus filtering
	to the retained mass. The token crossing top-p is kept, including rank 0
	when top-p is zero. Nonpositive top-k and top-p >= 1 disable their filters.
	The optional flags let callers skip filters using known host decisions.

	Nonpositive temperatures use a safe divisor of one; callers select their
	greedy result separately. Logit validation and invalid-row policy likewise
	remain with the caller. Inputs are never mutated.
	"""
	scores = logits.float()
	shape = (scores.shape[0],) + (1,) * (scores.ndim - 1)
	temps = temperature.to(device=logits.device, dtype=torch.float32).reshape(shape)
	safe_temp = torch.where(temps > 0, temps, torch.ones_like(temps))
	# Shift before division: finite positive logits can overflow at tiny temps.
	# Keep nonfinite rows invalid so the caller's bad-row policy still sees them.
	row_max = scores.amax(dim=-1, keepdim=True)
	safe_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
	shifted_scores = scores - safe_max
	scaled = shifted_scores / safe_temp
	if apply_top_k or apply_top_p:
		masked, indices = torch.sort(scaled, dim=-1, descending=True, stable=True)
		if apply_top_k:
			top_ks = top_k.to(device=logits.device, dtype=torch.int64).reshape(shape)
			rank = torch.arange(scores.shape[-1], device=scores.device)
			masked = masked.masked_fill((top_ks > 0) & (rank >= top_ks), -torch.inf)
		if apply_top_p:
			top_ps = top_p.to(device=logits.device, dtype=torch.float32).reshape(shape)
			probs = F.softmax(masked, dim=-1)
			over = probs.cumsum(dim=-1) > top_ps
			shifted = torch.zeros_like(over)
			shifted[..., 1:] = over[..., :-1]
			masked = masked.masked_fill(shifted & (top_ps < 1.0), -torch.inf)
		filtered = torch.zeros_like(scores).scatter(-1, indices, F.softmax(masked, dim=-1))
	else:
		filtered = F.softmax(scaled, dim=-1)
	return filtered


@torch.inference_mode()
def sample_tokens(
	logits: torch.Tensor,
	temperature: Union[float, torch.Tensor, None] = None,
	top_p: Union[float, torch.Tensor, None] = None,
	top_k: Union[int, torch.Tensor] = 0,
	host_decisions: Optional[SamplingHostDecisions] = None,
	bad_row_counter: Optional[torch.Tensor] = None,
) -> torch.Tensor:
	"""
	Efficient token sampling with per-sequence temperature, top-p, and top-k.

	Supports both scalar params (applied uniformly) and [B] tensor params
	(per-sequence). Mixed greedy/sampling batches are split and handled
	separately for mathematical exactness.

	Args:
		logits: [batch_size, vocab_size] raw logits from model
		temperature: Scaling factor. None or <=0 = greedy. Scalar or [B] tensor.
		top_p: Nucleus sampling threshold. None or >=1.0 = disabled. Scalar or [B] tensor.
		top_k: Top-k filtering. 0 = disabled. Scalar or [B] tensor.
		host_decisions: Branch decisions the caller already knows host-side,
			from `batchgen.worker.sampling_residency`. When given, the four
			device->host reductions that only re-derive what the host itself
			wrote (`greedy_mask.any()`, `sampling_mask.any()`,
			`s_top_ks.max().item()`, `(s_top_ps < 1.0).any()`) are skipped,
			the greedy/sampling split is taken from the host decision instead
			of from a device boolean mask (a uniform batch is not split at
			all; a mixed batch is split with its per-batch row-index tensors,
			and refused with `SamplingRowIndexError` without them), and the
			invalid-probability fallback is selected on device instead of
			being branched on host. Every decision must be derived from the
			*cast* parameter values (see that module) or a row can take the
			wrong branch. When None, every branch is decided on device exactly
			as before -- that is the reference path all non-decode callers use.
		bad_row_counter: Optional 0-d int64 device tensor. With
			`host_decisions`, the number of rows that fell back to greedy
			because filtering left them with invalid probabilities is added to
			it on device, because the host can no longer see that count without
			the readback this path exists to remove. Drained by the caller at
			heartbeat rate.

	Returns:
		[batch_size, 1] sampled token indices
	"""
	B, V = logits.shape

	if host_decisions is not None and host_decisions.n != B:
		raise SamplingResidencyShapeError(
			f"host sampling decisions describe {host_decisions.n} rows, "
			f"logits carry {B}"
		)

	# --- Determine greedy mask ---
	# Scalar fast path: all greedy or all same params
	if temperature is None or (isinstance(temperature, (int, float)) and temperature <= 0):
		return logits.float().argmax(dim=-1, keepdim=True)

	# Convert scalars to [B] tensors for uniform code path
	if isinstance(temperature, (int, float)):
		temps = torch.full((B,), temperature, device=logits.device, dtype=torch.float32)
	else:
		temps = temperature.to(device=logits.device, dtype=torch.float32)

	unfiltered_host_fast = (
		host_decisions is not None
		and host_decisions.max_top_k <= 0
		and not host_decisions.needs_top_p
	)
	if not unfiltered_host_fast:
		if isinstance(top_p, (int, float)):
			top_ps = torch.full((B,), top_p, device=logits.device, dtype=torch.float32)
		elif top_p is None:
			top_ps = torch.ones(B, device=logits.device, dtype=torch.float32)
		else:
			top_ps = top_p.to(device=logits.device, dtype=torch.float32)

		if isinstance(top_k, int):
			top_ks = torch.full((B,), top_k, device=logits.device, dtype=torch.int64)
		else:
			top_ks = top_k.to(device=logits.device, dtype=torch.int64)
	else:
		top_ps = None
		top_ks = None

	# --- Split greedy vs sampling ---
	# The split is derived from values the host wrote, so deciding it on device
	# just reads the host's own decision back through a stall -- twice: once
	# in `.any()`, and once in every boolean-mask gather/scatter below (an
	# implicit `nonzero`). When the caller already knows the answer, use it.
	if host_decisions is None:
		split = _MaskSplit(temps <= 0)
		any_greedy = bool(split.greedy_mask.any())
		any_sampling = bool(split.sampling_mask.any())
	else:
		split = _host_split(host_decisions, B, logits.device)
		any_greedy = host_decisions.any_greedy
		any_sampling = host_decisions.any_sampling

	result = torch.empty(B, 1, dtype=torch.long, device=logits.device)

	# Handle greedy sequences
	if any_greedy:
		split.write_greedy(
			result, split.greedy(logits).float().argmax(dim=-1, keepdim=True)
		)

	# Handle sampling sequences
	if not any_sampling:
		return result

	s_raw_logits = split.sampling(logits)  # [B_s, V]
	s_temps = split.sampling(temps)    # [B_s]
	s_top_ps = split.sampling(top_ps) if top_ps is not None else None  # [B_s]
	s_top_ks = split.sampling(top_ks) if top_ks is not None else None  # [B_s]
	B_s = s_raw_logits.shape[0]

	# --- Fast fused Split-V softmax + argmax + validate/draw when unfiltered ---
	if (
		unfiltered_host_fast
		and SAMPLED_DRAW_SYNC_FREE
		and s_raw_logits.is_cuda
		and s_raw_logits.is_contiguous()
		and s_raw_logits.dtype in (torch.bfloat16, torch.float32)
	):
		from batchgen.ops.moe import routing

		has_draw = getattr(routing, "has_sampling_splitv_softmax_draw", None)
		if has_draw is not None and has_draw():
			q = torch.empty_like(s_raw_logits).exponential_(1)
			sampled, bad_rows = routing.sampling_splitv_softmax_draw_cuda(
				s_raw_logits, s_temps, q
			)
			del s_raw_logits, q
			if bad_row_counter is not None:
				bad_row_counter.add_(bad_rows.sum())
			split.write_sampling(result, sampled)
			return result

		has_validate = getattr(routing, "has_sampling_splitv_softmax_validate", None)
		if has_validate is not None and has_validate():
			probs, fallback_tokens_all, bad_rows = routing.sampling_splitv_softmax_validate_cuda(
				s_raw_logits, s_temps
			)
			del s_raw_logits
			bad_col = bad_rows.unsqueeze(-1)
			sampled = _draw_one_per_row(probs)
			sampled = torch.where(bad_col, fallback_tokens_all, sampled)
			if bad_row_counter is not None:
				bad_row_counter.add_(bad_rows.sum())
			split.write_sampling(result, sampled)
			return result

	# The invalid-probability fallback below is an argmax over the UNSCALED
	# masked logits. On the sync-free path it has to be available without
	# knowing yet whether any row needs it, so take it here, off the masked
	# copy that already exists, and keep only the [B_s, 1] result. Release the
	# logits after probability construction.
	fallback_tokens_all = None
	if host_decisions is not None:
		fallback_tokens_all = s_raw_logits.argmax(dim=-1, keepdim=True)

	# --- Shared FP32 temperature scaling and top-k/top-p filtering ---
	if host_decisions is None:
		max_k = s_top_ks.max().item()
	else:
		max_k = host_decisions.max_top_k
	if host_decisions is None:
		needs_top_p = (s_top_ps < 1.0).any()
	else:
		needs_top_p = host_decisions.needs_top_p
	probs = compute_filtered_sampling_probs(
		s_raw_logits, s_temps, s_top_ps, s_top_ks,
		apply_top_k=max_k > 0, apply_top_p=needs_top_p,
	)
	del s_raw_logits

	if host_decisions is not None:
		# Sync-free form: validate probs and mask bad rows to 1.0 in one CUDA
		# kernel when available (bit-identical to the multi-op PyTorch path).
		used_fused_val = False
		if (
			SAMPLED_DRAW_SYNC_FREE
			and probs.is_cuda
			and probs.is_contiguous()
			and probs.dtype in (torch.bfloat16, torch.float32)
		):
			from batchgen.ops.moe import routing

			has_val = getattr(routing, "has_sampling_validate_and_mask", None)
			if has_val is not None and has_val():
				bad_rows = routing.sampling_validate_and_mask_cuda(probs)
				bad_col = bad_rows.unsqueeze(-1)
				sampled = _draw_one_per_row(probs)
				used_fused_val = True
		if not used_fused_val:
			bad_rows = torch.isnan(probs).any(dim=-1) | (probs.sum(dim=-1) < 1e-10)
			bad_col = bad_rows.unsqueeze(-1)
			probs = probs.masked_fill_(bad_col, 1.0)
			if SAMPLED_DRAW_SYNC_FREE:
				bad_rows = _invalid_draw_rows(probs, bad_rows)
				bad_col = bad_rows.unsqueeze(-1)
				sampled = _draw_one_per_row(probs)
			else:
				sampled = torch.multinomial(probs, num_samples=1)
		sampled = torch.where(bad_col, fallback_tokens_all, sampled)
		if bad_row_counter is not None:
			bad_row_counter.add_(bad_rows.sum())
		split.write_sampling(result, sampled)
		return result

	# Per-sequence NaN fallback: if filtering removed all tokens, use argmax
	bad_rows = torch.isnan(probs).any(dim=-1) | (probs.sum(dim=-1) < 1e-10)

	if bad_rows.any():
		logger.warning(
			f"Invalid probabilities after filtering for {bad_rows.sum().item()} sequences, "
			"falling back to greedy for those"
		)
		# Fix bad rows with uniform over original logits
		fallback_tokens = split.sampling(logits)[bad_rows].argmax(dim=-1, keepdim=True)
		# Sample good rows
		good_rows = ~bad_rows
		sampled = torch.empty(B_s, 1, dtype=torch.long, device=logits.device)
		if good_rows.any():
			sampled[good_rows] = torch.multinomial(probs[good_rows], num_samples=1)
		sampled[bad_rows] = fallback_tokens
	else:
		sampled = torch.multinomial(probs, num_samples=1)

	split.write_sampling(result, sampled)
	return result
