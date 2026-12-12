# ---------------------------------------------------------------------------- #
#  BatchGen                                                                    #
#  Copyright (c) 2025-2026 BatchGen Team                                       #
# ---------------------------------------------------------------------------- #

"""Per-sequence top-k logprob readback history for batch API requests.

Responsibility: Stage and commit requested top-k token log probabilities across decode steps.
Owns: Pending tensor readbacks and committed records for each sequence.
Depends on: PyTorch tensors and caller-supplied sampling results.
Out of scope: Computing model logits or deciding which tokens to sample.
"""

MODULE_CONTRACT = {
	"purpose": (
		"Track opt-in per-sequence top-k token logprob readbacks across "
		"decode steps, phase transitions, and rank migrations."
	),
	"state_lifetime": "batch",
	"owned_mutable_state": ("TokenLogprobHistory.pending", "TokenLogprobHistory.records"),
	"allowed_collaborators": (),
}

import torch


class TokenLogprobHistory:
	"""Requested samples, indexed by generated-token position across phase changes."""

	def __init__(self, k: int):
		self.k = k
		self.pending = {}
		self.records = {}

	def stage(self, position: int, logits: torch.Tensor, token: torch.Tensor) -> None:
		"""Queue the small readback before the existing sampled-token readiness event."""
		self.bind_pending(position, self.stage_packet(self.k, logits, token))

	@staticmethod
	def stage_packet(k: int, logits: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
		"""Queue a position-independent packet; rejected slots retain their sentinel."""
		probs = torch.log_softmax(logits.float(), dim=-1)
		values, ids = torch.topk(probs, k)
		token = token.reshape(1)
		safe_tok = token.clamp(min=0)
		chosen = probs.gather(0, safe_tok)
		# One int32 carrier preserves both integer IDs and the fp32 bit patterns.
		packet = torch.cat((token.int(), ids.int(), chosen.view(torch.int32), values.view(torch.int32)))
		if packet.is_cuda:
			host = torch.empty_like(packet, device="cpu", pin_memory=True)
			host.copy_(packet, non_blocking=True)
		else:
			host = packet
		return host

	def bind_pending(self, position: int, host_packet: torch.Tensor) -> None:
		"""Bind a retired packet after earlier host steps have advanced the sequence."""
		self.pending[position] = host_packet

	def commit(self, position: int, token_id: int) -> None:
		"""Called only when this row's host trajectory accepts the sampled token."""
		host = self.pending.pop(position, None)
		if host is None or host[0].item() != token_id:
			self.records[position] = None
			return
		boundary = 1 + self.k
		ids = host[1:boundary].tolist()
		chosen, *values = host[boundary:].view(torch.float32).tolist()
		self.records[position] = (token_id, chosen, ids, values)

	def merge(self, records: dict) -> None:
		# Old owners can hold earlier positions after a migration. A conflict
		# marks only this request as incomplete for the server's final check.
		for position, record in records.items():
			if position in self.records and self.records[position] != record:
				record = None
			self.records[position] = record
