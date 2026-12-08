"""Serving protocol adapter with externally retired token/count readback."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import torch
import torch.distributed as dist
from batchgen.worker.async_dma_channel import NativeTaskResult, TaskCompletionEvent

MODULE_CONTRACT = {
    "purpose": "Connect a composed multi-token runtime to serving row rebinding and CPU readback retirement.",
    "state_lifetime": "round",
    "owned_mutable_state": ("SpecServingStepper.executor", "SpecServingStepper._launches"),
    "allowed_collaborators": ("batchgen.worker.async_dma_channel",),
}


class SpecServingControl:
    """Agree on host-known launch geometry before model collectives execute.

    Row counts cross the control group only at membership boundaries.
    Draft depth is agreed by every rank before each step's model collectives.
    Each forward derives its token counts from those rows and a shared width.
    """
    def __init__(self, *, world_size, process_group, tp_size, bind_counts,
                 begin_forward, end_forward, max_draft_k, rank=0, tp_group=None, device="cpu"):

        self.world_size, self.process_group, self.tp_size = world_size, process_group, tp_size
        self.device = torch.device(device)
        with torch.inference_mode(False):
            self._gather_host = torch.empty((world_size,), dtype=torch.int64, device="cpu")
        self._gather_stream = None
        self._gather_pinned = None
        self._gather_local_pinned = None
        self._gather_local_dev = None
        self._gather_dev_list = None
        self.bind_counts = bind_counts
        self.begin_forward, self.end_forward = begin_forward, end_forward
        self.max_draft_k = max_draft_k
        self.rank, self.tp_group = rank, tp_group
        with torch.inference_mode(False):
            self._count_staging = torch.empty((2, 2 * max_draft_k + 4, world_size), dtype=torch.int64,
                                              device="cpu", pin_memory=self.device.type == "cuda")
        self._count_slot = -1
        self._count_call = 0
        self._decode_active = False
        self._row_counts = None
        if tp_size > 1 and tp_group is None:
            raise ValueError("speculative sampling requires the attention TP group")

    def _gather(self, value):
        if self.world_size == 1:
            return [value]
        gather_device = "cpu"
        if (self.device.type == "cuda" and dist.is_initialized()
                and (self.process_group is None or isinstance(self.process_group, dist.ProcessGroup))
                and dist.get_backend(self.process_group) == "nccl"):
            gather_device = self.device
        cuda_mod = getattr(torch, "cuda", None)
        if gather_device != "cpu" and cuda_mod is not None and cuda_mod.is_available():
            if self._gather_stream is None:
                self._gather_stream = cuda_mod.Stream(device=self.device)
                with torch.inference_mode(False):
                    self._gather_pinned = torch.empty(
                        (self.world_size,), dtype=torch.int64, device="cpu", pin_memory=True
                    )
                    self._gather_local_pinned = torch.empty(
                        (1,), dtype=torch.int64, device="cpu", pin_memory=True
                    )
                    self._gather_local_dev = torch.empty(
                        (1,), dtype=torch.int64, device=gather_device
                    )
                    self._gather_dev_list = [
                        torch.empty((1,), dtype=torch.int64, device=gather_device)
                        for _ in range(self.world_size)
                    ]
            self._gather_local_pinned[0] = value
            with cuda_mod.stream(self._gather_stream):
                self._gather_local_dev.copy_(self._gather_local_pinned, non_blocking=True)
                dist.all_gather(
                    self._gather_dev_list, self._gather_local_dev, group=self.process_group
                )
                self._gather_pinned.copy_(torch.cat(self._gather_dev_list), non_blocking=True)
            self._gather_stream.synchronize()
            return [int(v) for v in self._gather_pinned.tolist()]
        local = torch.tensor([value], dtype=torch.int64, device=gather_device)
        gathered = [torch.empty_like(local) for _ in range(self.world_size)]
        dist.all_gather(gathered, local, group=self.process_group)
        # Host-visible agreement is required before launching model collectives.
        self._gather_host.copy_(torch.cat(gathered))
        return [int(v) for v in self._gather_host.tolist()]

    def bind_rows(self, count):
        """Exchange host-known membership before any native forward calls."""
        if self._decode_active:
            raise RuntimeError("cannot change speculative rows during a step")
        counts = tuple(self._gather(count))
        for start in range(0, len(counts), self.tp_size):
            if len(set(counts[start:start + self.tp_size])) != 1:
                raise ValueError("speculative TP peers disagree on model input rows")
        self._row_counts = counts

    def choose_depth(self, depth, active_count):
        # Called on every step, including empty ranks: abstain with the maximum
        # depth so all peers execute the same target and native collectives.
        return min(self._gather(depth if active_count else self.max_draft_k))

    def history_width(self, width):
        return max(self._gather(width))

    def begin_step(self):
        self._count_slot = (self._count_slot + 1) % 2
        self._count_call = 0
        self._decode_active = True

    def end_step(self):
        self._decode_active = False

    def bind_tokens(self, count, *, width):
        if self._row_counts is None:
            raise RuntimeError("bind speculative rows before binding model tokens")
        if type(width) is not int or width < 1:
            raise ValueError("speculative forward width must be positive")
        counts = tuple(rows * width for rows in self._row_counts)
        if counts[self.rank] != count:
            raise ValueError("speculative input tokens disagree with bound rows and width")
        host = None
        if self._decode_active:
            if self._count_call == self._count_staging.shape[1]:
                raise RuntimeError("speculative step exceeded its count staging capacity")
            host = self._count_staging[self._count_slot, self._count_call]
            self._count_call += 1
            for rank, value in enumerate(counts):
                host[rank] = value
        self.bind_counts(counts=tuple(counts), host_counts=host)

    def uniform(self, shape, *, device):
        samples = torch.rand(shape, device=device)
        if self.tp_size > 1 and samples.numel():
            dist.broadcast(samples, src=self.rank // self.tp_size * self.tp_size, group=self.tp_group)
        return samples


class SpecServingStepper:
    # A CPU repetition verdict must precede the following KDA commit. The
    # caller polls the existing copy event before launching that next step.
    counts_already_committed = True

    def __init__(self, *, runtime, inputs, max_step_tokens):
        self.runtime, self.inputs = runtime, inputs
        self.max_step_tokens = max_step_tokens
        self.retire_before_launch = bool(runtime.linear)
        self.executor = None
        self._launches = {}

    def bind_rows(self, sequences, *, batch_key, row_epochs, model_context_length):
        if self._launches:
            raise RuntimeError("cannot reconstruct rows with unretired accepted tokens")
        self.executor = self.runtime.bind_rows(
            sequences, batch_key=batch_key, row_epochs=row_epochs,
            model_context_length=model_context_length,
        )

    def prepare_step(self, plan):
        if self.executor is None:
            raise RuntimeError("serving rows must be bound before speculative launch")
        self.runtime.begin_step()
        return self.executor.prepare_step(plan)

    def launch_step(self, plan, prepared):
        result = self.executor.launch_step(plan, prepared)
        self._launches[plan.step_id] = result
        tokens = result.device_tokens
        if tokens.shape[1] < self.max_step_tokens:
            tokens = torch.nn.functional.pad(tokens, (0, self.max_step_tokens - tokens.shape[1]), value=-1)
        return replace(result, forward_handle=SimpleNamespace(probe_tag=None),
                       device_tokens=tokens, device_token_counts=result.device_token_counts.to(torch.int32))

    def retire_tokens(self, step_id, token_rows, counts):
        self.runtime.retire_tokens(step_id, token_rows, counts)

    def harvest_retired_step(self, outcome):
        original = self._launches[outcome.step_id]
        retired = self.executor.harvest_retired_step(replace(
            original, retired_token_counts=outcome.retired_token_counts,
            completion_flags=outcome.completion_flags,
        ))
        if retired is None:
            raise RuntimeError("serving readback was marked ready before retirement")
        self.runtime.publish_cpu_completion(outcome.completion_flags)
        del self._launches[outcome.step_id]
        return retired

    def gather_compact_state(self, permutation, *, batch_key, row_epochs):
        return self.executor.gather_compact_state(
            permutation, batch_key=batch_key, row_epochs=row_epochs,
        )


class AcceptedHostKVAppend:
    """Launch the native accepted-prefix copy and retain both pool sources."""
    def __init__(self, host, *, dual=False):
        self.host, self.dual = host, dual

    def __call__(self, *, primary_entries, auxiliary_entries, **metadata):
        if self.dual:
            task = self.host.async_append_decode_kv_to_host_variable_count_batched_kernel_dual(
                primary_entries=primary_entries, auxiliary_entries=auxiliary_entries, **metadata)
            tasks = (NativeTaskResult(task.primary_task), NativeTaskResult(task.aux_task))
        else:
            if auxiliary_entries:
                raise ValueError("auxiliary accepted KV has no host destination")
            tasks = (NativeTaskResult(self.host.async_append_decode_kv_to_host_variable_count_batched_kernel(
                entries=list(primary_entries), **metadata)),)
        return dict(primary_event=TaskCompletionEvent((tasks[0],)),
                    aux_event=TaskCompletionEvent((tasks[1],)) if self.dual else None,
                    tasks=tasks, keepalive_tensors=(primary_entries, auxiliary_entries))
