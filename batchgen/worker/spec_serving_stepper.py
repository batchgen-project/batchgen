"""Serving protocol adapter with externally retired token/count readback.

Responsibility: Bind speculative execution to live serving rows.
Owns: Step launches, rank agreement and readback retirement.
Depends on: The injected runtime, DMA channel and bounded waits.
Out of scope: Algorithm selection and model construction.
"""
from __future__ import annotations

import inspect
import time
from dataclasses import replace
from types import SimpleNamespace

import torch
import torch.distributed as dist

from batchgen.worker.async_dma_channel import (
    NativeTaskResult,
    TaskCompletionEvent,
)
from batchgen.worker.bounded_collective import (
    BoundaryGatherShutdown,
    check_dist_work_error,
)

MODULE_CONTRACT = {
    "purpose": "Connect a composed multi-token runtime to serving row rebinding and CPU readback retirement.",
    "state_lifetime": "round",
    "owned_mutable_state": ("SpecServingStepper.executor", "SpecServingStepper._launches"),
    "allowed_collaborators": (
        "batchgen.worker.bounded_collective","batchgen.worker.async_dma_channel",),
}


class SpecServingControl:
    """Agree on host-known launch geometry before model collectives execute.

    Row counts cross the boundary group only at drained membership boundaries.
    Draft depth arrives from the scheduler's existing asynchronous step vote.
    Each forward derives its token counts from those rows and a shared width.
    """
    def __init__(self, *, world_size, process_group, tp_size, bind_counts,
                 begin_forward, end_forward, max_draft_k, rank=0, tp_group=None, device="cpu", stream=None,
                 require_wait_hooks: bool = False):

        self._require_wait_hooks = require_wait_hooks
        self.world_size, self.process_group, self.tp_size = world_size, process_group, tp_size
        self.device = torch.device(device)
        if (world_size > 1 and self.device.type == "cuda" and dist.is_initialized()
                and dist.get_backend(process_group) == "nccl"
                and (process_group is None or stream is None)):
            raise ValueError("NCCL speculative boundaries require the boundary transport's group and stream")
        with torch.inference_mode(False):
            self._gather_host = torch.empty((world_size,), dtype=torch.int64, device="cpu")
        self._gather_stream = stream
        self._gather_event = None
        self._gather_pinned = None
        self._gather_local_pinned = None
        self._gather_local_dev = None
        self._gather_dev_list = None
        self.bind_counts = bind_counts
        parameters = inspect.signature(bind_counts).parameters
        self._bind_geometry = tuple(name for name in ("width", "max_group_rows")
            if name in parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()))
        self.begin_forward, self.end_forward = begin_forward, end_forward
        self.max_draft_k = max_draft_k
        self.agreed_depth = max_draft_k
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

    def _gather(self, value, *, deadline_check=None, shutdown_probe=None):
        if self._decode_active:
            raise RuntimeError("speculative boundary gather cannot run during a step")
        if self.world_size == 1:
            return [value]
        if self._require_wait_hooks and (deadline_check is None or shutdown_probe is None):
            raise ValueError("serving speculative boundary gather requires deadline_check and shutdown_probe")
        gather_device = "cpu"
        if (self.device.type == "cuda" and dist.is_initialized()
                and (self.process_group is None or isinstance(self.process_group, dist.ProcessGroup))
                and dist.get_backend(self.process_group) == "nccl"):
            gather_device = self.device
        cuda_mod = getattr(torch, "cuda", None)
        if gather_device != "cpu" and cuda_mod is not None and cuda_mod.is_available():
            if self._gather_stream is None or self.process_group is None:
                raise ValueError("NCCL speculative boundaries require the boundary transport's group and stream")
            if self._gather_pinned is None:
                with torch.inference_mode(False):
                    self._gather_pinned = torch.empty(
                        (self.world_size,), dtype=torch.int64, device="cpu", pin_memory=True
                    )
                    self._gather_local_pinned = torch.empty(
                        (1,), dtype=torch.int64, device="cpu", pin_memory=True
                    )
                    with cuda_mod.stream(self._gather_stream):
                        self._gather_local_dev = torch.empty(
                            (1,), dtype=torch.int64, device=gather_device
                        )
                        self._gather_dev_list = [
                            torch.empty((1,), dtype=torch.int64, device=gather_device)
                            for _ in range(self.world_size)
                        ]
                self._gather_event = cuda_mod.Event()
            self._gather_local_pinned[0] = value
            with cuda_mod.stream(self._gather_stream):
                self._gather_local_dev.copy_(self._gather_local_pinned, non_blocking=True)
                if deadline_check is None and shutdown_probe is None:
                    dist.all_gather(
                        self._gather_dev_list, self._gather_local_dev, group=self.process_group
                    )
                else:
                    work = dist.all_gather(
                        self._gather_dev_list, self._gather_local_dev,
                        group=self.process_group, async_op=True,
                    )
                    if work is None:
                        raise RuntimeError("async boundary spec gather returned no Work handle")
                    work_verified = False
                    if callable(getattr(work, "block_current_stream", None)):
                        # Order D2H without a host wait, even with NCCL blocking wait enabled.
                        work.block_current_stream()
                    else:
                        if not self._poll_gather(work.is_completed,
                                                 deadline_check=deadline_check, shutdown_probe=shutdown_probe,
                                                 work=work):
                            work.wait()
                        work_verified = True
                self._gather_pinned.copy_(torch.cat(self._gather_dev_list), non_blocking=True)
                self._gather_event.record(self._gather_stream)
            if deadline_check is None and shutdown_probe is None:
                self._gather_event.synchronize()
            else:
                self._poll_gather(self._gather_event.query,
                                  deadline_check=deadline_check, shutdown_probe=shutdown_probe,
                                  work=None if work_verified else work, stream=self._gather_stream)
            return [int(v) for v in self._gather_pinned.tolist()]
        local = torch.tensor([value], dtype=torch.int64, device=gather_device)
        gathered = [torch.empty_like(local) for _ in range(self.world_size)]
        if deadline_check is None and shutdown_probe is None:
            dist.all_gather(gathered, local, group=self.process_group)
        else:
            work = dist.all_gather(gathered, local, group=self.process_group, async_op=True)
            if work is None:
                raise RuntimeError("async boundary spec gather returned no Work handle")
            if not self._poll_gather(work.is_completed,
                                     deadline_check=deadline_check, shutdown_probe=shutdown_probe, work=work):
                work.wait()
        # Host-visible agreement is required before launching model collectives.
        self._gather_host.copy_(torch.cat(gathered))
        return [int(v) for v in self._gather_host.tolist()]

    @staticmethod
    def _poll_gather(ready, *, deadline_check, shutdown_probe, work=None, stream=None) -> bool:
        work_verified = False

        def verify_work() -> None:
            nonlocal work_verified
            if work is None or work_verified:
                return
            if stream is not None:
                with torch.cuda.stream(stream):
                    work_verified = check_dist_work_error(work)
            else:
                work_verified = check_dist_work_error(work)

        spins = 0
        while not ready():
            verify_work()
            if shutdown_probe is not None and shutdown_probe():
                raise BoundaryGatherShutdown("cohort shutdown during boundary spec gather")
            if deadline_check is not None:
                deadline_check("boundary spec gather")
            spins += 1
            if spins >= 64:
                time.sleep(0.0005)
        verify_work()
        return work_verified

    def bind_rows(self, count, *, deadline_check=None, shutdown_probe=None):
        """Exchange host-known membership before any native forward calls."""
        if self._decode_active:
            raise RuntimeError("cannot change speculative rows during a step")
        counts = tuple(self._gather(count, deadline_check=deadline_check, shutdown_probe=shutdown_probe))
        for start in range(0, len(counts), self.tp_size):
            if len(set(counts[start:start + self.tp_size])) != 1:
                raise ValueError("speculative TP peers disagree on model input rows")
        self._row_counts = counts

    def choose_depth(self, depth, active_count):
        return min(depth if active_count else self.max_draft_k, self.agreed_depth)

    def apply_agreed_draft_k(self, depth):
        if type(depth) is not int or not 0 <= depth <= self.max_draft_k:
            raise ValueError("agreed draft depth exceeds the serving capability")
        self.agreed_depth = depth

    def validate_sampling(self, mode, *, deadline_check=None, shutdown_probe=None):
        """Only TP peers share random draws; different DP groups may differ."""
        if mode not in ("greedy", "stochastic"):
            raise ValueError("invalid speculative sampling mode")
        modes = self._gather(int(mode == "stochastic"),
                             deadline_check=deadline_check, shutdown_probe=shutdown_probe)
        for start in range(0, len(modes), self.tp_size):
            if len(set(modes[start:start + self.tp_size])) != 1:
                raise ValueError("speculative TP peers disagree on sampling mode")

    def history_width(self, width, *, deadline_check=None, shutdown_probe=None):
        return max(self._gather(width, deadline_check=deadline_check, shutdown_probe=shutdown_probe))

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
        geometry = dict(width=width, max_group_rows=max(self._row_counts, default=0))
        self.bind_counts(counts=tuple(counts), host_counts=host,
                         **{name: geometry[name] for name in self._bind_geometry})

    def uniform(self, shape, *, device):
        samples = torch.rand(shape, device=device)
        if self.tp_size > 1 and samples.numel():
            dist.broadcast(samples, src=self.rank // self.tp_size * self.tp_size, group=self.tp_group)
        return samples


class SpecServingStepper:
    # A CPU repetition verdict must precede the following KDA commit. The
    # caller polls the existing copy event before launching that next step.
    def __init__(self, *, runtime, inputs, max_step_tokens):
        self.runtime, self.inputs = runtime, inputs
        self.max_step_tokens = max_step_tokens
        self.retire_before_launch = bool(runtime.linear)
        self.executor = None
        self._launches = {}

    def bind_rows(self, sequences, *, batch_key, row_epochs, model_context_length,
                  deadline_check=None, shutdown_probe=None):
        if self._launches:
            raise RuntimeError("cannot reconstruct rows with unretired accepted tokens")
        self.executor = self.runtime.bind_rows(
            sequences, batch_key=batch_key, row_epochs=row_epochs,
            model_context_length=model_context_length,
            deadline_check=deadline_check, shutdown_probe=shutdown_probe,
        )

    def propose_next_draft_k(self, step_id):
        return self.executor.policy.propose_draft_k(
            step_id, len(self.executor.state.batch_key), self.executor.algorithm.capability,
        )

    def apply_agreed_draft_k(self, depth):
        self.runtime.control.apply_agreed_draft_k(depth)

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

    def bind_retired_logprobs(self, step_id, sequences, accepted_counts):
        self.runtime.bind_retired_logprobs(step_id, sequences, accepted_counts)

    def retire_tokens(self, step_id, token_rows, counts, raw_counts=None):
        self.runtime.retire_tokens(step_id, token_rows, counts, raw_counts=raw_counts)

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
