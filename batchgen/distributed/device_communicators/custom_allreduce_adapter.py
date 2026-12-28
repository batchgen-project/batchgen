"""Optional vLLM transport for the decode TP group's tensor sum."""

import logging

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

#: The single-shot payload cap we pass to vLLM CustomAllreduce (vLLM's own
#: default is the same value).
CUSTOM_AR_MAX_SIZE_BYTES = 8 * 1024 * 1024
#: vLLM allocates a fixed 8 MiB pointer table for registered IPC tuples
#: (custom_all_reduce.py, ``self.rank_data``).
_CUSTOM_AR_RANK_DATA_BYTES = 8 * 1024 * 1024


def custom_allreduce_device_bytes(
    meta_size_bytes: int,
    max_size_bytes: int = CUSTOM_AR_MAX_SIZE_BYTES,
) -> int:
    """Device bytes vLLM CustomAllreduce holds per rank for its lifetime.

    Exact identity from vllm/distributed/device_communicators/
    custom_all_reduce.py: the meta buffer (the synchronization Signal block of
    ``ops.meta_size()`` bytes plus a max_size staging half), the pre-registered
    eager IPC buffer (max_size), and the rank_data pointer table.
    """
    return (meta_size_bytes + max_size_bytes) + max_size_bytes + _CUSTOM_AR_RANK_DATA_BYTES


class CustomAllReduceAdapter:
    """Delegate eager and graph reductions to the IPC buffer owner in vLLM."""

    def __init__(self, group, device, max_size_bytes):
        try:
            from vllm.distributed.device_communicators.custom_all_reduce import (
                CustomAllreduce,
                ops,
            )

            backend = CustomAllreduce(group, device, max_size=max_size_bytes)
            if backend.disabled:
                raise RuntimeError(
                    "vLLM disabled CustomAllreduce. It requires an available "
                    "custom op and a supported single-node GPU topology with P2P."
                )
            device_bytes = custom_allreduce_device_bytes(
                ops.meta_size(), max_size_bytes
            )
        except Exception as exc:
            raise RuntimeError(
                f"--decode-custom-allreduce failed to initialize vLLM "
                f"CustomAllreduce: {exc}"
            ) from exc
        self._backend = backend
        #: Per-rank device residency of the transport, held for its lifetime;
        #: the K3 decode memory identity carries this exact term
        #: (machine_profile.CUSTOM_AR_META_SIZE_BYTES documents the meta size).
        self.device_bytes = device_bytes

    def should_use(self, tensor: torch.Tensor) -> bool:
        return self._backend.should_custom_ar(tensor)

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor | None:
        return self._backend.custom_all_reduce(tensor)

    def capture(self):
        return self._backend.capture()

    def close(self):
        self._backend.close()


DECODE_COMM_BACKEND_NCCL = "nccl"
DECODE_COMM_BACKEND_CUSTOM_AR = "custom_ar"
DECODE_COMM_BACKEND_MIXED_COMM = "mixed_comm"
DECODE_COMM_BACKENDS = (
    DECODE_COMM_BACKEND_NCCL,
    DECODE_COMM_BACKEND_CUSTOM_AR,
    DECODE_COMM_BACKEND_MIXED_COMM,
)


class DecodeTPCommunicator:
    """Return the TP sum (and optional MoE dispatch gather) for decode."""

    def __init__(
        self,
        group,
        device,
        *,
        custom_allreduce: bool = False,
        backend: str | None = None,
        enable_cake_gemm: bool = False,
    ):
        self.group = group
        self.custom_allreduce = None
        self.mixed_comm = None
        if backend is None:
            backend = (
                DECODE_COMM_BACKEND_CUSTOM_AR
                if custom_allreduce
                else DECODE_COMM_BACKEND_NCCL
            )
        if backend not in DECODE_COMM_BACKENDS:
            raise ValueError(
                f"Unknown decode comm backend {backend!r}; expected one of "
                f"{DECODE_COMM_BACKENDS}"
            )
        self.backend_name = backend

        if backend == DECODE_COMM_BACKEND_CUSTOM_AR:
            ranks = dist.get_process_group_ranks(group)
            # Refused-by-flag for non-TP8. The server refuses multi-node
            # launches and vLLM also checks that these ranks share a node.
            if len(ranks) != 8:
                raise RuntimeError(
                    "--decode-custom-allreduce requires a single-node TP group "
                    f"of size 8, got {len(ranks)} ranks"
                )
            try:
                # vLLM exchanges IPC metadata over a CPU group with the exact
                # membership of the NCCL group serving the activation tensors.
                ipc_group = dist.new_group(ranks=ranks, backend="gloo")
            except Exception as exc:
                raise RuntimeError(
                    f"--decode-custom-allreduce failed to create the TP IPC "
                    f"process group: {exc}"
                ) from exc
            self.custom_allreduce = CustomAllReduceAdapter(
                ipc_group, device, max_size_bytes=CUSTOM_AR_MAX_SIZE_BYTES,
            )
            logger.info(
                "[CUSTOM_ALLREDUCE] decode TP-sum transport active: vLLM "
                "CustomAllreduce over %d ranks on %s (max payload %d B, "
                "%d device bytes/rank held for the transport lifetime); "
                "NCCL serves ineligible payloads",
                len(ranks), str(device), CUSTOM_AR_MAX_SIZE_BYTES,
                self.custom_allreduce.device_bytes,
            )
        elif backend == DECODE_COMM_BACKEND_MIXED_COMM:
            from batchgen.distributed.device_communicators.mixed_comm_adapter import (
                MixedCommDecodeAdapter,
            )

            self.mixed_comm = MixedCommDecodeAdapter(
                group, device, enable_cake_gemm=enable_cake_gemm,
            )

    @property
    def supports_moe_dispatch_gather(self) -> bool:
        return self.mixed_comm is not None

    @property
    def capture_context(self):
        if self.mixed_comm is not None:
            return self.mixed_comm.capture
        if self.custom_allreduce is not None:
            return self.custom_allreduce.capture
        return None

    @property
    def device_bytes(self) -> int:
        if self.mixed_comm is not None:
            return self.mixed_comm.device_bytes
        if self.custom_allreduce is not None:
            return self.custom_allreduce.device_bytes
        return 0

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.mixed_comm is not None:
            return self.mixed_comm.all_reduce(tensor)
        backend = self.custom_allreduce
        if backend is not None and backend.should_use(tensor):
            output = backend.all_reduce(tensor)
            if output is None:
                raise RuntimeError(
                    "vLLM CustomAllreduce returned None for an eligible decode TP tensor"
                )
            return output
        dist.all_reduce(tensor, group=self.group)
        return tensor

    def all_gather_fp32(
        self, x_in: torch.Tensor, x_out: torch.Tensor
    ) -> torch.Tensor:
        if self.mixed_comm is None:
            raise RuntimeError(
                "all_gather_fp32 requires the mixed_comm decode backend"
            )
        return self.mixed_comm.all_gather_fp32(x_in, x_out)

    def release_for_prefill(self) -> None:
        if self.mixed_comm is not None:
            self.mixed_comm.release_for_prefill()

    def restore_for_decode(self) -> None:
        if self.mixed_comm is not None:
            self.mixed_comm.restore_for_decode()

    def close(self) -> None:
        if self.mixed_comm is not None:
            self.mixed_comm.close()
        if self.custom_allreduce is not None:
            self.custom_allreduce.close()
