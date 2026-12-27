"""Dispatch small-M BF16 projections to FlashInfer or PyTorch by shape and device."""

from __future__ import annotations

import atexit
import logging
import os
import shutil
import tempfile
from contextlib import nullcontext
from typing import Iterable, Optional, Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_SM10X_CACHE: dict[int, bool] = {}
_MM_BF16_FN = None
_MM_BF16_PROBED = False
_COLD_L2_CACHE_DIRS: dict[str, str] = {}


def _get_cold_l2_cache_dir(device: torch.device) -> str:
    from flashinfer import __version__ as fi_ver

    major, minor = torch.cuda.get_device_capability(device)
    persistent_path = os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
        "batchgen", "small_m_bf16_cold_l2", f"sm{major}{minor}_{fi_ver}",
    )
    cached = _COLD_L2_CACHE_DIRS.get(persistent_path)
    if cached is not None:
        return cached
    path = persistent_path
    try:
        os.makedirs(path, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path, prefix=".write_probe_") as probe:
            probe.write(b"cache")
            probe.flush()
    except OSError as exc:
        path = tempfile.mkdtemp(prefix="batchgen_fi_small_m_bf16_")
        atexit.register(shutil.rmtree, path, ignore_errors=True)
        logger.warning(
            "small_m_bf16 prewarm: persistent cold-L2 cache %s unavailable (%s); "
            "falling back to temporary cache %s",
            persistent_path, exc, path,
        )
    _COLD_L2_CACHE_DIRS[persistent_path] = path
    return path


def _is_sm10x_device(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _SM10X_CACHE.get(idx)
    if cached is not None:
        return cached
    major, _minor = torch.cuda.get_device_capability(idx)
    ok = major >= 10
    _SM10X_CACHE[idx] = ok
    return ok


def _get_mm_bf16():
    global _MM_BF16_FN, _MM_BF16_PROBED
    if not _MM_BF16_PROBED:
        _MM_BF16_PROBED = True
        try:
            from flashinfer.gemm import mm_bf16

            _MM_BF16_FN = mm_bf16
        except Exception:
            _MM_BF16_FN = None
    return _MM_BF16_FN


def small_m_bf16_available(device: Optional[torch.device] = None) -> bool:
    """Return True when FlashInfer small-M BF16 GEMM is available on the device."""
    if _get_mm_bf16() is None:
        return False
    if device is None:
        if not torch.cuda.is_available():
            return False
        device = torch.device("cuda", torch.cuda.current_device())
    return _is_sm10x_device(device)


def select_small_m_bf16_backend(
    m: int, n: int, k: int, device: Optional[torch.device] = None
) -> Optional[str]:
    """Choose a backend for an aligned projection inside the calibrated shape limits.

    Select FlashInfer's ``cute-dsl``, ``tgv``, or ``cublaslt`` backend using the
    cold-L2 envelope. Other shapes use cuBLAS through ``F.linear`` or ``torch.mm``.
    """
    if not (0 < m <= 256 and n > 0 and n % 16 == 0 and k >= 128 and k % 128 == 0):
        return None

    nk = n * k
    backend = None
    if m <= 4:
        if nk <= 160 * 1024 * 1024:
            backend = "cute-dsl"
    elif m <= 8:
        if nk <= 64 * 1024 * 1024:
            backend = "cute-dsl"
    elif m <= 16:
        if (
            (k == 7168 and (n <= 4096 or n >= 6160))
            or (k >= 3584 and n <= 4096)
            or (k in (768, 1024) and n == 7168)
            or (k == 1536 and (n <= 2560 or n >= 6400))
            or (k == 128 and n <= 2048)
        ):
            backend = "cute-dsl"
    elif m <= 32:
        if k == 7168 and n >= 20480:
            backend = "cublaslt"
        elif (
            (k == 7168 and n >= 6160)
            or (k == 1536 and n >= 6400)
            or (k in (768, 1024, 2048) and n == 7168)
        ):
            backend = "tgv"
        elif (
            (k == 7168 and n <= 4096)
            or (k == 3584 and n <= 1024)
            or (k == 512 and n <= 1024)
            or (k == 1536 and (n == 512 or 1536 <= n <= 2048))
            or (k == 128 and n <= 2048)
        ):
            backend = "cute-dsl"
    elif m <= 64:
        if (
            (k == 7168 and n <= 2240)
            or (k == 2048 and n == 7168)
            or (k == 128 and n <= 2048)
        ):
            backend = "cute-dsl"
        elif (
            (k == 7168 and (n >= 6160 or 2496 <= n <= 4096))
            or (k == 3584 and n <= 1024)
            or (k == 1536 and (n == 2048 or n >= 6400))
            or (k == 768 and n == 7168)
        ):
            backend = "tgv"
    elif m <= 128:
        if (
            (k == 3584 and n <= 1024)
            or (k == 7168 and n == 2048)
            or (k == 1536 and n == 512)
        ):
            backend = "tgv"
        elif (
            (k == 1024 and n == 7168)
            or (k == 7168 and (n <= 512 or 2512 <= n <= 3072 or 6288 < n < 7936 or n == 3776))
        ):
            backend = "cublaslt"
        elif (
            (k == 7168 and ((512 < n <= 2240 and n != 2048) or n == 2496 or 6160 <= n <= 6288 or n >= 7936))
            or (k == 128 and n <= 2048)
        ):
            backend = "cute-dsl"
    else:
        if k == 7168 and n == 3808:
            backend = "tgv"
        elif (
            (k == 3584 and n <= 1024)
            or (k == 896 and n == 7168)
            or (k == 7168 and (n >= 6160 or n == 3776))
            or (k == 1536 and n >= 6400)
        ):
            backend = "cublaslt"
        elif (k == 7168 and n <= 2240) or (k == 128 and n <= 2048):
            backend = "cute-dsl"
    if backend is None:
        return None
    return backend if small_m_bf16_available(device) else None


def use_small_m_bf16(m: int, n: int, k: int, device: Optional[torch.device] = None) -> bool:
    return select_small_m_bf16_backend(m, n, k, device) is not None


def small_m_bf16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute ``x @ weight.t()`` using the selected small-M backend when supported.

    Args:
        x: ``[M, K]`` BF16 activation (2D; non-2D or non-BF16 falls through to ``F.linear``).
        weight: ``[N, K]`` BF16 weight matrix (row-major, no bias).
        out: Optional pre-allocated ``[M, N]`` BF16 output tensor.
    """
    if (
        x.is_cuda
        and weight.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.ndim == 2
        and weight.ndim == 2
        and x.is_contiguous()
        and weight.is_contiguous()
        and (x.data_ptr() & 31) == 0
        and (weight.data_ptr() & 31) == 0
    ):
        m, k = int(x.shape[0]), int(x.shape[1])
        n = int(weight.shape[0])
        backend = select_small_m_bf16_backend(m, n, k, x.device)
        if (
            backend is not None
            and int(weight.shape[1]) == k
            and (
                out is None
                or (
                    out.is_cuda
                    and out.dtype == torch.bfloat16
                    and out.shape == (m, n)
                    and out.is_contiguous()
                    and (out.data_ptr() & 31) == 0
                )
            )
        ):
            mm_bf16 = _get_mm_bf16()
            if out is None:
                out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            return mm_bf16(
                x, weight.t(), out=out, backend=backend,
                pdl=backend in ("cute-dsl", "tgv"),
            )

    if out is not None:
        return torch.mm(x, weight.t(), out=out)
    return F.linear(x, weight)


def prewarm_small_m_bf16(
    shapes_mnk: Iterable[Tuple[int, int, int]],
    device: torch.device,
    *,
    process_group=None,
) -> int:
    """Prewarm FlashInfer kernels for all active small-M shapes before readiness.

    Uses FlashInfer's cold-L2 measurement policy (``autotune_v2`` +
    ``MeasurementPolicy(cold_l2=True)``) when available so weights smaller than
    L2 are ranked by cold-L2 HBM bandwidth rather than hot-L2 hits, and
    synchronizes tactic timings across ``process_group`` when provided so every
    TP rank selects the same winning tactic.

    Returns the number of unique ``(M, N, K)`` entries warmed.
    """
    if not small_m_bf16_available(device):
        return 0
    mm_bf16 = _get_mm_bf16()
    warmed = 0
    seen = set()
    autotune_v2_fn = None
    cold_policy = None
    autotune_ctx = None
    set_pg_fn = None
    get_pg_fn = None
    try:
        from flashinfer.autotune_cache import MeasurementPolicy, autotune_v2

        autotune_v2_fn = autotune_v2
        cold_policy = MeasurementPolicy(cold_l2=True)
    except Exception as exc:
        logger.warning(
            "small_m_bf16 prewarm: FlashInfer autotune_v2 / MeasurementPolicy(cold_l2=True) "
            "unavailable (%s); falling back to legacy autotuner",
            exc,
        )
        autotune_v2_fn = None
    try:
        from flashinfer.autotuner import (
            autotune as _fi_autotune,
        )
        from flashinfer.autotuner import (
            get_autotune_process_group,
            set_autotune_process_group,
        )

        autotune_ctx = _fi_autotune
        set_pg_fn = set_autotune_process_group
        get_pg_fn = get_autotune_process_group
    except Exception as exc:
        try:
            from flashinfer.autotuner import autotune as _fi_autotune

            autotune_ctx = _fi_autotune
            if process_group is not None:
                raise RuntimeError(
                    "small_m_bf16 prewarm requires flashinfer.autotuner.set_autotune_process_group "
                    "when process_group is provided so all ranks select identical tactics"
                ) from exc
        except RuntimeError:
            raise
        except Exception as exc2:
            if process_group is not None:
                raise RuntimeError(
                    "small_m_bf16 prewarm requires flashinfer.autotuner process-group support "
                    "when process_group is provided"
                ) from exc2
            logger.warning(
                "small_m_bf16 prewarm: flashinfer.autotuner unavailable (%s); "
                "shapes will run untuned",
                exc2,
            )
            autotune_ctx = None

    # Deduplicate and filter shapes up front so cross-rank shape consistency can
    # be verified before entering synchronized autotune collectives.
    planned = []
    for shape in shapes_mnk:
        m, n, k = key = tuple(map(int, shape))
        if key in seen:
            continue
        backend = select_small_m_bf16_backend(m, n, k, device)
        if backend is None:
            continue
        seen.add(key)
        tune = backend in ("cute-dsl", "tgv", "cublaslt")
        planned.append((m, n, k, backend, tune))

    if (
        process_group is not None
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        local_tuned = [(m, n, k, backend) for (m, n, k, backend, tune) in planned if tune]
        gathered = [None] * torch.distributed.get_world_size(process_group)
        torch.distributed.all_gather_object(gathered, local_tuned, group=process_group)
        if any(rank_shapes != gathered[0] for rank_shapes in gathered[1:]):
            raise RuntimeError(
                "small_m_bf16 prewarm shape mismatch across ranks before synchronized autotune: "
                f"rank0={len(gathered[0])} shapes, counts={[len(g) for g in gathered]}"
            )

    prev_pg = None
    pg_set = False
    if process_group is not None and set_pg_fn is not None and get_pg_fn is not None:
        prev_pg = get_pg_fn()
        set_pg_fn(process_group)
        pg_set = True
    tuned_count = 0
    policy_name = (
        "cold_l2_v2"
        if autotune_v2_fn is not None
        else ("legacy_hot_l2" if autotune_ctx is not None else "untuned")
    )
    try:
        cache_dir = _get_cold_l2_cache_dir(device) if autotune_v2_fn is not None else None
        for m, n, k, backend, tune in planned:
            x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
            w = torch.zeros((n, k), dtype=torch.bfloat16, device=device)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            if tune and autotune_v2_fn is not None:
                ctx = autotune_v2_fn(
                    mode="tune",
                    persistent_cache=True,
                    cache_root=cache_dir,
                    measurement_policy=cold_policy,
                )
                tuned_count += 1
            elif tune and autotune_ctx is not None:
                ctx = autotune_ctx(True)
                tuned_count += 1
            else:
                ctx = nullcontext()
            with ctx:
                mm_bf16(
                    x, w.t(), out=out, backend=backend,
                    pdl=backend in ("cute-dsl", "tgv"),
                )
            warmed += 1
    finally:
        if pg_set and set_pg_fn is not None:
            set_pg_fn(prev_pg)
    if warmed:
        torch.cuda.synchronize(device)
        logger.info(
            "small_m_bf16 prewarm completed: warmed=%d tuned=%d policy=%s world_sync=%s",
            warmed,
            tuned_count,
            policy_name,
            pg_set,
        )
    return warmed
