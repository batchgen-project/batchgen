"""Runtime compatibility check for batchgen_kernels.

batchgen_kernels is not on PyPI, so pip cannot enforce version constraints.
Process entry points call check_kernels_version() before any kernel import;
it raises a clear error if the kernel package is too old.
"""

import logging

from packaging.version import InvalidVersion, Version

logger = logging.getLogger(__name__)

# Minimum batchgen_kernels version required by this batchgen release.
# Bump this when batchgen starts using new kernel APIs.
MIN_KERNELS_VERSION = (0, 7, 0)

# First stable release containing FlashInfer #5176 in both the FA2 planner
# and paged launch. 0.7.0.post1 still omits the padding mask without split KV.
MIN_FLASHINFER_VERSION = Version("0.7.1")


def check_flashinfer_version(module):
    """Require the FA2 CUDA-graph padding-mask fix in the imported runtime.

    Graph plans launch padded CTAs even with split KV disabled. Older kernels
    read uninitialized request indices in those CTAs, particularly when a new
    local batch shape recycles a workspace. Use the upstream fix for every
    batch shape, rather than changing the scheduling mode for shrinking ranks.
    """
    installed = getattr(module, "__version__", None)
    try:
        version = Version(installed) if isinstance(installed, str) else None
    except InvalidVersion as exc:
        raise RuntimeError(f"FlashInfer has an invalid version: {installed!r}") from exc
    if version is None or version < MIN_FLASHINFER_VERSION:
        raise RuntimeError(
            f"FlashInfer >= {MIN_FLASHINFER_VERSION} is required for FA2 "
            "CUDA-graph padding masks with split KV disabled (FlashInfer #5176); "
            f"imported version is {installed!r}. Upgrade flashinfer-python and "
            "its matching kernel packages before starting workers."
        )

# First stable release containing FlashInfer #5176 in both the FA2 planner
# and paged launch. 0.7.0.post1 still omits the padding mask without split KV.
MIN_FLASHINFER_VERSION = Version("0.7.1")


def check_flashinfer_version(module):
    """Require the FA2 CUDA-graph padding-mask fix in the imported runtime.

    Graph plans launch padded CTAs even with split KV disabled. Older kernels
    read uninitialized request indices in those CTAs, particularly when a new
    local batch shape recycles a workspace. Use the upstream fix for every
    batch shape, rather than changing the scheduling mode for shrinking ranks.
    """
    installed = getattr(module, "__version__", None)
    try:
        version = Version(installed) if isinstance(installed, str) else None
    except InvalidVersion as exc:
        raise RuntimeError(f"FlashInfer has an invalid version: {installed!r}") from exc
    if version is None or version < MIN_FLASHINFER_VERSION:
        raise RuntimeError(
            f"FlashInfer >= {MIN_FLASHINFER_VERSION} is required for FA2 "
            "CUDA-graph padding masks with split KV disabled (FlashInfer #5176); "
            f"imported version is {installed!r}. Upgrade flashinfer-python and "
            "its matching kernel packages before starting workers."
        )


def check_kernels_version():
    """Check batchgen_kernels version compatibility; process entry points call it."""
    try:
        import batchgen_kernels
    except ImportError as exc:
        raise RuntimeError(
            "batchgen_kernels is required; install the matching AOT wheel before "
            "starting BatchGen"
        ) from exc

    if not hasattr(batchgen_kernels, "version_info"):
        raise RuntimeError(
            "batchgen_kernels has no version_info attribute; refusing an "
            "unverifiable/source-only kernel package"
        )

    installed = batchgen_kernels.version_info
    if installed < MIN_KERNELS_VERSION:
        min_str = ".".join(str(x) for x in MIN_KERNELS_VERSION)
        cur_str = batchgen_kernels.__version__
        raise RuntimeError(
            f"batchgen requires batchgen_kernels >= {min_str}, "
            f"found {cur_str}. Rebuild: pip install -e batchgen_kernels/ --no-build-isolation"
        )
