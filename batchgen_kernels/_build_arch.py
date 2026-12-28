"""The architecture ``batchgen_kernels`` compiles for.

``BUILD_ARCH`` selects the extension list and the ``-gencode`` targets in
``setup.py``. An extension built for another architecture still IMPORTS; it
fails only at its first kernel launch with "no kernel image is available for
execution on the device", long after the build reported success. So the
architecture is resolved from the visible GPUs whenever there are any:

* GPUs visible, ``BUILD_ARCH`` unset: the GPUs' architecture.
* GPUs visible, ``BUILD_ARCH`` set: it must build device code for them, or the
  build is refused by name.
* No GPU visible (a build host): ``BUILD_ARCH`` as given, else the documented
  release default ``sm90a``.

Kept free of package imports so ``setup.py`` and the build scripts can load it
by path (``python batchgen_kernels/_build_arch.py`` prints the resolved value).
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

_LOGGER = logging.getLogger(__name__)

#: Compute capability -> the ``BUILD_ARCH`` whose build carries its device code.
DEVICE_BUILD_ARCH = {
    (9, 0): "sm90a",
    (10, 0): "sm100",
    (10, 3): "sm103a",
    (12, 0): "sm120",
}

#: Device architectures each ``BUILD_ARCH`` value builds device code for.
BUILD_ARCH_DEVICES = {
    "sm90a": frozenset({"sm90a"}),
    "sm100": frozenset({"sm100"}),
    "sm103a": frozenset({"sm103a"}),
    "sm120": frozenset({"sm120"}),
    # sm_80 + sm_90 (+ sm_100 on CUDA >= 12.8) and the sm90a extension list.
    "all": frozenset({"sm90a", "sm100"}),
}

#: Release default for a build host without a GPU.
DEFAULT_BUILD_ARCH = "sm90a"


class BuildArchError(RuntimeError):
    """The requested kernel architecture cannot serve the visible GPUs."""


def visible_device_build_arch() -> Optional[str]:
    """The ``BUILD_ARCH`` of the visible GPUs; ``None`` when none is visible."""
    try:
        import torch
    except ImportError:
        _LOGGER.warning(
            "torch is unavailable; skipping visible GPU build-arch detection")
        return None
    if not torch.cuda.is_available():
        return None
    archs = set()
    for index in range(torch.cuda.device_count()):
        capability = tuple(torch.cuda.get_device_capability(index))
        arch = DEVICE_BUILD_ARCH.get(capability)
        if arch is None:
            raise BuildArchError(
                f"GPU {index} has compute capability "
                f"{capability[0]}.{capability[1]}, for which batchgen_kernels "
                "has no build architecture")
        archs.add(arch)
    if len(archs) != 1:
        raise BuildArchError(
            f"the visible GPUs need different kernel architectures "
            f"{sorted(archs)}; build on one architecture at a time")
    return archs.pop()


def resolve_build_arch(requested: Optional[str],
                       device_arch: Optional[str]) -> str:
    """The ``BUILD_ARCH`` to build, given the request and the visible GPUs."""
    if requested is not None and requested not in BUILD_ARCH_DEVICES:
        raise BuildArchError(
            f"unsupported BUILD_ARCH={requested!r}; expected one of "
            f"{sorted(BUILD_ARCH_DEVICES)}")
    if device_arch is None:
        return requested or DEFAULT_BUILD_ARCH
    if requested is None:
        return device_arch
    if device_arch not in BUILD_ARCH_DEVICES[requested]:
        raise BuildArchError(
            f"BUILD_ARCH={requested} builds no device code for the visible "
            f"{device_arch} GPUs; set BUILD_ARCH={device_arch} or leave it "
            "unset")
    return requested


def resolve_from_environment() -> str:
    """``resolve_build_arch`` for this process's ``BUILD_ARCH`` and GPUs."""
    return resolve_build_arch(
        os.environ.get("BUILD_ARCH") or None, visible_device_build_arch())


if __name__ == "__main__":
    try:
        sys.stdout.write(f"{resolve_from_environment()}\n")
    except BuildArchError as exc:
        sys.stderr.write(f"BUILD_ARCH: {exc}\n")
        sys.exit(1)
