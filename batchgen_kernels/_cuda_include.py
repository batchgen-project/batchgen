"""CUDA development header resolution, shared by every build entry point.

One fact, many readers: ``op_builder`` (core_engine, JIT loads) and this
package's ``setup.py`` must assemble identical include directories, or an
image that ships the CUDA headers only as pip wheels compiles one and fails
the other. This module imports nothing from BatchGen so the kernels wheel
can build standalone.
"""

import os


def cuda_wheel_include_paths():
    """CUDA development include directories, when the system toolkit has none.

    Some container images ship the CUDA runtime only as pip wheels (for example
    Torch cu130 with CUDA 13 headers under ``<site-packages>/nvidia/cu13/include``
    while ``/usr/local/cuda/include`` has no ``cusparse.h``). Torch derives the
    compile-time CUDA root from the system path, so without this resolver every
    translation unit that includes ``ATen/cuda/CUDAContextLight.h`` fails on a
    missing ``cusparse.h``.

    When the toolkit at ``CUDA_HOME`` has the headers, returns its include
    directory: the host compiler of a ``CppExtension`` build (core_engine's
    ``.cpp`` units) receives no CUDA include from Torch, so returning an empty
    list causes those units to fail on ``cuda.h`` when ``CUDA_HOME`` points at
    a non-default toolkit location. Only when the toolkit lacks the header do
    the wheel directories stand in. When neither has it, the caller gets an
    empty list and the compiler's own error; ``require_cuda_headers`` is the
    loud check for that case.
    """
    import torch
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME and os.path.isfile(os.path.join(CUDA_HOME, "include", "cusparse.h")):
        return [os.path.join(CUDA_HOME, "include")]
    cuda = getattr(torch.version, "cuda", None)
    if not cuda:
        return []
    major = cuda.split(".")[0]
    site = os.path.dirname(os.path.dirname(os.path.abspath(torch.__file__)))
    roots = [os.path.join(site, "nvidia", f"cu{major}", "include")]
    # The CUDA 12 wheels use a per-library layout instead of one cuNN tree.
    nvidia = os.path.join(site, "nvidia")
    if os.path.isdir(nvidia):
        for entry in sorted(os.listdir(nvidia)):
            candidate = os.path.join(nvidia, entry, "include")
            if candidate not in roots and os.path.isdir(candidate):
                roots.append(candidate)
    return [root for root in roots if os.path.isdir(root)]


def require_cuda_headers(context="build"):
    """Fail by name when no CUDA development headers are reachable."""
    from torch.utils.cpp_extension import CUDA_HOME

    candidates = []
    if CUDA_HOME:
        candidates.append(os.path.join(CUDA_HOME, "include"))
    candidates.extend(cuda_wheel_include_paths())
    for directory in candidates:
        if os.path.isfile(os.path.join(directory, "cusparse.h")):
            return directory
    raise RuntimeError(
        f"{context}: no CUDA development headers found (cusparse.h is in none "
        f"of {candidates or ['<no candidate>']}). This image ships no toolkit "
        "headers and no nvidia-*-cu* wheel that carries them; install the "
        "channel's requirements file (batchgen/hardware/torch_pins.py names it)."
    )
