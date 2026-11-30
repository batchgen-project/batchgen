"""HY4 A49B initializer — e4 registration stub (FAIL LOUD).

The dispatch entry in batchgen/get_initializer.py resolves here so the
hy_v4 line is declared in the registration seam (exact names only — the
substring "hy4" alone must never match: it would also catch hy4-flash,
which is a different architecture with its own package). Construction
refuses by name until the implementation lands per the e8 kernel plan;
a silent stub model would violate the no-silent-fallback rule.
"""

from batchgen.models.hy.hy_v4.config import HyV4Config  # noqa: F401


class HyV4Initializer:
    def __init__(self, input_arguments):
        raise NotImplementedError(
            "hy_v4 (HY4 A49B, tencent/Hy4) is registered but not implemented "
            "yet: e4 scaffold stage of batchgen-hy4-a49b-model-support. "
            "Refusing by name rather than serving a stub."
        )
