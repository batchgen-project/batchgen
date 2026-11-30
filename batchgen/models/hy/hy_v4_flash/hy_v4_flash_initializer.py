"""HY4 flash / A12B initializer — e4 registration stub (FAIL LOUD).

Exact-name dispatch only; construction refuses by name until the
implementation lands (compressed indexer, mixed DSA/SWA stack, engram and
per-layer-type rope are new seams — see the A12B e8 sketch).
"""

from batchgen.models.hy.hy_v4_flash.config import HyV4FlashConfig  # noqa: F401


class HyV4FlashInitializer:
    def __init__(self, input_arguments):
        raise NotImplementedError(
            "hy_v4_flash (HY4 flash / A12B, tencent/Hy4-flash) is registered "
            "but not implemented yet: e4 scaffold stage of "
            "batchgen-hy4-a12b-model-support. Refusing by name rather than "
            "serving a stub."
        )
