"""HY4 A49B (Tencent HY4 flagship, HF tencent/Hy4) — BatchGen package.

Exact-model registration (FAIL FAST: registries key on the exact model,
never a family prefix). Importing this package registers HyV4Config under
model_type "hy_v4_vl" via the register_config decorator.

Text path first; the vision tower is a follow-up sub-project
(batchgen-hy4-a49b-model-support, Scope).
"""

from .config import HyV4Config  # noqa: F401  (import registers the config)

# The registry already imports this family entry point during discovery.
# Keep the Flash config a leaf so both config classes can be imported directly.
from batchgen.config.model_registry import register_config
from ..hy_v4_flash.config import HyV4FlashConfig

register_config("hy_v4_flash")(HyV4FlashConfig)
