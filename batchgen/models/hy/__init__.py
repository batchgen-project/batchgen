"""HY model identifiers and configuration registration."""

FLASH_MODEL_NAMES = frozenset({
    "tencent/hy4-flash",
    "tencent/hy4-flash-fp8",
    "hy4-a12b",
    "hy_v4_flash",
    "tencent-hy4-flash",
    "hy4-flash",
})


def register_hy4_configs(register_config, a49b_config):
    """Register both exact model types without importing the registry during discovery."""
    from .hy_v4_flash import HyV4FlashConfig

    for config in (a49b_config, HyV4FlashConfig):
        register_config(config.model_type)(config)
