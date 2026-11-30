"""HY4 flash / A12B (HF tencent/Hy4-flash) — BatchGen package.

Second support line of the HY4 family. Registers its OWN config under exact
model_type "hy_v4_flash" — there is deliberately no family fallback from or
to hy_v4 (A49B): the two lines differ structurally (mixed DSA/SWA stack,
compressed indexer, engram, per-layer-type rope).
"""

from .config import HyV4FlashConfig  # noqa: F401  (registers "hy_v4_flash")
