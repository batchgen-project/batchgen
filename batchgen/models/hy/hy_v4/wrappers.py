"""HY4 A49B attention + expert wrappers (e4 scaffold).

Planned wrappers (names final once e8 kernel plan is approved):
  HyV4AttnWrapper  — MLA+DSA with tail-dim indexer RoPE, sinks on every
                     branch, elementwise gate before o_proj.
  HyV4ExpertWrapper — 256-expert sigmoid router (selection-only bias,
                     renorm, routed scaling), clamped SwiGLU (routed
                     only), shared expert unclamped.
  iHC pre/post/head segments own the [tokens, 4, hidden] residual carry.
"""
# Intentionally no imports yet: nothing here may be importable before the
# implementations exist (no silent capability fallback).
