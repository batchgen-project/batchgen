"""HY4 A49B (Tencent HY4 flagship) — BatchGen integration package.

Exact-model registration (FAIL FAST: registries key on the exact model, never
a family prefix). Checkpoint: HF tencent/Hy4 (model_type "hy_v4_vl",
architectures ["HYV4VLForConditionalGeneration"]; the nested text_config
carries model_type "hy_v4"). Text path first; the vision tower is a follow-up
sub-project (batchgen-hy4-a49b-model-support, Scope).

Config registration is wired when Hy4Config lands; importing this package
before that must raise, not silently register a stub.
"""

raise NotImplementedError(
    "hy_v4 (HY4 A49B) scaffold: config class not implemented yet — "
    "see knowledge/projects/batchgen/sub-projects/hy4-a49b-model-support/ "
    "(e4 in progress; no silent stub registration by design)"
)
