"""K5 contract and behavior tests for Phase E2-a model-owned hooks.

Uses AST-isolated class compilation (the same pattern as
``tests/unit/test_deepseekv3_phase_hooks.py``) so every registered
ParallelStrategyManager's hook definitions are verified on CPU-only
environments without requiring ``triton`` or CUDA extensions.
"""

from __future__ import annotations

import ast
import logging
import sys
import types
from pathlib import Path

import pytest

from batchgen.model_hooks import MODEL_HOOK_SIGNATURES, verify_model_hooks
from batchgen.worker.worker_lifecycle_engine import verify_manager_model_hooks

REPO = Path(__file__).resolve().parents[2]

ALL_PSM_SPECS = (
    ("batchgen/models/deepseek/deepseekv3/Parallel_Strategy_Manager.py", "DeepseekV3ParallelStrategyManager"),
    ("batchgen/models/deepseek/deepseekv4_flash/Parallel_Strategy_Manager.py", "DeepSeekV4FlashParallelStrategyManager"),
    ("batchgen/models/glm/glm5/Parallel_Strategy_Manager.py", "GLM5ParallelStrategyManager"),
    ("batchgen/models/hy/hy_v4/Parallel_Strategy_Manager.py", "HyV4ParallelStrategyManager"),
    ("batchgen/models/minimax/minimax_m25/Parallel_Strategy_Manager.py", "MiniMaxM25ParallelStrategyManager"),
    ("batchgen/models/moonshotai/kimi_k25/Parallel_Strategy_Manager.py", "KimiK25ParallelStrategyManager"),
    ("batchgen/models/moonshotai/kimi_linear/Parallel_Strategy_Manager.py", "KimiLinearParallelStrategyManager"),
    ("batchgen/models/openai/gpt_oss_120b/Parallel_Strategy_Manager.py", "GptOssParallelStrategyManager"),
)


def _isolated_psm_hooks_class(rel_path: str, class_name: str, extra_methods=()):
    path = REPO / rel_path
    tree = ast.parse(path.read_text(), filename=str(path))
    source_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    wanted = set(MODEL_HOOK_SIGNATURES) | set(extra_methods)
    methods = [
        node
        for node in source_class.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    isolated = ast.Module(
        body=[
            ast.ClassDef(
                name=class_name,
                bases=[],
                keywords=[],
                body=methods,
                decorator_list=[],
            )
        ],
        type_ignores=[],
    )
    namespace = {"logging": logging}
    exec(compile(ast.fix_missing_locations(isolated), str(path), "exec"), namespace)
    return namespace[class_name]


@pytest.mark.parametrize("rel_path,class_name", ALL_PSM_SPECS)
def test_every_registered_psm_satisfies_model_hooks_contract(rel_path, class_name):
    cls = _isolated_psm_hooks_class(rel_path, class_name)
    instance = cls()
    assert verify_model_hooks(instance) == []
    verify_manager_model_hooks(parallel_manager=instance)


def test_missing_or_drifted_model_hook_fails_loudly_by_name():
    class EmptyManager:
        pass

    errors = verify_model_hooks(EmptyManager())
    assert len(errors) == len(MODEL_HOOK_SIGNATURES)
    for hook_name in MODEL_HOOK_SIGNATURES:
        assert any(hook_name in err for err in errors), (hook_name, errors)

    with pytest.raises(RuntimeError, match="model hook contract failed"):
        verify_manager_model_hooks(parallel_manager=EmptyManager())


def test_glm5_hooks_own_lmhead_key_and_wgmma_buffer_release(monkeypatch):
    cls = _isolated_psm_hooks_class(
        "batchgen/models/glm/glm5/Parallel_Strategy_Manager.py",
        "GLM5ParallelStrategyManager",
        extra_methods=("_dispatch_trace_flag_enabled",),
    )
    mgr = cls()
    assert mgr.prefill_lmhead_fp32_debug_key() == "glm5_lmhead_fp32"
    assert mgr.prefill_profile_debug_key() is None
    assert mgr.legacy_decode_uses_mask_position_ids() is False

    freed = []

    class FakeBufs:
        def free_buffers(self):
            freed.append("freed")

    fake_moe = types.SimpleNamespace(_wgmma_shared_bufs=FakeBufs(), _wgmma_next_layer_id=7)
    fake_mod = types.SimpleNamespace(Glm5MoE=fake_moe)
    monkeypatch.setitem(sys.modules, "batchgen.models.glm.glm5.model", fake_mod)
    mgr.release_class_level_buffers()
    assert freed == ["freed"]
    assert fake_moe._wgmma_shared_bufs is None
    assert fake_moe._wgmma_next_layer_id == 0


def test_deepseek_hooks_toggle_flash_attention_and_legacy_position_ids():
    for rel_path, cls_name in ALL_PSM_SPECS[:2]:
        cls = _isolated_psm_hooks_class(rel_path, cls_name)
        mgr = cls()
        fake_model = types.SimpleNamespace(model=types.SimpleNamespace(_use_flash_attention_2=True))
        mgr.prepare_model_attention_for_phase(fake_model, "prefill")
        assert fake_model.model._use_flash_attention_2 is False
        mgr.prepare_model_attention_for_phase(fake_model, "decode")
        assert fake_model.model._use_flash_attention_2 is True
        assert mgr.legacy_decode_uses_mask_position_ids() is True
        assert mgr.prefill_profile_debug_key() is None
        assert mgr.prefill_lmhead_fp32_debug_key() is None


def test_kimi_linear_hooks_declare_prefill_profile_key():
    cls = _isolated_psm_hooks_class(
        "batchgen/models/moonshotai/kimi_linear/Parallel_Strategy_Manager.py",
        "KimiLinearParallelStrategyManager",
    )
    mgr = cls()
    assert mgr.prefill_profile_debug_key() == "k3_prefill_profile"
    assert mgr.prefill_lmhead_fp32_debug_key() is None
    assert mgr.legacy_decode_uses_mask_position_ids() is False


def _make_valid_sync_manager_cls():
    namespace = {}
    for hook_name, params in MODEL_HOOK_SIGNATURES.items():
        sig = ", ".join(params)
        body = "self.released = True" if hook_name == "release_class_level_buffers" else "return None"
        exec(f"def {hook_name}({sig}):\n    {body}\n", namespace)
    return type("ValidSyncManager", (), {name: namespace[name] for name in MODEL_HOOK_SIGNATURES})


def test_async_and_generator_lifecycle_hooks_are_rejected_and_sync_cleanup_executes():
    base_cls = _make_valid_sync_manager_cls()
    ok_mgr = base_cls()
    ok_mgr.released = False
    assert verify_model_hooks(ok_mgr) == []
    verify_manager_model_hooks(parallel_manager=ok_mgr)
    ok_mgr.release_class_level_buffers()
    assert ok_mgr.released is True

    class AsyncCleanupManager(base_cls):
        async def release_class_level_buffers(self):
            self.released = True

    async_errors = verify_model_hooks(AsyncCleanupManager())
    assert len(async_errors) == 1
    assert "release_class_level_buffers" in async_errors[0]
    assert "synchronous" in async_errors[0]
    with pytest.raises(RuntimeError, match="model hook contract failed"):
        verify_manager_model_hooks(parallel_manager=AsyncCleanupManager())

    class GeneratorCleanupManager(base_cls):
        def release_class_level_buffers(self):
            self.released = True
            yield

    gen_errors = verify_model_hooks(GeneratorCleanupManager())
    assert len(gen_errors) == 1
    assert "generator" in gen_errors[0]

    class AsyncGenCleanupManager(base_cls):
        async def release_class_level_buffers(self):
            self.released = True
            yield

    agen_errors = verify_model_hooks(AsyncGenCleanupManager())
    assert len(agen_errors) == 1
    assert "async generator" in agen_errors[0]


def test_instance_shadowing_and_custom_getattribute_are_rejected_without_executing_hooks():
    base_cls = _make_valid_sync_manager_cls()

    # 1. Shadowing a required hook on the instance (e.g. inside __init__) must fail loudly.
    shadowed = base_cls()
    shadowed.on_decode_round_cleanup = None
    errors = verify_model_hooks(shadowed)
    assert len(errors) == 1
    assert "on_decode_round_cleanup" in errors[0]
    assert "shadows" in errors[0]
    with pytest.raises(RuntimeError, match="model hook contract failed"):
        verify_manager_model_hooks(parallel_manager=shadowed)

    # 2. Shadowing with a callable (e.g. lambda) must also be rejected.
    shadowed_fn = base_cls()
    shadowed_fn.on_decode_round_cleanup = lambda: None
    fn_errors = verify_model_hooks(shadowed_fn)
    assert len(fn_errors) == 1
    assert "shadows" in fn_errors[0]

    # 3. Custom __getattribute__ redirecting lookup away from the verified method must fail.
    class RedirectingManager(base_cls):
        def __getattribute__(self, item):
            if item == "on_decode_round_cleanup":
                return None
            return super().__getattribute__(item)

    redir_errors = verify_model_hooks(RedirectingManager())
    assert len(redir_errors) == 1
    assert "did not bind" in redir_errors[0]

    # 4. Verification must never execute hook bodies (e.g. release_class_level_buffers).
    clean = base_cls()
    clean.released = False
    assert verify_model_hooks(clean) == []
    assert clean.released is False


def test_spoofed_dunder_signature_and_wrapped_cannot_bypass_code_inspection():
    import inspect

    base_cls = _make_valid_sync_manager_cls()
    good = base_cls.configure_decode_dispatch_trace

    def bad(self):
        return None

    bad.__signature__ = inspect.signature(good)
    bad.__wrapped__ = good

    class SpoofedSigManager(base_cls):
        configure_decode_dispatch_trace = bad

    errors = verify_model_hooks(SpoofedSigManager())
    assert len(errors) == 1
    assert "configure_decode_dispatch_trace" in errors[0]
    assert "do not match the contract" in errors[0]

    def bad_varargs(self, debug, batch_sequences, rank, *extra):
        return None

    bad_varargs.__signature__ = inspect.signature(good)

    class SpoofedVarargsManager(base_cls):
        configure_decode_dispatch_trace = bad_varargs

    varargs_errors = verify_model_hooks(SpoofedVarargsManager())
    assert any("*extra is not allowed" in e for e in varargs_errors), varargs_errors

    def bad_posonly_and_default(self, debug, /, batch_sequences, *, rank=0):
        return None

    bad_posonly_and_default.__signature__ = inspect.signature(good)

    class SpoofedKindManager(base_cls):
        configure_decode_dispatch_trace = bad_posonly_and_default

    kind_errors = verify_model_hooks(SpoofedKindManager())
    assert any("positional-only" in e for e in kind_errors), kind_errors
    assert any("keyword-only" in e for e in kind_errors), kind_errors
    assert any("must not have a default" in e for e in kind_errors), kind_errors
