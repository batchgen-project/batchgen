# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                            #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
#  you may not use this file except in compliance with the license.             #
#                                                                               #
#  you may obtain a copy of the license at                                      #
#                                                                               #
#                  http://www.apache.org/licenses/license-2.0                   #
#                                                                               #
#  unless required by applicable law or agreed to in writing, software          #
#  distributed under the license is distributed on an "as is" basis,            #
#  without warranties or conditions of any kind, either express or implied.     #
#  see the license for the specific language governing permissions and          #
#  limitations under the license.                                               #
# ---------------------------------------------------------------------------- #

"""Required model-owned lifecycle hooks and predicates (Phase E2-a).

Every registered parallel strategy manager must explicitly implement every
hook listed in :data:`MODEL_HOOK_SIGNATURES`. The worker calls these hooks
unconditionally instead of branching on model family names or probing with
``hasattr`` / ``getattr`` fallbacks.

Per K5 / FAIL FAST, :func:`verify_model_hooks` checks every required hook by
name and parameter signature at startup so a model missing a hook fails loudly
before serving rather than silently taking an implicit default.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": 'Declare startup-verified model lifecycle, timing, and diagnostic hook signatures.',
    "state_lifetime": 'stateless',
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}

import inspect
import types
from typing import Any, List

MODEL_HOOK_SIGNATURES = {
    "configure_decode_dispatch_trace": ("self", "debug", "batch_sequences", "rank"),
    "flush_decode_dispatch_trace": ("self", "reason", "rank"),
    "release_class_level_buffers": ("self",),
    "prepare_model_attention_for_phase": ("self", "model", "phase"),
    "legacy_decode_uses_mask_position_ids": ("self",),
    "prefill_profile_debug_key": ("self",),
    "prefill_lmhead_fp32_debug_key": ("self",),
    "reset_prefill_profile": ("self", "enabled"),
    "emit_prefill_profile_log": (
        "self",
        "profile_topk",
        "rank",
        "local_rank",
        "core_engine",
        "weight_passes",
    ),
    "on_decode_step_metadata": ("self", "cache_seqlens", "index_topk"),
    "on_decode_step_empty": ("self",),
    "on_decode_round_cleanup": ("self",),
    "log_prefill_timing": ("self",),
    "log_decode_timing": ("self",),
}


def _signature_errors(
    owner: str, name: str, member: Any, expected: tuple[str, ...]
) -> List[str]:
    where = f"{owner}.{name}"
    if not inspect.isfunction(member):
        return [
            f"{where}: must be a plain instance method, "
            f"got {type(member).__name__}"
        ]
    if inspect.iscoroutinefunction(member):
        return [f"{where}: must be a synchronous method, got coroutine function (async def)"]
    if inspect.isasyncgenfunction(member):
        return [f"{where}: must be a synchronous method, got async generator function"]
    if inspect.isgeneratorfunction(member):
        return [f"{where}: must be a synchronous method, got generator function"]
    errors: List[str] = []
    params = list(
        inspect.signature(member, follow_wrapped=False).parameters.values()
    )
    for param in params:
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            errors.append(f"{where}: *{param.name} is not allowed")
        elif param.kind is inspect.Parameter.VAR_KEYWORD:
            errors.append(f"{where}: **{param.name} is not allowed")
    named = [
        param
        for param in params
        if param.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    names = tuple(param.name for param in named)
    if names != expected:
        errors.append(
            f"{where}: parameters ({', '.join(names)}) do not match the "
            f"contract ({', '.join(expected)})"
        )
        return errors
    for param in named:
        if param.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD:
            errors.append(
                f"{where}: parameter {param.name!r} must be positional-or-"
                f"keyword, got {param.kind.description}"
            )
        if param.default is not inspect.Parameter.empty:
            errors.append(
                f"{where}: parameter {param.name!r} must not have a default"
            )
    return errors


def verify_model_hooks(manager: Any) -> List[str]:
    """Return one readable error per missing, drifted, or shadowed model hook on ``manager``."""
    cls = type(manager)
    owner = cls.__qualname__
    errors: List[str] = []
    for name, expected in MODEL_HOOK_SIGNATURES.items():
        try:
            member = inspect.getattr_static(cls, name)
        except AttributeError:
            errors.append(f"{owner}.{name}: required model hook is missing")
            continue
        sig_errors = _signature_errors(owner, name, member, expected)
        if sig_errors:
            errors.extend(sig_errors)
            continue
        try:
            inst_static = inspect.getattr_static(manager, name)
        except AttributeError:
            errors.append(f"{owner}.{name}: required model hook is missing on instance")
            continue
        if inst_static is not member:
            errors.append(
                f"{owner}.{name}: instance attribute shadows required class method "
                f"(got {type(inst_static).__name__})"
            )
            continue
        try:
            bound = getattr(manager, name)
        except Exception as exc:
            errors.append(
                f"{owner}.{name}: failed to bind required model hook on instance "
                f"({type(exc).__name__}: {exc})"
            )
            continue
        if not (
            isinstance(bound, types.MethodType)
            and bound.__func__ is member
            and bound.__self__ is manager
        ):
            errors.append(
                f"{owner}.{name}: instance lookup did not bind to the verified "
                f"class method (got {type(bound).__name__})"
            )
    return errors


__all__ = ["MODEL_HOOK_SIGNATURES", "verify_model_hooks"]
