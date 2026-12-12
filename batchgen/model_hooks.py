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

"""Required model lifecycle hooks and predicates.

Responsibility: Check that model managers implement the required synchronous hooks at startup.
Owns: None (stateless).
Depends on: Python signature and function inspection.
Out of scope: Implementing model behavior or dispatching worker calls.

Every registered parallel strategy manager must explicitly implement every
hook listed in :data:`MODEL_HOOK_SIGNATURES`. The worker calls these hooks
unconditionally instead of branching on model family names or probing with
``hasattr`` / ``getattr`` fallbacks.

:func:`verify_model_hooks` checks every required hook by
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

MODEL_HOOK_SIGNATURES = types.MappingProxyType(
    {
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
)


def _signature_errors(
    owner: str, name: str, member: Any, expected: tuple[str, ...]
) -> List[str]:
    where = f"{owner}.{name}"
    if not inspect.isfunction(member):
        return [
            f"{where}: must be a plain instance method, "
            f"got {type(member).__name__}"
        ]
    code = member.__code__
    co_flags = code.co_flags
    if inspect.iscoroutinefunction(member) or (
        co_flags & (inspect.CO_COROUTINE | inspect.CO_ITERABLE_COROUTINE)
    ):
        return [f"{where}: must be a synchronous method, got coroutine function (async def)"]
    if inspect.isasyncgenfunction(member) or (co_flags & inspect.CO_ASYNC_GENERATOR):
        return [f"{where}: must be a synchronous method, got async generator function"]
    if inspect.isgeneratorfunction(member) or (co_flags & inspect.CO_GENERATOR):
        return [f"{where}: must be a synchronous method, got generator function"]
    errors: List[str] = []
    posonly_count = code.co_posonlyargcount
    arg_count = code.co_argcount
    kwonly_count = code.co_kwonlyargcount
    total_named = arg_count + kwonly_count
    varnames = code.co_varnames
    var_idx = total_named
    if co_flags & inspect.CO_VARARGS:
        errors.append(f"{where}: *{varnames[var_idx]} is not allowed")
        var_idx += 1
    if co_flags & inspect.CO_VARKEYWORDS:
        errors.append(f"{where}: **{varnames[var_idx]} is not allowed")
    names = tuple(varnames[:total_named])
    if names != expected:
        errors.append(
            f"{where}: parameters ({', '.join(names)}) do not match the "
            f"contract ({', '.join(expected)})"
        )
        return errors
    defaults = member.__defaults__ or ()
    default_start = arg_count - len(defaults)
    kwdefaults = member.__kwdefaults__ or {}
    for idx, param_name in enumerate(names):
        if idx < posonly_count:
            errors.append(
                f"{where}: parameter {param_name!r} must be positional-or-"
                "keyword, got positional-only"
            )
        elif idx >= arg_count:
            errors.append(
                f"{where}: parameter {param_name!r} must be positional-or-"
                "keyword, got keyword-only"
            )
        if idx < arg_count and idx >= default_start:
            errors.append(
                f"{where}: parameter {param_name!r} must not have a default"
            )
        elif idx >= arg_count and param_name in kwdefaults:
            errors.append(
                f"{where}: parameter {param_name!r} must not have a default"
            )
    return errors


def verify_sync_bound_hook(
    manager: Any,
    name: str,
    expected: tuple[str, ...],
    *,
    missing_label: str = "model hook",
) -> tuple[Any | None, List[str]]:
    """Validate one required synchronous bound instance method on ``manager``."""
    cls = type(manager)
    owner = cls.__qualname__
    try:
        member = inspect.getattr_static(cls, name)
    except AttributeError:
        return None, [f"{owner}.{name}: required {missing_label} is missing"]
    sig_errors = _signature_errors(owner, name, member, expected)
    if sig_errors:
        return member, sig_errors
    try:
        inst_static = inspect.getattr_static(manager, name)
    except AttributeError:
        return member, [f"{owner}.{name}: required {missing_label} is missing on instance"]
    if inst_static is not member:
        return member, [
            f"{owner}.{name}: instance attribute shadows required class method "
            f"(got {type(inst_static).__name__})"
        ]
    try:
        bound = getattr(manager, name)
    except Exception as exc:
        return member, [
            f"{owner}.{name}: failed to bind required {missing_label} on instance "
            f"({type(exc).__name__}: {exc})"
        ]
    if not (
        isinstance(bound, types.MethodType)
        and bound.__func__ is member
        and bound.__self__ is manager
    ):
        return member, [
            f"{owner}.{name}: instance lookup did not bind to the verified "
            f"class method (got {type(bound).__name__})"
        ]
    return member, []


def verify_model_hooks(manager: Any) -> List[str]:
    """Return one readable error per missing, drifted, or shadowed model hook on ``manager``."""
    errors: List[str] = []
    for name, expected in MODEL_HOOK_SIGNATURES.items():
        _, hook_errors = verify_sync_bound_hook(
            manager, name, expected, missing_label="model hook"
        )
        errors.extend(hook_errors)
    return errors


__all__ = ["MODEL_HOOK_SIGNATURES", "verify_model_hooks", "verify_sync_bound_hook"]
