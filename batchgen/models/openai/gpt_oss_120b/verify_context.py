"""Context-local binding for active GPT-OSS serving verification metadata."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

MODULE_CONTRACT = {
    "purpose": "Hold the active GPT-OSS speculative verify context without importing other model packages.",
    "state_lifetime": "phase",
    "owned_mutable_state": ("_gpt_context",),
    "allowed_collaborators": (),
}

_gpt_context = ContextVar("gpt_verify_context", default=None)


def current_gpt_verify_context():
    return _gpt_context.get()


@contextmanager
def bind_gpt_verify_context(context):
    token = _gpt_context.set(context)
    try:
        yield
    finally:
        _gpt_context.reset(token)
