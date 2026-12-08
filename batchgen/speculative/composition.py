"""Narrow speculative factory seam; registration never chooses a fallback."""

from __future__ import annotations

from typing import Callable

from batchgen.contracts.spec_algorithm import SpecAlgorithm, SpecCapability
from batchgen.speculative.policy import AdaptiveSpecSchedulingPolicy

MODULE_CONTRACT = {
    "purpose": "Register speculative providers and construct policies and decode executors.",
    "state_lifetime": "process",
    "owned_mutable_state": ("_ALGORITHMS",),
    "allowed_collaborators": (
        "batchgen.contracts.spec_algorithm",
        "batchgen.speculative.policy",
        "batchgen.speculative.algorithms.dflash",
        "batchgen.speculative.algorithms.eagle3",
        "batchgen.speculative.algorithms.mtp",
        "batchgen.speculative.spec_adapter",
        "batchgen.speculative.vanilla_adapter",
    ),
}


def _eagle3(**kwargs):
    from batchgen.speculative.algorithms.eagle3 import Eagle3Algorithm

    return Eagle3Algorithm(**kwargs)


def _dflash(**kwargs):
    from batchgen.speculative.algorithms.dflash import DFlashAlgorithm

    return DFlashAlgorithm(**kwargs)


def _mtp(**kwargs):
    from batchgen.speculative.algorithms.mtp import NativeMtpAlgorithm

    return NativeMtpAlgorithm(**kwargs)


def _dfly(**kwargs):
    from batchgen.speculative.algorithms.mtp import HyV4DflyAlgorithm

    return HyV4DflyAlgorithm(**kwargs)


_ALGORITHMS: dict[str, Callable[..., SpecAlgorithm]] = {
    "eagle3": _eagle3,
    "dflash": _dflash,
    "mtp": _mtp,
    "dfly": _dfly,
}


def register_spec_algorithm(
    name: str, factory: Callable[..., SpecAlgorithm]
) -> None:
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise ValueError(
            "algorithm name must be non-empty without surrounding whitespace"
        )
    if not callable(factory):
        raise TypeError("algorithm factory must be callable")
    if name in _ALGORITHMS:
        raise ValueError(f"speculative algorithm already registered: {name}")
    _ALGORITHMS[name] = factory


def list_spec_algorithms() -> tuple[str, ...]:
    return tuple(sorted(_ALGORITHMS))


def create_spec_algorithm(name: str, **kwargs) -> SpecAlgorithm:
    if name not in _ALGORITHMS:
        raise KeyError(f"unknown speculative algorithm: {name}")
    algorithm = _ALGORITHMS[name](**kwargs)
    if not isinstance(algorithm, SpecAlgorithm) or not isinstance(
        algorithm.capability, SpecCapability
    ):
        raise TypeError(f"invalid speculative algorithm provider: {name}")
    if algorithm.name != name:
        raise ValueError("registered name does not match algorithm identity")
    return algorithm


def create_spec_scheduling_policy(**kwargs) -> AdaptiveSpecSchedulingPolicy:
    return AdaptiveSpecSchedulingPolicy(**kwargs)


def create_decode_step_executor(*, algorithm=None, policy=None, **kwargs):
    """None explicitly selects vanilla; every named algorithm must be registered.

    Algorithms are already loaded through their load/on_prefill lifecycle by
    the composition caller. Backend callbacks and tensor state are mandatory.
    """
    if algorithm is None:
        if policy is not None:
            raise ValueError(
                "vanilla execution does not accept a speculative policy"
            )
        from batchgen.speculative.vanilla_adapter import (
            VanillaDecodeStepExecutor,
        )

        return VanillaDecodeStepExecutor(**kwargs)
    if isinstance(algorithm, str):
        algorithm = create_spec_algorithm(algorithm)
    if policy is None:
        policy = create_spec_scheduling_policy()
    from batchgen.speculative.spec_adapter import SpeculativeDecodeStepExecutor

    return SpeculativeDecodeStepExecutor(
        algorithm=algorithm, policy=policy, **kwargs
    )
