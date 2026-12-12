"""The cost-profile arm is a launch parameter, and the cache follows it.

Scoring the packer's targets by predicted seconds (profile) and balancing their
computed tokens (no profile) are the two arms of the packing comparison. The
arm is a property of the server (``--prefix-rank-cost-profile``): the engine
reads its deployment config, so every rank resolves the same arm. The
deployment's profile lookup is cached PER ARM on
``PrefixReuseState.prefix_rank_cost_profiles``, so the cache can never answer
for the other arm.
"""

import ast
from pathlib import Path

import pytest
import torch

from batchgen.prefix_reuse.executor_cost import (
    PROFILES,
    find_executor_cost_profile,
)
from batchgen.worker.prefill_engine import PrefillDeploymentConfig, PrefillEngine
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker.rank_context import RankContext


INTAKE = Path(__file__).resolve().parents[2] / "batchgen" / "worker" / "admission" / "intake.py"
ENGINE = Path(__file__).resolve().parents[2] / "batchgen" / "worker" / "prefill_engine.py"

K3_MODEL = "moonshotai/Kimi-Linear-48B-A3B-Instruct"
SM90 = (9, 0)
MEM_141G = int(141 * 1024 ** 3)
WORLD = 16
G = 8


def _class_method_ast(path, class_name, name):
    tree = ast.parse(path.read_text())
    klass = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    return next(
        node
        for node in klass.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _engine_method_ast(name):
    return _class_method_ast(ENGINE, "PrefillEngine", name)


class _Props:
    major, minor = SM90
    total_memory = MEM_141G


def _engine(*, model=K3_MODEL, world=WORLD, group=G, cost_profile="on"):
    cfg = PrefillDeploymentConfig(
        model_name=model,
        prefix_rank_cost_profile=cost_profile,
    )
    prefix_reuse = PrefixReuseState(rank=0, world_size=world)
    rank_ctx = RankContext(
        rank=0,
        world_size=world,
        local_rank=0,
        local_world_size=min(8, world),
        decode_group_size=group,
    )
    return PrefillEngine(
        config=cfg,
        prefix_reuse=prefix_reuse,
        rank_ctx=rank_ctx,
    )


@pytest.fixture(autouse=True)
def _device_properties(monkeypatch):
    """One H200-class device, so the real lookup can match on it."""
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: _Props,
        raising=False,
    )


# ------------------------------------------------------- the table entry --- #


def test_the_k3_entry_matches_this_deployment():
    profile = find_executor_cost_profile(K3_MODEL, SM90, MEM_141G, WORLD, G)
    assert profile is not None
    assert (profile.model, profile.group_size, profile.world_size) == (
        "kimi-linear-48b-a3b-instruct",
        G,
        WORLD,
    )


@pytest.mark.parametrize(
    "kwargs,why",
    [
        (dict(group_size=1), "a pure-DP rank is not an 8-rank serve group"),
        (dict(world_size=8), "the fit saw one world only"),
        (dict(compute_capability=(10, 0)), "another compute capability"),
        (dict(total_memory_bytes=int(96 * 1024 ** 3)), "another memory class"),
        (dict(model_name="moonshotai/Kimi-Linear-96B-A6B"), "another checkpoint"),
        (
            dict(model_name="moonshotai/Kimi-Linear-48B-A3B"),
            "the base name is not the served Instruct checkpoint",
        ),
    ],
)
def test_the_entry_refuses_every_neighbouring_layout(kwargs, why):
    call = dict(
        model_name=K3_MODEL,
        compute_capability=SM90,
        total_memory_bytes=MEM_141G,
        world_size=WORLD,
        group_size=G,
    )
    call.update(kwargs)
    assert find_executor_cost_profile(**call) is None, why


def test_per_chunk_is_pinned_and_the_rest_are_positive():
    profile = find_executor_cost_profile(K3_MODEL, SM90, MEM_141G, WORLD, G)
    assert profile.per_chunk == 0.0
    assert profile.per_1e5_computed_tokens > 0
    assert profile.per_1e9_attention_pairs > 0
    assert profile.per_100_item_rows > 0
    base = profile.seconds(10_000, 10 ** 8, 50, 1)
    assert profile.seconds(10_000, 10 ** 8, 50, 4) == base


def test_the_gpt_oss_entry_is_untouched():
    assert any(
        profile.model == "gpt-oss-120b" and profile.group_size == 1
        for profile in PROFILES
    )


# ------------------------------------------------------------- the arm --- #


@pytest.mark.parametrize("value,expected", [("on", False), ("off", True)])
def test_the_arm_is_the_launch_value(value, expected):
    assert _engine(cost_profile=value)._prefix_rank_cost_profile_disabled([]) is expected


@pytest.mark.parametrize("value", ["", "0", "OFF", " off ", True, 1, "disabled"])
def test_a_value_the_launcher_cannot_produce_is_refused_not_read_as_on(value):
    engine = _engine(cost_profile=value)
    with pytest.raises(ValueError, match="must be 'on' or 'off'"):
        engine._prefix_rank_cost_profile_disabled([])


def test_explicit_none_value_falls_back_to_config_and_invalid_config_raises():
    engine = _engine(cost_profile=None)
    with pytest.raises(ValueError, match="must be 'on' or 'off'"):
        engine._prefix_rank_cost_profile_disabled([])


# ----------------------------------------------------------- the cache --- #


def test_the_default_arm_resolves_the_profile():
    engine = _engine()
    profile = engine._cached_prefix_rank_cost_profile(False)
    assert profile is not None and profile.model == "kimi-linear-48b-a3b-instruct"


def test_the_off_arm_resolves_to_the_token_balance_fallback():
    assert _engine()._cached_prefix_rank_cost_profile(True) is None


def test_both_arms_alternate_in_one_process():
    engine = _engine()
    seen = [
        engine._cached_prefix_rank_cost_profile(disabled)
        for disabled in (False, True, False, True, False)
    ]
    assert [item is None for item in seen] == [False, True, False, True, False]
    assert seen[0] is seen[2] is seen[4]
    assert set(engine.prefix_reuse.prefix_rank_cost_profiles) == {False, True}


def test_the_arms_do_not_share_a_cache_entry(monkeypatch):
    engine = _engine()
    calls = []
    import batchgen.prefix_reuse.executor_cost as module

    real = module.find_executor_cost_profile

    def counting(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "find_executor_cost_profile", counting)
    engine._cached_prefix_rank_cost_profile(True)
    assert calls == [], "the off arm must not even look a profile up"
    engine._cached_prefix_rank_cost_profile(False)
    engine._cached_prefix_rank_cost_profile(False)
    assert len(calls) == 1, "the on arm looks up once and caches"


def test_a_deployment_without_an_entry_falls_back_on_both_arms():
    engine = _engine(model="some/unfitted-model")
    assert engine._cached_prefix_rank_cost_profile(False) is None
    assert engine._cached_prefix_rank_cost_profile(True) is None


# --------------------------------------------------------- call sites --- #


@pytest.mark.parametrize(
    "method,kwarg",
    [
        ("pack_decode_dp_groups_for_sharing", "profile"),
        ("assign_ranks_for_prefix_sharing", "get_cost_profile"),
    ],
)
def test_both_packer_call_sites_pass_the_server_arm(method, kwarg):
    node = _class_method_ast(INTAKE, "IntakePolicy", method)
    kwonly = {arg.arg for arg in node.args.kwonlyargs}
    assert kwarg in kwonly
    body = ast.unparse(node)
    assert "prefix_rank_cost_profile" not in body
    disabled_body = ast.unparse(_engine_method_ast("_prefix_rank_cost_profile_disabled"))
    assert "self._config.prefix_rank_cost_profile" in disabled_body


def test_the_cache_is_keyed_and_never_a_single_attribute():
    body = ast.unparse(_engine_method_ast("_cached_prefix_rank_cost_profile"))
    assert "prefix_rank_cost_profiles" in body
    assert "key = bool(disabled)" in body
    assert "hasattr(self, '_prefix_rank_cost_profile')" not in body
