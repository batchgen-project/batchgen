"""Shared host-memory accounting contract: exact allocator identities vs reserves.

Covers the frozen Track 0 seams: ``HostMemoryTerm`` / ``HostAuxStateModel``
(contracts), the hy_v4_flash ``FlashHostPages`` byte identity and its
model-layer declaration (``get_model_aux_host_state``), the plan's labelled
terms, and the new launch capabilities.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import batchgen.runtime.host_memory_preflight as preflight
from batchgen.contracts.server_launch import (
    HOST_TERM_EXACT,
    HOST_TERM_RESERVE,
    HostAuxStateModel,
    HostMemoryTerm,
    ModelLaunchCapabilities,
)
from batchgen.models.host_weight_budgets import (
    flash_host_pages_bytes,
    flash_host_pages_record_bytes,
)

GIB = preflight.GIB


# --------------------------------------------------------------------------- #
#  Contract value types                                                       #
# --------------------------------------------------------------------------- #


def test_host_memory_term_validates_kind_and_sign():
    HostMemoryTerm("weights", 1, HOST_TERM_EXACT, "checkpoint-index")
    with pytest.raises(ValueError, match="kind"):
        HostMemoryTerm("weights", 1, "guess", "x")
    with pytest.raises(ValueError, match="negative"):
        HostMemoryTerm("weights", -1, HOST_TERM_RESERVE, "x")


def test_aux_state_scales_with_whole_host_kv_pages():
    aux = HostAuxStateModel("arena", record_bytes=100, host_kv_page_bytes=1000,
                            exact=True, source="test")
    assert aux.host_kv_pages(9_999) == 9
    assert aux.bytes_for(9_999) == 900
    assert aux.bytes_for(0) == 0
    with pytest.raises(ValueError):
        HostAuxStateModel("arena", record_bytes=1, host_kv_page_bytes=0,
                          exact=True, source="test")


def test_new_capabilities_default_to_the_conservative_value():
    caps = ModelLaunchCapabilities()
    assert caps.requires_o200k_tiktoken is False
    assert caps.supports_ep_offloading_in_shared is False


# --------------------------------------------------------------------------- #
#  The exact FlashHostPages identity (K3)                                     #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("n_dsa_layers", "page_tokens"), [(0, 4), (2, 4), (21, 64), (42, 64), (21, 256)]
)
def test_flash_record_matches_the_arena_layout(n_dsa_layers, page_tokens):
    # 24-byte header, then per DSA layer (page_tokens/4) index groups of 132 B
    # and one 4 x 131 float32 tail ring.
    expected = 24 + n_dsa_layers * ((page_tokens // 4) * 132 + 4 * 131 * 4)
    assert flash_host_pages_record_bytes(n_dsa_layers, page_tokens) == expected
    assert flash_host_pages_bytes(n_dsa_layers, 1000, page_tokens) == 1000 * (expected + 4)


def test_flash_record_must_stay_8_byte_aligned():
    # One layer of one index group: 24 + 132 + 2096 = 2252 B, which would
    # misalign the int64 header of every following record.
    with pytest.raises(ValueError, match="8-byte aligned"):
        flash_host_pages_record_bytes(1, 4)


@pytest.mark.parametrize("page_tokens", [0, 2, 6, 65])
def test_flash_record_rejects_partial_index_groups(page_tokens):
    with pytest.raises(ValueError):
        flash_host_pages_record_bytes(1, page_tokens)


def test_flash_record_matches_flash_host_pages_view_geometry():
    torch = pytest.importorskip("torch")
    from batchgen.models.hy.hy_v4_flash.host_prefix import FlashHostPages

    layers, page_tokens, pages = (1, 3, 5), 64, 7
    arena = FlashHostPages.create(pages, page_tokens, layers, 1, 0)
    assert arena.record_bytes == flash_host_pages_record_bytes(len(layers), page_tokens)
    assert arena.data.numel() + arena.mrope_position_delta.nbytes == flash_host_pages_bytes(
        len(layers), pages, page_tokens
    )
    assert arena.data.dtype == torch.uint8


# --------------------------------------------------------------------------- #
#  Model-layer declaration                                                    #
# --------------------------------------------------------------------------- #


def _flash_checkpoint(tmp_path, monkeypatch, layer_types):
    """A checkpoint directory whose serving config yields ``layer_types``."""
    from batchgen.models.hy.hy_v4_flash import config as flash_config

    (tmp_path / "config.json").write_text(json.dumps({"stub": True}))
    monkeypatch.setattr(
        flash_config,
        "load_serving_config",
        lambda directory: SimpleNamespace(layer_types=list(layer_types)),
    )
    return tmp_path


def test_non_flash_models_declare_no_aux_state():
    from batchgen.models.composition import get_model_aux_host_state

    assert get_model_aux_host_state("zai-org/GLM-5.2-FP8", cache_dir=None) is None
    assert get_model_aux_host_state("openai/gpt-oss-120b", cache_dir=None) is None
    assert get_model_aux_host_state(None, cache_dir=None) is None


def test_flash_aux_state_is_exact_with_the_checkpoint_schedule(tmp_path, monkeypatch):
    from batchgen.models.composition import (
        ensure_kv_catalog_initialized,
        get_model_aux_host_state,
    )

    schedule = ["deepseek_sparse_attention", "sliding_attention"] * 21
    cache_dir = _flash_checkpoint(tmp_path, monkeypatch, schedule)
    aux = get_model_aux_host_state("tencent/hy4-flash", cache_dir=cache_dir)
    profile = ensure_kv_catalog_initialized().resolve_primary("tencent/hy4-flash")
    assert aux is not None and aux.exact
    assert aux.name == "flash_host_pages"
    assert aux.record_bytes == flash_host_pages_bytes(21, 1, profile.page_size)
    # The page count is the one the host KV config derives from its budget:
    # budget // (num_layers * bytes_per_page) -- HostPagedKVConfig.num_pages,
    # which is what the worker's view reports as num_total_pages.
    assert aux.host_kv_page_bytes == profile.num_layers * profile.bytes_per_page()
    budget = 700 * GIB
    assert aux.bytes_for(budget) == flash_host_pages_bytes(
        21, budget // aux.host_kv_page_bytes, profile.page_size
    )


def test_flash_aux_state_without_checkpoint_is_an_upper_bound_reserve():
    from batchgen.models.composition import (
        ensure_kv_catalog_initialized,
        get_model_aux_host_state,
    )

    aux = get_model_aux_host_state("tencent/hy4-flash-fp8", cache_dir=None)
    profile = ensure_kv_catalog_initialized().resolve_primary("tencent/hy4-flash-fp8")
    assert aux is not None and not aux.exact
    assert aux.record_bytes == flash_host_pages_bytes(
        profile.num_layers, 1, profile.page_size
    )
    assert "upper bound" in aux.source


def test_composition_root_exposes_the_declaration():
    from batchgen.worker.engine import composition_root

    assert composition_root.get_model_aux_host_state("zai-org/GLM-5.2-FP8", cache_dir=None) is None


# --------------------------------------------------------------------------- #
#  The plan's labelled terms                                                  #
# --------------------------------------------------------------------------- #


def _plan(host_kv_gib, *, weights_source="checkpoint-index", aux=None,
          mem_total=1967 * GIB, weights=705 * GIB, ranks=8):
    return preflight.build_plan(
        mem_total_bytes=mem_total,
        weights_bytes=weights,
        host_kv_bytes=host_kv_gib * GIB,
        local_world_size=ranks,
        weights_source=weights_source,
        aux_host_state=aux,
    )


def test_terms_split_exact_identities_from_reserves():
    plan = _plan(700)
    kinds = {term.name: term.kind for term in plan.terms()}
    assert kinds == {
        "weights": HOST_TERM_EXACT,
        "host_kv": HOST_TERM_EXACT,
        "worker_private_rss": HOST_TERM_RESERVE,
        "page_cache_slack": HOST_TERM_RESERVE,
    }
    assert sum(term.bytes for term in plan.terms()) == plan.required_bytes


def test_envelope_weights_are_a_reserve_not_an_identity():
    plan = _plan(700, weights_source="host-weight-envelope")
    assert not plan.weights_exact
    assert {t.name: t.kind for t in plan.terms()}["weights"] == HOST_TERM_RESERVE
    for source in preflight.EXACT_WEIGHT_SOURCES:
        assert _plan(700, weights_source=source).weights_exact


def test_worker_private_rss_reserve_scales_with_local_ranks():
    assert preflight.worker_private_rss_reserve_bytes(8) == 8 * 19 * GIB
    plan = _plan(700, ranks=4)
    assert plan.worker_private_rss_reserve_bytes == 4 * 19 * GIB
    assert plan.page_cache_slack_bytes == 384 * GIB


FLASH_LIKE = HostAuxStateModel(
    "flash_host_pages",
    record_bytes=flash_host_pages_record_bytes(21, 64),
    host_kv_page_bytes=42 * 64 * 576 * 2,
    exact=True,
    source="flash_host_pages_bytes(21 DSA layers)",
)


def test_aux_arena_is_charged_outside_the_host_kv_budget():
    without = _plan(700)
    with_aux = _plan(700, aux=FLASH_LIKE)
    assert with_aux.aux_host_state_bytes == FLASH_LIKE.bytes_for(700 * GIB)
    assert with_aux.aux_host_state_bytes > 0
    assert with_aux.required_bytes == without.required_bytes + with_aux.aux_host_state_bytes
    terms = {t.name: t for t in with_aux.terms()}
    assert terms["flash_host_pages"].kind == HOST_TERM_EXACT
    assert sum(t.bytes for t in with_aux.terms()) == with_aux.required_bytes


def test_inexact_aux_arena_is_labelled_a_reserve():
    upper = HostAuxStateModel("flash_host_pages", 10, 1000, exact=False, source="ub")
    terms = {t.name: t for t in _plan(700, aux=upper).terms()}
    assert terms["flash_host_pages"].kind == HOST_TERM_RESERVE


def test_max_host_kv_charges_the_arena_at_every_size():
    plan = _plan(796, aux=FLASH_LIKE)
    best = plan.max_host_kv_gib
    assert best < _plan(796).max_host_kv_gib
    assert _plan(best, aux=FLASH_LIKE).fits
    assert not _plan(best + 1, aux=FLASH_LIKE).fits


def test_render_and_refusal_name_the_arena():
    plan = _plan(796, aux=FLASH_LIKE)
    line = plan.render()
    assert f"aux_host=flash_host_pages:{plan.aux_host_state_bytes // (1 << 20)}MiB" in line
    assert "exact=weights,host_kv,flash_host_pages" in line
    assert line.endswith("reserve=worker_private_rss,page_cache_slack")
    refusal = plan.refusal()
    assert "flash_host_pages" in refusal
    assert f"--host-kv-cache-size {plan.max_host_kv_gib} " in refusal


@pytest.mark.parametrize(
    "kv_dtype, page_bytes",
    [
        ("bfloat16", 42 * 64 * 576 * 2),
        ("bf16", 42 * 64 * 576 * 2),
        ("fp8_ds_mla", 42 * 64 * 656),
    ],
)
def test_preflight_resolves_the_arena_through_the_model_layer(
    tmp_path, monkeypatch, kv_dtype, page_bytes
):
    schedule = ["deepseek_sparse_attention"] * 12 + ["sliding_attention"] * 30
    cache_dir = _flash_checkpoint(tmp_path, monkeypatch, schedule)
    monkeypatch.setattr(preflight, "read_mem_total_bytes", lambda: 1967 * GIB)
    monkeypatch.setattr(
        preflight, "resolve_weights_bytes", lambda args: (705 * GIB, "checkpoint-index")
    )
    monkeypatch.setattr(preflight, "_log_gpu_plan", lambda args: None)
    args = SimpleNamespace(
        model="tencent/hy4-flash", cache_dir=cache_dir, kv_dtype=kv_dtype,
        distributed_weight_config=None,
        host_kv_cache_size=600, world_size=8, nnodes=1,
    )
    plan = preflight.run_host_memory_preflight(args)
    aux = plan.aux_host_state
    assert aux is not None and aux.exact
    assert aux.host_kv_page_bytes == page_bytes
    assert aux.record_bytes == 50_524
    assert aux.bytes_for(2 * page_bytes - 1) == 50_524
    assert aux.bytes_for(2 * page_bytes) == 101_048
    assert plan.aux_host_state_bytes == (600 * GIB // page_bytes) * 50_524


def test_flash_preflight_rejects_unknown_kv_dtype_without_checkpoint():
    args = SimpleNamespace(model="tencent/hy4-flash", kv_dtype="unknown")
    with pytest.raises(ValueError, match="unknown"):
        preflight.resolve_aux_host_state(args)


# --------------------------------------------------------------------------- #
#  Launch capabilities                                                        #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("model", "o200k"),
    [
        ("openai/gpt-oss-120b", True),
        ("tencent/hy4-flash", False),
        ("zai-org/GLM-5.2-FP8", False),
    ],
)
def test_o200k_tiktoken_capability(model, o200k):
    from batchgen.models.composition import get_model_launch_capabilities

    caps = get_model_launch_capabilities(model)
    assert caps.requires_o200k_tiktoken is o200k
    assert caps.supports_ep_offloading_in_shared is False
