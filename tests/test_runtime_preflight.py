import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import batchgen.runtime.runtime_preflight as preflight

SITE = Path("/opt/conda/lib/python3.11/site-packages")


@pytest.mark.parametrize("capability", [(10, 0), (10, 3)])
@pytest.mark.parametrize("model_type", ["gpt_oss", "hy_v4_vl", "glm_moe_dsa_5_3"])
def test_blackwell_attention_contracts(model_type, capability):
    contract = preflight._contract_for_capability(model_type, capability)
    common = tuple(
        name for name in preflight._COMMON_EXTENSIONS
        if name != "batchgen_kernels.attention._C_gqa_mha_decode_bf16"
    )
    expected = {
        "gpt_oss": common + preflight._ext("moe._C_mxfp4_dequant_cute"),
        "hy_v4_vl": common + preflight._DSA_PAGE_SPLIT_INDEXER_EXTENSIONS
        + preflight._ext("common._C_mgn_ops", "attention._C_fused_rope_hadamard"),
        "glm_moe_dsa_5_3": preflight._SM103A_EXTENSIONS
        + preflight._ext("attention._C_add_rmsnorm_fp8_quant_ue8m0"),
    }
    assert contract.modules == ("flashinfer", "flash_mla", "libucx")
    assert contract.extensions == expected[model_type]
    assert contract.hopper_extensions == ()
    assert contract.require_deepgemm is True


@pytest.mark.parametrize("model_type", sorted(preflight._CONTRACTS))
def test_hopper_retains_its_exact_contract(model_type):
    assert preflight._contract_for_capability(model_type, (9, 0)) is preflight._CONTRACTS[model_type]


@pytest.mark.parametrize("model_type", sorted(preflight._BLACKWELL_KIMI_CONTRACTS))
@pytest.mark.parametrize("capability", [(10, 0), (10, 3)])
def test_blackwell_kimi_contracts_remain_selected(model_type, capability):
    contract = preflight._contract_for_capability(model_type, capability)
    assert contract is preflight._BLACKWELL_KIMI_CONTRACTS[model_type]
    assert contract.modules == ("flash_mla", "flashinfer", "libucx")
    expected_ext = (
        preflight._SM103A_EXTENSIONS + ("batchgen_kernels.attention._C_dcp_nvlink",)
        if model_type == "kimi_k31"
        else preflight._SM103A_EXTENSIONS
    )
    assert contract.extensions == expected_ext
    assert contract.require_deepgemm == preflight._CONTRACTS[model_type].require_deepgemm


def test_deepseek_v41_hopper_does_not_require_flash_attn():
    contract = preflight._contract_for_capability("deepseek_v41", (9, 0))
    assert contract.modules == ("libucx",)


@pytest.mark.parametrize("version", ["2.13.0", "2.13.0+cu130", "2.14.1", "2.14.1+cu130"])
def test_cu130_pinned_torch_passes(monkeypatch, version):
    monkeypatch.setenv("TORCH_CUDA_CHANNEL", "cu130")
    monkeypatch.setattr(preflight.torch, "__version__", version)
    monkeypatch.setattr(preflight.torch.version, "cuda", "13.0")
    preflight._check_torch()


@pytest.mark.parametrize("version,cuda,match", [
    ("2.9.0+cu130", "13.0", r"expected 2\.13\.0 or 2\.14\.x for cu130"),
    ("2.15.0+cu130", "13.0", r"expected 2\.13\.0 or 2\.14\.x for cu130"),
    ("2.13.0+cu128", "12.8", "does not match"),
    ("2.13.0", None, "does not match"),
])
def test_cu130_rejects_wrong_torch_or_cuda(monkeypatch, version, cuda, match):
    monkeypatch.setenv("TORCH_CUDA_CHANNEL", "cu130")
    monkeypatch.setattr(preflight.torch, "__version__", version)
    monkeypatch.setattr(preflight.torch.version, "cuda", cuda)
    with pytest.raises(preflight.RuntimePreflightError, match=match):
        preflight._check_torch()


def test_unknown_model_type_fails_closed(monkeypatch):
    monkeypatch.setattr(preflight, "_check_torch", lambda: None)
    monkeypatch.setattr(preflight, "_detect_model_type_from_identifier", lambda _: "new_model")

    with pytest.raises(preflight.RuntimePreflightError, match="no declared runtime contract"):
        preflight.run_runtime_preflight(SimpleNamespace(model="new-model"))


def test_preflight_checks_contract_before_core_engine(monkeypatch):
    calls = []

    monkeypatch.setattr(preflight, "_check_torch", lambda: calls.append("torch"))
    monkeypatch.setattr(preflight, "_resolve_model_type", lambda _: "gpt_oss")
    monkeypatch.setattr(preflight, "_check_tokenizer", lambda _: calls.append("tokenizer"))
    monkeypatch.setattr(preflight, "_batchgen_root", lambda: SITE)
    monkeypatch.setattr(preflight, "_site_roots", lambda: (SITE,))

    def fake_import(name, *, origin=None):
        calls.append((name, origin))
        if name == "batchgen.core_engine":
            return SimpleNamespace(__file__=str(SITE / "batchgen/core_engine.so"))
        if name == "libucx":
            return SimpleNamespace(load_library=lambda: calls.append("ucx-load"))
        if name == "deep_gemm":
            return SimpleNamespace(fp8_mqa_logits=lambda max_seqlen_k: None)
        return SimpleNamespace(__file__=str(SITE / "module.py"))

    monkeypatch.setattr(preflight, "_import_required", fake_import)
    monkeypatch.setattr(preflight.importlib.metadata, "version", lambda _: "0.1.5.post3")

    assert preflight.run_runtime_preflight(SimpleNamespace(model="openai/gpt-oss-120b")) == "gpt_oss"
    assert calls[0] == "torch"
    assert calls.index("ucx-load") < calls.index(("batchgen.core_engine", "batchgen"))
    assert ("batchgen_kernels.attention._C_fused_ops", "batchgen") in calls
    assert ("flash_attn_interface", "site") in calls


def test_non_aot_core_engine_fails(monkeypatch):
    monkeypatch.setattr(preflight, "_import_required", lambda name, *, origin=None: SimpleNamespace(
        __file__="/tmp/core_engine.py"
    ))

    with pytest.raises(preflight.RuntimePreflightError, match="not an AOT native module"):
        preflight._check_core_engine()


def test_ucx_load_failure_fails():
    def broken():
        raise OSError("libucp.so.0: cannot open shared object file")

    with pytest.raises(preflight.RuntimePreflightError, match="libucp"):
        preflight._check_ucx(SimpleNamespace(load_library=broken))


# --- provenance: same-root rule ------------------------------------------------


@pytest.fixture
def worktrees(tmp_path, monkeypatch):
    """Two source worktrees plus a pyroot that symlinks into worktree A."""

    a, b = tmp_path / "wt_a", tmp_path / "wt_b"
    for wt in (a, b):
        (wt / "batchgen").mkdir(parents=True)
        (wt / "batchgen_kernels/attention").mkdir(parents=True)
        (wt / "core").mkdir()
    pyroot = tmp_path / "pyroot_a"
    pyroot.mkdir()
    os.symlink(a / "batchgen", pyroot / "batchgen")
    os.symlink(a / "batchgen_kernels", pyroot / "batchgen_kernels")
    monkeypatch.setattr(preflight, "_site_roots", lambda: (SITE,))
    monkeypatch.setattr(preflight, "_batchgen_root", lambda: a.resolve())
    return SimpleNamespace(a=a, b=b, pyroot=pyroot)


def _mod(path):
    return SimpleNamespace(__file__=str(path))


def test_pyroot_kernels_from_same_worktree_pass(worktrees):
    ext = worktrees.pyroot / "batchgen_kernels/attention/_C_fused_ops.so"
    (worktrees.a / "batchgen_kernels/attention/_C_fused_ops.so").touch()
    resolved = preflight._require_origin("k", _mod(ext), preflight._ORIGIN_BATCHGEN)
    assert resolved == (worktrees.a / "batchgen_kernels/attention/_C_fused_ops.so").resolve()


def test_kernels_from_other_worktree_fail(worktrees):
    ext = worktrees.b / "batchgen_kernels/attention/_C_fused_ops.so"
    with pytest.raises(preflight.RuntimePreflightError, match="same install or worktree"):
        preflight._require_origin("k", _mod(ext), preflight._ORIGIN_BATCHGEN)


def test_kernels_from_site_packages_fail_for_source_batchgen(worktrees):
    ext = SITE / "batchgen_kernels/attention/_C_fused_ops.so"
    with pytest.raises(preflight.RuntimePreflightError, match="same install or worktree"):
        preflight._require_origin("k", _mod(ext), preflight._ORIGIN_BATCHGEN)


def test_third_party_native_shadowed_by_worktree_fails(worktrees):
    with pytest.raises(preflight.RuntimePreflightError, match="outside site-packages"):
        preflight._require_origin(
            "flash_mla", _mod(worktrees.a / "flash_mla/__init__.py"), preflight._ORIGIN_SITE
        )


# --- core_engine freshness in a source worktree --------------------------------


def _core_engine_at(monkeypatch, so_path):
    monkeypatch.setattr(
        preflight,
        "_import_required",
        lambda name, *, origin=None: _mod(so_path),
    )


def test_stale_core_engine_fails(worktrees, monkeypatch):
    so = worktrees.a / "batchgen/core_engine.cpython-311-x86_64-linux-gnu.so"
    so.touch()
    src = worktrees.a / "core/batchgen.cpp"
    src.touch()
    os.utime(so, (1000, 1000))
    os.utime(src, (2000, 2000))
    _core_engine_at(monkeypatch, so)

    with pytest.raises(preflight.RuntimePreflightError, match="older than"):
        preflight._check_core_engine()


def test_fresh_core_engine_passes(worktrees, monkeypatch):
    so = worktrees.a / "batchgen/core_engine.cpython-311-x86_64-linux-gnu.so"
    so.touch()
    src = worktrees.a / "core/batchgen.cpp"
    src.touch()
    os.utime(src, (1000, 1000))
    os.utime(so, (2000, 2000))
    _core_engine_at(monkeypatch, so)

    preflight._check_core_engine()


def test_installed_core_engine_skips_source_freshness(monkeypatch):
    monkeypatch.setattr(preflight, "_site_roots", lambda: (SITE,))
    monkeypatch.setattr(preflight, "_batchgen_root", lambda: SITE)
    _core_engine_at(monkeypatch, SITE / "batchgen/core_engine.so")

    preflight._check_core_engine()


def test_missing_core_dir_fails_in_source_mode(worktrees, monkeypatch):
    (worktrees.a / "core").rmdir()
    so = worktrees.a / "batchgen/core_engine.so"
    so.touch()
    _core_engine_at(monkeypatch, so)

    with pytest.raises(preflight.RuntimePreflightError, match="no core/ directory"):
        preflight._check_core_engine()


def test_non_source_files_do_not_mark_core_engine_stale(worktrees, monkeypatch):
    so = worktrees.a / "batchgen/core_engine.so"
    so.touch()
    note = worktrees.a / "core/NOTES.md"
    note.touch()
    os.utime(so, (1000, 1000))
    os.utime(note, (2000, 2000))
    _core_engine_at(monkeypatch, so)

    preflight._check_core_engine()


def test_newer_external_header_marks_core_engine_stale(worktrees, monkeypatch):
    so = worktrees.a / "batchgen/core_engine.so"
    so.touch()
    header = worktrees.a / "external/dep/api.h"
    header.parent.mkdir(parents=True)
    header.touch()
    os.utime(so, (1000, 1000))
    os.utime(header, (2000, 2000))
    _core_engine_at(monkeypatch, so)

    with pytest.raises(preflight.RuntimePreflightError, match="older than"):
        preflight._check_core_engine()


def test_kernels_dev_jit_is_rejected(monkeypatch):
    monkeypatch.setenv("BATCHGEN_KERNELS_DEV", "1")

    with pytest.raises(preflight.RuntimePreflightError, match="BATCHGEN_KERNELS_DEV"):
        preflight.run_runtime_preflight(SimpleNamespace(model="openai/gpt-oss-120b"))


def test_batchgen_root_resolves_through_pyroot_symlink(worktrees, monkeypatch):
    # Exercise the real _batchgen_root: batchgen imported via pyroot/batchgen.
    monkeypatch.undo()
    monkeypatch.setattr(preflight, "_site_roots", lambda: (SITE,))
    fake = SimpleNamespace(__file__=str(worktrees.pyroot / "batchgen/__init__.py"))
    monkeypatch.setitem(__import__("sys").modules, "batchgen", fake)

    assert preflight._batchgen_root() == worktrees.a.resolve()
    assert preflight._is_source_root(worktrees.a.resolve())


def test_batchgen_root_in_site_packages_is_installed(tmp_path, monkeypatch):
    site_dir = tmp_path / "site-packages"
    (site_dir / "batchgen").mkdir(parents=True)
    monkeypatch.setattr(preflight, "_site_roots", lambda: (site_dir.resolve(),))
    fake = SimpleNamespace(__file__=str(site_dir / "batchgen/__init__.py"))
    monkeypatch.setitem(__import__("sys").modules, "batchgen", fake)

    assert preflight._batchgen_root() == site_dir.resolve()
    assert not preflight._is_source_root(site_dir.resolve())


@pytest.mark.parametrize(
    ("capability", "sm_count", "expect_wgmma"),
    [((9, 0), 78, True), ((9, 0), 132, False), ((10, 0), 78, False)],
)
def test_wgmma_decode_selected_only_on_h20(monkeypatch, capability, sm_count, expect_wgmma):
    imported = []

    monkeypatch.setattr(preflight, "_check_torch", lambda: None)
    monkeypatch.setattr(preflight, "_resolve_model_type", lambda _: "gpt_oss")
    monkeypatch.setattr(preflight, "_check_tokenizer", lambda _: None)
    monkeypatch.setattr(preflight, "_check_core_engine", lambda: None)
    monkeypatch.setattr(preflight, "_check_deepgemm", lambda *args: None)
    monkeypatch.setattr(preflight.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(preflight.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(preflight.torch.cuda, "get_device_capability", lambda *_: capability)
    monkeypatch.setattr(
        preflight.torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=sm_count),
    )

    def fake_import(name, *, origin=None):
        imported.append(name)
        if name == "libucx":
            return SimpleNamespace(load_library=lambda: None)
        if name == "batchgen_kernels.attention.decode":
            return SimpleNamespace(attention_decode_bf16=lambda: None)
        return SimpleNamespace(__file__=str(SITE / "module.py"), __version__="0.7.1")

    monkeypatch.setattr(preflight, "_import_required", fake_import)

    preflight.run_runtime_preflight(SimpleNamespace(model="openai/gpt-oss-120b"))
    assert ("batchgen_kernels.attention.decode" in imported) == expect_wgmma


def test_glm5_dsa_contracts_cover_the_decode_extensions():
    """Every GLM-5 DSA contract must import the extensions its decode loads.

    The AOT build makes these extensions available; nothing else in the start
    path imports them, so if they are missing from the contract a partial
    kernel build passes preflight and the failure moves into decode.
    """
    for model_type in ("glm_moe_dsa", "glm_moe_dsa_5_2", "glm_moe_dsa_5_3"):
        extensions = preflight._CONTRACTS[model_type].extensions
        for name in preflight._GLM5_DSA_EXTENSIONS:
            assert name in extensions, f"{model_type} does not check {name}"


def test_glm5_dsa_contracts_cover_the_moe_wgmma_extensions():
    for model_type in ("glm_moe_dsa", "glm_moe_dsa_5_2", "glm_moe_dsa_5_3"):
        extensions = preflight._CONTRACTS[model_type].extensions
        for name in preflight._DSA_MOE_WGMMA_EXTENSIONS:
            assert name in extensions, f"{model_type} does not check {name}"


def test_every_contract_extension_is_built_ahead_of_time():
    """A name a contract requires but setup.py never builds would refuse every
    start of that model; check against the extension list and the one
    prebuilt library shipped as package data."""
    setup_text = (
        Path(__file__).resolve().parents[1]
        / "batchgen_kernels" / "setup.py"
    ).read_text()
    shipped = {"batchgen_kernels.attention._C_gqa_mha_decode_bf16"}
    for model_type, contract in preflight._CONTRACTS.items():
        for name in contract.extensions:
            assert name in shipped or f'"{name}"' in setup_text, (
                f"{model_type} requires {name}, which setup.py does not build"
            )


#: Contracts of models that take a page-split DSA path, and the DSA
#: extensions each requires beyond its dense set.
_PAGE_SPLIT_DSA_CONTRACTS = {
    "hy_v4_vl": "_DSA_PAGE_SPLIT_INDEXER_EXTENSIONS",
    "hy_v4_flash": "_DSA_PAGE_SPLIT_INDEXER_EXTENSIONS",
    "glm_moe_dsa": "_GLM5_DSA_EXTENSIONS",
    "glm_moe_dsa_5_2": "_GLM5_DSA_EXTENSIONS",
    "glm_moe_dsa_5_3": "_GLM5_DSA_EXTENSIONS",
    "kimi_k31": "_DSA_PAGE_SPLIT_INDEXER_EXTENSIONS",
}


def test_non_dsa_contracts_do_not_require_the_dsa_extensions():
    """A model that never takes a DSA path must not be refused for one, and a
    DSA model is refused only for the DSA extensions its own path loads."""
    for model_type, contract in preflight._CONTRACTS.items():
        allowed = set(getattr(preflight, _PAGE_SPLIT_DSA_CONTRACTS.get(model_type, ""), ()) or ())
        for name in preflight._GLM5_DSA_EXTENSIONS:
            if name in allowed:
                assert name in contract.extensions, f"{model_type} does not check {name}"
            else:
                assert name not in contract.extensions, (
                    f"{model_type} should not require {name}"
                )


def test_the_page_split_indexer_extensions_are_part_of_every_glm5_dsa_contract():
    assert set(preflight._DSA_PAGE_SPLIT_INDEXER_EXTENSIONS) <= set(
        preflight._GLM5_DSA_EXTENSIONS)


# --- Kimi-K3.1 -------------------------------------------------------------


@pytest.mark.parametrize("model, expected", [
    ("moonshotai/Kimi-K3.1-Pro", "kimi_k31"),
    ("Kimi-K3.1-Pro", "kimi_k31"),
    ("/data/models/kimi-k3.1-pro", "kimi_k31"),
    ("moonshotai/Kimi-K3", "kimi_k3"),
    ("moonshotai/Kimi-Linear-48B-A3B-Instruct", "kimi_linear"),
])
def test_kimi_identifiers_resolve_to_their_own_contract(model, expected):
    """"Kimi-K3" is a substring of "Kimi-K3.1-Pro": without the specific entry
    first, K3.1 is checked against the DENSE K3 contract and starts without
    its DSA extensions or DeepGEMM."""
    assert preflight._resolve_model_type(model) == expected


def test_the_k31_contract_is_the_k3_contract_plus_the_dsa_indexer():
    k3, k31 = preflight._CONTRACTS["kimi_k3"], preflight._CONTRACTS["kimi_k31"]
    assert k31.modules == k3.modules
    assert k31.extensions == k3.extensions + preflight._K31_DSA_EXTENSIONS
    assert k31.require_deepgemm and not k3.require_deepgemm


# The entries the table dropped as dead (2026-11-06), with the type each
# resolved to. They must still resolve identically through what remains.
_DROPPED_DEAD_PATTERNS = (
    ("DeepSeek-V2-Lite", "deepseek_v2"),
    ("GLM-5.3-FP8", "glm_moe_dsa_5_3"),
    ("GLM-5.2-FP8", "glm_moe_dsa_5_2"),
    ("GLM-5.1-FP8", "glm_moe_dsa"),
    ("GLM-5.1", "glm_moe_dsa"),
    ("GLM-5-FP8", "glm_moe_dsa"),
    ("Kimi-Linear-48B-A3B", "kimi_linear"),
)


@pytest.mark.parametrize("pattern, expected", _DROPPED_DEAD_PATTERNS)
def test_dropped_dead_patterns_resolve_unchanged(pattern, expected):
    for model in (pattern, f"org/{pattern}-Instruct", pattern.lower()):
        assert preflight._detect_model_type_from_identifier(model) == expected


def test_the_identifier_table_has_no_shadowed_or_dead_entry():
    table = preflight._KNOWN_IDENTIFIER_PATTERNS
    for i, (pattern, model_type) in enumerate(table):
        # reachable: no EARLIER pattern is contained in it
        for earlier, _ in table[:i]:
            assert earlier.lower() not in pattern.lower(), (
                f"{pattern!r} is shadowed by the earlier {earlier!r}")
        # not dead: the first LATER pattern it contains (the entry that would
        # resolve its identifiers without it) must resolve them differently
        contained = [(later, later_type) for later, later_type in table[i + 1:]
                     if later.lower() in pattern.lower()]
        if contained:
            later, later_type = contained[0]
            assert later_type != model_type, (
                f"{pattern!r} is dead: the later {later!r} resolves it the same way")


@pytest.mark.parametrize('model_type',['glm_moe_dsa_5_3','hy_v4_vl'])
def test_sm103_missing_deepgemm_entrypoint_fails_before_serving(monkeypatch,model_type):
    required=preflight._contract_for_capability(model_type,(10,3)).deepgemm_symbols
    assert 'fp8_paged_mqa_logits' in required
    monkeypatch.setattr(preflight.importlib.metadata,'version',lambda _: '0.1.5.post3')
    module=SimpleNamespace(fp8_mqa_logits=lambda max_seqlen_k: None,
                           **{name: lambda: None for name in required})
    monkeypatch.setattr(preflight,'_import_required',lambda _: module)
    preflight._check_deepgemm(required)
    for missing in required:
        value=getattr(module,missing)
        delattr(module,missing)
        with pytest.raises(preflight.RuntimePreflightError,match=missing):
            preflight._check_deepgemm(required)
        setattr(module,missing,value)


@pytest.mark.parametrize("model_type", ["glm_moe_dsa_5_3", "kimi_k31", "hy_v4_vl"])
def test_sm120_dsa_contract(model_type):
    contract = preflight._contract_for_capability(model_type, (12, 0))
    assert contract is preflight._CONTRACTS[model_type].sm120
    modules = ("flashinfer", "libucx")
    if model_type != "kimi_k31":
        modules += ("batchgen_kernels.triton.sm120_fp8_gemm", "batchgen_kernels.triton.sm120_fp8_moe")
    assert contract.modules == modules + (
        "batchgen_kernels.triton.sm120_sparse_mla",
        "batchgen_kernels.triton.sm120_mqa_logits",
    )
    assert contract.require_deepgemm is False
    assert not contract.deepgemm_symbols
    assert not contract.hopper_extensions
    with pytest.raises(preflight.RuntimePreflightError, match="unsupported capability"):
        preflight._contract_for_capability(model_type, (12, 1))


@pytest.mark.parametrize("model_type", ["glm_moe_dsa_5_3", "kimi_k31", "hy_v4_vl"])
def test_missing_sm120_indexer_fails_before_core_engine(monkeypatch, model_type):
    monkeypatch.setattr(preflight, "_check_torch", lambda: None)
    monkeypatch.setattr(preflight, "_resolve_model_type", lambda _: model_type)
    monkeypatch.setattr(preflight, "_detect_runtime_capability", lambda: ((12, 0), 128))
    monkeypatch.setattr(preflight, "_check_tokenizer", lambda _: None)
    monkeypatch.setattr(preflight, "_check_ucx", lambda _: None)
    monkeypatch.setattr(preflight, "check_flashinfer_version", lambda _: None)
    monkeypatch.setattr(preflight, "_check_core_engine", lambda: pytest.fail("core engine reached"))

    def missing_indexer(name):
        if name == "batchgen_kernels.triton.sm120_mqa_logits":
            raise ModuleNotFoundError(name)
        return SimpleNamespace()

    monkeypatch.setattr(preflight.importlib, "import_module", missing_indexer)
    with pytest.raises(preflight.RuntimePreflightError, match="sm120_mqa_logits"):
        preflight.run_runtime_preflight(SimpleNamespace(model="m"))
