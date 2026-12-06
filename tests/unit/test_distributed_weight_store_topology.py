"""Regression checks for generalized distributed host-weight store topology in core."""

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DAEMON_CPP = REPO_ROOT / "core" / "Weights_Storage" / "distributed_weight_daemon.cpp"
STORAGE_CPP = REPO_ROOT / "core" / "Weights_Storage" / "Weights_Storage.cpp"


def test_daemon_reads_num_moe_layers_and_num_experts_with_k3_defaults():
    src = DAEMON_CPP.read_text(encoding="utf-8")
    assert 'config.value("num_moe_layers", kDefaultLayers)' in src
    assert 'config.value("num_experts", kDefaultExperts)' in src
    assert 'summary["num_moe_layers"] = num_layers;' in src
    assert 'summary["num_experts"] = num_experts;' in src
    # No stale hardcoded K3 constants left in schedule/key checks.
    assert "constexpr int kLayers" not in src
    assert "constexpr int kExperts" not in src


def test_weights_storage_reads_num_experts_with_k3_default():
    src = STORAGE_CPP.read_text(encoding="utf-8")
    assert 'config.value("num_experts", kDefaultDistributedExperts)' in src
    assert "kKimiK3Experts" not in src
    assert "kKimiK3ExpertsPerWorker" not in src
    assert "experts_per_ep_rank" in src
