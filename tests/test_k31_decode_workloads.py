"""Contract test for the Kimi-K3.1-Pro decode_workloads registry entry."""

import json
import re
from pathlib import Path

MODEL = "moonshotai/Kimi-K3.1-Pro"


def test_k31_decode_workload_profiles():
    path = Path(__file__).resolve().parents[1] / "benchmarks/configs/decode_workloads.json"
    registry = json.loads(path.read_text())
    entry, = [m for m in registry["models"] if m["name"] == "kimi-k3.1-pro"]
    assert entry["moe"] and entry["dsa"] and entry["dsa_index_topk"] == 2048
    assert entry["mmlu_template"] == "kimi-k3"
    assert entry["match"][:3] == ["k31", "kimi-k31", "kimi-k3.1-pro"]
    pattern = entry["match"][3].removeprefix("~")
    assert re.search(pattern, MODEL) and re.search(pattern, "Kimi-K3.1-Pro/")
    assert not re.search(pattern, "Kimi-K3")
    profiles = entry["profiles"]["single_batch"]
    assert profiles == [
        "k3-diverse-v1",
        "livecodebench-codegen",
        "eval-mixed-mmlu-longbench",
        "narrativeqa-64k-grouped",
        "narrativeqa-64k-distinct",
    ]
    assert all(registry["profiles"][name]["lane"] == "single_batch" for name in profiles)
