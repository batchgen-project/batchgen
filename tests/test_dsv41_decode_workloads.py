"""Contract test for the DeepSeek-V4.1-Flash decode_workloads registry entry."""

import json
import re
from pathlib import Path

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"


def test_v41_decode_workload_profiles():
    path = Path(__file__).resolve().parents[1] / "benchmarks/configs/decode_workloads.json"
    registry = json.loads(path.read_text())
    entry, = [m for m in registry["models"] if m["name"] == "deepseek-v4.1-flash"]
    assert entry["moe"] and entry["mmlu_template"] == "deepseek-v4-flash"
    assert entry["match"][:2] == ["deepseek-v4.1-flash", "dsv41"]
    pattern = entry["match"][2].removeprefix("~")
    assert re.search(pattern, MODEL) and re.search(pattern, "DeepSeek-V4.1-Flash/")
    assert not re.search(pattern, "DeepSeek-V4-Flash")
    profiles = entry["profiles"]["single_batch"]
    assert profiles == [
        "livecodebench-codegen",
        "eval-mixed-mmlu-longbench",
        "narrativeqa-64k-grouped",
        "narrativeqa-64k-distinct",
    ]
    assert all(registry["profiles"][name]["lane"] == "single_batch" for name in profiles)
