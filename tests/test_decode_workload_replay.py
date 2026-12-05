"""Unit tests for decode_workload.py replay and canonical benchmark profiles."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import decode_workload  # noqa: E402
import workload_policy  # noqa: E402


def test_canonical_profiles_registered():
    registry = workload_policy.load_registry()
    profiles = registry["profiles"]
    for name in (
        "narrativeqa-64k-distinct",
        "narrativeqa-64k-grouped",
        "livecodebench-codegen",
        "eval-mixed-mmlu-longbench",
    ):
        assert name in profiles, f"missing canonical profile {name}"


def test_replay_stamps_per_request_lengths_and_checks_oversubscription(tmp_path: Path):
    base_rows = [
        {
            "custom_id": "row-0",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": "test/model",
                "messages": [{"role": "user", "content": "q0"}],
                "max_completion_tokens": 4096,
                "temperature": 1.0,
                "ignore_eos": False,
            },
        },
        {
            "custom_id": "row-1",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": "test/model",
                "messages": [{"role": "user", "content": "q1"}],
                "max_completion_tokens": 4096,
                "temperature": 1.0,
                "ignore_eos": False,
            },
        },
    ]
    recorded_rows = [
        {
            "custom_id": "row-0",
            "response": {
                "status_code": 200,
                "body": {
                    "usage": {"prompt_tokens": 2000, "completion_tokens": 123},
                    "choices": [{"finish_reason": "stop", "message": {"content": "a"}}],
                },
            },
        },
        {
            "custom_id": "row-1",
            "response": {
                "status_code": 200,
                "body": {
                    "usage": {"prompt_tokens": 3000, "completion_tokens": 456},
                    "choices": [{"finish_reason": "stop", "message": {"content": "b"}}],
                },
            },
        },
    ]
    base_jsonl = tmp_path / "base.jsonl"
    rec_jsonl = tmp_path / "recorded.jsonl"
    base_jsonl.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")
    rec_jsonl.write_text("\n".join(json.dumps(r) for r in recorded_rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    rc = decode_workload.main([
        "replay",
        "--input",
        str(base_jsonl),
        "--recorded-outputs",
        str(rec_jsonl),
        "--profile",
        "livecodebench-codegen",
        "--gpu-kv-pool-tokens",
        "1000",
        "--min-oversubscription",
        "4.0",
        "--strict-oversubscription",
        "--out-dir",
        str(out_dir),
    ])
    assert rc == 0

    replay_jsonl = out_dir / "livecodebench-codegen_n2_replay.jsonl"
    manifest_path = out_dir / "livecodebench-codegen_n2_replay.manifest.json"
    assert replay_jsonl.exists()
    assert manifest_path.exists()

    stamped = [json.loads(line) for line in replay_jsonl.read_text(encoding="utf-8").splitlines()]
    assert [r["body"]["max_completion_tokens"] for r in stamped] == [123, 456]
    assert all(r["body"]["ignore_eos"] is True for r in stamped)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["request_jsonl_sha256"] == workload_policy.sha256_bytes(replay_jsonl.read_bytes())
    assert manifest["recorded_completion_tokens"]["total"] == 579
    assert manifest["total_prompt_tokens"] == 5000
    assert manifest["oversubscription_ratio"] == pytest.approx(5.579, abs=1e-3)


def test_replay_strict_oversubscription_rejects_under_pressure(tmp_path: Path):
    base_jsonl = tmp_path / "base.jsonl"
    rec_jsonl = tmp_path / "recorded.jsonl"
    base_jsonl.write_text(
        json.dumps({
            "custom_id": "row-0",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {"model": "m", "messages": [{"role": "user", "content": "q"}], "max_completion_tokens": 4096},
        })
        + "\n",
        encoding="utf-8",
    )
    rec_jsonl.write_text(
        json.dumps({
            "custom_id": "row-0",
            "response": {
                "status_code": 200,
                "body": {
                    "usage": {"prompt_tokens": 500, "completion_tokens": 100},
                    "choices": [{"finish_reason": "stop", "message": {"content": "a"}}],
                },
            },
        })
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match="oversubscription_ratio"):
        decode_workload.main([
            "replay",
            "--input",
            str(base_jsonl),
            "--recorded-outputs",
            str(rec_jsonl),
            "--gpu-kv-pool-tokens",
            "1000",
            "--min-oversubscription",
            "4.0",
            "--strict-oversubscription",
            "--out-dir",
            str(tmp_path / "out"),
        ])


def test_replay_fails_fast_on_missing_custom_id(tmp_path: Path):
    base_jsonl = tmp_path / "base.jsonl"
    rec_jsonl = tmp_path / "recorded.jsonl"
    base_jsonl.write_text(
        json.dumps({
            "custom_id": "row-missing",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {"model": "m", "messages": [{"role": "user", "content": "q"}], "max_completion_tokens": 4096},
        })
        + "\n",
        encoding="utf-8",
    )
    rec_jsonl.write_text("", encoding="utf-8")

    with pytest.raises(SystemExit, match="missing 1/1 custom_ids"):
        decode_workload.main([
            "replay",
            "--input",
            str(base_jsonl),
            "--recorded-outputs",
            str(rec_jsonl),
            "--out-dir",
            str(tmp_path / "out"),
        ])
