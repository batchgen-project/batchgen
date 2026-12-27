"""CPU checks for wall-time accounting and the actual Host KV load boundary."""

import logging
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

import batchgen.worker.engine.batchgen_worker as worker_mod
import batchgen.worker.kv_capacity_engine as kv_cap_mod
from batchgen.worker.kv_capacity_state import KVCapacityState


@pytest.mark.parametrize("debug", [True, False])
def test_resuming_lookup_and_bytes(debug, caplog, monkeypatch):
    ids = []
    def lookup(idx):
        ids.append(idx)
        return NS(decoded_length=idx, current_context_length=100 + idx)

    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(kv_cap_mod, "BATCHGEN_CB_DEBUG", debug)
    ctx = NS(
        core_engine=NS(host_paged_kv_worker_view=NS(
            async_load_layer_paged_kv_to_device=lambda **kwargs: NS(wait=lambda: None),
        )),
        facts=NS(rank=3, device="cpu"),
        sched=NS(pool=NS(get_sequence_by_global_idx=lookup)),
    )
    pool = NS(
        config=NS(num_layers=2), _layout=NS(k_page_bytes=10, v_page_bytes=5),
        get_padded_3d_page_pointers=lambda: (None, None),
        export_active_sequence_page_counts=lambda: torch.tensor([1, 2]),
    )
    metrics = dict(host_kv_load=0, host_kv_bytes=0)
    with caplog.at_level(logging.DEBUG):
        kv_cap_mod.KVCapacityEngine(KVCapacityState())._load_host_kv_to_gpu(
            ctx, pool, [0, 7], metrics=metrics
        )
    assert ids == ([0, 7] if debug else [])
    assert ("1 RESUMING" in caplog.text) == debug
    assert ("'current_context_length': 107" in caplog.text) == debug
    assert metrics["host_kv_bytes"] == 90
    assert metrics["host_kv_load"] > 0


@pytest.mark.parametrize("tag,fields,kv", [
    ("PREFILL_POST", "kv_offload_wait kda_offload handoff_sync kda_retain prefix_commit", None),
    ("P2D_DETAIL", "activate_decoding kv_remap kda_restore host_kv_load config_decode", 90),
])
def test_phase_report(tag, fields, kv, caplog, monkeypatch):
    worker = Path(__file__).resolve().parents[2] / "batchgen/worker/engine/batchgen_worker.py"
    assert f'.report(\n                        "{tag}"' in worker.read_text() or f'.report("{tag}"' in worker.read_text()
    ticks = iter([0, *range(1, 6)])
    monkeypatch.setattr(worker_mod.time, "perf_counter", lambda: next(ticks))
    timer = worker_mod._PhaseSpans(*fields.split())
    for name in fields.split():
        timer.mark(name)
    with caplog.at_level(logging.INFO):
        timer.report(tag, 3, 42, kv)
    assert f"[{tag}] rank=3" in caplog.text
    assert all(f"{name}_s=1.000000" in caplog.text for name in fields.split())
    assert "other_s=0.000000 total_s=5.000000" in caplog.text
    assert f"total_known_bytes={42 + (kv or 0)}" in caplog.text
