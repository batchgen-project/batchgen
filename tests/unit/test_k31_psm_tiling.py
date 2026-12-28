"""CPU checks for K3 prefill mode switches and streamed buffer teardown."""

from types import SimpleNamespace

from batchgen.models.moonshotai.kimi_linear.Parallel_Strategy_Manager import (
    KimiLinearParallelStrategyManager as Strategy,
)


def test_streamed_prefill_clears_resident_tp_cap():
    manager = Strategy.__new__(Strategy)
    manager._prefill_moe_mode = "resident_ep"
    layout = SimpleNamespace(prefill=SimpleNamespace(moe=SimpleNamespace(scheme="tp")))
    manager.engine_config = SimpleNamespace(Basic_Config=SimpleNamespace(server_layout=layout))
    module = SimpleNamespace(_resident_prefill_segment_tokens=None,
                             _resident_prefill_token_tile=None)
    manager.model = SimpleNamespace(
        _modules={"child": module},
        modules=lambda: [module],
        model=SimpleNamespace(layers=[]),
    )
    assert manager._prefill_layout_mode() == "resident_tp"
    manager._set_resident_ep_prefill_enabled(True)
    assert module._resident_prefill_segment_tokens == 4096
    assert module._resident_prefill_token_tile == 512

    manager._prefill_moe_mode = "streamed_sp8"
    manager._set_streamed_sp8_prefill_enabled(True)
    assert module._resident_prefill_segment_tokens is None
    assert module._resident_prefill_token_tile == 8192
    manager._set_streamed_sp8_prefill_enabled(False)
    assert module._resident_prefill_token_tile is None


def test_release_clears_both_buffers_without_forcing_cache_flush(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    manager = Strategy.__new__(Strategy)
    manager.model = None
    events = []
    manager._streamed_sp8_buffer = SimpleNamespace(close=lambda: events.append("close"))
    manager._streamed_full_latent = {0: object()}
    manager._streamed_full_latent_mempool = object()

    monkeypatch.setattr("torch.cuda.empty_cache", lambda: events.append("flush"))
    manager._release_streamed_sp8_prefill()
    assert manager._streamed_sp8_buffer is None
    assert not manager._streamed_full_latent
    assert manager._streamed_full_latent_mempool is None
    assert events == ["close"]
