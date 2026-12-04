"""CPU checks for the worker's HY4 host-to-paged-KV serving path."""

from types import SimpleNamespace

import pytest
import torch

from batchgen.models.hy.hy_v4.Parallel_Strategy_Manager import _PhaseModel
from batchgen.models.hy.hy_v4.model import HyV4IndexerProjections
from batchgen.models.hy.hy_v4.wrappers import HyV4AttnWrapper
from batchgen.models.wrappers import AttnWrapperBase

from .test_hy_v4_config import _tiny_cfg
from .test_hy_v4_wrappers import _attention_module


class _Pages:
    def __init__(self, layers, dim, allocation, *, dtype=torch.float32):
        self.config = SimpleNamespace(page_size_tokens=2)
        self.layers = {
            layer: torch.full((8, 2, 1, dim), torch.nan, dtype=dtype) for layer in layers
        }
        self.slots = list(allocation)
        self.table = torch.tensor(list(allocation.values()), dtype=torch.int32)
        self._gpu_page_table_manager = SimpleNamespace(
            slot_to_seq_id=self.slots,
            seq_id_to_slot={seq_id: slot for slot, seq_id in enumerate(self.slots)},
        )

    def get_layer_kv_with_page_table(self, layer):
        return self.layers[layer], None, self.table

    def slot(self, seq_id, position):
        block, offset = divmod(position, self.config.page_size_tokens)
        return self.table[self.slots.index(seq_id), block], offset

    def load(self, layer, seq_id, keys):
        for position, key in enumerate(keys):
            page, offset = self.slot(seq_id, position)
            self.layers[layer][page, offset] = key


class _HostView:
    def __init__(self):
        self.rows = {}

    def async_offload_layer_kv_to_host(
        self, *, layer_idx, sequence_ids, k_tensor, v_tensor, sequence_lengths,
    ):
        assert v_tensor is None
        assert k_tensor.shape[:3] == (1, sequence_lengths[0], 1)
        seq_id, = sequence_ids

        def finish_copy():
            self.rows[layer_idx, seq_id] = k_tensor[0].clone()

        return SimpleNamespace(wait=finish_copy)

    def stage(self, manager):
        for (layer, seq_id), keys in self.rows.items():
            manager.load(layer, seq_id, keys)


def _bind_step(patch, seq_ids, lengths):
    patch.setattr(AttnWrapperBase.current_phase_state(), "cur_batch", seq_ids)
    patch.setattr(AttnWrapperBase.current_phase_state(), "cache_seqlens", torch.tensor(lengths, dtype=torch.int32))
    patch.setattr(AttnWrapperBase.current_phase_state(), "max_seqlen", max(lengths, default=0))
    patch.setattr(AttnWrapperBase.current_phase_state(), "position_ids", torch.tensor(lengths, dtype=torch.long)[:, None] - 1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_paged_decode_logits_match_hidden_state_replay(monkeypatch, dtype):
    torch.manual_seed(21)
    cfg = _tiny_cfg()
    cfg.index_topk = 2
    attn = _attention_module(cfg)
    attn.learnable_sink_param.copy_(torch.tensor([0.7, -0.3]))
    for name, parameter in attn.named_parameters():
        if name != "learnable_sink_param" and not name.startswith("indexer.k_norm."):
            parameter.data = parameter.to(dtype)
    wrapper = HyV4AttnWrapper(attn, 0, None, None, cfg)
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "phase", "decode")
    lm_head = torch.nn.Linear(cfg.hidden_size, 11, bias=False, dtype=dtype)
    primary = _Pages([0], cfg.compressed_kv_dim, {42: [6, -1], 91: [4, 2]}, dtype=dtype)
    auxiliary = _Pages([0], cfg.index_head_dim, {91: [7, 3], 42: [5, -1]}, dtype=dtype)
    contexts = [torch.randn(1, length, cfg.hidden_size).to(dtype) for length in (4, 2)]
    expected = []
    for seq_id, context in zip((91, 42), contexts):
        history, token = context[:, :-1], context[:, -1:]
        # Seed the decode manager independently of the prefill wrapper.
        positions = torch.arange(history.size(1))
        cos, sin = attn.rotary_emb(positions)
        latent, rope = attn.project_kv(history, cos, sin)
        primary.load(0, seq_id, torch.cat((latent, rope), dim=-1)[0, :, None])
        _, index_keys, _ = wrapper.project_indexer(history[0], positions)
        auxiliary.load(0, seq_id, index_keys[:, None])
        replay, _, _ = wrapper(token, past_hidden_states=history)
        expected.append(lm_head(replay))

    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "gpu_paged_kv_manager", primary)
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "gpu_paged_kv_manager_aux", auxiliary)
    _bind_step(monkeypatch, [91, 42], [4, 2])
    output, weights, present = wrapper(torch.cat([context[:, -1:] for context in contexts]))
    assert weights is present is None
    torch.testing.assert_close(lm_head(output), torch.cat(expected))

    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "gpu_paged_kv_manager_aux", None)
    first_page = primary.layers[0].clone()
    with pytest.raises(NotImplementedError, match="auxiliary GPU KV manager"):
        wrapper(torch.cat([context[:, -1:] for context in contexts]))
    torch.testing.assert_close(primary.layers[0], first_page, equal_nan=True)


@torch.no_grad()
def test_prefill_offloads_and_decode_reads_and_extends_pages(monkeypatch):
    torch.manual_seed(7)
    cfg = _tiny_cfg()
    cfg.num_hidden_layers = 4
    cfg.first_k_dense_replace = 3
    cfg.indexer_types = ["full", "shared", "full", "shared"]
    cfg.layer_types = ["deepseek_sparse_attention"] * cfg.num_hidden_layers
    cfg.intermediate_size = 32
    cfg.vocab_size = 19
    cfg.index_topk = 2
    cfg.index_n_heads = 3
    cfg.index_head_dim = 8
    cfg.n_routed_experts = cfg.num_local_experts = 4
    cfg.num_experts_per_tok = 2
    cfg.moe_intermediate_size = 16
    model = _PhaseModel(cfg).eval()
    moe = model.model.layers[-1].mlp
    moe.gate.weight.normal_(std=0.05)
    moe.experts_gate_up.normal_(std=0.05)
    moe.experts_down.normal_(std=0.05)
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        if cfg.indexer_types[i] == "full":
            attn.indexer = HyV4IndexerProjections(cfg)
        layer.self_attn = HyV4AttnWrapper(attn, i, None, None, cfg)
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "phase", "prefill")

    trajectory = {91: [1, 3, 5, 7, 9], 42: [2, 4, 6, 8]}
    prompt_lengths = {91: 3, 42: 2}
    expected = {
        (seq_id, length): model(torch.tensor([tokens[:length]])).logits[:, -1:]
        for seq_id, tokens in trajectory.items()
        for length in range(prompt_lengths[seq_id], len(tokens) + 1)
    }

    host, host_aux = _HostView(), _HostView()
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "host_paged_kv_worker_view", host)
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "host_paged_kv_worker_view_aux", host_aux)
    monkeypatch.setattr(AttnWrapperBase, "pending_prefill_offload_tensors", [])
    monkeypatch.setattr(AttnWrapperBase, "pending_prefill_offload_tasks", [])
    monkeypatch.setattr(AttnWrapperBase, "pending_prefill_offload_layer_idx", None)
    with monkeypatch.context() as patch:
        patch.setattr(AttnWrapperBase.current_phase_state(), "host_paged_kv_worker_view_aux", None)
        patch.setattr(AttnWrapperBase.current_phase_state(), "cur_batch", [91])
        patch.setattr(AttnWrapperBase.current_phase_state(), "attention_mask", torch.ones((1, 3)))
        with pytest.raises(NotImplementedError, match="auxiliary host KV view"):
            model(torch.tensor([[1, 3, 5]]))
        assert not AttnWrapperBase.pending_prefill_offload_tasks

    for seq_id, length in prompt_lengths.items():
        prompt = torch.tensor([trajectory[seq_id][:length] + [0] * (3 - length)])
        mask = torch.tensor([[1] * length + [0] * (3 - length)])
        monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "cur_batch", [seq_id])
        monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "attention_mask", mask)
        logits = model(prompt, attention_mask=mask).logits
        assert logits.shape == (1, length, cfg.vocab_size)
        torch.testing.assert_close(logits[:, -1:], expected[seq_id, length], atol=1e-6, rtol=1e-5)
    AttnWrapperBase.retire_pending_prefill_offloads()
    assert len(host.rows) == 8
    assert set(host_aux.rows) == {(i, seq_id) for i in (0, 2) for seq_id in trajectory}
    for (_, seq_id), keys in (*host.rows.items(), *host_aux.rows.items()):
        assert keys.size(0) == prompt_lengths[seq_id]
        assert keys.isfinite().all()

    primary = _Pages(range(4), cfg.compressed_kv_dim, {91: [3, 1, 6], 42: [0, 4, -1]})
    auxiliary = _Pages((0, 2), cfg.index_head_dim, {91: [2, 4, 1], 42: [5, 7, -1]})
    host.stage(primary)
    host_aux.stage(auxiliary)
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "phase", "decode")
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "gpu_paged_kv_manager", primary)
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "gpu_paged_kv_manager_aux", auxiliary)
    for step in (1, 2):
        primary_appends, aux_appends = {}, {}
        monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "kv_append_callback",
                            lambda i, k, v, pa=primary_appends: pa.update({i: k}))
        monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "kv_append_callback_aux",
                            lambda i, k, v, aa=aux_appends: aa.update({i: k}))
        seq_ids = list(trajectory)
        lengths = [prompt_lengths[seq_id] + step for seq_id in seq_ids]
        _bind_step(monkeypatch, seq_ids, lengths)
        tokens = torch.tensor([[trajectory[seq_id][length - 1]]
                               for seq_id, length in zip(seq_ids, lengths)])
        logits = model(tokens, position_ids=AttnWrapperBase.current_phase_state().position_ids).logits
        torch.testing.assert_close(
            logits, torch.cat([expected[seq_id, length] for seq_id, length in zip(seq_ids, lengths)]),
            atol=1e-6, rtol=1e-5,
        )
        assert set(primary_appends) == set(primary.layers)
        assert set(aux_appends) == set(auxiliary.layers)
        for manager, appends in ((primary, primary_appends), (auxiliary, aux_appends)):
            for layer, keys in appends.items():
                for row, (seq_id, length) in enumerate(zip(seq_ids, lengths)):
                    page, offset = manager.slot(seq_id, length - 1)
                    torch.testing.assert_close(manager.layers[layer][page, offset], keys[row, 0])

    _bind_step(monkeypatch, [], [])
    assert model(torch.empty((0, 1), dtype=torch.long)).logits.shape == (0, 1, cfg.vocab_size)
