"""Batched state commit parity without running device kernels."""
import pytest
import torch

from tests.models.test_kimi_k31_spec_and_kda_rollback import manager, pools
from batchgen.kv_cache import kda_state_gpu_manager as state_module
from batchgen.kv_cache import gpu_kv_kernels


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batch", [0, 6])
def test_masked_paged_commit_matches_reference_and_preserves_inactive_bits(monkeypatch, dtype, batch):
    pool = torch.zeros(5, 2, 3, dtype=dtype)
    pool[0].fill_(-0.0)
    pool[1].fill_(float("nan"))
    before = pool.clone()
    slots = torch.tensor([2, -1, 2, 4, 0, 2][:batch], dtype=torch.int32)
    active = torch.tensor([False, False, True, True, False, False][:batch], dtype=torch.bool)
    values = torch.arange(batch * 6, dtype=torch.float32).reshape(batch, 2, 3).to(dtype)
    calls = []
    def copy(**kw):
        calls.append(kw)
        assert kw["page_size_tokens"] == 1
        assert kw["k_tokens"].is_contiguous()
        # CPU oracle at the existing paged operator boundary: negative slots
        # skip the entire row before reading a page or touching destination.
        for row, slot in enumerate(kw["slot_indices"].tolist()):
            if slot < 0:
                continue
            page = kw["page_table"][slot, 0]
            kw["k_cache"][page, 0].copy_(kw["k_tokens"][row].reshape(2, 3))
    monkeypatch.setattr(gpu_kv_kernels, "run_paged_kv_token_update_fused", copy)
    state_module._commit_speculative_state_rows_paged(pool, slots, active, values)
    reference = before.clone()
    state_module.commit_speculative_state_rows(reference, slots, active, values)
    assert len(calls) == 1
    assert torch.equal(pool.view(torch.uint8), reference.view(torch.uint8))
    assert torch.equal(pool[:2].view(torch.uint8), before[:2].view(torch.uint8))


def test_checkpoint_commit_batches_all_layers_and_rows(monkeypatch):
    mgr = manager(layers=3, slots=5)
    work = mgr.allocate_spec_checkpoint_workspace(4, 3)
    for ckpt in work.tensors():
        ckpt.copy_(torch.arange(ckpt.numel()).reshape(ckpt.shape))
    before = [pool.clone() for pool in pools(mgr)]
    slots = torch.tensor([3, 1, -1, 3], dtype=torch.int32)
    counts = torch.tensor([2, 1, 0, 0], dtype=torch.int32)
    calls = []
    original = state_module.commit_speculative_state_rows
    def commit(*args):
        calls.append(args[1].shape)
        return original(*args)
    monkeypatch.setattr(state_module, "commit_speculative_state_rows", commit)
    mgr.commit_from_checkpoints(slots, counts, *work.tensors())
    assert calls == [(12,)] * 4  # One batched copy per state pool.
    for actual, previous, checkpoint in zip(pools(mgr), before, work.tensors()):
        previous[:, 3] = checkpoint[:, 0, 1]
        previous[:, 1] = checkpoint[:, 1, 0]
        torch.testing.assert_close(actual, previous, rtol=0, atol=0)
