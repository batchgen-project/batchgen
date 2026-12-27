"""Blackwell sparse MLA prefill (trtllm-gen over paged latent rows) equals
softmax attention over each row's selected tokens.

Reference in float32: for each query row, gather its active token rows
``[c (512) | k_pe (64)]``, logits = scale * q . row, softmax, output = p . c.
K3.1 geometry (latent 512 + rope 64, top-k 2048, 12 heads per TP rank), a
latent row count that is not a multiple of the 64-token page, lengths from 1
to the full top-k, and row chunks smaller than the batch.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="trtllm-gen MLA runs on Blackwell (SM10x) only",
)

from batchgen.ops.attention.mla import sparse_dispatch as sd  # noqa: E402

LORA, ROPE, TOPK = 512, 64, 2048
SCALE = 0.0721


def _reference(q_pe, q_latent, kv_rows, token_rows, lengths):
    out = torch.empty(q_latent.shape, dtype=torch.float32, device=q_latent.device)
    query = torch.cat([q_latent, q_pe], dim=-1).float()[:, 0]  # [N, H, 576]
    for n in range(q_latent.shape[0]):
        rows = kv_rows[token_rows[n, : int(lengths[n])].long()].float()  # [L, 576]
        logits = SCALE * query[n] @ rows.T  # [H, L]
        out[n, 0] = torch.softmax(logits, dim=-1) @ rows[:, :LORA]
    return out


@pytest.mark.parametrize("heads", [12, 96])
def test_trtllm_gen_sparse_prefill_matches_the_reference(monkeypatch, heads):
    torch.manual_seed(heads)
    device = torch.device("cuda")
    total, kv_count = 96, 5_000  # 5000 rows: not a whole number of 64-token pages
    monkeypatch.setattr(sd, "_TRTLLM_PREFILL_ROW_CHUNK", 40)
    sd._BACKEND = None
    q_pe = (torch.randn(total, 1, heads, ROPE, device=device) * 0.5).bfloat16()
    q_latent = (torch.randn(total, 1, heads, LORA, device=device) * 0.5).bfloat16()
    kv_rows = (torch.randn(kv_count, LORA + ROPE, device=device) * 0.5).bfloat16()
    lengths = torch.randint(1, TOPK + 1, (total,), dtype=torch.int32, device=device)
    lengths[0], lengths[1] = 1, TOPK
    token_rows = torch.stack([
        torch.randperm(kv_count, device=device)[:TOPK] for _ in range(total)
    ]).to(torch.int32)
    out = sd.sparse_mla_prefill(q_pe, q_latent, kv_rows, token_rows, lengths, SCALE)
    ref = _reference(q_pe, q_latent, kv_rows, token_rows, lengths)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
