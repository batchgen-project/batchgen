"""HY4 A49B model implementation for BatchGen.

Architecture (verified, e1 claim ledger e1-claim-ledger-a49b.md, code-read):
  78 layers (layer 0 dense FFN, 77 MoE), hidden 6144, vocab 120832, 1M ctx.
  Attention: MLA (latent 512 + rope 64) + DSA full per-token indexer
    (FP8 index-K cache, index_topk 2048, 32 index heads, full/shared
    indexer alternation; shared layers read a cross-layer top-k buffer).
  Per-head learnable sinks (FP32) on EVERY attention branch.
  Elementwise gate: sigmoid(linear(hidden)) * attn_out BEFORE o_proj.
  Hyper-connections (iHC): [tokens, hc_mult=4, hidden] residual carry;
    pre/post gates in FP32; NOT replaceable by a plain residual add.
  MoE: 256 routed + 1 shared, top-8, norm_topk (no sigmoid), routed_scaling
    2.827; clamped SwiGLU (limit 10) on ROUTED experts only.
  fp32 lm_head (FP32-output GEMM request; accumulator dtype unverified).
  Indexer RoPE sits in the TAIL dims (GLM-5: front) — P0 porting risk B1.

Reuse base: GLM-5 MLA+DSA path (Glm5Indexer/Glm5MLA, packed sparse prefill,
graph segments) per e8 sketch D1-D7 in the claim ledger.
"""
# e4 scaffold only. Forward pass lands per the e8 kernel plan.
