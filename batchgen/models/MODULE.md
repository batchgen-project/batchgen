# `batchgen/models/`

Model packages translate checkpoint tensors into runnable layers and declare
which parallel layouts their workers can bind. Start with `get_initializer.py`
for configuration and `get_parallel_strategy_manager.py` for layout selection.

## Model families

| Directory | Models and module notes |
|-----------|-------------------------|
| `deepseek/` | DeepSeek-V2/V3, V4 Flash and Pro, and [DeepSeek-V4.1-Flash-1214 (`deepseekv41_flash/`)](deepseek/deepseekv41_flash/MODULE.md) |
| `glm/` | GLM-5 |
| `hy/` | HY V4 and V4 Flash |
| `minimax/` | MiniMax M2.5 |
| `mixtral/` | Mixtral |
| `moonshotai/` | Kimi-Linear, Kimi K2.5 and the [Kimi-K3 tokenizer](moonshotai/kimi_k3/MODULE.md) |
| `openai/` | [GPT-OSS-120B](openai/gpt_oss_120b/MODULE.md) |

## Dependencies and change scope

Keep checkpoint formats and forward logic in the owning model package.
Shared model adapters live in `wrappers/`. Models call shared operators in
`batchgen.ops` and kernels in `batchgen_kernels`. The kernel package must
never import `batchgen`. Scheduling and KV page allocation belong to their
respective runtime components.
