# Model matrix

The server has no per-model branches. Switching checkpoint is configuration only:
`MODEL`, `MODELS`, `DEFAULT_MODEL` and `MLXCEL_MODEL` (resolved snapshot path) select
what the engine loads, and the `LLAMA_ARG_*` / `MLXCEL_*` launcher variables tune the
engine's memory, context and KV cache. The engine (`mlxcel-server`) owns model-family
knowledge, including chat templates and tool-call parsing.

Checkpoints exercised with this server:

| Checkpoint | Engine family | Reasoning / template knob | KV cache | Launcher notes |
|---|---|---|---|---|
| `mlx-community/AREX-2-6bit` | `arex` | `enable_thinking` in `chat_template_kwargs` | fp16 | Default model; peaks ~21–23 GiB. |
| `mlx-community/gpt-oss-20b-MXFP4-Q4` | `gpt_oss` | Harmony template; reads `reasoning_effort` (`LLAMA_ARG_REASONING_EFFORT=low` as a server default), not `enable_thinking` | K fp16, V turbo4 | `MLXCEL_WIRED_LIMIT=14336MB`, `MLXCEL_MEMORY_LIMIT=13G`, `LLAMA_ARG_CTX_SIZE=8192`, `LLAMA_ARG_BATCH=512` on a 16 GB M4. |
| `openbmb/MiniCPM5-15B-A2.5B-MLX` | `minicpm5_moe` | `chat_template.jinja`; boolean `enable_thinking` (empty `<think></think>` when false) | fp16 (turbo4 admitted by the engine registry; validate before enabling) | Requires an engine pin carrying the MiniCPM5 MoE port; same 16 GB envelope (`LLAMA_ARG_CTX_SIZE=8192`, `LLAMA_ARG_BATCH=512`, `MLXCEL_WIRED_LIMIT=14336MB`, `MLXCEL_MEMORY_LIMIT=13G`). Tool calls are the template's bare XML dialect `<function name="fn"><param name="k">v</param></function>`. |

Keep the previous checkpoint in the Hugging Face cache until the new one has been
validated; `/v1/models` serves exactly the configured id, so the old id stops
resolving the moment the engine restarts with a different checkpoint.
