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

## TTS checkpoints

The speech routes (`/v1/audio/speech`, `/api/tts/synthesize`) serve whatever engine
`MLXCEL_SPAWN=false` + `MLXCEL_PORT` point at, and describe it with `TTS_PROVIDER`,
`TTS_DEFAULT_VOICE`, `TTS_ACCEPTED_PROVIDERS` and `TTS_ENGINE_MAX_CHARS`. Two engines
exist:

- **`mlxcel-server`** (spawned, the default): Kokoro — `mlx-community/Kokoro-82M-bf16`
  (54 voice packs, bf16, ~11 GB phys_footprint on a 16 GB M4). `TTS_PROVIDER=kokoro`,
  `TTS_DEFAULT_VOICE=af_heart`, `TTS_ENGINE_MAX_CHARS=4096`.
- **mlx-audio Python sidecar** (external, `MLXCEL_SPAWN=false`): Qwen3-TTS. The engine
  contract is the same three routes (`GET /health`, `GET /v1/models`,
  `POST /v1/audio/speech` → 24 kHz mono PCM16 WAV); the sidecar code and its env live
  in gitops-production (`scripts/host-configs/mini1/tts-engine/`). Qwen3-TTS is
  24 kHz mono, takes `voice` (preset speaker), `instruct` (emotion/style, also the
  narration `voice_acting` field), `lang_code` (`english chinese german italian
  portuguese spanish japanese korean french russian` or `auto`) and `ref_audio` +
  `ref_text` (Base models only). It has no Dutch. `speed` is applied after generation.

| Checkpoint | `tts_model_type` | Voices / limits | Size on disk (4-bit) | Notes |
|---|---|---|---|---|
| `mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-4bit` | `custom_voice` | 9 speakers: `serena vivian uncle_fu ryan aiden ono_anna sohee eric dylan`; `instruct` works | 3.39 GB | Recommended mini1 TTS checkpoint; English speakers `ryan`/`aiden`. |
| `mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit` | `custom_voice` | same 9 speakers | 2.20 GB | Fallback when 1.7B does not fit or is slow. |
| `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-4bit` | `base` | no preset voices; needs `ref_audio` + `ref_text` | 3.43 GB | Voice cloning. |
| `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit` | `voice_design` | no voices; `instruct` describes the voice | 3.39 GB | Voice design from a text description. |

Switching is one env change: set `TTS_MODEL_ID` (and the matching `TTS_DEFAULT_VOICE`),
keep one checkpoint loaded at a time, and set `TTS_ENGINE_MAX_CHARS` /
`MLXCEL_SPEECH_TIMEOUT_SECS` from the measured RTF. Provider/voice compatibility with
existing callers is explicit: `TTS_ACCEPTED_PROVIDERS=kokoro,qwen3-tts` keeps the
agent's `provider:"kokoro"` accepted, and the sidecar's `TTS_VOICE_ALIASES`
(e.g. `af_heart=aiden`) maps a legacy voice id; any other unknown name is a 400.
