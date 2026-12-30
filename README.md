# MLX Inference

[![Tests](https://github.com/nonagenticai/mlx-inference-server/actions/workflows/tests.yml/badge.svg)](https://github.com/nonagenticai/mlx-inference-server/actions/workflows/tests.yml)
[![Secret scan](https://github.com/nonagenticai/mlx-inference-server/actions/workflows/secret-scan.yml/badge.svg)](https://github.com/nonagenticai/mlx-inference-server/actions/workflows/secret-scan.yml)
[![Release](https://img.shields.io/github/v/release/nonagenticai/mlx-inference-server)](https://github.com/nonagenticai/mlx-inference-server/releases)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

OpenAI- and Anthropic-compatible inference server for Apple Silicon, with a browser console.
Serves `mlx-community/AREX-2-6bit` by default; any checkpoint the engine supports can be loaded
instead. Model switching is configuration only — the launcher selects the checkpoint with
`MODEL`/`MODELS`/`DEFAULT_MODEL`/`MLXCEL_MODEL` and the engine owns model-family behaviour. See
[docs/model-matrix.md](docs/model-matrix.md) for the checkpoints exercised with this server and
their launcher knobs.

| | |
|---|---|
| **HTTP** | Rust · axum · tokio |
| **Inference** | Rust engine (`mlxcel-server`) over Apple's MLX C++ · Metal |
| **Hardware** | Apple Silicon (M1/M2/M3/M4/M5) required — MLX needs host Metal |
| **Runs on** | native macOS processes, not containers, not Kubernetes |
| **Python** | none, in the server or the request path |

## Architecture

```
browser / client
      │  HTTP + SSE
      ▼
mlx-inference-server (Rust, axum)
      │   auth · request validation · SSE framing · /v1/models
      │   /v1/stats · /metrics · static console · image gateway
      │
      │  HTTP + SSE on 127.0.0.1:8996
      ▼
mlxcel-server (Rust over MLX C++)
      │   model load · attention · vision tower
      │   sampling · KV cache · prefix cache · usage counts
      ▼
MLX / Metal
```

Two Rust processes, no interpreter. `mlx-inference-server` owns the HTTP contract;
`mlxcel-server` owns every Metal call and loads the MLX SafeTensors checkpoint directly, with no
conversion step. The engine is supervised: its loopback port is checked before every start, a
failed cold start is retried a bounded number of times, and SIGTERM stops it rather than orphaning
a 20 GB process.

The HTTP contract is frozen as executable goldens in `tests/contract/golden/`;
`rust/mlx-inference-server/tests/contract.rs` replays them.

## Requirements

- macOS on Apple Silicon.
- [Homebrew](https://brew.sh) — the engine binary comes from a tap.
- Rust: the pinned toolchain in `rust-toolchain.toml` (installs automatically with rustup).
- Enough unified memory for the checkpoint you serve. `AREX-2-6bit` peaks around 21–23 GiB,
  so a 16 GiB machine cannot serve it; reserve headroom for the KV cache and for the rest of
  the system.

## Quick Start

```bash
brew tap lablup/tap && brew install lablup/tap/mlxcel   # once
./scripts/serve_arex.sh                                 # UI on http://localhost:8998/
```

The launcher resolves the pinned local snapshot, refuses a port that is already in use, builds the
server when it is stale, and starts the engine as a supervised child. A cold model load takes
seconds to a minute; `/health/live` answers immediately while `/health` reports
`models_loaded: []` until the engine has the checkpoint resident.

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/v1/chat/completions` | OpenAI-compatible chat completion, streaming (SSE) or one-shot; tool calling (`tools`, `tool_choice`) round-trips |
| POST | `/v1/completions` | OpenAI-compatible text completion |
| POST | `/v1/messages` | **Anthropic Messages API**, streaming (SSE) or one-shot; `tools`/`tool_use`/`tool_result`, vision image blocks, extended thinking |
| POST | `/v1/messages/count_tokens` | Exact token count through the engine's own tokenizer |
| GET | `/v1/models` | Loaded models with `owned_by` and `max_context_length`; the Anthropic list shape when `anthropic-version` is sent |
| GET | `/v1/models/{model_id}` | One model; ids containing `/` work |
| GET | `/v1/stats` | The last 50 completed requests, newest last |
| GET | `/metrics` | Prometheus text exposition, including idle-park state and counters |
| GET | `/model/info` | Detailed model information |
| GET | `/` and `/ui` | The browser console |
| GET | `/health` | Status, loaded models, default model, fingerprint, worker state |
| GET | `/health/ready` | 503 until the engine is up |
| GET | `/health/live` | Process liveness |

`/health` also reports the idle lifecycle: `worker_state` is one of
`running`, `parking`, `parked` or `waking`, `parked` is true only while the engine child is
stopped and held for a wake, and `is_sleeping` mirrors the engine's own
`is_sleeping` field (the chat batch worker slumbering under `MLXCEL_SLEEP_IDLE_SECS`),
cached from the health monitor's `/health` and `/props` probes so serving `/health` never
adds an engine request or wakes a parked child. On a chat host the monitor also reads
`/props` after a healthy `/health`: `capabilities.generation: false` while `is_sleeping`
is false (mlxcel's failed sleep-wake reload zombie) counts as a failed probe, so the
supervisor restarts a spawned child after `MLXCEL_HEALTH_FAILURES` consecutive failures.
Normal sleep keeps `capabilities.generation: true` and is not a failure; non-chat hosts
are not probed. `/metrics` appends the idle families after
the frozen reference families: `mlx_inference_worker_parked` (0/1; 1 only while `parked`),
`mlx_inference_idle_parks_total`, `mlx_inference_idle_wakes_total`,
`mlx_inference_idle_wake_seconds` (duration of the last completed wake) and
`mlx_inference_worker_sleeping` (0/1). Counters and durations are accurate through
`running -> parking -> parked -> waking -> running`; a failed wake counts as a wake attempt
but records no duration.

Each host serves a subset of the capability routes below, named by
`MLXCEL_CAPABILITIES` (chat, embedding, rerank, speech, transcription). A
capability the host does not name is a 404, not a route that fails later.

| Method | Path | Description |
|--------|------|-------------|
| POST | `/v1/embeddings` | OpenAI-compatible embeddings, forwarded to the engine's own `--embedding-model` |
| POST | `/v1/rerank` | Rerank, forwarded to `--reranker-model`. `relevance_score` is a **probability in `[0, 1]`**, the same contract `mlx_api` had — verified on the engine itself (relevant `0.9998`, partial `0.1948`, unrelated `0.000016`), so this server forwards it untouched |
| POST | `/interactive/v1/embeddings`, `/interactive/v1/rerank` | The same two routes for a caller with a short answer budget: with `GPU_LOCK_FILE` set, they take a released lock before every waiting normal request of this process. They do not interrupt the request that is running |
| POST | `/v1/audio/speech` | Speech synthesis, 24 kHz mono WAV; `voice` selects a voice of the served engine (Kokoro's 54 packs or Qwen3-TTS's preset speakers); `instruct`/`lang_code` pass through to engines that take them |
| POST | `/api/tts/synthesize` | The legacy narration contract `tts_backend` served: SSML-free text in, WAV or base64 JSON out, with the loudness premaster and its headers; `voice_acting` is forwarded as the engine's `instruct` |
| POST | `/v1/audio/transcriptions` | OpenAI-compatible transcription. Whisper support is fp16/f32 only, WAV only, greedy, and returns no timestamps — a quantized checkpoint will not load |

The TTS engine is configuration, not code: `TTS_PROVIDER` names what the speech routes report
and validate by, `TTS_DEFAULT_VOICE` is used when a caller names none, `TTS_ACCEPTED_PROVIDERS`
lists legacy provider aliases callers may still send, `TTS_ENGINE_MAX_CHARS` sets the per-call
character ceiling the engine accepts, and `MLXCEL_SPAWN=false` + `MLXCEL_PORT` point the server
at an externally managed engine (e.g. the mlx-audio Qwen3-TTS sidecar on mini1). All pieces of
one speech request travel in one GPU-lock acquisition under one overall deadline
(`TTS_REQUEST_TIMEOUT_SECS`, 150 s by default), so a chunked narration cannot multiply the
lock wait or outlive the caller's budget. Checkpoint sizes and the swap recipe live in
[`docs/model-matrix.md`](docs/model-matrix.md).

`/v1/*` and `/metrics` require authentication unless `AUTH_ENABLED=false`.

## Authentication

Disabled by default for loopback use (`AUTH_ENABLED=false` in the launcher). When enabled, there
are two layers, in this order — and the order matters, because they emit different error
envelopes:

1. **JWT middleware** on every path except `/`, `/health*`, `/docs`, `/redoc`, `/openapi.json` and
   `/static*`. RS256 only, key from `JWT_PUBLIC_KEY` or `JWT_PUBLIC_KEY_PATH`; `exp` and `sub`
   required, `iss`/`aud` validated when configured. A peer inside `TRUSTED_CIDRS` (default
   `127.0.0.1/32`, `::1/128`, `192.168.0.0/16`, `172.16.0.0/12`, `10.0.0.0/8`) with no
   `Authorization` header is treated as internal. `X-Forwarded-For` is never trusted.
2. **Static API key** on `/v1/models`, `/v1/models/{id}`, `/v1/chat/completions`, `/v1/completions`
   and `/v1/stats` when `API_KEY` is set, compared in constant time, returning the OpenAI-shaped
   `authentication_error` envelope.

`/model/info` and `/metrics` are guarded by the JWT layer only.

**The Anthropic surface authenticates differently, on purpose.** Anthropic clients send
`x-api-key` and `anthropic-version` and carry no JWT, so `/v1/messages` and
`/v1/messages/count_tokens` are exempt from the JWT layer and guarded by their own key check
instead. That check accepts `x-api-key` **or** `Authorization: Bearer` and **fails closed**: if
`AUTH_ENABLED=true` and `API_KEY` is unset, those routes answer 401 rather than falling through to
the open path the OpenAI key layer takes when it has nothing configured. Errors on that surface
use Anthropic's `{"type":"error","error":{…}}` envelope, not the OpenAI one.
`anthropic-version` is required: omitting it is a 400.

`GET /v1/models` is one route serving two client shapes — the Anthropic body when
`anthropic-version` is present, the OpenAI body otherwise — which is why the shared key check also
accepts `x-api-key`.

## Configuration

Everything is environment. The launcher sets the first block for local use.

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL` | `mlx-community/AREX-2-6bit` | Model the launcher serves |
| `MODELS` | — | JSON array of model ids, e.g. `["mlx-community/AREX-2-6bit"]` |
| `DEFAULT_MODEL` | first of `MODELS` | Model used when a request omits the field |
| `OPENAI_API_HOST` / `HOST` | `127.0.0.1` when auth is off, else `0.0.0.0` | Bind address |
| `OPENAI_API_PORT` / `PORT` | `8998` | Bind port |
| `MLXCEL_BIN` | `mlxcel-server` | Engine binary (Homebrew installs it on PATH) |
| `MLXCEL_MODEL` | resolved snapshot | Checkpoint directory or repo id passed to the engine |
| `MLXCEL_EMBEDDING_MODEL` | — | Side checkpoint served on `/v1/embeddings` |
| `MLXCEL_RERANKER_MODEL` | — | Side checkpoint served on `/v1/rerank` |
| `MLXCEL_IMAGE_MODEL` | — | Image checkpoint; required when `image` is named |
| `MLXCEL_CAPABILITIES` | chat + every configured side checkpoint | Which routes exist, e.g. `chat,embedding,rerank` |
| `MLXCEL_IMAGE_TIMEOUT_SECS` | `600` | Per-request budget for a forwarded image generation |
| `MLXCEL_SPEECH_TIMEOUT_SECS` | `120` | Per-engine-call budget for one forwarded speech synthesis chunk; the whole request is bounded by `TTS_REQUEST_TIMEOUT_SECS` |
| `MLXCEL_PORT` | `8996` | Engine loopback port |
| `MLXCEL_API_KEY` | `mlx-inference-local` | Bearer the engine requires on loopback |
| `MLXCEL_READY_TIMEOUT_SECS` | `300` | Bound on a cold model load |
| `MLXCEL_SPAWN` | `true` | `false` connects to an externally managed engine (no supervisor, so `MLXCEL_IDLE_PARK_SECS` is rejected) |
| `MLXCEL_HEALTH_INTERVAL_SECS` | `15` | Gap between engine health probes; on chat hosts a healthy `/health` is followed by `/props` (snapshot route, does not wake a sleeping engine); `0` disables monitoring |
| `MLXCEL_HEALTH_FAILURES` | `3` | Consecutive failed probes before the engine is declared down (including `/props` reporting generation unavailable while awake) |
| `SHUTDOWN_GRACE_SECS` | `30` | In-flight responses may finish this long after SIGTERM |
| `MLXCEL_STOP_TIMEOUT_SECS` | `35` | Engine must exit this long after SIGTERM, else SIGKILL |
| `MLXCEL_WATCHDOG_KILL_SECS` | `10` | A watchdog restart waits this long after SIGTERM, then SIGKILLs |
| `MLXCEL_GENERATE_TIMEOUT_SECS` | `60` | Budget on time-to-headers for a chat generation (the stream itself is not cut) |
| `MLXCEL_TOKENIZE_TIMEOUT_SECS` | `30` | Total budget for one `/tokenize` call |
| `MLXCEL_SLEEP_IDLE_SECS` | — | **Spawned chat/vision hosts only.** When set, spawn the engine with `--sleep-idle-seconds N`: the chat/vision batch worker unloads weights and caches after N idle seconds and reloads transparently (mlxcel 0.8.1+). Its `is_sleeping` report is cached by the health monitor and exposed on `/health` and `/metrics` (`mlx_inference_worker_sleeping`). A failed wake reload that leaves `/health` at 200 while `/props` reports generation unavailable is detected by the monitor as a failed probe and the child is restarted. Rejected at startup on an image-only host, which has no batch worker to sleep |
| `MLXCEL_IDLE_PARK_SECS` | — (`0` disables) | **Spawned children only (`MLXCEL_SPAWN=true`).** Front-side idle park: stop the engine after N idle seconds with no in-flight request and respawn on the next `generate`/`forward`. Rejected at startup with `MLXCEL_SPAWN=false`. `/v1/models`, `/health` and `/health/ready` stay green through `Parking`, `Parked` and `Waking`; `/v1/messages/count_tokens` during a park answers 503 `overloaded_error` and does not wake the child. State, counters and the last wake duration are exposed on `/health` (`worker_state`, `parked`) and `/metrics`; the idle task and parked supervisor wait on watches/deadlines instead of polling |
| `MLXCEL_LOG_FILE` | `logs/mlxcel-sidecar.log` | Engine log destination |
| `MLXCEL_LOG_LEVEL` | `info` | Engine `RUST_LOG` level |
| `TTS_PROVIDER` | `kokoro` | Speech provider name reported by `/api/tts/synthesize` and matched against `provider` |
| `TTS_DEFAULT_VOICE` | `af_heart` | Voice used by `/api/tts/synthesize` and `/v1/audio/speech` when the request omits one |
| `TTS_ACCEPTED_PROVIDERS` | served provider only | Extra provider names callers may send, e.g. `kokoro` while serving `qwen3-tts` |
| `TTS_ENGINE_MAX_CHARS` | `4096` | Per-call character ceiling the speech engine accepts; longer requests are chunked |
| `TTS_REQUEST_TIMEOUT_SECS` | `150` | Overall budget for one speech request: the shared GPU-lock wait plus every synthesized piece. Kept under the 180 s caller deadline so the gateway answers 504 instead of outliving its caller. Must be > 0 |
| `ADMISSION_WAIT_SECS` | `60` | Queue budget for the single generation slot; `0` rejects at once |
| `GPU_LOCK_FILE` | unset | Shared advisory lock file. When set, every generation and forwarded capability request holds an exclusive `flock` on it for the GPU work, serializing co-resident MLX services that name the same file. A multi-piece speech request holds one acquisition for all its pieces. A request waiting on the lock still counts as in flight, so an idle park cannot stop the engine while it queues. Unset disables. |
| `GPU_LOCK_WAIT_SECS` | `300` | Bounded wait for `GPU_LOCK_FILE` before the request fails with 503 and `Retry-After: 30` naming the gpu-busy reason; `0` tries once. For speech the overall `TTS_REQUEST_TIMEOUT_SECS` deadline bounds the wait too |
| `STATIC_DIR` | `static` | Directory holding `index.html` |
| `PDFTOPPM_BIN` | `pdftoppm` | PDF rasteriser for `/v1/ocr` |
| `OCR_MAX_PAGES` | `500` | Pages one `/v1/ocr` request may OCR (matches `STRATA_INGEST_MAX_PDF_PAGES`) |
| `PDFTOPPM_TIMEOUT_SECS` | `60` | One rasteriser run is killed after this long |
| `OCR_PAGE_TIMEOUT_SECS` | `180` | Budget on one page's OCR generation |
| `AUTH_ENABLED` | `true` | JWT authentication on/off |
| `API_KEY` | — | Optional static bearer for the `/v1` surface |
| `JWT_PUBLIC_KEY` / `JWT_PUBLIC_KEY_PATH` | — | RS256 public key, inline or file |
| `JWT_ALGORITHM` | `RS256` | Anything else is rejected at startup |
| `JWT_ISSUER` / `JWT_AUDIENCE` | — | Validated when set |
| `TRUSTED_CIDRS` | see above | Peers that bypass the JWT requirement |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:3000` (the launcher sets `:8998` + `127.0.0.1:8998`) | Comma-separated |
| `W2V_LICENSE_GATE_ENABLED` | off | Arm the licence gate (needs `W2V_LICENSES_URL`) |
| `LOG_LEVEL` / `LOG_FORMAT` | `INFO` / text | `json` for structured logs |

Serving the model and the measured performance live in [`mlx.md`](mlx.md).

## Use with Claude Code

`scripts/claude-code-arex.sh` points Claude Code at the local server without touching your shell
configuration or your Anthropic API key:

```bash
./scripts/serve_arex.sh                  # in another terminal
./scripts/claude-code-arex.sh            # interactive
./scripts/claude-code-arex.sh -p "hi"    # one-shot
```

It unsets `ANTHROPIC_API_KEY`, sets `ANTHROPIC_BASE_URL` to the local server, follows the server's
default model, and raises the client timeouts to cover a multi-minute prefill. Override
`MLX_INFERENCE_BASE_URL`, `MLX_INFERENCE_API_KEY` or `MLX_INFERENCE_MODEL` as needed.
`--strict-mcp-config` is not optional: the default MCP tool set can exceed the engine's tool
limit.

## Use from an Anthropic SDK

Any Anthropic SDK works against the same port — the official Python SDK, the TypeScript SDK, or a
tool built on them. Point it at the server root (the SDK appends `/v1/messages` itself) and give
it a key:

```python
import anthropic

client = anthropic.Anthropic(
    base_url="http://localhost:8998",
    api_key="local",              # ignored while AUTH_ENABLED=false
)
client.messages.create(
    model="mlx-community/AREX-2-6bit",
    max_tokens=1024,
    thinking={"type": "disabled"},  # the template thinks for 1k–4k tokens otherwise
    messages=[{"role": "user", "content": "Hello"}],
)
```

Text, streaming, `tools`/`tool_use`/`tool_result` round-trips, base64 image blocks and extended
thinking all work; `count_tokens` counts with the engine's own tokenizer. `response_format` and the
OpenAI Responses API are deliberately absent — see the out-of-scope list in
[`docs/anthropic-contract.md`](docs/anthropic-contract.md). Embeddings are served when the host
names the `embedding` capability (see the capability table above).

## Testing

```bash
cd rust
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace        # no model needed: the engine boundary is a fake SSE peer

# contract replay against the frozen goldens (needs the running server;
# CI does not run these — they are the on-demand oracle)
cargo test --test contract -- --ignored --nocapture
```

Live ladders against a running server:

```bash
./scripts/smoke_anthropic.sh   # count_tokens, text, streaming, tool_use, vision, both /v1/models shapes
./scripts/smoke_arex.sh        # text, thinking, vision, streaming, cancel, telemetry, tools
```

## Building the engine

`scripts/build-mlxcel.sh` builds `mlxcel` from a **pinned revision** (v0.9.0 upstream), writes that
revision to `vendor/mlxcel/REVISION`, and refuses to build when the checkout lacks the fixes this
project depends on (Kokoro TTS start-up without a tokenizer file, the Metal prefill SDPA chunk
gate). The binary itself reports only the crate version, so that file is the only durable link
between a deployed engine and its source.

Everything else about the build is accommodation, not behaviour: the overlay patch reuses a
prebuilt `mlx.metallib` and a clang-based `xcrun metal` shim is put on PATH, because this host has
only the Command Line Tools. The engine binary and the metallib must come from the **same release
artifact** — a mismatched pair loads the model, answers `/health`, and aborts on the first
quantized op — so the script resolves the metallib from the installed `mlxcel` formula and drops
any CMake cache entry that points at a different one. The result installs under `vendor/mlxcel/`,
which `serve_rust.sh` prefers over the Homebrew binary. See [`mlx.md`](mlx.md) for the measurements
and the memory settings that go with it.

## Layout

```
rust/mlx-inference-server/     HTTP surface (axum) + engine supervisor:
                               auth, chat, SSE, models, stats, metrics,
                               console, media gateway, mlxcel worker
static/index.html              the browser console (served unchanged)
tests/contract/                corpus + frozen goldens: the HTTP contract
scripts/                       launchers, build recipe, smoke ladder
patches/                       the Metal SDPA chunk-gate patch for mlxcel
docs/                          Anthropic contract and tool-calling notes
mlx.md                         running AREX-2 locally: memory, limits, measurements
```

## Security

Report vulnerabilities privately through the repository's Security tab — see
[`SECURITY.md`](SECURITY.md). Do not open a public issue for a security problem.

## Contributing

Issues and pull requests are welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the setup,
the test and lint commands, and the commit conventions. Commits carry DCO sign-off.

## Licensing

The code in this repository is Apache-2.0 and needs no licence key to build, test or run.
The inference server carries an **optional** entitlement gate: `W2V_LICENSE_GATE_ENABLED`
absent means off. The estate's mini deployments arm it — a deployment decision, not a
requirement of this code. Armed, it requires `W2V_LICENSES_URL`, introspects the caller's
licence token, and answers `401` for a missing or unrecognised token and `402` for expired or
revoked tenants rather than serving them. It covers `/v1/audio/*`, `/api/tts/synthesize`,
`/v1/ocr`, `/v1/images/generations` and `/v1/jobs`.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE). Attribution for the engine and the ML framework is
in [`NOTICE`](NOTICE).
