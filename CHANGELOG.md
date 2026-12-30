# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security

- `POST /v1/images/generations` runs the licence gate on a host that arms it. A missing or
  unrecognised licence token is now `401` on every gated route instead of
  `503 license_unavailable`.

### Added

- `POST /interactive/v1/embeddings` and `POST /interactive/v1/rerank` go ahead of this process's
  waiting normal requests for `GPU_LOCK_FILE`, so batch traffic no longer queues in front of a
  caller with a short answer budget. `/v1/*` keeps its behaviour while no interactive request waits.

- Idle observability: `/health` reports `worker_state` (`running|parking|parked|waking`),
  `parked` and the engine's cached `is_sleeping` (from the existing health monitor probes);
  `/metrics` appends `mlx_inference_worker_parked`, `mlx_inference_idle_parks_total`,
  `mlx_inference_idle_wakes_total`, `mlx_inference_idle_wake_seconds` and
  `mlx_inference_worker_sleeping` after the frozen reference families.
- The idle park task, parked supervisor and health monitor wait on lifecycle/activity watches
  and deadlines instead of polling every 25–250 ms; parked/running hosts no longer wake
  repeatedly while idle, and wake latency is unchanged.

- `TTS_REQUEST_TIMEOUT_SECS` (150 s default) bounds one speech request end to end — GPU-lock
  wait plus every chunk; `MLXCEL_SPEECH_TIMEOUT_SECS` remains the per-engine-call budget.
- TTS engine/model switching is configuration: `TTS_PROVIDER`, `TTS_DEFAULT_VOICE`,
  `TTS_ACCEPTED_PROVIDERS`, `TTS_ENGINE_MAX_CHARS` and `MLXCEL_SPEECH_TIMEOUT_SECS`
  (defaults unchanged: provider `kokoro`, voice `af_heart`, 4096 chars, 120 s). The legacy
  `/api/tts/synthesize` request now forwards `instruct` (else conveyor's `voice_acting`) and
  `lang_code` to the engine, so a Qwen3-TTS sidecar can be served without code changes.
  `docs/model-matrix.md` documents the Qwen3-TTS checkpoints and the swap recipe.

- `Capability::Image` and `POST /v1/images/generations`, forwarded unchanged to the engine. An
  image-only host passes `--image-model` and **no** `-m` (the engine's image-only mode), and its
  forward budget is `MLXCEL_IMAGE_TIMEOUT_SECS` (600 s default) instead of the 120 s the other
  capabilities keep. The legacy `/api/image/generate` dialect the Python `w2v` service served was
  retired with that caller; the native route is the only image API here.
- `POST /v1/ocr`, the Mistral document-OCR contract `strata_ingest` speaks: a
  `document_url`/`image_url` (base64 `data:` URI or guarded HTTP fetch), PDFs rasterised
  page by page with `pdftoppm` at the reference's 200 dpi, one `OCR:` chat turn per page
  against the served PaddleOCR-VL checkpoint, and the
  `{model, pages:[{index, markdown, images, dimensions}], usage_info}` response. This is
  the last route that kept the Python `mlx_api` on mini1. `PDFTOPPM_BIN` overrides the
  rasteriser path for hosts whose launchd `PATH` is not a login shell's.

### Documented

- `/v1/rerank` answers with **probabilities in `[0, 1]`**, the same contract `mlx_api`
  had: measured on both the deployed engine and the pinned one, a relevant pair scores
  `0.9998465`, a partial one `0.19477175` and an unrelated one `0.0000161`. Issue #7
  recorded the engine as returning a raw logit because `3.56e-05` was read from the
  unrelated row. Nothing needed changing here, and nothing was changed.

### Changed

- The engine build is pinned to an explicit upstream revision instead of whatever the
  local `$MLXCEL_SRC` clone happens to contain, and the build asserts that the revision
  carries the fixes this project depends on. See `scripts/build-mlxcel.sh`.
- `/v1/chat/completions` and `/v1/completions` take the same process-wide generation slot as
  `/v1/messages`: the engine runs `--parallel 1` and queues silently, so an unguarded route
  reported 200 while the second caller waited behind the first. A streaming response holds the
  slot until its last frame; the wait is `ADMISSION_WAIT_SECS` (60 s default) and the rejection
  is the OpenAI 429 envelope with `Retry-After`.
- Chat-shaped routes follow `MLXCEL_CAPABILITIES`: `/v1/chat/completions`, `/v1/completions`,
  `/v1/messages` and `/v1/ocr` are absent on a host that does not name `chat`, matching the
  documented "a capability the host does not name is a 404". `/v1/messages/count_tokens` is
  metadata and stays mounted.
- An externally managed engine (`MLXCEL_SPAWN=false`) starts `Connecting` instead of claiming
  `Up`; a monitor probes readiness and keeps watching after `Up`. After
  `MLXCEL_HEALTH_FAILURES` (3 default) consecutive failed probes it marks the engine `Down` and,
  for a spawned child, SIGTERMs it so the supervisor restarts it.
  `MLXCEL_HEALTH_INTERVAL_SECS` (15 s default; `0` disables) sets the cadence.
- SIGTERM now drains in-flight responses for `SHUTDOWN_GRACE_SECS` (30 s default) before the
  engine is stopped, and waits `MLXCEL_STOP_TIMEOUT_SECS` (35 s default) for it to exit before
  SIGKILL. The previous path killed the engine, slept 300 ms and exited, cutting live streams.
- Speech requests are planned as one GPU batch under one overall deadline
  (`TTS_REQUEST_TIMEOUT_SECS`, 150 s default, under the 180 s caller budget): `/v1/audio/speech`
  chunks and `/api/tts/synthesize` sentences share one shared-GPU-lock acquisition, one lock
  wait, and one 504 timeout instead of paying them per piece. A timed-out speech request answers
  504 `timeout` rather than continuing to synthesize after the caller gave up.

### Fixed

- Dropping a `GenerateStream` (including a timed-out `/v1/ocr` page future) now cancels the
  generation, and its GPU/idle guards stay held until the engine task has actually stopped —
  the shared GPU lock is no longer released while the activated mlxcel stream could still be
  decoding.
- A busy shared GPU lock is now a distinct `WorkerError::GpuBusy` rendered on every route
  (chat, completions, OCR, Anthropic, speech, image, embeddings, transcription) as 503 with
  the gpu-busy reason and `Retry-After: 30`; chat-shaped routes no longer collapse it into
  "No models loaded", and capability routes no longer answer `Retry-After: 1`. Other
  engine-unavailable 503s keep their reason and share the 30 s hint.
- The health monitor detects mlxcel 0.8.1's failed sleep-wake reload zombie. On a
  chat-capable host, after `/health` answers healthy it also reads `/props` (a snapshot
  route that does not wake a sleeping engine). `capabilities.generation: false` while
  `is_sleeping: false` (or a reload-error indicator) counts as a failed probe, so after
  `MLXCEL_HEALTH_FAILURES` consecutive failures the worker marks the engine `Down` and the
  supervisor restarts the spawned child. Normal sleep (`is_sleeping: true`, generation
  still true) is not flagged; `MLXCEL_SPAWN=false` engines are marked down/up without a
  restart, and non-chat sidecars (image, embedding, rerank, speech) are not probed.
- `deploy/start.sh` supports an externally managed speech engine (`MLXCEL_SPAWN=false`): it no
  longer requires the `mlxcel-server` binary or refuses to start when the external engine already
  holds `MLXCEL_PORT` (the TTS sidecar does by design). `PORT` is still checked.
- Engine SSE is decoded as bytes and only **complete** events as UTF-8. A multibyte character
  split across two network chunks was previously replaced with U+FFFD by a per-chunk
  `String::from_utf8_lossy`, corrupting streamed text.
- README corrected: embeddings are a served capability (not "deliberately absent"), the CORS
  default and the pinned engine version match the code, and the env table lists the capability,
  model, admission and supervision variables. A `NOTICE` file now carries the MLX (Apple, MIT)
  and mlxcel (Lablup, Apache-2.0) attribution the README referenced.

### Bounded (unreleased)

- `/v1/ocr` sends an image document with the media type its bytes are. A JPEG uploaded to a
  `document_url`/`image_url` was forwarded to the engine labelled `data:image/png`.
- `/v1/ocr` is bounded four ways: an inline `data:` document is capped at the same 20 MB the
  fetched path already used, `OCR_MAX_PAGES` (500, matching `STRATA_INGEST_MAX_PDF_PAGES`) caps
  the pages one request may OCR — a `pages: null` PDF is refused by a one-page probe past the cap
  before anything is rendered — each `pdftoppm` run is killed at `PDFTOPPM_TIMEOUT_SECS`, and one
  page's generation is bounded by `OCR_PAGE_TIMEOUT_SECS`.
- `/v1/audio/speech` caps total input at 10 000 characters, the same bound the legacy
  `/api/tts/synthesize` contract already enforced.
- Engine calls are bounded: `MLXCEL_GENERATE_TIMEOUT_SECS` bounds time-to-headers for a
  generation (the stream body is not cut) and `MLXCEL_TOKENIZE_TIMEOUT_SECS` bounds `/tokenize`.
  The engine-event channel is bounded, so a consumer that stops reading applies backpressure
  instead of growing memory without limit.
- Supervision: only the task that owns the engine `Child` signals it. The health watchdog now
  requests a generation-tagged stop; the supervisor SIGTERMs, waits
  `MLXCEL_WATCHDOG_KILL_SECS` (or `MLXCEL_STOP_TIMEOUT_SECS` on a process shutdown), then
  SIGKILLs and restarts. An engine that ignores SIGTERM was previously never restarted.
  `shutdown_and_wait` waits for the supervisor rather than for a pid that is `None` between
  children, and a stop request that outlives its child can no longer hit the replacement.
- Shutdown: the listener binds before the engine is spawned, the engine's stop path runs on a
  serve error too, and the drain deadline now stops the engine so the remaining streams actually
  end within the bound.
- The 29 frozen contract goldens replay in CI against a canned engine; the replay body is shared
  with the manual live-server check.


## [0.1.0] - 2026-11-13

First public release.

### Added

- OpenAI-compatible HTTP surface: `/v1/chat/completions` (streaming SSE and one-shot),
  `/v1/completions`, `/v1/models`, `/v1/models/{id}`.
- Anthropic Messages-compatible surface: `/v1/messages` and `/v1/messages/count_tokens`,
  including `tools` / `tool_use` / `tool_result`, vision image blocks and extended thinking.
- Rust end to end: an axum front server and a supervised `mlxcel-server` engine process that
  loads MLX SafeTensors checkpoints directly over Metal.
- Browser console at `/` and `/ui`; Prometheus metrics at `/metrics`; request history at
  `/v1/stats`; health at `/health` and `/health/live`.
- Executable HTTP-contract goldens in `tests/contract/golden/`, replayed by
  `rust/mlx-inference-server/tests/contract.rs`.
