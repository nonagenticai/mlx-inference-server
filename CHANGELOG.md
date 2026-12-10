# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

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

### Fixed

- Engine SSE is decoded as bytes and only **complete** events as UTF-8. A multibyte character
  split across two network chunks was previously replaced with U+FFFD by a per-chunk
  `String::from_utf8_lossy`, corrupting streamed text.
- README corrected: embeddings are a served capability (not "deliberately absent"), the CORS
  default and the pinned engine version match the code, and the env table lists the capability,
  model, admission and supervision variables. A `NOTICE` file now carries the MLX (Apple, MIT)
  and mlxcel (Lablup, Apache-2.0) attribution the README referenced.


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
