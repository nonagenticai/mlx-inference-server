//! Audio capability routes: `POST /v1/audio/speech` and `POST /v1/audio/transcriptions`.
//!
//! Both forward to the engine's own endpoints, which own the acoustics and the
//! queueing. What this module adds is the one thing the engine cannot do for
//! this estate: accept narration text longer than the engine's per-request caps
//! and answer with a single file.
//!
//! The engine synthesises at most [`MAX_SPEECH_INPUT_CHARS`] characters and
//! [`MAX_SPEECH_PHONEMES`] phonemes per call, so a narration script is chunked
//! on sentence boundaries, each chunk is synthesised separately, and the PCM is
//! concatenated behind one WAV header. Chunks are cut well below the phoneme
//! cap: English runs near one phoneme per character, and the engine rejects the
//! whole request when a chunk exceeds it.
//!
//! Every piece of one request is sent as one [`crate::worker::Worker::forward_batch`]
//! call under one overall deadline (`TTS_REQUEST_TIMEOUT_SECS`). That gives the
//! request one shared-GPU-lock acquisition and one lock wait instead of paying
//! both per chunk, and stops synthesis when the caller's budget is spent.
//!
//! Two segmentations exist because the two callers differ:
//!
//! - [`Segmentation::EngineCap`] — the OpenAI route. The request goes to the
//!   engine whole unless it exceeds the engine's caps, exactly as before.
//! - [`Segmentation::Pieces`] — the legacy narration contract. Every sentence is
//!   its own engine call and the pieces are joined with [`PIECE_GAP_SECONDS`] of
//!   silence, because that is what the service this replaces did: without the
//!   gap consecutive sentences run together and the narration sounds breathless.
//!
//! Transcription is a pure pass-through — the request is multipart and the
//! engine's answer is carried back verbatim.

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::Value;

use crate::capability::Capability;
use crate::error::ApiError;
use crate::gpu_lock::GpuPriority;
use crate::worker::{EngineRequest, EngineResponse};

use super::AppState;

/// Default characters the engine accepts in one synthesis request.
///
/// `TTS_ENGINE_MAX_CHARS` overrides it per host (`config.tts_engine_max_chars`);
/// Kokoro's cap is this default, an engine with a tighter budget sets its own.
pub const MAX_SPEECH_INPUT_CHARS: usize = crate::config::DEFAULT_TTS_ENGINE_MAX_CHARS;

/// Total characters `/v1/audio/speech` accepts in one synchronous request.
///
/// Chunking ([`CHUNK_TARGET_CHARS`]) divides the work into engine-sized pieces
/// but does not bound the total, so without this a single request could occupy
/// the engine for as long as the client likes. Measured on mini1: 360 chars in
/// 9.6 s (~37.5 chars/s), 700 chars in 20.8 s (~33.6 chars/s); 2400 chars is
/// ~64-71 s, inside the 120 s speech forward budget and the 210 s request
/// budget with margin. Longer text uses the async job path (`POST /v1/jobs`).
/// This is the same ceiling the legacy narration contract enforces
/// (`tts_compat::MAX_TEXT_CHARS`).
pub const MAX_SPEECH_TOTAL_CHARS: usize = 2_400;

/// Phonemes the engine accepts in one synthesis request.
pub const MAX_SPEECH_PHONEMES: usize = 510;

/// Characters per chunk. English is close to one phoneme per character, so this
/// keeps every chunk well under [`MAX_SPEECH_PHONEMES`] even for text that
/// spells out numbers and initialisms.
pub const CHUNK_TARGET_CHARS: usize = 360;

/// The sample rate Kokoro synthesises at. The legacy contract rejects a
/// `sample_rate` that differs rather than resampling.
pub const ENGINE_SAMPLE_RATE: u32 = 24_000;

/// How one request is cut before it reaches the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Segmentation {
    /// Only when the engine's per-request caps demand it.
    EngineCap,
    /// One engine call per sentence, joined with a fixed pause.
    Pieces,
}

/// One synthesized clip and the figures the routes report about it.
#[derive(Debug, Clone)]
pub struct SpeechAudio {
    pub wav: Vec<u8>,
    pub sample_rate: u32,
    /// Length of the whole clip, speech plus inserted pauses.
    pub duration_sec: f64,
    /// The part of `duration_sec` that is speech.
    pub speech_seconds: f64,
    /// The part of `duration_sec` that is inserted silence.
    pub pause_seconds: f64,
}

/// `POST /v1/audio/speech`.
pub async fn speech(State(app): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    // The licence entitlement check runs before any audio work, exactly where
    // the Python service mounted it router-wide: an unlicensed tenant must not
    // reach the engine at all, and a 402/503 must not cost a GPU call.
    if let Err(refusal) = app.licence.authorise(&headers).await {
        return refusal;
    }
    speech_after_auth(app, &headers, body).await
}

/// The OpenAI speech work after the licence check. The sync route checks the
/// caller's token first; the async job runner checked it when the job was
/// submitted (the job row is authenticated) and must not re-present an empty
/// header map to the gate.
#[allow(clippy::result_large_err)]
pub(crate) async fn speech_after_auth(app: AppState, headers: &HeaderMap, body: Bytes) -> Response {
    let mut request: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(err) => {
            return ApiError::invalid_request(format!("invalid JSON body: {err}")).into_response();
        }
    };
    let voice = request
        .get("voice")
        .and_then(Value::as_str)
        .unwrap_or(app.config.tts_default_voice.as_str())
        .to_owned();
    let input = request
        .get("input")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();

    // Bound the total before any synthesis. One request is many engine calls
    // (one per chunk), and nothing else in the path caps how many.
    let total_chars = input.chars().count();
    if total_chars > MAX_SPEECH_TOTAL_CHARS {
        return ApiError::invalid_request(format!(
            "input is {total_chars} characters; a synchronous request accepts at most \
             {MAX_SPEECH_TOTAL_CHARS}. Submit longer text as an async job \
             (POST /v1/jobs, kind speech)."
        ))
        .with_code("input_too_long")
        .with_param("input")
        .into_response();
    }

    // The engine requires `model` and validates nothing about it, while this
    // server's contract is that the served checkpoint names itself. Inject it
    // only when the client left it out, so an explicit pin still wins.
    if request.get("model").is_none()
        && let Some(model) = served_model(&app)
    {
        request["model"] = Value::String(model);
    }

    match synthesize(&app, headers, &request, &input, Segmentation::EngineCap).await {
        Ok(audio) => with_audio_headers(audio, Some(&voice)),
        Err(response) => response,
    }
}

/// `POST /v1/audio/transcriptions` — multipart, forwarded untouched.
pub async fn transcriptions(
    State(app): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(refusal) = app.licence.authorise(&headers).await {
        return refusal;
    }
    match call(
        &app,
        Capability::Transcription,
        headers.get(header::CONTENT_TYPE),
        body,
    )
    .await
    {
        Ok(response) => passthrough(response),
        Err(response) => response,
    }
}

/// Cut `input` into the engine calls one request becomes.
///
/// `engine_cap` is the per-call character ceiling the configured engine accepts
/// (`TTS_ENGINE_MAX_CHARS`, [`MAX_SPEECH_INPUT_CHARS`] by default). A chunk
/// target never exceeds it, and a sentence the `Pieces` splitter left longer
/// than the cap is cut again — a host with a tighter engine cap cannot be
/// handed a piece the engine refuses.
pub(crate) fn plan_pieces(
    input: &str,
    segmentation: Segmentation,
    engine_cap: usize,
) -> Vec<String> {
    let cap = engine_cap.max(1);
    let target = CHUNK_TARGET_CHARS.min(cap);
    match segmentation {
        Segmentation::EngineCap if input.chars().count() <= cap => vec![input.to_owned()],
        Segmentation::EngineCap => chunk_text(input, target),
        Segmentation::Pieces => sentence_pieces(input)
            .into_iter()
            .flat_map(|piece| {
                if piece.chars().count() > cap {
                    chunk_text(&piece, target)
                } else {
                    vec![piece]
                }
            })
            .collect(),
    }
}

/// One engine synthesis call in a planned speech request.
pub(crate) struct PlannedPiece {
    pub request: EngineRequest,
    /// Trim model edge silence before joining (legacy narration pieces).
    pub trim: bool,
}

/// One ordered item of the assembled clip.
pub(crate) enum TimelineItem {
    Speech {
        piece: usize,
        gap_before: Option<f64>,
    },
    Silence(f64),
}

/// The engine calls and output timeline for one speech request.
///
/// A request is planned in full before it reaches the worker so every piece
/// travels in one `Worker::forward_batch` call: one shared GPU-lock acquisition
/// and one request-level deadline (`TTS_REQUEST_TIMEOUT_SECS`) instead of a
/// lock wait per piece.
pub(crate) struct SpeechRequestPlan {
    pub pieces: Vec<PlannedPiece>,
    pub timeline: Vec<TimelineItem>,
}

fn speech_content_type(headers: &HeaderMap) -> Option<String> {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}

/// Encode one engine request from the caller's template, replacing only `input`.
// The error variant is an already-built HTTP response: same convention as
// `synthesize`/`call`.
#[allow(clippy::result_large_err)]
pub(crate) fn speech_engine_request(
    base: &Value,
    input: &str,
    content_type: Option<&str>,
) -> Result<EngineRequest, Response> {
    let mut request = base.clone();
    request["input"] = Value::String(input.to_owned());
    let encoded = serde_json::to_vec(&request).map_err(|err| {
        ApiError::internal(format!("re-encoding the chunk failed: {err}")).into_response()
    })?;
    Ok(EngineRequest {
        content_type: content_type.map(str::to_owned),
        body: Bytes::from(encoded),
        priority: GpuPriority::Normal,
    })
}

/// Plan a single input under `segmentation` (used by `/v1/audio/speech`).
// The error variant is an already-built HTTP response: same convention as
// `synthesize`/`call`.
#[allow(clippy::result_large_err)]
pub(crate) fn plan_single_speech(
    base: &Value,
    input: &str,
    segmentation: Segmentation,
    engine_cap: usize,
    content_type: Option<&str>,
) -> Result<SpeechRequestPlan, Response> {
    let pieces = plan_pieces(input, segmentation, engine_cap);
    if pieces.is_empty() {
        return Err(ApiError::invalid_request("input produced no audio").into_response());
    }
    let gap = segmentation == Segmentation::Pieces;
    let content_pacing = crate::audio::content_pacing_enabled();
    let mut plan = SpeechRequestPlan {
        pieces: Vec::with_capacity(pieces.len()),
        timeline: Vec::with_capacity(pieces.len()),
    };
    for (index, piece) in pieces.iter().enumerate() {
        let request = speech_engine_request(base, piece, content_type)?;
        let gap_before = if gap && index > 0 {
            crate::audio::trailing_punct(&pieces[index - 1])
                .map(|trailing| crate::audio::piece_gap_seconds(Some(trailing), content_pacing))
        } else {
            None
        };
        plan.pieces.push(PlannedPiece { request, trim: gap });
        plan.timeline.push(TimelineItem::Speech {
            piece: index,
            gap_before,
        });
    }
    Ok(plan)
}

/// Run one planned speech request as one GPU batch under the overall request
/// budget (`TTS_REQUEST_TIMEOUT_SECS`), then assemble the returned audio.
///
/// The deadline covers the shared GPU-lock wait and every piece together, so a
/// request can neither multiply its lock wait across chunks nor keep
/// synthesizing after the caller has given up.
// The error variant is an already-built HTTP response: same convention as
// `synthesize`/`call`.
#[allow(clippy::result_large_err)]
pub(crate) async fn render_speech_plan(
    app: &AppState,
    plan: SpeechRequestPlan,
) -> Result<SpeechAudio, Response> {
    let deadline = tokio::time::Instant::now() + app.config.tts_request_timeout;
    render_speech_plan_until(app, plan, deadline).await
}

/// [`render_speech_plan`] against a caller-owned deadline, so work that must
/// share the one request budget (the legacy narration route's loudness premaster)
/// can be bounded by the same instant instead of a fresh full timeout.
#[allow(clippy::result_large_err)]
pub(crate) async fn render_speech_plan_until(
    app: &AppState,
    plan: SpeechRequestPlan,
    deadline: tokio::time::Instant,
) -> Result<SpeechAudio, Response> {
    if plan.pieces.is_empty() {
        return Err(ApiError::invalid_request("input produced no audio").into_response());
    }
    let requests: Vec<EngineRequest> = plan
        .pieces
        .iter()
        .map(|piece| piece.request.clone())
        .collect();
    let timeout = app.config.tts_request_timeout;
    let responses = tokio::time::timeout_at(
        deadline,
        app.worker.forward_batch(Capability::Speech, requests),
    )
    .await
    .map_err(|_| {
        ApiError::gateway_timeout(format!(
            "the speech request did not finish within {:?} (TTS_REQUEST_TIMEOUT_SECS)",
            timeout
        ))
        .with_code("timeout")
        .into_response()
    })?
    .map_err(|err| super::capabilities::forward_failure_response(Capability::Speech, err))?;

    // A failed piece fails the request: half a narration is worse than an error
    // the caller can retry. `forward_batch` stops at the first non-200 answer,
    // so that answer is the last response we received.
    if let Some(failed) = responses.iter().find(|response| response.status != 200) {
        return Err(passthrough(failed.clone()));
    }
    if responses.len() != plan.pieces.len() {
        return Err(ApiError::internal(
            "the speech worker returned fewer responses than planned pieces",
        )
        .into_response());
    }

    let mut parsed: Vec<(WavFormat, Vec<u8>)> = Vec::with_capacity(responses.len());
    let mut format: Option<WavFormat> = None;
    for (index, response) in responses.iter().enumerate() {
        let parsed_wav =
            parse_wav(&response.body).map_err(|err| ApiError::internal(err).into_response())?;
        let piece_format = parsed_wav.format.clone();
        match &format {
            None => format = Some(piece_format.clone()),
            Some(existing) if *existing != piece_format => {
                return Err(ApiError::internal(
                    "the engine answered chunks in different audio formats",
                )
                .into_response());
            }
            Some(_) => {}
        }
        let data = if plan.pieces[index].trim {
            // The narration contract trims kokoro's model padding off every piece
            // and pays for it in the gap (see `TRIM_GAP_COMPENSATION_SECONDS`).
            crate::audio::trim_edge_silence(
                parsed_wav.data,
                piece_format.channels,
                piece_format.sample_rate,
                piece_format.bits_per_sample,
            )
        } else {
            parsed_wav.data.to_vec()
        };
        parsed.push((piece_format, data));
    }
    let Some(format) = format else {
        return Err(ApiError::invalid_request("input produced no audio").into_response());
    };

    let mut pcm = Vec::new();
    let mut speech_seconds = 0.0f64;
    let mut pause_seconds = 0.0f64;
    for item in &plan.timeline {
        match item {
            TimelineItem::Silence(seconds) => {
                pause_seconds += *seconds;
                push_silence(&mut pcm, &format, *seconds);
            }
            TimelineItem::Speech { piece, gap_before } => {
                if let Some(seconds) = gap_before {
                    pause_seconds += *seconds;
                    push_silence(&mut pcm, &format, *seconds);
                }
                let (piece_format, data) = &parsed[*piece];
                speech_seconds += piece_format.duration_secs(data.len());
                pcm.extend_from_slice(data);
            }
        }
    }
    let duration_sec = format.duration_secs(pcm.len());
    Ok(SpeechAudio {
        wav: build_wav(format.clone(), &pcm),
        sample_rate: format.sample_rate,
        duration_sec,
        speech_seconds,
        pause_seconds,
    })
}

/// Synthesize `input`, using `base` as the engine request template.
///
/// `base` carries every field the caller set (voice, speed, model, and anything
/// this server does not model). Only `input` is replaced.
// The error variant is an already-built HTTP response, the same shape `call`
// returns below: boxing it would only move the allocation to the error path of
// every call site.
#[allow(clippy::result_large_err)]
pub async fn synthesize(
    app: &AppState,
    headers: &HeaderMap,
    base: &Value,
    input: &str,
    segmentation: Segmentation,
) -> Result<SpeechAudio, Response> {
    let content_type = speech_content_type(headers);
    let plan = plan_single_speech(
        base,
        input,
        segmentation,
        app.config.tts_engine_max_chars,
        content_type.as_deref(),
    )?;
    render_speech_plan(app, plan).await
}

/// The checkpoint this host serves, for the engine's required `model` field.
pub fn served_model(app: &AppState) -> Option<String> {
    app.config
        .default_model
        .clone()
        .or_else(|| app.config.models.first().cloned())
}

// The error variant is an already-built HTTP response: this helper exists to
// let a handler `return` the engine's failure unchanged, so boxing it would only
// move the allocation to the error path of every call site.
#[allow(clippy::result_large_err)]
async fn call(
    app: &AppState,
    capability: Capability,
    content_type: Option<&header::HeaderValue>,
    body: Bytes,
) -> Result<EngineResponse, Response> {
    let request = EngineRequest {
        content_type: content_type
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned),
        body,
        priority: GpuPriority::Normal,
    };
    app.worker
        .forward(capability, request)
        .await
        .map_err(|err| super::capabilities::forward_failure_response(capability, err))
}

/// Carry the engine's answer back unchanged.
fn passthrough(response: EngineResponse) -> Response {
    let status = StatusCode::from_u16(response.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let mut builder = Response::builder().status(status);
    if let Some(content_type) = response.content_type {
        builder = builder.header(header::CONTENT_TYPE, content_type);
    }
    builder
        .body(axum::body::Body::from(response.body))
        .unwrap_or_else(|_| {
            ApiError::internal("failed to build the audio response").into_response()
        })
}

/// Add the headers the live narration caller already reads.
fn with_audio_headers(audio: SpeechAudio, voice: Option<&str>) -> Response {
    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "audio/wav");
    if let Ok(value) = header::HeaderValue::from_str(&audio.sample_rate.to_string()) {
        builder = builder.header("x-sample-rate", value);
    }
    if let Ok(value) = header::HeaderValue::from_str(&format!("{:.3}", audio.duration_sec)) {
        builder = builder.header("x-duration-sec", value);
    }
    if let Some(voice) = voice
        && let Ok(value) = header::HeaderValue::from_str(voice)
    {
        builder = builder.header("x-tts-voice", value);
    }
    builder
        .body(axum::body::Body::from(audio.wav))
        .unwrap_or_else(|_| {
            ApiError::internal("failed to build the audio response").into_response()
        })
}

/// Append `seconds` of silence in `format` to `pcm`.
pub(crate) fn push_silence(pcm: &mut Vec<u8>, format: &WavFormat, seconds: f64) {
    let block_align = format.block_align().max(1) as f64;
    let bytes = (f64::from(format.sample_rate) * seconds * block_align).round() as usize;
    pcm.resize(pcm.len() + bytes, 0);
}

/// One engine piece per sentence, each at most `CHUNK_TARGET_CHARS`.
///
/// The split is the reference's `_SENT_RE`: punctuation followed by WHITESPACE.
/// Splitting on every `.` instead costs real narration — "Wait... that is not the
/// whole story." became five pieces and 1.2 s of inserted silence against the
/// reference's two pieces and 0.46 s — and "Version 2.0.1 ships on 2026-11-13"
/// shreds at every dot that is not a sentence end at all.
///
/// A boundary whose left side ends in a known abbreviation, a dotted letter chain
/// ("e.g.", "U.S.") or a single capital initial is suppressed, exactly as
/// `_NO_SPLIT_AFTER_RE` suppresses it: "Dr. Smith" must not become two utterances
/// with a hole and a prosody restart in the middle of a name.
pub fn sentence_pieces(text: &str) -> Vec<String> {
    let mut pieces = Vec::new();
    let mut start = 0usize;
    let bytes = text.as_bytes();
    let mut index = 0usize;
    while index < bytes.len() {
        let ch = bytes[index] as char;
        if matches!(ch, '.' | '!' | '?') {
            // The boundary is the whitespace AFTER the punctuation run.
            let mut end = index + 1;
            while end < bytes.len() && matches!(bytes[end] as char, '.' | '!' | '?') {
                end += 1;
            }
            if end < bytes.len() && (bytes[end] as char).is_whitespace() {
                let left = &text[start..end];
                if !suppress_boundary(left) {
                    push_piece(&mut pieces, left);
                    start = end;
                    while start < bytes.len() && (bytes[start] as char).is_whitespace() {
                        start += 1;
                    }
                }
            }
            index = end;
            continue;
        }
        index += 1;
    }
    push_piece(&mut pieces, &text[start..]);
    pieces
}

/// Trim and split `piece` to the engine's caps, then keep it if anything is left.
fn push_piece(pieces: &mut Vec<String>, piece: &str) {
    for part in hard_split(piece, CHUNK_TARGET_CHARS) {
        let part = part.trim();
        if !part.is_empty() {
            pieces.push(part.to_owned());
        }
    }
}

/// The reference's `_NO_SPLIT_AFTER_RE`: is this boundary really a sentence end?
fn suppress_boundary(left: &str) -> bool {
    const ABBREVIATIONS: &[&str] = &[
        "Dr", "Mr", "Mrs", "Ms", "Mx", "Prof", "Rev", "Hon", "Sr", "Jr", "St", "Capt", "Col",
        "Gen", "Lt", "Sgt", "Messrs", "Fig", "Figs", "No", "Nos", "Vol", "Vols", "Ch", "Sec", "Eq",
        "Ref", "Refs", "pp", "Ed", "Eds", "Op", "Mt", "Inc", "Ltd", "Co", "Corp", "Dept", "Univ",
        "Est", "Assn", "Bros", "vs", "etc", "al", "cf", "ca", "approx", "viz", "ibid",
    ];
    let trimmed = left.trim_end();
    let Some(stem) = trimmed.strip_suffix('.') else {
        return false;
    };
    // Only the LAST token matters: "Use e.g." is suppressed because `e.g` is a
    // dotted chain, not because the whole clause looks unusual. The token is cut
    // at whitespace or an opening quote/bracket — the positions the reference's
    // regex allows before an abbreviation.
    let token = stem
        .rsplit(|ch: char| ch.is_whitespace() || matches!(ch, '(' | '[' | '"' | '\''))
        .next()
        .unwrap_or(stem);
    if token.is_empty() {
        return false;
    }
    // A dotted letter chain: "e.g", "U.S", "A.B.C".
    let dotted: Vec<&str> = token.split('.').collect();
    if dotted.len() >= 2
        && dotted.iter().all(|part| {
            part.chars().count() == 1 && part.chars().all(|ch| ch.is_ascii_alphabetic())
        })
    {
        return true;
    }
    // A single capital initial: "J. Smith".
    if token.chars().count() == 1 && token.chars().all(|ch| ch.is_ascii_uppercase()) {
        return true;
    }
    // A listed abbreviation, itself preceded by start-of-text, whitespace or an
    // opening bracket — so "Waterloo." never matches the listed "Co.".
    ABBREVIATIONS.contains(&token)
}

/// Split text on sentence boundaries into pieces of at most `target` characters.
///
/// Sentence boundaries keep the prosody sane; a single sentence longer than the
/// target is cut on the nearest whitespace so a pathological input still
/// synthesises instead of failing the whole request.
pub fn chunk_text(text: &str, target: usize) -> Vec<String> {
    let target = target.max(1);
    let mut sentences: Vec<String> = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        current.push(ch);
        if matches!(ch, '.' | '!' | '?' | '\n') {
            sentences.push(std::mem::take(&mut current));
        }
    }
    if !current.trim().is_empty() {
        sentences.push(current);
    }

    let mut chunks = Vec::new();
    let mut current = String::new();
    for sentence in sentences {
        for piece in hard_split(&sentence, target) {
            if current.chars().count() + piece.chars().count() > target && !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
            }
            current.push_str(&piece);
        }
    }
    if !current.trim().is_empty() {
        chunks.push(current);
    }
    chunks
        .into_iter()
        .map(|chunk| chunk.trim().to_owned())
        .filter(|chunk| !chunk.is_empty())
        .collect()
}

/// Cut one sentence into pieces of at most `target` characters on whitespace.
fn hard_split(sentence: &str, target: usize) -> Vec<String> {
    if sentence.chars().count() <= target {
        return vec![sentence.to_owned()];
    }
    let mut pieces = Vec::new();
    let mut current = String::new();
    for word in sentence.split_inclusive(char::is_whitespace) {
        if current.chars().count() + word.chars().count() > target && !current.is_empty() {
            pieces.push(std::mem::take(&mut current));
        }
        // A single "word" longer than the target is cut by characters.
        if word.chars().count() > target {
            let mut piece = String::new();
            for ch in word.chars() {
                piece.push(ch);
                if piece.chars().count() == target {
                    pieces.push(std::mem::take(&mut piece));
                }
            }
            current.push_str(&piece);
            continue;
        }
        current.push_str(word);
    }
    if !current.is_empty() {
        pieces.push(current);
    }
    pieces
}

/// The parts of a WAV file this module needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WavFormat {
    pub channels: u16,
    pub sample_rate: u32,
    pub bits_per_sample: u16,
}

impl WavFormat {
    fn block_align(&self) -> u32 {
        u32::from(self.channels) * u32::from(self.bits_per_sample) / 8
    }

    /// Seconds of audio in `data_len` bytes of PCM.
    pub fn duration_secs(&self, data_len: usize) -> f64 {
        let block = self.block_align().max(1) as f64;
        let rate = f64::from(self.sample_rate.max(1));
        data_len as f64 / block / rate
    }
}

/// One parsed WAV file: its format and its PCM payload.
pub struct ParsedWav<'a> {
    pub format: WavFormat,
    pub data: &'a [u8],
}

/// Parse a RIFF/WAVE file's `fmt ` and `data` chunks.
pub fn parse_wav(bytes: &[u8]) -> Result<ParsedWav<'_>, &'static str> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("the engine returned a non-WAV body");
    }
    let mut offset = 12;
    let mut format: Option<WavFormat> = None;
    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let body_start = offset + 8;
        let body_end = body_start.saturating_add(size).min(bytes.len());
        match id {
            b"fmt " => {
                if body_end - body_start < 16 {
                    return Err("the WAV fmt chunk is truncated");
                }
                format = Some(WavFormat {
                    channels: u16::from_le_bytes([bytes[body_start + 2], bytes[body_start + 3]]),
                    sample_rate: u32::from_le_bytes([
                        bytes[body_start + 4],
                        bytes[body_start + 5],
                        bytes[body_start + 6],
                        bytes[body_start + 7],
                    ]),
                    bits_per_sample: u16::from_le_bytes([
                        bytes[body_start + 14],
                        bytes[body_start + 15],
                    ]),
                });
            }
            b"data" => {
                let Some(format) = format else {
                    return Err("the WAV data chunk precedes its format");
                };
                return Ok(ParsedWav {
                    format,
                    data: &bytes[body_start..body_end],
                });
            }
            _ => {}
        }
        // Chunks are word-aligned.
        offset = body_start + size + (size & 1);
    }
    Err("the engine's WAV has no data chunk")
}

/// Build a canonical 44-byte-header WAV around `pcm`.
pub fn build_wav(format: WavFormat, pcm: &[u8]) -> Vec<u8> {
    let block_align = format.block_align() as u16;
    let byte_rate = format.sample_rate * u32::from(block_align);
    let data_len = pcm.len() as u32;
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&format.channels.to_le_bytes());
    out.extend_from_slice(&format.sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&format.bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_text_is_one_chunk() {
        let chunks = chunk_text("Hello there.", 360);
        assert_eq!(chunks, vec!["Hello there."]);
    }

    #[test]
    fn a_lowered_engine_cap_chunks_every_route() {
        // Default cap: a 500-char input goes whole on the OpenAI route.
        let text = "word ".repeat(100);
        let default = plan_pieces(text.trim(), Segmentation::EngineCap, MAX_SPEECH_INPUT_CHARS);
        assert_eq!(default.len(), 1);

        // A host whose engine refuses more than 120 chars gets smaller chunks.
        let capped = plan_pieces(text.trim(), Segmentation::EngineCap, 120);
        assert!(capped.len() > 1);
        assert!(capped.iter().all(|piece| piece.chars().count() <= 120));

        // The sentence route re-cuts a long sentence longer than the cap.
        let sentence = format!("{} trailing.", "word ".repeat(80));
        let pieces = plan_pieces(sentence.trim(), Segmentation::Pieces, 120);
        assert!(pieces.len() > 1);
        assert!(pieces.iter().all(|piece| piece.chars().count() <= 120));

        // Default cap leaves sentence splitting untouched.
        let pieces = plan_pieces("First one. Second one!", Segmentation::Pieces, 4096);
        assert_eq!(pieces, vec!["First one.", "Second one!"]);
    }

    #[test]
    fn every_chunk_respects_the_target() {
        let sentence = "The quick brown fox jumps over the lazy dog. ";
        let text = sentence.repeat(80);
        let chunks = chunk_text(&text, 60);
        assert!(chunks.len() > 1);
        for chunk in &chunks {
            assert!(
                chunk.chars().count() <= 60,
                "chunk over target: {} chars",
                chunk.chars().count()
            );
        }
        // Nothing is lost: the concatenation carries every word.
        let rejoined = chunks.join(" ");
        for word in ["quick", "brown", "fox", "lazy", "dog."] {
            assert_eq!(rejoined.matches(word).count(), text.matches(word).count());
        }
    }

    #[test]
    fn a_single_long_sentence_is_cut_on_whitespace() {
        let text = "word ".repeat(200);
        let chunks = chunk_text(text.trim(), 40);
        assert!(chunks.len() > 1);
        for chunk in &chunks {
            assert!(chunk.chars().count() <= 40);
            assert!(!chunk.ends_with(' '));
        }
    }

    #[test]
    fn pieces_are_one_per_sentence() {
        let pieces = sentence_pieces("First one. Second one! Third?");
        assert_eq!(pieces, vec!["First one.", "Second one!", "Third?"]);
    }

    #[test]
    fn a_long_sentence_becomes_several_pieces() {
        let pieces = sentence_pieces(&"word ".repeat(200));
        assert!(pieces.len() > 1);
        for piece in &pieces {
            assert!(piece.chars().count() <= CHUNK_TARGET_CHARS);
        }
    }

    #[test]
    fn an_ellipsis_is_one_boundary_not_three() {
        let pieces = sentence_pieces("Wait... that is not the whole story.");
        assert_eq!(
            pieces,
            vec!["Wait...", "that is not the whole story."],
            "the reference makes two pieces here"
        );
    }

    #[test]
    fn a_version_and_a_date_do_not_split() {
        let pieces = sentence_pieces("Version 2.0.1 ships on 2026-11-13 at 09:30.");
        assert_eq!(
            pieces,
            vec!["Version 2.0.1 ships on 2026-11-13 at 09:30."],
            "a dot with no whitespace after it is not a boundary"
        );
    }

    #[test]
    fn an_abbreviation_does_not_split() {
        assert_eq!(
            sentence_pieces("Dr. Smith arrived. Then he left."),
            vec!["Dr. Smith arrived.", "Then he left."]
        );
        assert_eq!(
            sentence_pieces("Use e.g. this one. Then stop."),
            vec!["Use e.g. this one.", "Then stop."]
        );
        assert_eq!(
            sentence_pieces("J. Smith wrote it."),
            vec!["J. Smith wrote it."]
        );
    }

    #[test]
    fn silence_is_appended_in_whole_frames() {
        let format = WavFormat {
            channels: 1,
            sample_rate: 24_000,
            bits_per_sample: 16,
        };
        let mut pcm = Vec::new();
        push_silence(&mut pcm, &format, crate::audio::PIECE_GAP_SECONDS);
        assert_eq!(pcm.len(), (0.17 * 24_000f64 * 2.0) as usize);
    }

    fn wav_of(samples: usize) -> Vec<u8> {
        let format = WavFormat {
            channels: 1,
            sample_rate: 24_000,
            bits_per_sample: 16,
        };
        build_wav(format, &vec![0u8; samples * 2])
    }

    #[test]
    fn parse_round_trips_a_built_wav() {
        let bytes = wav_of(100);
        let parsed = parse_wav(&bytes).expect("parses");
        assert_eq!(parsed.format.sample_rate, 24_000);
        assert_eq!(parsed.data.len(), 200);
        assert!((parsed.format.duration_secs(parsed.data.len()) - 200.0 / 48_000.0).abs() < 1e-9);
    }

    #[test]
    fn parse_rejects_a_non_wav_body() {
        assert!(parse_wav(b"not a wav").is_err());
    }
}
