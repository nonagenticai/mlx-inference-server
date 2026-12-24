//! `POST /api/tts/synthesize` — the legacy narration contract.
//!
//! This route exists for two live callers that predate the OpenAI audio surface:
//! `w2v`'s TTS gateway worker (which asks for the JSON envelope) and
//! `content_service`'s narrative client (which reads raw WAV bytes). Both send
//! the licence token in `X-Tenant-Id`, both send per-line `speed`, and the w2v
//! narration path sends SSML because `NARRATION_SSML_ENABLED` is on in the live
//! ConfigMap. Replacing their service without this route would break narration
//! outright; replacing it with an approximation would quietly change how it
//! sounds.
//!
//! Three behaviours are load-bearing and are reproduced exactly:
//!
//! 1. **Response variant by `Accept`.** `application/json` → an envelope with
//!    base64 audio and the timing figures; anything else → raw `audio/wav`. The
//!    two callers each rely on a different one.
//! 2. **`word_timings` is absent, not null.** The Python model excludes `None`,
//!    and the engine here emits no word timings at all. No caller reads the
//!    field, so omitting it is the honest shape.
//! 3. **The premaster.** Every clip is normalised to `master_lufs` (−18 by
//!    default) and reports `X-TTS-LUFS` on BOTH variants. `w2v` re-masters a clip
//!    that arrives without that header; `content_service` never re-masters, so an
//!    unmastered clip would ship at whatever level the engine happened to emit.

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use serde::{Deserialize, Serialize};

use crate::audio::premaster::{DEFAULT_TARGET_LUFS, TARGET_LUFS_MAX, TARGET_LUFS_MIN};
use crate::audio::ssml::{self, Unit};
use crate::error::ApiError;

use super::AppState;
use super::audio::{
    ENGINE_SAMPLE_RATE, PlannedPiece, Segmentation, SpeechRequestPlan, TimelineItem, parse_wav,
    plan_pieces, render_speech_plan_until, speech_engine_request,
};

/// Longest accepted `text`, matching the reference request model. Shared with
/// the OpenAI speech route so the two contracts cannot drift.
pub const MAX_TEXT_CHARS: usize = super::audio::MAX_SPEECH_TOTAL_CHARS;
/// The engine's accepted speed range.
pub const SPEED_MIN: f64 = 0.5;
pub const SPEED_MAX: f64 = 2.0;
/// The legacy request body.
#[derive(Debug, Deserialize)]
struct SynthesizeRequest {
    text: String,
    provider: Option<String>,
    voice: Option<String>,
    speed: Option<f64>,
    sample_rate: Option<u32>,
    output_format: Option<String>,
    ssml: Option<bool>,
    master_lufs: Option<f64>,
    /// Emotion/style instruction for engines that take one (Qwen3-TTS
    /// CustomVoice/VoiceDesign). Forwarded as `instruct`.
    instruct: Option<String>,
    /// The narration direction conveyor sends (`audiobook.direction`); used as
    /// the engine instruction when `instruct` is absent.
    voice_acting: Option<String>,
    /// Language name the engine should speak (`english`, `chinese`, …).
    lang_code: Option<String>,
}

/// The JSON variant's body. `word_timings` is deliberately not a field: it is
/// absent from the reference's output on this path, and there is nothing here
/// that could populate it.
#[derive(Debug, Serialize)]
struct Envelope {
    audio_base64: String,
    sample_rate: u32,
    duration_sec: f64,
    provider: String,
    voice: String,
    format: String,
    speech_seconds: f64,
    pause_seconds: f64,
}

/// `POST /api/tts/synthesize`.
pub async fn synthesize_compat(
    State(app): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    // Entitlement first, exactly where the reference mounted it router-wide: an
    // unlicensed tenant must not reach the engine, and a 402/503 must not cost a
    // GPU call.
    if let Err(refusal) = app.licence.authorise(&headers).await {
        return refusal;
    }
    synthesize_compat_after_auth(app, &headers, body).await
}

/// The legacy narration work after the licence check. The sync route checks
/// the caller's token first; the async job runner checked it when the job was
/// submitted and executes without a token on the wire.
#[allow(clippy::result_large_err)]
pub(crate) async fn synthesize_compat_after_auth(
    app: AppState,
    headers: &HeaderMap,
    body: Bytes,
) -> Response {
    // One request budget from arrival covers both the synthesis batch and the
    // loudness premaster below (the premaster used to run outside the deadline).
    let deadline = tokio::time::Instant::now() + app.config.tts_request_timeout;

    let request: SynthesizeRequest = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(err) => {
            return ApiError::invalid_request(format!("invalid JSON body: {err}")).into_response();
        }
    };
    let validated = match validate(&request, &app.config) {
        Ok(validated) => validated,
        Err(message) => return ApiError::invalid_request(message).into_response(),
    };

    let units = match lower_units(&request) {
        Ok(units) => units,
        Err(message) => return ApiError::invalid_request(message).into_response(),
    };

    let base = engine_base(&validated, super::audio::served_model(&app).as_deref());
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);

    // The reference decides each pause from the PREVIOUS piece's trailing
    // punctuation, and inserts none across a boundary that is mid-sentence
    // (which is exactly what an `<emphasis>` span creates) or around an authored
    // break. Build the whole request as one plan so every sentence piece runs
    // in one GPU batch under one request deadline.
    let mut plan = SpeechRequestPlan {
        pieces: Vec::new(),
        timeline: Vec::new(),
    };
    let mut previous_text: Option<String> = None;
    let content_pacing = crate::audio::content_pacing_enabled();
    for unit in units {
        match unit {
            Unit::Break { seconds } => {
                plan.timeline.push(TimelineItem::Silence(seconds));
                previous_text = None;
            }
            Unit::Text { text, speed_factor } => {
                let speed = match speed_factor {
                    Some(factor) => ssml::effective_speed(validated.speed, factor),
                    None => validated.speed,
                };
                let mut unit_base = base.clone();
                unit_base["speed"] = serde_json::json!(speed);
                let cross_gap = previous_text
                    .as_deref()
                    .and_then(crate::audio::trailing_punct)
                    .map(|trailing| {
                        crate::audio::piece_gap_seconds(Some(trailing), content_pacing)
                    });
                let pieces =
                    plan_pieces(&text, Segmentation::Pieces, app.config.tts_engine_max_chars);
                if pieces.is_empty() {
                    return ApiError::invalid_request("text contains no speakable content")
                        .into_response();
                }
                for (index, piece) in pieces.iter().enumerate() {
                    let piece_index = plan.pieces.len();
                    let request =
                        match speech_engine_request(&unit_base, piece, content_type.as_deref()) {
                            Ok(request) => request,
                            Err(response) => return response,
                        };
                    let gap_before = if index == 0 {
                        cross_gap
                    } else {
                        crate::audio::trailing_punct(&pieces[index - 1]).map(|trailing| {
                            crate::audio::piece_gap_seconds(Some(trailing), content_pacing)
                        })
                    };
                    plan.pieces.push(PlannedPiece {
                        request,
                        trim: true,
                    });
                    plan.timeline.push(TimelineItem::Speech {
                        piece: piece_index,
                        gap_before,
                    });
                }
                previous_text = Some(text);
            }
        }
    }
    if plan.pieces.is_empty() {
        return ApiError::invalid_request("text contains no speakable content").into_response();
    }
    let audio = match render_speech_plan_until(&app, plan, deadline).await {
        Ok(audio) => audio,
        Err(response) => return response,
    };
    let speech_seconds = audio.speech_seconds;
    let pause_seconds = audio.pause_seconds;
    let duration_sec = audio.duration_sec;
    let wav = audio.wav;
    let format = match parse_wav(&wav) {
        Ok(parsed) => parsed.format,
        Err(err) => return ApiError::internal(err).into_response(),
    };

    // The premaster spawns two ffmpeg processes, so it runs off the reactor.
    // It never fails: a mastering fault returns the clip unchanged with a reason.
    let masterer = app.masterer.clone();
    let sample_rate = format.sample_rate;
    let targets = validated.master_lufs;
    let mastered = match tokio::time::timeout_at(
        deadline,
        tokio::task::spawn_blocking(move || masterer.master(&wav, sample_rate, targets)),
    )
    .await
    {
        Ok(Ok(mastered)) => mastered,
        Ok(Err(err)) => {
            return ApiError::internal(format!("the premaster task failed: {err}")).into_response();
        }
        Err(_) => {
            return ApiError::gateway_timeout(format!(
                "the speech request (with its premaster) did not finish within {:?} (TTS_REQUEST_TIMEOUT_SECS)",
                app.config.tts_request_timeout
            ))
            .with_code("timeout")
            .into_response();
        }
    };

    if accepts_json(headers) {
        let envelope = Envelope {
            audio_base64: base64::engine::general_purpose::STANDARD.encode(&mastered.wav),
            sample_rate,
            duration_sec,
            provider: app.config.tts_provider.clone(),
            voice: validated.voice.clone(),
            format: "wav".to_owned(),
            speech_seconds,
            pause_seconds,
        };
        match serde_json::to_vec(&envelope) {
            Ok(body) => with_master_headers(
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "application/json"),
                &mastered,
            )
            .body(axum::body::Body::from(body))
            .unwrap_or_else(|_| ApiError::internal("building the response failed").into_response()),
            Err(err) => {
                ApiError::internal(format!("encoding the response failed: {err}")).into_response()
            }
        }
    } else {
        let mut builder = Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "audio/wav")
            .header("X-TTS-Provider", app.config.tts_provider.as_str())
            .header("X-TTS-Voice", validated.voice.as_str())
            .header("X-TTS-Sample-Rate", sample_rate.to_string())
            .header("X-TTS-Duration-Sec", format!("{duration_sec:.3}"))
            .header("X-TTS-Speech-Seconds", format!("{speech_seconds:.3}"))
            .header("X-TTS-Pause-Seconds", format!("{pause_seconds:.3}"));
        builder = with_master_headers(builder, &mastered);
        builder
            .body(axum::body::Body::from(mastered.wav))
            .unwrap_or_else(|_| ApiError::internal("building the response failed").into_response())
    }
}

/// The request's validated, defaulted fields.
#[derive(Debug)]
struct Validated {
    voice: String,
    speed: f64,
    master_lufs: f64,
    /// Emotion/style instruction (`instruct`, else `voice_acting`).
    instruct: Option<String>,
    /// Language name for engines that take one.
    lang_code: Option<String>,
}

/// The engine request template shared by every unit of one narration.
///
/// `model` is the id the serving host names itself with; the engine ignores it
/// (or pins its own), but the OpenAI speech route carries the same field.
fn engine_base(validated: &Validated, model: Option<&str>) -> serde_json::Value {
    let mut base = serde_json::json!({
        "voice": validated.voice.clone(),
        "speed": validated.speed,
    });
    if let Some(model) = model {
        base["model"] = serde_json::Value::String(model.to_owned());
    }
    if let Some(instruct) = &validated.instruct {
        base["instruct"] = serde_json::Value::String(instruct.clone());
    }
    if let Some(lang_code) = &validated.lang_code {
        base["lang_code"] = serde_json::Value::String(lang_code.clone());
    }
    base
}

fn validate(
    request: &SynthesizeRequest,
    config: &crate::config::Config,
) -> Result<Validated, String> {
    let chars = request.text.chars().count();
    if chars == 0 {
        return Err("text must not be empty".to_owned());
    }
    if chars > MAX_TEXT_CHARS {
        return Err(format!("text must be at most {MAX_TEXT_CHARS} characters"));
    }
    if let Some(provider) = &request.provider {
        let accepted = config
            .tts_accepted_providers
            .iter()
            .any(|allowed| allowed == provider);
        if !accepted {
            if provider == "kitten" {
                return Err(format!(
                    "provider 'kitten' is not available on this service; use '{}'",
                    config.tts_provider
                ));
            }
            return Err(format!(
                "unknown provider '{provider}'; this service serves '{}'",
                config.tts_provider
            ));
        }
    }
    let speed = request.speed.unwrap_or(1.0);
    if !speed.is_finite() || !(SPEED_MIN..=SPEED_MAX).contains(&speed) {
        return Err(format!("speed must be between {SPEED_MIN} and {SPEED_MAX}"));
    }
    if let Some(sample_rate) = request.sample_rate
        && sample_rate != ENGINE_SAMPLE_RATE
    {
        return Err(format!(
            "sample_rate {sample_rate} is not supported; the engine synthesises at {ENGINE_SAMPLE_RATE} Hz"
        ));
    }
    if let Some(output_format) = &request.output_format
        && output_format != "wav"
    {
        return Err(format!(
            "output_format '{output_format}' is not supported; only 'wav'"
        ));
    }
    let master_lufs = request.master_lufs.unwrap_or(DEFAULT_TARGET_LUFS);
    if !master_lufs.is_finite() || !(TARGET_LUFS_MIN..=TARGET_LUFS_MAX).contains(&master_lufs) {
        return Err(format!(
            "master_lufs must be between {TARGET_LUFS_MIN} and {TARGET_LUFS_MAX}"
        ));
    }
    Ok(Validated {
        voice: {
            let voice = request
                .voice
                .clone()
                .filter(|voice| !voice.trim().is_empty())
                .unwrap_or_else(|| config.tts_default_voice.clone());
            // The voice is echoed back in a response header, so it has to be a
            // legal header value: a caller-supplied newline would otherwise turn
            // an echoed name into a 500.
            let legal = voice.len() <= 64
                && voice
                    .chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.'));
            if !legal {
                return Err(
                    "voice must be at most 64 characters of ASCII letters, digits, '_', '-' or '.'"
                        .to_owned(),
                );
            }
            voice
        },
        speed,
        master_lufs,
        instruct: request
            .instruct
            .clone()
            .filter(|value| !value.trim().is_empty())
            .or_else(|| {
                request
                    .voice_acting
                    .clone()
                    .filter(|value| !value.trim().is_empty())
            }),
        lang_code: request
            .lang_code
            .clone()
            .filter(|value| !value.trim().is_empty()),
    })
}

/// Lower the request body to render units.
///
/// `ssml: false` means plain text, `ssml: true` means the body must parse, and
/// an absent flag auto-detects — the reference's three-way behaviour.
fn lower_units(request: &SynthesizeRequest) -> Result<Vec<Unit>, String> {
    let markup = ssml::has_markup(&request.text);
    match request.ssml {
        Some(false) => Ok(vec![Unit::Text {
            text: request.text.clone(),
            speed_factor: None,
        }]),
        Some(true) => ssml::lower(&request.text).map_err(|err| err.to_string()),
        None if markup => ssml::lower(&request.text).map_err(|err| err.to_string()),
        None => Ok(vec![Unit::Text {
            text: request.text.clone(),
            speed_factor: None,
        }]),
    }
}

fn accepts_json(headers: &HeaderMap) -> bool {
    headers
        .get(header::ACCEPT)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.to_ascii_lowercase().contains("application/json"))
}

/// Attach the mastering headers, each only when the figure is real.
///
/// A missing `X-TTS-LUFS` is itself information: it is how `w2v` learns the clip
/// is unproven and re-masters it. So an unmeasured clip must omit the header
/// rather than send a placeholder.
fn with_master_headers(
    builder: axum::http::response::Builder,
    mastered: &crate::audio::premaster::MasteredAudio,
) -> axum::http::response::Builder {
    let mut builder = builder;
    if let Some(lufs) = mastered.lufs {
        builder = builder.header("X-TTS-LUFS", format!("{lufs:.2}"));
    }
    if let Some(peak) = mastered.true_peak {
        builder = builder.header("X-TTS-TruePeak-dBTP", format!("{peak:.2}"));
    }
    if let Some(reason) = &mastered.degraded {
        // Header values must be ASCII and single-line; the reason is built here
        // and never carries caller text.
        let reason: String = reason
            .chars()
            .map(|ch| {
                if ch.is_ascii_graphic() || ch == ' ' {
                    ch
                } else {
                    ' '
                }
            })
            .take(120)
            .collect();
        builder = builder.header("X-TTS-Premaster-Degraded", reason.trim());
    }
    builder
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(text: &str) -> SynthesizeRequest {
        SynthesizeRequest {
            text: text.to_owned(),
            provider: None,
            voice: None,
            speed: None,
            sample_rate: None,
            output_format: None,
            ssml: None,
            master_lufs: None,
            instruct: None,
            voice_acting: None,
            lang_code: None,
        }
    }

    fn config(pairs: &[(&str, &str)]) -> crate::config::Config {
        let env: std::collections::HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        crate::config::Config::from_env(&env).expect("config parses")
    }

    #[test]
    fn an_empty_body_is_rejected() {
        assert!(validate(&request(""), &config(&[])).is_err());
    }

    #[test]
    fn kitten_is_named_in_the_refusal() {
        let mut req = request("hi");
        req.provider = Some("kitten".to_owned());
        let err = validate(&req, &config(&[])).unwrap_err();
        assert!(err.contains("kitten"), "{err}");
    }

    #[test]
    fn a_legacy_provider_alias_is_accepted_and_errors_name_the_served_provider() {
        let mut req = request("hi");
        req.provider = Some("kokoro".to_owned());
        assert!(validate(&req, &config(&[("TTS_PROVIDER", "qwen3-tts")])).is_err());
        assert!(
            validate(
                &req,
                &config(&[
                    ("TTS_PROVIDER", "qwen3-tts"),
                    ("TTS_ACCEPTED_PROVIDERS", "kokoro"),
                ])
            )
            .is_ok()
        );

        let mut req = request("hi");
        req.provider = Some("nope".to_owned());
        let err = validate(&req, &config(&[("TTS_PROVIDER", "qwen3-tts")])).unwrap_err();
        assert!(err.contains("qwen3-tts"), "{err}");
    }

    #[test]
    fn the_default_voice_comes_from_config() {
        let validated =
            validate(&request("hi"), &config(&[("TTS_DEFAULT_VOICE", "aiden")])).expect("valid");
        assert_eq!(validated.voice, "aiden");
        let validated = validate(&request("hi"), &config(&[])).expect("valid");
        assert_eq!(validated.voice, "af_heart");
    }

    #[test]
    fn instruct_voice_acting_and_lang_code_reach_the_engine_body() {
        let mut req = request("hi");
        req.voice_acting = Some("warm and slow".to_owned());
        req.lang_code = Some("english".to_owned());
        let validated = validate(&req, &config(&[])).expect("valid");
        let base = engine_base(&validated, Some("model-x"));
        assert_eq!(base["instruct"], "warm and slow");
        assert_eq!(base["lang_code"], "english");
        assert_eq!(base["model"], "model-x");

        let mut req = request("hi");
        req.instruct = Some("excited".to_owned());
        req.voice_acting = Some("ignored".to_owned());
        let validated = validate(&req, &config(&[])).expect("valid");
        let base = engine_base(&validated, None);
        assert_eq!(base["instruct"], "excited");
        assert!(base.get("lang_code").is_none());
        assert!(base.get("model").is_none());
    }

    #[test]
    fn the_engine_sample_rate_is_the_only_one() {
        let cfg = config(&[]);
        let mut req = request("hi");
        req.sample_rate = Some(22_050);
        assert!(validate(&req, &cfg).is_err());
        req.sample_rate = Some(24_000);
        assert!(validate(&req, &cfg).is_ok());
    }

    #[test]
    fn speed_and_loudness_ranges_are_enforced() {
        let cfg = config(&[]);
        let mut req = request("hi");
        req.speed = Some(3.0);
        assert!(validate(&req, &cfg).is_err());
        req.speed = Some(0.9);
        assert!(validate(&req, &cfg).is_ok());
        let mut req = request("hi");
        req.master_lufs = Some(-40.0);
        assert!(validate(&req, &cfg).is_err());
        req.master_lufs = Some(-16.0);
        assert!(validate(&req, &cfg).is_ok());
    }

    #[test]
    fn a_plain_body_with_the_flag_absent_is_one_unit() {
        let units = lower_units(&request("Hello there.")).expect("lowered");
        assert_eq!(units.len(), 1);
    }

    #[test]
    fn ssml_false_disables_parsing() {
        let mut req = request("<speak>hi</speak>");
        req.ssml = Some(false);
        let units = lower_units(&req).expect("lowered");
        assert!(matches!(&units[0], Unit::Text { text, .. } if text == "<speak>hi</speak>"));
    }

    #[test]
    fn markup_is_detected_without_the_flag() {
        let units =
            lower_units(&request("<speak><break time=\"200ms\"/>hi</speak>")).expect("lowered");
        assert_eq!(units.len(), 2);
        assert!(matches!(units[0], Unit::Break { .. }));
    }

    #[test]
    fn the_accept_header_selects_the_variant() {
        let mut headers = HeaderMap::new();
        assert!(!accepts_json(&headers));
        headers.insert(
            header::ACCEPT,
            "application/json, text/plain".parse().expect("header"),
        );
        assert!(accepts_json(&headers));
    }
}
