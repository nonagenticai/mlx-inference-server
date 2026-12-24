//! Server-side configuration, parsed from the process environment.
//!
//! Server-side settings plus the engine knobs the Rust process owns. The engine
//! is spawned with an explicit argument list and its own log level; nothing in
//! this module is forwarded to it implicitly.

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

use crate::capability::Capability;

/// Default `TRUSTED_CIDRS`, copied verbatim from `auth/middleware.py`.
pub const DEFAULT_TRUSTED_CIDRS: &str =
    "127.0.0.1/32,::1/128,192.168.0.0/16,172.16.0.0/12,10.0.0.0/8";
/// Canonical cutover port. 8999 is the legacy Python server, 8997 the captured
/// reference server, and 8000 is never used on this box.
pub const DEFAULT_PORT: u16 = 8998;
pub const DEFAULT_CORS_ALLOWED_ORIGINS: &str = "http://localhost:3000";
pub const DEFAULT_STATIC_DIR: &str = "static";
pub const DEFAULT_LOG_LEVEL: &str = "INFO";
/// Sidecar port for the native engine. 8998 is this server, 8999 the retired
/// legacy Python server, and 8000 is never used on this box.
pub const DEFAULT_MLXCEL_PORT: u16 = 8996;
/// Default binary name; `MLXCEL_BIN` overrides it with an absolute path.
pub const DEFAULT_MLXCEL_BIN: &str = "mlxcel-server";
/// Model loading dominates startup; 22.8 GB takes ~10 s warm, minutes cold.
pub const DEFAULT_MLXCEL_READY_TIMEOUT: Duration = Duration::from_secs(300);
/// Default per-request budget for a forwarded image generation.
///
/// Diffusion is not an embedding: a MOSS-Image render loads the text encoder,
/// drops it, loads the transformer, denoises at up to 50 steps and decodes. The
/// engine's own image worker defaults to 900 s for the same reason; this sits
/// under that, above any real render, and well above the 120 s the other
/// capabilities use.
pub const DEFAULT_IMAGE_TIMEOUT: Duration = Duration::from_secs(600);
/// Default gap between engine health probes once the engine has answered.
///
/// `/health` reads atomics in the engine and, on a chat host, a healthy answer is
/// followed by the cheap `/props` snapshot (which does not wake a sleeping
/// engine); neither waits on a generation, so a busy engine still answers. 15 s
/// keeps a wedged or failed-reload engine from holding a dead status for long
/// without adding meaningful traffic.
pub const DEFAULT_MLXCEL_HEALTH_INTERVAL: Duration = Duration::from_secs(15);
/// Consecutive failed probes before the engine is declared down.
pub const DEFAULT_MLXCEL_HEALTH_FAILURES: u32 = 3;
/// Time in-flight HTTP responses get to finish after SIGTERM or SIGINT.
pub const DEFAULT_SHUTDOWN_GRACE: Duration = Duration::from_secs(30);
/// Time the engine child gets to exit after SIGTERM before it is killed.
///
/// The engine drains live responses for 30 s on SIGTERM (its default), so this
/// sits just above that bound.
pub const DEFAULT_MLXCEL_STOP_TIMEOUT: Duration = Duration::from_secs(35);
/// Default ceiling on the pages OCR'd for one `/v1/ocr` request.
///
/// `strata_ingest` caps a PDF at 500 pages of its own (`STRATA_INGEST_MAX_PDF_PAGES`),
/// so this matches the live caller's ceiling: no request that works today is refused,
/// and a client that sends no page selection cannot make the front render a whole
/// thousand-page document.
pub const DEFAULT_OCR_MAX_PAGES: u32 = 500;
/// Time one `pdftoppm` run gets before it is killed.
pub const DEFAULT_PDFTOPPM_TIMEOUT: Duration = Duration::from_secs(60);
/// Time one OCR page generation gets before the request fails.
pub const DEFAULT_OCR_PAGE_TIMEOUT: Duration = Duration::from_secs(180);
/// Overall deadline for one `/v1/ocr` request (and for one async OCR job): the
/// page loop previously had no overall bound and could run pages x page timeout.
/// 900 s sits above the per-page 900 s host setting so a single page keeps its
/// full budget, below the gateway's 960 s upstream timeout and the 1020 s Envoy
/// /ocr/ route timeout (each + 60 s margin).
pub const DEFAULT_OCR_REQUEST_TIMEOUT: Duration = Duration::from_secs(900);
/// Time a chat request waits for the engine's response headers.
///
/// This is time-to-headers only: the engine streams the body after that, and a
/// total deadline would cut legitimate long generations.
pub const DEFAULT_MLXCEL_GENERATE_TIMEOUT: Duration = Duration::from_secs(60);
/// Time a `/tokenize` call gets end to end (a metadata call, never a generation).
pub const DEFAULT_MLXCEL_TOKENIZE_TIMEOUT: Duration = Duration::from_secs(30);
/// Time a wedged engine gets to exit after the watchdog's SIGTERM before SIGKILL.
pub const DEFAULT_MLXCEL_WATCHDOG_KILL: Duration = Duration::from_secs(10);
/// Per-request budget for a forwarded speech synthesis call.
///
/// Matches [`crate::worker::mlxcel::FORWARD_TIMEOUT`]: Kokoro answers in seconds.
/// An autoregressive engine (Qwen3-TTS) is slower, so a host sets its own
/// budget with `MLXCEL_SPEECH_TIMEOUT_SECS`.
pub const DEFAULT_MLXCEL_SPEECH_TIMEOUT: Duration = Duration::from_secs(120);
/// Overall budget for one speech request: GPU-lock wait plus every engine
/// piece the request is chunked into. The previous 150 s equalled 30 s lock
/// wait + 120 s speech forward with zero margin; 210 s adds 60 s margin. The
/// deployed agent caller waits 330 s and the Envoy /tts/ route 270 s, and a
/// long request goes to the async job path instead.
pub const DEFAULT_TTS_REQUEST_TIMEOUT: Duration = Duration::from_secs(210);
/// The provider name the speech routes report and validate by default.
pub const DEFAULT_TTS_PROVIDER: &str = "kokoro";
/// The default voice when a caller names none (`af_heart` for Kokoro).
pub const DEFAULT_TTS_DEFAULT_VOICE: &str = "af_heart";
/// Per-request character ceiling the speech engine accepts (Kokoro's limit).
pub const DEFAULT_TTS_ENGINE_MAX_CHARS: usize = 4096;
/// The most `TTS_ENGINE_MAX_CHARS` may be configured to: the same character cap
/// the legacy narration contract enforces on one request.
pub const TTS_ENGINE_MAX_CHARS_CEILING: usize = 10_000;

/// Only RS256 is supported, matching `config.Settings.JWT_ALGORITHM`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JwtAlgorithm {
    Rs256,
}

impl JwtAlgorithm {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rs256 => "RS256",
        }
    }

    fn parse(raw: &str) -> Result<Self, ConfigError> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "RS256" => Ok(Self::Rs256),
            _ => Err(ConfigError::UnsupportedJwtAlgorithm(raw.trim().to_owned())),
        }
    }
}

/// Effective server configuration.
///
/// Empty strings are treated as unset, matching the way `require_api_key`
/// treats an empty `API_KEY` as "auth disabled".
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    pub port: u16,
    pub host: String,
    pub api_key: Option<String>,
    pub auth_enabled: bool,
    pub jwt_public_key: Option<String>,
    pub jwt_public_key_path: Option<PathBuf>,
    pub jwt_algorithm: JwtAlgorithm,
    pub jwt_issuer: Option<String>,
    pub jwt_audience: Option<String>,
    pub trusted_cidrs: Vec<String>,
    pub cors_allowed_origins: Vec<String>,
    /// `MODELS`: the model ids the worker is expected to load. The worker owns
    /// the authoritative list; this is what the server can answer before the
    /// worker is up (`/v1/stats`'s `model` field).
    pub models: Vec<String>,
    /// `DEFAULT_MODEL`, falling back to the first entry of `models`.
    pub default_model: Option<String>,
    pub static_dir: PathBuf,
    pub log_level: String,
    /// `MLXCEL_BIN`: the sidecar binary (default `mlxcel-server` from PATH).
    pub mlxcel_bin: PathBuf,
    /// `MLXCEL_MODEL`: the checkpoint directory or repo id passed as `-m`.
    /// Falls back to the default model id.
    pub mlxcel_model: Option<String>,
    /// `MLXCEL_EMBEDDING_MODEL`: checkpoint served on `/v1/embeddings` next to
    /// the chat model, as `--embedding-model`.
    pub mlxcel_embedding_model: Option<String>,
    /// `MLXCEL_RERANKER_MODEL`: checkpoint served on `/v1/rerank`, as
    /// `--reranker-model`.
    pub mlxcel_reranker_model: Option<String>,
    /// `MLXCEL_IMAGE_MODEL`: checkpoint served on `/v1/images/generations`, as
    /// `--image-model`. An image-only host passes no `-m` at all.
    pub mlxcel_image_model: Option<String>,
    /// `MLXCEL_IMAGE_TIMEOUT_SECS`: per-request budget for a forwarded image
    /// generation, which is minutes where the other capabilities are seconds.
    pub mlxcel_image_timeout: Duration,
    /// `MLXCEL_CAPABILITIES`: which capabilities this host serves. Defaults to
    /// chat plus every capability whose checkpoint is set, so a device that only
    /// names an embedding model does not mount a chat route it cannot answer.
    pub mlxcel_capabilities: Vec<Capability>,
    /// `MLXCEL_PORT`: loopback port the sidecar binds. Never 8000.
    pub mlxcel_port: u16,
    /// `MLXCEL_API_KEY`: bearer the sidecar requires; unset means no auth.
    pub mlxcel_api_key: Option<String>,
    /// `MLXCEL_READY_TIMEOUT_SECS`: how long a cold model load may take.
    pub mlxcel_ready_timeout: Duration,
    /// `MLXCEL_SPAWN`: false connects to an already-running sidecar.
    pub mlxcel_spawn: bool,
    /// `MLXCEL_HEALTH_INTERVAL_SECS`: gap between probes once the engine is
    /// answering. `0` disables the monitor.
    pub mlxcel_health_interval: Duration,
    /// `MLXCEL_HEALTH_FAILURES`: consecutive failed probes before the engine is
    /// declared down and (when spawned) restarted. On a chat host a `/props`
    /// report of `capabilities.generation: false` while awake counts as a
    /// failed probe (failed sleep-wake reload zombie).
    pub mlxcel_health_failures: u32,
    /// `SHUTDOWN_GRACE_SECS`: how long in-flight HTTP responses may finish after
    /// a termination signal. `0` stops at once.
    pub shutdown_grace: Duration,
    /// `MLXCEL_STOP_TIMEOUT_SECS`: how long the engine child gets to exit after
    /// SIGTERM before it is killed.
    pub mlxcel_stop_timeout: Duration,
    /// `MLXCEL_GENERATE_TIMEOUT_SECS`: how long a chat request waits for the
    /// engine's response headers.
    pub mlxcel_generate_timeout: Duration,
    /// `MLXCEL_TOKENIZE_TIMEOUT_SECS`: total budget for one `/tokenize` call.
    pub mlxcel_tokenize_timeout: Duration,
    /// `MLXCEL_WATCHDOG_KILL_SECS`: how long a wedged engine gets after the
    /// watchdog's SIGTERM before it is SIGKILLed.
    pub mlxcel_watchdog_kill: Duration,
    /// `OCR_MAX_PAGES`: ceiling on pages rendered for one `/v1/ocr` request.
    pub ocr_max_pages: u32,
    /// `PDFTOPPM_TIMEOUT_SECS`: time one `pdftoppm` run gets before it is killed.
    pub pdftoppm_timeout: Duration,
    /// `OCR_PAGE_TIMEOUT_SECS`: time one page's generation gets.
    pub ocr_page_timeout: Duration,
    /// `OCR_REQUEST_TIMEOUT_SECS`: overall deadline for one OCR request (the
    /// whole page loop), and the async OCR job ceiling.
    pub ocr_request_timeout: Duration,
    /// `TTS_PROVIDER`: the speech provider name this host serves, echoed in
    /// the narration envelope and `X-TTS-Provider` header.
    pub tts_provider: String,
    /// `TTS_DEFAULT_VOICE`: the voice a speech request gets when it names none.
    pub tts_default_voice: String,
    /// `TTS_ACCEPTED_PROVIDERS`: provider names callers may send on
    /// `/api/tts/synthesize`. The served provider is always accepted; the list
    /// adds legacy aliases (e.g. `kokoro` while the host serves `qwen3-tts`).
    pub tts_accepted_providers: Vec<String>,
    /// `TTS_ENGINE_MAX_CHARS`: characters the speech engine accepts in one
    /// synthesis call; longer requests are chunked below it.
    pub tts_engine_max_chars: usize,
    /// `MLXCEL_SPEECH_TIMEOUT_SECS`: per-request budget for one forwarded
    /// speech synthesis call.
    pub mlxcel_speech_timeout: Duration,
    /// `TTS_REQUEST_TIMEOUT_SECS`: overall budget for one speech request —
    /// the shared GPU-lock wait plus every chunk transmitted under it. Must
    /// stay under the shortest caller's deadline (180 s).
    pub tts_request_timeout: Duration,
    /// `MLXCEL_SLEEP_IDLE_SECS`: when set, the spawned engine is passed
    /// `--sleep-idle-seconds N` so the chat/vision batch worker unloads its
    /// weights and caches after N idle seconds and reloads on the next request.
    pub mlxcel_sleep_idle_secs: Option<u64>,
    /// `MLXCEL_IDLE_PARK_SECS`: front-side idle park for spawned children.
    /// After this many seconds with no in-flight request the child is stopped
    /// and respawned on the next `generate`/`forward`; `0` disables.
    pub mlxcel_idle_park: Duration,
}

impl Config {
    /// Parse configuration from a captured environment map.
    ///
    /// `HOST` defaults to `127.0.0.1` when auth is disabled (local dev, the
    /// shape `scripts/serve_arex.sh` uses) and `0.0.0.0` when auth is enabled
    /// (the `config.Settings.HOST` default).
    pub fn from_env(env: &HashMap<String, String>) -> Result<Self, ConfigError> {
        let auth_enabled = parse_bool(env, "AUTH_ENABLED")?.unwrap_or(true);

        let port = match raw_non_empty(env, "PORT") {
            Some(raw) => raw
                .parse::<u16>()
                .map_err(|_| ConfigError::InvalidPort(raw.to_owned()))?,
            None => DEFAULT_PORT,
        };

        let host = raw_non_empty(env, "HOST")
            .map(str::to_owned)
            .unwrap_or_else(|| {
                if auth_enabled {
                    "0.0.0.0".to_owned()
                } else {
                    "127.0.0.1".to_owned()
                }
            });

        let jwt_algorithm = match raw_non_empty(env, "JWT_ALGORITHM") {
            Some(raw) => JwtAlgorithm::parse(raw)?,
            None => JwtAlgorithm::Rs256,
        };

        let trusted_cidrs =
            split_list(raw_non_empty(env, "TRUSTED_CIDRS").unwrap_or(DEFAULT_TRUSTED_CIDRS));
        let cors_allowed_origins = split_list(
            raw_non_empty(env, "CORS_ALLOWED_ORIGINS").unwrap_or(DEFAULT_CORS_ALLOWED_ORIGINS),
        );

        let models = parse_models(raw_non_empty(env, "MODELS"));
        let default_model = raw_non_empty(env, "DEFAULT_MODEL")
            .map(str::to_owned)
            .or_else(|| models.first().cloned());

        let mlxcel_port = match raw_non_empty(env, "MLXCEL_PORT") {
            Some(raw) => raw
                .parse::<u16>()
                .map_err(|_| ConfigError::InvalidMlxcelPort(raw.to_owned()))?,
            None => DEFAULT_MLXCEL_PORT,
        };
        let mlxcel_ready_timeout = match raw_non_empty(env, "MLXCEL_READY_TIMEOUT_SECS") {
            Some(raw) => Duration::from_secs(
                raw.parse::<u64>()
                    .map_err(|_| ConfigError::InvalidMlxcelTimeout(raw.to_owned()))?,
            ),
            None => DEFAULT_MLXCEL_READY_TIMEOUT,
        };

        let mlxcel_embedding_model =
            raw_non_empty(env, "MLXCEL_EMBEDDING_MODEL").map(str::to_owned);
        let mlxcel_reranker_model = raw_non_empty(env, "MLXCEL_RERANKER_MODEL").map(str::to_owned);
        let mlxcel_image_model = raw_non_empty(env, "MLXCEL_IMAGE_MODEL").map(str::to_owned);
        let mlxcel_image_timeout = match raw_non_empty(env, "MLXCEL_IMAGE_TIMEOUT_SECS") {
            Some(raw) => Duration::from_secs(
                raw.parse::<u64>()
                    .map_err(|_| ConfigError::InvalidMlxcelTimeout(raw.to_owned()))?,
            ),
            None => DEFAULT_IMAGE_TIMEOUT,
        };
        let mlxcel_capabilities = parse_capabilities(
            raw_non_empty(env, "MLXCEL_CAPABILITIES"),
            mlxcel_embedding_model.is_some(),
            mlxcel_reranker_model.is_some(),
        )?;
        // A host that advertises image without a checkpoint would mount a route
        // whose engine spawn has no `--image-model`, and the engine would start
        // in image-only mode with nothing to load. Refuse at parse time.
        if mlxcel_capabilities.contains(&Capability::Image) && mlxcel_image_model.is_none() {
            return Err(ConfigError::InvalidCapability(
                "image needs MLXCEL_IMAGE_MODEL".to_owned(),
            ));
        }

        let mlxcel_health_interval = match raw_non_empty(env, "MLXCEL_HEALTH_INTERVAL_SECS") {
            Some(raw) => Duration::from_secs(
                raw.parse::<u64>()
                    .map_err(|_| ConfigError::InvalidHealthInterval(raw.to_owned()))?,
            ),
            None => DEFAULT_MLXCEL_HEALTH_INTERVAL,
        };
        let mlxcel_health_failures = match raw_non_empty(env, "MLXCEL_HEALTH_FAILURES") {
            Some(raw) => {
                let failures = raw
                    .parse::<u32>()
                    .map_err(|_| ConfigError::InvalidHealthFailures(raw.to_owned()))?;
                if failures == 0 {
                    return Err(ConfigError::InvalidHealthFailures(raw.to_owned()));
                }
                failures
            }
            None => DEFAULT_MLXCEL_HEALTH_FAILURES,
        };
        let shutdown_grace = match raw_non_empty(env, "SHUTDOWN_GRACE_SECS") {
            Some(raw) => Duration::from_secs(
                raw.parse::<u64>()
                    .map_err(|_| ConfigError::InvalidShutdownGrace(raw.to_owned()))?,
            ),
            None => DEFAULT_SHUTDOWN_GRACE,
        };
        let mlxcel_stop_timeout = match raw_non_empty(env, "MLXCEL_STOP_TIMEOUT_SECS") {
            Some(raw) => Duration::from_secs(
                raw.parse::<u64>()
                    .map_err(|_| ConfigError::InvalidStopTimeout(raw.to_owned()))?,
            ),
            None => DEFAULT_MLXCEL_STOP_TIMEOUT,
        };
        let mlxcel_generate_timeout = parse_seconds(
            env,
            "MLXCEL_GENERATE_TIMEOUT_SECS",
            DEFAULT_MLXCEL_GENERATE_TIMEOUT,
        )?;
        let mlxcel_tokenize_timeout = parse_seconds(
            env,
            "MLXCEL_TOKENIZE_TIMEOUT_SECS",
            DEFAULT_MLXCEL_TOKENIZE_TIMEOUT,
        )?;
        let mlxcel_watchdog_kill = parse_seconds(
            env,
            "MLXCEL_WATCHDOG_KILL_SECS",
            DEFAULT_MLXCEL_WATCHDOG_KILL,
        )?;
        let pdftoppm_timeout =
            parse_seconds(env, "PDFTOPPM_TIMEOUT_SECS", DEFAULT_PDFTOPPM_TIMEOUT)?;
        let ocr_page_timeout =
            parse_seconds(env, "OCR_PAGE_TIMEOUT_SECS", DEFAULT_OCR_PAGE_TIMEOUT)?;
        let ocr_request_timeout =
            parse_seconds(env, "OCR_REQUEST_TIMEOUT_SECS", DEFAULT_OCR_REQUEST_TIMEOUT)?;
        let mlxcel_speech_timeout = {
            let timeout = parse_seconds(
                env,
                "MLXCEL_SPEECH_TIMEOUT_SECS",
                DEFAULT_MLXCEL_SPEECH_TIMEOUT,
            )?;
            if timeout.is_zero() {
                return Err(ConfigError::InvalidSeconds {
                    key: "MLXCEL_SPEECH_TIMEOUT_SECS",
                    value: "0".to_owned(),
                });
            }
            timeout
        };
        let tts_request_timeout = {
            let timeout =
                parse_seconds(env, "TTS_REQUEST_TIMEOUT_SECS", DEFAULT_TTS_REQUEST_TIMEOUT)?;
            if timeout.is_zero() {
                return Err(ConfigError::InvalidSeconds {
                    key: "TTS_REQUEST_TIMEOUT_SECS",
                    value: "0".to_owned(),
                });
            }
            timeout
        };
        let mlxcel_sleep_idle_secs = match raw_non_empty(env, "MLXCEL_SLEEP_IDLE_SECS") {
            Some(raw) => {
                let secs = raw
                    .parse::<u64>()
                    .map_err(|_| ConfigError::InvalidSeconds {
                        key: "MLXCEL_SLEEP_IDLE_SECS",
                        value: raw.to_owned(),
                    })?;
                if secs == 0 {
                    return Err(ConfigError::InvalidSeconds {
                        key: "MLXCEL_SLEEP_IDLE_SECS",
                        value: raw.to_owned(),
                    });
                }
                Some(secs)
            }
            None => None,
        };
        let mlxcel_idle_park = parse_seconds(env, "MLXCEL_IDLE_PARK_SECS", Duration::ZERO)?;
        let mlxcel_spawn = parse_bool(env, "MLXCEL_SPAWN")?.unwrap_or(true);
        // Knobs that belong to another role are silent no-ops otherwise.
        // Refuse the misconfiguration at startup, like an image capability
        // without a checkpoint, instead of pretending the knob works.
        if !mlxcel_spawn && !mlxcel_idle_park.is_zero() {
            return Err(ConfigError::InapplicableSetting {
                key: "MLXCEL_IDLE_PARK_SECS",
                reason: "idle park only manages children this process spawns; it has no effect with MLXCEL_SPAWN=false",
            });
        }
        let image_only = !mlxcel_capabilities.is_empty()
            && mlxcel_capabilities
                .iter()
                .all(|capability| *capability == Capability::Image);
        if image_only && mlxcel_sleep_idle_secs.is_some() {
            return Err(ConfigError::InapplicableSetting {
                key: "MLXCEL_SLEEP_IDLE_SECS",
                reason: "the engine's --sleep-idle-seconds slumbers the chat/vision batch worker, and an image-only host has none",
            });
        }
        let tts_provider = raw_non_empty(env, "TTS_PROVIDER")
            .map(|raw| raw.trim().to_owned())
            .unwrap_or_else(|| DEFAULT_TTS_PROVIDER.to_owned());
        let tts_default_voice = raw_non_empty(env, "TTS_DEFAULT_VOICE")
            .map(|raw| raw.trim().to_owned())
            .unwrap_or_else(|| DEFAULT_TTS_DEFAULT_VOICE.to_owned());
        let mut tts_accepted_providers = vec![tts_provider.clone()];
        if let Some(raw) = raw_non_empty(env, "TTS_ACCEPTED_PROVIDERS") {
            for alias in split_list(raw) {
                if !tts_accepted_providers.contains(&alias) {
                    tts_accepted_providers.push(alias);
                }
            }
        }
        let tts_engine_max_chars = match raw_non_empty(env, "TTS_ENGINE_MAX_CHARS") {
            Some(raw) => {
                let parsed = raw
                    .parse::<usize>()
                    .map_err(|_| ConfigError::InvalidSeconds {
                        key: "TTS_ENGINE_MAX_CHARS",
                        value: raw.to_owned(),
                    })?;
                if parsed == 0 || parsed > TTS_ENGINE_MAX_CHARS_CEILING {
                    return Err(ConfigError::InvalidSeconds {
                        key: "TTS_ENGINE_MAX_CHARS",
                        value: raw.to_owned(),
                    });
                }
                parsed
            }
            None => DEFAULT_TTS_ENGINE_MAX_CHARS,
        };
        let ocr_max_pages = match raw_non_empty(env, "OCR_MAX_PAGES") {
            Some(raw) => {
                let pages = raw
                    .parse::<u32>()
                    .map_err(|_| ConfigError::InvalidSeconds {
                        key: "OCR_MAX_PAGES",
                        value: raw.to_owned(),
                    })?;
                if pages == 0 {
                    return Err(ConfigError::InvalidSeconds {
                        key: "OCR_MAX_PAGES",
                        value: raw.to_owned(),
                    });
                }
                pages
            }
            None => DEFAULT_OCR_MAX_PAGES,
        };

        Ok(Self {
            port,
            host,
            api_key: raw_non_empty(env, "API_KEY").map(|raw| raw.trim().to_owned()),
            auth_enabled,
            jwt_public_key: raw_non_empty(env, "JWT_PUBLIC_KEY").map(str::to_owned),
            jwt_public_key_path: raw_non_empty(env, "JWT_PUBLIC_KEY_PATH").map(PathBuf::from),
            jwt_algorithm,
            jwt_issuer: raw_non_empty(env, "JWT_ISSUER").map(str::to_owned),
            jwt_audience: raw_non_empty(env, "JWT_AUDIENCE").map(str::to_owned),
            trusted_cidrs,
            cors_allowed_origins,
            models,
            default_model,
            static_dir: raw_non_empty(env, "STATIC_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_STATIC_DIR)),
            log_level: raw_non_empty(env, "LOG_LEVEL")
                .unwrap_or(DEFAULT_LOG_LEVEL)
                .to_owned(),
            mlxcel_bin: raw_non_empty(env, "MLXCEL_BIN")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_MLXCEL_BIN)),
            mlxcel_model: raw_non_empty(env, "MLXCEL_MODEL").map(str::to_owned),
            mlxcel_embedding_model,
            mlxcel_reranker_model,
            mlxcel_image_model,
            mlxcel_image_timeout,
            mlxcel_capabilities,
            mlxcel_port,
            mlxcel_api_key: raw_non_empty(env, "MLXCEL_API_KEY").map(|raw| raw.trim().to_owned()),
            mlxcel_ready_timeout,
            mlxcel_spawn,
            mlxcel_health_interval,
            mlxcel_health_failures,
            shutdown_grace,
            mlxcel_stop_timeout,
            mlxcel_generate_timeout,
            mlxcel_tokenize_timeout,
            mlxcel_watchdog_kill,
            ocr_max_pages,
            pdftoppm_timeout,
            ocr_page_timeout,
            ocr_request_timeout,
            tts_provider,
            tts_default_voice,
            tts_accepted_providers,
            tts_engine_max_chars,
            mlxcel_speech_timeout,
            tts_request_timeout,
            mlxcel_sleep_idle_secs,
            mlxcel_idle_park,
        })
    }

    /// Base URL the native engine sidecar binds on loopback.
    pub fn mlxcel_base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.mlxcel_port)
    }

    /// The socket address the HTTP server binds to.
    pub fn bind_addr(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }
}

/// Configuration failures that must abort startup rather than run degraded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    InvalidPort(String),
    InvalidBool {
        key: &'static str,
        value: String,
    },
    UnsupportedJwtAlgorithm(String),
    InvalidMlxcelPort(String),
    InvalidMlxcelTimeout(String),
    InvalidHealthInterval(String),
    InvalidHealthFailures(String),
    InvalidShutdownGrace(String),
    InvalidStopTimeout(String),
    /// A positive-integer seconds knob (`MLXCEL_GENERATE_TIMEOUT_SECS`,
    /// `OCR_MAX_PAGES`, …) that did not parse or was zero.
    InvalidSeconds {
        key: &'static str,
        value: String,
    },
    InvalidCapability(String),
    /// A knob set for a role where it has no effect (e.g. idle park while
    /// connecting to an externally managed engine).
    InapplicableSetting {
        key: &'static str,
        reason: &'static str,
    },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPort(value) => write!(f, "invalid PORT: {value:?}"),
            Self::InvalidBool { key, value } => write!(f, "invalid {key}: {value:?}"),
            Self::UnsupportedJwtAlgorithm(value) => {
                write!(
                    f,
                    "unsupported JWT_ALGORITHM {value:?}: only RS256 is supported"
                )
            }
            Self::InvalidMlxcelPort(value) => write!(f, "invalid MLXCEL_PORT: {value:?}"),
            Self::InvalidMlxcelTimeout(value) => {
                write!(f, "invalid MLXCEL_READY_TIMEOUT_SECS: {value:?}")
            }
            Self::InvalidHealthInterval(value) => {
                write!(f, "invalid MLXCEL_HEALTH_INTERVAL_SECS: {value:?}")
            }
            Self::InvalidHealthFailures(value) => write!(
                f,
                "invalid MLXCEL_HEALTH_FAILURES: {value:?} (want a positive integer)"
            ),
            Self::InvalidShutdownGrace(value) => {
                write!(f, "invalid SHUTDOWN_GRACE_SECS: {value:?}")
            }
            Self::InvalidStopTimeout(value) => {
                write!(f, "invalid MLXCEL_STOP_TIMEOUT_SECS: {value:?}")
            }
            Self::InvalidSeconds { key, value } => {
                write!(f, "invalid {key}: {value:?} (want a positive integer)")
            }
            Self::InvalidCapability(value) => write!(
                f,
                "invalid MLXCEL_CAPABILITIES entry {value:?}: expected one of chat, embedding, rerank"
            ),
            Self::InapplicableSetting { key, reason } => write!(f, "invalid {key}: {reason}"),
        }
    }
}

impl std::error::Error for ConfigError {}

fn parse_bool(
    env: &HashMap<String, String>,
    key: &'static str,
) -> Result<Option<bool>, ConfigError> {
    let Some(raw) = raw_non_empty(env, key) else {
        return Ok(None);
    };
    match raw.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(Some(true)),
        "0" | "false" | "no" | "off" => Ok(Some(false)),
        _ => Err(ConfigError::InvalidBool {
            key,
            value: raw.to_owned(),
        }),
    }
}

fn raw_non_empty<'a>(env: &'a HashMap<String, String>, key: &str) -> Option<&'a str> {
    env.get(key)
        .map(String::as_str)
        .filter(|v| !v.trim().is_empty())
}

/// Parse a seconds knob, falling back to `default` when unset or empty.
fn parse_seconds(
    env: &HashMap<String, String>,
    key: &'static str,
    default: Duration,
) -> Result<Duration, ConfigError> {
    match raw_non_empty(env, key) {
        Some(raw) => {
            raw.parse::<u64>()
                .map(Duration::from_secs)
                .map_err(|_| ConfigError::InvalidSeconds {
                    key,
                    value: raw.to_owned(),
                })
        }
        None => Ok(default),
    }
}

/// Parse `MODELS`, which the launchers set as a JSON array
/// (`["mlx-community/AREX-2-6bit"]`) but which people also write as a bare
/// comma-separated list. Both are accepted; anything else is one entry.
fn parse_models(raw: Option<&str>) -> Vec<String> {
    let Some(raw) = raw else {
        return Vec::new();
    };
    let trimmed = raw.trim();
    if let Some(parsed) = trimmed
        .strip_prefix('[')
        .and_then(|_| serde_json::from_str::<Vec<String>>(trimmed).ok())
    {
        return parsed;
    }
    split_list(trimmed)
}

fn split_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Resolve `MLXCEL_CAPABILITIES`.
///
/// An unset list means "whatever this host was given a checkpoint for", which is
/// the only default that cannot mount a route the engine has no model behind.
/// An explicit list is authoritative: it may *narrow* the defaults (a device
/// that holds an embedding model but must not answer `/v1/embeddings`) or
/// *widen* them to chat, and nothing else.
///
/// Audio capabilities are opt-in only. The engine serves Kokoro and Whisper as
/// the *primary* checkpoint rather than beside the chat model, so a host that
/// lists `speech` or `transcription` is a host whose `MLXCEL_MODEL` names that
/// audio checkpoint. There is no default that could pick it for you.
///
/// `image` is opt-in for the same reason and one more: `mlxcel-server
/// --image-model` on its own starts in image-only mode, with no `-m` and no chat
/// route. Inferring it from a checkpoint would silently turn a chat host into a
/// different shape than the one its operator wrote down.
fn parse_capabilities(
    raw: Option<&str>,
    has_embedding: bool,
    has_reranker: bool,
) -> Result<Vec<Capability>, ConfigError> {
    let Some(raw) = raw else {
        let mut caps = vec![Capability::Chat];
        if has_embedding {
            caps.push(Capability::Embedding);
        }
        if has_reranker {
            caps.push(Capability::Rerank);
        }
        return Ok(caps);
    };

    let mut caps: Vec<Capability> = Vec::new();
    for part in split_list(raw) {
        let cap =
            Capability::parse(&part).ok_or_else(|| ConfigError::InvalidCapability(part.clone()))?;
        if !caps.contains(&cap) {
            caps.push(cap);
        }
    }
    if caps.is_empty() {
        caps.push(Capability::Chat);
    }
    // Canonical order, so `/health` reads the same on every host.
    caps.sort_unstable();
    Ok(caps)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    #[test]
    fn image_is_opt_in_and_needs_a_checkpoint() {
        // A checkpoint alone does not advertise the route: the operator writes
        // the capability down, the same way audio works.
        let cfg = Config::from_env(&env(&[("MLXCEL_IMAGE_MODEL", "/models/moss")]))
            .expect("config parses");
        assert!(!cfg.mlxcel_capabilities.contains(&Capability::Image));
        assert_eq!(
            Config::from_env(&env(&[("MLXCEL_CAPABILITIES", "image")])).unwrap_err(),
            ConfigError::InvalidCapability("image needs MLXCEL_IMAGE_MODEL".to_owned())
        );
        let cfg = Config::from_env(&env(&[
            ("MLXCEL_CAPABILITIES", "image"),
            ("MLXCEL_IMAGE_MODEL", "/models/moss"),
        ]))
        .expect("config parses");
        assert_eq!(cfg.mlxcel_capabilities, vec![Capability::Image]);
        assert_eq!(cfg.mlxcel_image_timeout, DEFAULT_IMAGE_TIMEOUT);
    }

    #[test]
    fn the_image_timeout_is_configurable_and_validated() {
        let cfg = Config::from_env(&env(&[
            ("MLXCEL_CAPABILITIES", "image"),
            ("MLXCEL_IMAGE_MODEL", "/models/moss"),
            ("MLXCEL_IMAGE_TIMEOUT_SECS", "900"),
        ]))
        .expect("config parses");
        assert_eq!(cfg.mlxcel_image_timeout, Duration::from_secs(900));
        assert!(
            Config::from_env(&env(&[
                ("MLXCEL_CAPABILITIES", "image"),
                ("MLXCEL_IMAGE_MODEL", "/models/moss"),
                ("MLXCEL_IMAGE_TIMEOUT_SECS", "soon"),
            ]))
            .is_err()
        );
    }

    #[test]
    fn defaults_match_the_python_server() {
        let cfg = Config::from_env(&HashMap::new()).expect("defaults are valid");
        assert_eq!(cfg.port, DEFAULT_PORT);
        assert_eq!(cfg.host, "0.0.0.0");
        assert!(cfg.auth_enabled);
        assert_eq!(cfg.api_key, None);
        assert_eq!(cfg.jwt_algorithm, JwtAlgorithm::Rs256);
        assert_eq!(
            cfg.trusted_cidrs,
            vec![
                "127.0.0.1/32",
                "::1/128",
                "192.168.0.0/16",
                "172.16.0.0/12",
                "10.0.0.0/8"
            ]
        );
        assert_eq!(cfg.static_dir, PathBuf::from(DEFAULT_STATIC_DIR));
        assert_eq!(cfg.log_level, DEFAULT_LOG_LEVEL);
        assert_eq!(cfg.mlxcel_bin, PathBuf::from(DEFAULT_MLXCEL_BIN));
        assert_eq!(cfg.mlxcel_port, DEFAULT_MLXCEL_PORT);
        assert_eq!(cfg.mlxcel_ready_timeout, DEFAULT_MLXCEL_READY_TIMEOUT);
        assert_eq!(cfg.mlxcel_api_key, None);
        assert!(cfg.mlxcel_spawn);
        assert_eq!(cfg.mlxcel_health_interval, DEFAULT_MLXCEL_HEALTH_INTERVAL);
        assert_eq!(cfg.mlxcel_health_failures, DEFAULT_MLXCEL_HEALTH_FAILURES);
        assert_eq!(cfg.shutdown_grace, DEFAULT_SHUTDOWN_GRACE);
        assert_eq!(cfg.mlxcel_stop_timeout, DEFAULT_MLXCEL_STOP_TIMEOUT);
    }

    #[test]
    fn the_bound_knobs_default_and_validate() {
        let cfg = Config::from_env(&env(&[])).expect("config parses");
        assert_eq!(cfg.ocr_max_pages, DEFAULT_OCR_MAX_PAGES);
        assert_eq!(cfg.pdftoppm_timeout, DEFAULT_PDFTOPPM_TIMEOUT);
        assert_eq!(cfg.ocr_page_timeout, DEFAULT_OCR_PAGE_TIMEOUT);
        assert_eq!(cfg.ocr_request_timeout, DEFAULT_OCR_REQUEST_TIMEOUT);
        assert_eq!(cfg.tts_request_timeout, DEFAULT_TTS_REQUEST_TIMEOUT);
        assert_eq!(cfg.mlxcel_generate_timeout, DEFAULT_MLXCEL_GENERATE_TIMEOUT);
        assert_eq!(cfg.mlxcel_tokenize_timeout, DEFAULT_MLXCEL_TOKENIZE_TIMEOUT);
        assert_eq!(cfg.mlxcel_watchdog_kill, DEFAULT_MLXCEL_WATCHDOG_KILL);

        let cfg = Config::from_env(&env(&[
            ("OCR_MAX_PAGES", "32"),
            ("PDFTOPPM_TIMEOUT_SECS", "5"),
            ("OCR_PAGE_TIMEOUT_SECS", "9"),
            ("MLXCEL_GENERATE_TIMEOUT_SECS", "11"),
            ("MLXCEL_TOKENIZE_TIMEOUT_SECS", "3"),
            ("MLXCEL_WATCHDOG_KILL_SECS", "2"),
        ]))
        .expect("config parses");
        assert_eq!(cfg.ocr_max_pages, 32);
        assert_eq!(cfg.pdftoppm_timeout, Duration::from_secs(5));
        assert_eq!(cfg.ocr_page_timeout, Duration::from_secs(9));
        assert_eq!(cfg.mlxcel_generate_timeout, Duration::from_secs(11));
        assert_eq!(cfg.mlxcel_tokenize_timeout, Duration::from_secs(3));
        assert_eq!(cfg.mlxcel_watchdog_kill, Duration::from_secs(2));

        // A page ceiling of zero would make the route useless, and a non-number
        // must fail at startup rather than silently fall back to the default.
        for (key, value) in [("OCR_MAX_PAGES", "0"), ("OCR_PAGE_TIMEOUT_SECS", "soon")] {
            assert_eq!(
                Config::from_env(&env(&[(key, value)])).unwrap_err(),
                ConfigError::InvalidSeconds {
                    key,
                    value: value.to_owned()
                }
            );
        }
    }

    #[test]
    fn tts_settings_default_and_validate() {
        let cfg = Config::from_env(&env(&[])).expect("config parses");
        assert_eq!(cfg.tts_provider, DEFAULT_TTS_PROVIDER);
        assert_eq!(cfg.tts_default_voice, DEFAULT_TTS_DEFAULT_VOICE);
        assert_eq!(cfg.tts_accepted_providers, vec!["kokoro"]);
        assert_eq!(cfg.tts_engine_max_chars, DEFAULT_TTS_ENGINE_MAX_CHARS);
        assert_eq!(cfg.mlxcel_speech_timeout, DEFAULT_MLXCEL_SPEECH_TIMEOUT);
        assert_eq!(cfg.tts_request_timeout, DEFAULT_TTS_REQUEST_TIMEOUT);
        assert_eq!(cfg.mlxcel_sleep_idle_secs, None);
        assert_eq!(cfg.mlxcel_idle_park, Duration::ZERO);

        let cfg = Config::from_env(&env(&[
            ("TTS_PROVIDER", "qwen3-tts"),
            ("TTS_DEFAULT_VOICE", "aiden"),
            ("TTS_ACCEPTED_PROVIDERS", "kokoro, qwen3-tts"),
            ("TTS_ENGINE_MAX_CHARS", "1200"),
            ("MLXCEL_SPEECH_TIMEOUT_SECS", "600"),
            ("TTS_REQUEST_TIMEOUT_SECS", "90"),
        ]))
        .expect("config parses");
        assert_eq!(cfg.tts_provider, "qwen3-tts");
        assert_eq!(cfg.tts_default_voice, "aiden");
        // The served provider is always accepted, listed or not.
        assert_eq!(cfg.tts_accepted_providers, vec!["qwen3-tts", "kokoro"]);
        assert_eq!(cfg.tts_engine_max_chars, 1200);
        assert_eq!(cfg.mlxcel_speech_timeout, Duration::from_secs(600));
        assert_eq!(cfg.tts_request_timeout, Duration::from_secs(90));

        let cfg = Config::from_env(&env(&[
            ("TTS_PROVIDER", "qwen3-tts"),
            ("TTS_ACCEPTED_PROVIDERS", "kokoro"),
        ]))
        .expect("config parses");
        assert_eq!(cfg.tts_accepted_providers, vec!["qwen3-tts", "kokoro"]);

        for (key, value) in [
            ("TTS_ENGINE_MAX_CHARS", "0"),
            ("TTS_ENGINE_MAX_CHARS", "many"),
            ("TTS_ENGINE_MAX_CHARS", "10001"),
            ("MLXCEL_SPEECH_TIMEOUT_SECS", "0"),
            ("MLXCEL_SPEECH_TIMEOUT_SECS", "soon"),
            ("TTS_REQUEST_TIMEOUT_SECS", "0"),
            ("TTS_REQUEST_TIMEOUT_SECS", "soon"),
        ] {
            assert_eq!(
                Config::from_env(&env(&[(key, value)])).unwrap_err(),
                ConfigError::InvalidSeconds {
                    key,
                    value: value.to_owned()
                }
            );
        }
    }

    #[test]
    fn supervision_knobs_parse_and_reject_bad_values() {
        let cfg = Config::from_env(&env(&[
            ("MLXCEL_HEALTH_INTERVAL_SECS", "0"),
            ("MLXCEL_HEALTH_FAILURES", "5"),
            ("SHUTDOWN_GRACE_SECS", "12"),
            ("MLXCEL_STOP_TIMEOUT_SECS", "40"),
        ]))
        .expect("valid");
        assert_eq!(cfg.mlxcel_health_interval, Duration::ZERO);
        assert_eq!(cfg.mlxcel_health_failures, 5);
        assert_eq!(cfg.shutdown_grace, Duration::from_secs(12));
        assert_eq!(cfg.mlxcel_stop_timeout, Duration::from_secs(40));

        assert_eq!(
            Config::from_env(&env(&[("MLXCEL_HEALTH_FAILURES", "0")])).unwrap_err(),
            ConfigError::InvalidHealthFailures("0".to_owned()),
            "zero failures would declare the engine down on no evidence"
        );
        assert!(Config::from_env(&env(&[("MLXCEL_HEALTH_INTERVAL_SECS", "soon")])).is_err());
        assert!(Config::from_env(&env(&[("SHUTDOWN_GRACE_SECS", "-1")])).is_err());
        assert!(Config::from_env(&env(&[("MLXCEL_STOP_TIMEOUT_SECS", "x")])).is_err());
    }

    #[test]
    fn auth_disabled_defaults_to_loopback() {
        let cfg = Config::from_env(&env(&[("AUTH_ENABLED", "false")])).expect("valid");
        assert!(!cfg.auth_enabled);
        assert_eq!(cfg.host, "127.0.0.1");
    }

    #[test]
    fn explicit_host_wins_over_the_auth_dependent_default() {
        let cfg = Config::from_env(&env(&[("AUTH_ENABLED", "false"), ("HOST", "0.0.0.0")]))
            .expect("valid");
        assert_eq!(cfg.host, "0.0.0.0");
    }

    #[test]
    fn port_override_and_rejection() {
        let cfg = Config::from_env(&env(&[("PORT", "8999")])).expect("valid");
        assert_eq!(cfg.port, 8999);

        let err = Config::from_env(&env(&[("PORT", "eighty")])).expect_err("invalid port");
        assert_eq!(err, ConfigError::InvalidPort("eighty".to_owned()));
    }

    #[test]
    fn non_rs256_jwt_algorithm_is_rejected() {
        let err = Config::from_env(&env(&[("JWT_ALGORITHM", "HS256")])).expect_err("rejected");
        assert_eq!(
            err,
            ConfigError::UnsupportedJwtAlgorithm("HS256".to_owned())
        );

        let cfg = Config::from_env(&env(&[("JWT_ALGORITHM", "rs256")])).expect("case insensitive");
        assert_eq!(cfg.jwt_algorithm, JwtAlgorithm::Rs256);
    }

    #[test]
    fn empty_api_key_means_no_static_key() {
        let cfg = Config::from_env(&env(&[("API_KEY", "")])).expect("valid");
        assert_eq!(cfg.api_key, None);

        let cfg = Config::from_env(&env(&[("API_KEY", "  secret  ")])).expect("valid");
        assert_eq!(cfg.api_key.as_deref(), Some("secret"));
    }

    #[test]
    fn invalid_auth_enabled_value_is_an_error() {
        let err = Config::from_env(&env(&[("AUTH_ENABLED", "maybe")])).expect_err("rejected");
        assert_eq!(
            err,
            ConfigError::InvalidBool {
                key: "AUTH_ENABLED",
                value: "maybe".to_owned()
            }
        );
    }

    #[test]
    fn trusted_cidrs_and_cors_lists_are_split() {
        let cfg = Config::from_env(&env(&[
            ("TRUSTED_CIDRS", "10.0.0.0/8, 192.168.0.0/16 ,"),
            ("CORS_ALLOWED_ORIGINS", "http://a.example,http://b.example"),
        ]))
        .expect("valid");
        assert_eq!(cfg.trusted_cidrs, vec!["10.0.0.0/8", "192.168.0.0/16"]);
        assert_eq!(
            cfg.cors_allowed_origins,
            vec!["http://a.example", "http://b.example"]
        );
    }

    #[test]
    fn mlxcel_settings() {
        let cfg = Config::from_env(&env(&[
            ("MLXCEL_BIN", "/opt/homebrew/bin/mlxcel-server"),
            ("MLXCEL_MODEL", "/models/arex"),
            ("MLXCEL_PORT", "8996"),
            ("MLXCEL_API_KEY", " local "),
            ("MLXCEL_READY_TIMEOUT_SECS", "42"),
            ("MLXCEL_SPAWN", "false"),
        ]))
        .expect("valid");
        assert_eq!(
            cfg.mlxcel_bin,
            PathBuf::from("/opt/homebrew/bin/mlxcel-server")
        );
        assert_eq!(cfg.mlxcel_model.as_deref(), Some("/models/arex"));
        assert_eq!(cfg.mlxcel_port, 8996);
        assert_eq!(cfg.mlxcel_api_key.as_deref(), Some("local"));
        assert_eq!(cfg.mlxcel_ready_timeout, Duration::from_secs(42));
        assert!(!cfg.mlxcel_spawn);
        assert_eq!(cfg.mlxcel_base_url(), "http://127.0.0.1:8996");

        let err = Config::from_env(&env(&[("MLXCEL_PORT", "eight")])).expect_err("rejected");
        assert_eq!(err, ConfigError::InvalidMlxcelPort("eight".to_owned()));
    }

    #[test]
    fn capabilities_default_to_the_checkpoints_this_host_was_given() {
        let cfg =
            Config::from_env(&env(&[("MLXCEL_EMBEDDING_MODEL", "BAAI/bge-m3")])).expect("valid");
        assert_eq!(
            cfg.mlxcel_capabilities,
            vec![Capability::Chat, Capability::Embedding]
        );

        let cfg = Config::from_env(&env(&[
            ("MLXCEL_EMBEDDING_MODEL", "BAAI/bge-m3"),
            ("MLXCEL_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"),
        ]))
        .expect("valid");
        assert_eq!(
            cfg.mlxcel_capabilities,
            vec![Capability::Chat, Capability::Embedding, Capability::Rerank]
        );
    }

    #[test]
    fn an_explicit_capability_list_wins_and_is_deduplicated() {
        let cfg = Config::from_env(&env(&[
            ("MLXCEL_EMBEDDING_MODEL", "BAAI/bge-m3"),
            ("MLXCEL_CAPABILITIES", "rerank, embedding,embedding"),
        ]))
        .expect("valid");
        assert_eq!(
            cfg.mlxcel_capabilities,
            vec![Capability::Embedding, Capability::Rerank],
            "chat is dropped when the host does not list it"
        );
    }

    #[test]
    fn minicpm5_model_ids_are_plain_configuration() {
        // Model swapping is config-only: the server carries no per-model
        // branches, so an openbmb MiniCPM5 id flows through MODELS,
        // DEFAULT_MODEL and MLXCEL_MODEL like any other checkpoint.
        let cfg = Config::from_env(&env(&[
            ("MODELS", r#"["openbmb/MiniCPM5-15B-A2.5B-MLX"]"#),
            ("DEFAULT_MODEL", "openbmb/MiniCPM5-15B-A2.5B-MLX"),
            ("MLXCEL_MODEL", "/models/minicpm5-15b-a2.5b-mlx"),
        ]))
        .expect("config parses");
        assert_eq!(cfg.models, vec!["openbmb/MiniCPM5-15B-A2.5B-MLX"]);
        assert_eq!(
            cfg.default_model.as_deref(),
            Some("openbmb/MiniCPM5-15B-A2.5B-MLX")
        );
        assert_eq!(
            cfg.mlxcel_model.as_deref(),
            Some("/models/minicpm5-15b-a2.5b-mlx")
        );
        assert_eq!(cfg.mlxcel_capabilities, vec![Capability::Chat]);
    }

    #[test]
    fn idle_unload_knobs_parse_and_validate() {
        let cfg = Config::from_env(&env(&[
            ("MLXCEL_SLEEP_IDLE_SECS", "300"),
            ("MLXCEL_IDLE_PARK_SECS", "600"),
        ]))
        .expect("valid");
        assert_eq!(cfg.mlxcel_sleep_idle_secs, Some(300));
        assert_eq!(cfg.mlxcel_idle_park, Duration::from_secs(600));

        // Park accepts 0 as "disabled"; sleep-idle does not take 0 because it
        // is only forwarded to the engine when the operator asked for it.
        let cfg = Config::from_env(&env(&[("MLXCEL_IDLE_PARK_SECS", "0")])).expect("valid");
        assert_eq!(cfg.mlxcel_idle_park, Duration::ZERO);
        for (key, value) in [
            ("MLXCEL_SLEEP_IDLE_SECS", "0"),
            ("MLXCEL_SLEEP_IDLE_SECS", "soon"),
            ("MLXCEL_IDLE_PARK_SECS", "-1"),
            ("MLXCEL_IDLE_PARK_SECS", "later"),
        ] {
            assert_eq!(
                Config::from_env(&env(&[(key, value)])).unwrap_err(),
                ConfigError::InvalidSeconds {
                    key,
                    value: value.to_owned()
                }
            );
        }
    }

    #[test]
    fn idle_knobs_rejected_where_they_have_no_effect() {
        assert_eq!(
            Config::from_env(&env(&[
                ("MLXCEL_SPAWN", "false"),
                ("MLXCEL_IDLE_PARK_SECS", "600"),
            ]))
            .unwrap_err(),
            ConfigError::InapplicableSetting {
                key: "MLXCEL_IDLE_PARK_SECS",
                reason: "idle park only manages children this process spawns; it has no effect with MLXCEL_SPAWN=false",
            }
        );
        // An unset or zero park is not a misconfiguration for an external engine.
        Config::from_env(&env(&[
            ("MLXCEL_SPAWN", "false"),
            ("MLXCEL_IDLE_PARK_SECS", "0"),
        ]))
        .expect("disabled park is valid with spawn=false");

        assert_eq!(
            Config::from_env(&env(&[
                ("MLXCEL_CAPABILITIES", "image"),
                ("MLXCEL_IMAGE_MODEL", "/models/moss"),
                ("MLXCEL_SLEEP_IDLE_SECS", "300"),
            ]))
            .unwrap_err(),
            ConfigError::InapplicableSetting {
                key: "MLXCEL_SLEEP_IDLE_SECS",
                reason: "the engine's --sleep-idle-seconds slumbers the chat/vision batch worker, and an image-only host has none",
            }
        );
        // A host that also serves chat still has a batch worker to sleep.
        Config::from_env(&env(&[
            ("MLXCEL_CAPABILITIES", "chat,image"),
            ("MLXCEL_IMAGE_MODEL", "/models/moss"),
            ("MLXCEL_SLEEP_IDLE_SECS", "300"),
        ]))
        .expect("chat+image host keeps sleep-idle");
    }

    #[test]
    fn unknown_capabilities_are_rejected_and_audio_is_opt_in() {
        let err =
            Config::from_env(&env(&[("MLXCEL_CAPABILITIES", "vision")])).expect_err("rejected");
        assert_eq!(err, ConfigError::InvalidCapability("vision".to_owned()));

        let cfg = Config::from_env(&env(&[("MLXCEL_CAPABILITIES", "speech")]))
            .expect("speech is an explicit opt-in");
        assert_eq!(cfg.mlxcel_capabilities, vec![Capability::Speech]);
    }
}
