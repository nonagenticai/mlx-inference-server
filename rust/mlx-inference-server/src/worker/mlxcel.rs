//! Native engine worker: `mlxcel-server` over loopback HTTP and SSE.
//!
//! This is the Python-free replacement for [`crate::worker::RealWorker`]. The
//! HTTP layer above it is unchanged: this module implements the same
//! [`Worker`] trait, so validation, SSE framing, usage arithmetic, stats,
//! metrics and the console all keep their frozen contracts.
//!
//! The sidecar is a Rust binary over Apple's MLX C++ bindings; it loads the
//! same MLX SafeTensors checkpoint the Python worker loaded, with no
//! conversion step. Two Rust processes, no interpreter.
//!
//! Wiring:
//! - [`MlxcelWorker::start`] spawns and supervises the child, polling `/health`
//!   until the model is resident (a cold 27B load is minutes, not seconds).
//! - `models()` maps the sidecar's single loaded model onto the external model
//!   id this server serves, preserving the alias the goldens pin.
//! - `generate()` posts `/v1/chat/completions` with `stream:true` and
//!   `stream_options.include_usage`, then maps frames onto [`WorkerEvent`].
//! - The usage object is synthesised here: the sidecar reports token counts but
//!   not the timing keys (`ttft_ms`, `prompt_tps`, `completion_tps`,
//!   `total_ms`) or `draft_acceptance` the frozen contract requires.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant, SystemTime};

use async_trait::async_trait;
use axum::body::Bytes;
use serde_json::{Map, Value, json};
use tokio::process::{Child, Command};
use tokio::sync::{Mutex as AsyncMutex, Notify, mpsc, oneshot, watch};
use tokio::task::AbortHandle;
use tokio_stream::StreamExt;

use crate::capability::Capability;
use crate::config::Config;
use crate::error::ApiError;
use crate::worker::{
    CancelTarget, DeltaField, EngineRequest, EngineResponse, GenerateParams, GenerateRequest,
    GenerateStream, ModelRecord, StopSequence, Worker, WorkerError, WorkerEvent, WorkerSnapshot,
    WorkerState, WorkerStatus,
};

/// Largest image payload the sidecar accepts, matching `MediaLimits` (20 MB).
pub const MAX_IMAGE_PAYLOAD_BYTES: u32 = 20 * 1024 * 1024;
/// Per-request image cap, matching the reference `media.py` limit.
pub const MAX_IMAGES: u32 = 6;
/// Consecutive cold-start failures before the supervisor stops retrying.
/// Each retry loads the checkpoint, so an unbounded loop is a memory hazard.
pub const MAX_STARTUP_FAILURES: u32 = 3;
/// Seconds the supervisor waits for a busy sidecar port before giving up.
pub const MAX_PORT_CONFLICTS: u32 = 30;
/// Per-request budget for a forwarded capability call. Embedding a batch or
/// reranking a long document set is seconds, not minutes; a hung worker must
/// free the connection rather than pin it until the client gives up.
pub const FORWARD_TIMEOUT: Duration = Duration::from_secs(120);

/// Events buffered between the engine reader and the HTTP body.
///
/// Bounded, so a consumer that stops reading (a stalled client) applies TCP
/// backpressure to the engine instead of letting the buffer grow without limit.
/// 64 events is a few seconds of tokens at the estate's rates.
pub const STREAM_CHANNEL_CAPACITY: usize = 64;

/// How long a forwarded capability may take on this configuration.
///
/// An image generation is a diffusion run plus three checkpoint loads, so a host
/// that serves one sets its own budget (`MLXCEL_IMAGE_TIMEOUT_SECS`); a speech
/// synthesis call may be autoregressive and slower than Kokoro, so a host sets
/// `MLXCEL_SPEECH_TIMEOUT_SECS`; everything else is seconds and keeps the
/// tighter one, which is what frees a hung connection instead of pinning it.
fn forward_timeout_for(
    capability: Capability,
    image_timeout: Duration,
    speech_timeout: Duration,
) -> Duration {
    match capability {
        Capability::Image => image_timeout,
        Capability::Speech => speech_timeout,
        _ => FORWARD_TIMEOUT,
    }
}

/// Drop the JSON `model` field before forwarding a capability request.
///
/// A process serves at most one checkpoint per capability, and the engine
/// rejects a request that names any other — but the ids it accepts are the ones
/// it derived itself (a snapshot hash for a repo id, the directory name for a
/// path), which no caller can be expected to know. Verified against the engine on
/// 2026-11-13: an omitted field selects the served checkpoint. So the field is
/// removed rather than re-written. A body that is not a JSON object passes
/// through untouched: the engine's own 400 says more than anything invented here.
fn strip_model_field(capability: Capability, body: Bytes) -> Bytes {
    let Ok(mut value) = serde_json::from_slice::<Value>(&body) else {
        return body;
    };
    let Some(object) = value.as_object_mut() else {
        return body;
    };
    let Some(requested) = object.remove("model") else {
        return body;
    };
    tracing::debug!(
        capability = %capability,
        requested = requested.as_str().unwrap_or("<non-string>"),
        "forward: dropping the client's model id in favour of the served checkpoint"
    );
    match serde_json::to_vec(&value) {
        Ok(bytes) => Bytes::from(bytes),
        Err(_) => body,
    }
}

/// Everything the worker needs to reach (or start) the sidecar.
#[derive(Debug, Clone)]
pub struct MlxcelConfig {
    /// Loopback base URL, e.g. `http://127.0.0.1:8996`.
    pub base_url: String,
    /// Bearer token the sidecar requires, if any.
    pub api_key: Option<String>,
    /// Sidecar executable (`mlxcel-server`).
    pub bin: PathBuf,
    /// Checkpoint directory or repo id passed to `-m`.
    ///
    /// `None` on an image-only host: `mlxcel-server --image-model` alone starts
    /// without a chat model, and passing `-m` there would load a second, unused
    /// checkpoint into a 16 GiB box.
    pub model_path: Option<String>,
    /// Checkpoint served on `/v1/embeddings` next to the chat model, as
    /// `--embedding-model`. Unset means no embedding route.
    pub embedding_model: Option<String>,
    /// Checkpoint served on `/v1/rerank`, as `--reranker-model`.
    pub reranker_model: Option<String>,
    /// Checkpoint served on `/v1/images/generations`, as `--image-model`.
    /// Unset means no image route.
    pub image_model: Option<String>,
    /// Per-request budget for a forwarded image generation.
    pub image_timeout: Duration,
    /// Per-request budget for a forwarded speech synthesis call.
    pub speech_timeout: Duration,
    /// Capabilities this host serves. The HTTP layer mounts exactly these.
    pub capabilities: Vec<Capability>,
    /// The id this server exposes in `/v1/models` and accepts from clients.
    pub model_id: String,
    /// Loopback port the sidecar binds.
    pub port: u16,
    /// How long a cold model load may take before the supervisor gives up.
    pub ready_timeout: Duration,
    /// Spawn the child; false connects to an externally managed sidecar.
    pub spawn: bool,
    /// Gap between health probes once the engine is up. `0` disables monitoring.
    pub health_interval: Duration,
    /// Consecutive failed probes before the engine is declared down.
    pub health_failures: u32,
    /// Time-to-headers budget for one chat generation.
    pub generate_timeout: Duration,
    /// Total budget for one `/tokenize` call.
    pub tokenize_timeout: Duration,
    /// Grace a wedged engine gets after the watchdog's SIGTERM before SIGKILL.
    pub watchdog_kill: Duration,
    /// Grace the engine gets on a process shutdown (its own drain, 30 s).
    pub stop_timeout: Duration,
    /// When set, pass `--sleep-idle-seconds N` to the spawned engine so the
    /// chat/vision batch worker unloads weights and caches when idle.
    pub sleep_idle_secs: Option<u64>,
    /// Front-side idle park for spawned children. Zero disables.
    pub idle_park: Duration,
}

impl MlxcelConfig {
    /// Derive the engine configuration from the server config.
    pub fn from_config(config: &Config) -> Result<Self, WorkerError> {
        // An image-only host is the one shape with no chat checkpoint: the
        // engine's own `--image-model`-without-`-m` mode (#2825). Every other
        // shape still needs a model id to serve and to pin on the wire.
        let image_only = !config.mlxcel_capabilities.is_empty()
            && config
                .mlxcel_capabilities
                .iter()
                .all(|capability| *capability == Capability::Image);
        let model_id = if image_only {
            config.mlxcel_image_model.clone().ok_or_else(|| {
                WorkerError::Unavailable("image needs MLXCEL_IMAGE_MODEL".to_owned())
            })?
        } else {
            config
                .default_model
                .clone()
                .or_else(|| config.models.first().cloned())
                .ok_or_else(|| {
                    WorkerError::Unavailable(
                        "ENGINE=mlxcel needs MODELS or DEFAULT_MODEL to name the served model"
                            .to_owned(),
                    )
                })?
        };
        let model_path = if image_only {
            None
        } else {
            Some(
                config
                    .mlxcel_model
                    .clone()
                    .unwrap_or_else(|| model_id.clone()),
            )
        };
        Ok(Self {
            base_url: config.mlxcel_base_url(),
            api_key: config.mlxcel_api_key.clone(),
            bin: config.mlxcel_bin.clone(),
            model_path,
            embedding_model: config.mlxcel_embedding_model.clone(),
            reranker_model: config.mlxcel_reranker_model.clone(),
            image_model: config.mlxcel_image_model.clone(),
            image_timeout: config.mlxcel_image_timeout,
            speech_timeout: config.mlxcel_speech_timeout,
            capabilities: config.mlxcel_capabilities.clone(),
            model_id,
            port: config.mlxcel_port,
            ready_timeout: config.mlxcel_ready_timeout,
            spawn: config.mlxcel_spawn,
            health_interval: config.mlxcel_health_interval,
            health_failures: config.mlxcel_health_failures,
            generate_timeout: config.mlxcel_generate_timeout,
            tokenize_timeout: config.mlxcel_tokenize_timeout,
            watchdog_kill: config.mlxcel_watchdog_kill,
            stop_timeout: config.mlxcel_stop_timeout,
            sleep_idle_secs: config.mlxcel_sleep_idle_secs,
            idle_park: config.mlxcel_idle_park,
        })
    }

    /// A configuration for tests: no child, the caller runs the fake peer.
    pub fn for_test(base_url: impl Into<String>, model_id: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            api_key: None,
            bin: PathBuf::from("mlxcel-server"),
            model_path: Some("test-model".to_owned()),
            embedding_model: None,
            reranker_model: None,
            image_model: None,
            image_timeout: crate::config::DEFAULT_IMAGE_TIMEOUT,
            speech_timeout: crate::config::DEFAULT_MLXCEL_SPEECH_TIMEOUT,
            capabilities: vec![Capability::Chat],
            model_id: model_id.into(),
            port: 0,
            ready_timeout: Duration::from_secs(1),
            spawn: false,
            health_interval: Duration::from_millis(50),
            health_failures: 2,
            generate_timeout: crate::config::DEFAULT_MLXCEL_GENERATE_TIMEOUT,
            tokenize_timeout: crate::config::DEFAULT_MLXCEL_TOKENIZE_TIMEOUT,
            watchdog_kill: Duration::from_millis(200),
            stop_timeout: Duration::from_secs(2),
            sleep_idle_secs: None,
            idle_park: Duration::ZERO,
        }
    }

    /// Override the monitor cadence, for tests that need a fast probe loop.
    pub fn with_health_monitor(mut self, interval: Duration, failures: u32) -> Self {
        self.health_interval = interval;
        self.health_failures = failures;
        self
    }

    /// True when this host serves chat generation and was given a checkpoint.
    ///
    /// Only a chat engine can enter the failed-reload zombie state; image,
    /// embedding, rerank and speech-only hosts legitimately report
    /// `capabilities.generation: false` on `/props`, so they are never probed
    /// for it.
    fn is_chat_capable(&self) -> bool {
        self.capabilities.contains(&Capability::Chat) && self.model_path.is_some()
    }
}

// The front-side idle lifecycle states live in the public [`WorkerState`] enum
// so `/health` and `/metrics` can report them.
//
// While `Parking`, `Parked` or `Waking` the worker stays serviceable:
// `status()` remains `Up` (so `/health/ready` does not drain callers during a
// wake), `models()` answers with the configured model id and the supervisor
// owns the child's lifecycle instead of the health monitor. A request
// transitions `Parked -> Waking` and the supervisor reloads the child before
// the request is forwarded.

struct IdleInner {
    phase: WorkerState,
    in_flight: u64,
    last_activity: Instant,
    parks_total: u64,
    wakes_total: u64,
    wake_started: Option<Instant>,
    last_wake_seconds: Option<f64>,
    activity_seq: u64,
}

/// Shared in-flight/idle state plus watch channels for lifecycle transitions
/// and request-activity changes.
struct IdleState {
    inner: Mutex<IdleInner>,
    phase_tx: watch::Sender<WorkerState>,
    activity_tx: watch::Sender<u64>,
}

impl IdleState {
    fn new() -> Self {
        let (phase_tx, _) = watch::channel(WorkerState::Running);
        let (activity_tx, _) = watch::channel(0_u64);
        Self {
            inner: Mutex::new(IdleInner {
                phase: WorkerState::Running,
                in_flight: 0,
                last_activity: Instant::now(),
                parks_total: 0,
                wakes_total: 0,
                wake_started: None,
                last_wake_seconds: None,
                activity_seq: 0,
            }),
            phase_tx,
            activity_tx,
        }
    }

    fn phase(&self) -> WorkerState {
        lock(&self.inner).phase
    }

    /// Bump the activity generation so waiters recompute their idle deadline.
    fn signal_activity(inner: &mut IdleInner, tx: &watch::Sender<u64>) {
        inner.activity_seq = inner.activity_seq.wrapping_add(1);
        tx.send_replace(inner.activity_seq);
    }

    fn transition(&self, from: WorkerState, to: WorkerState) -> bool {
        let mut inner = lock(&self.inner);
        if inner.phase != from {
            return false;
        }
        inner.phase = to;
        match (from, to) {
            (WorkerState::Parking, WorkerState::Parked) => inner.parks_total += 1,
            (WorkerState::Parked, WorkerState::Waking) => {
                inner.wakes_total += 1;
                inner.wake_started = Some(Instant::now());
            }
            _ => {}
        }
        self.phase_tx.send_replace(to);
        true
    }

    /// Force the lifecycle back to `Running` (used when a wake fails or
    /// supervision is exiting). An abandoned wake records no duration.
    fn mark_running(&self) {
        let mut inner = lock(&self.inner);
        inner.wake_started = None;
        if inner.phase != WorkerState::Running {
            inner.phase = WorkerState::Running;
            self.phase_tx.send_replace(WorkerState::Running);
        }
    }

    /// The supervisor reached readiness: complete a wake (recording how long it
    /// took since the request left `Parked`) and report `Running`.
    fn startup_ready(&self) {
        let mut inner = lock(&self.inner);
        if inner.phase == WorkerState::Waking
            && let Some(started) = inner.wake_started.take()
        {
            inner.last_wake_seconds = Some(started.elapsed().as_secs_f64());
        }
        if inner.phase != WorkerState::Running {
            inner.phase = WorkerState::Running;
            self.phase_tx.send_replace(WorkerState::Running);
        }
    }

    fn touch(&self) {
        let mut inner = lock(&self.inner);
        inner.last_activity = Instant::now();
        Self::signal_activity(&mut inner, &self.activity_tx);
    }

    /// Account for one in-flight request. The guard drops when the request
    /// finishes (or its stream is dropped), restarting the idle window.
    fn enter(self: &Arc<Self>) -> RequestGuard {
        let mut inner = lock(&self.inner);
        inner.in_flight += 1;
        inner.last_activity = Instant::now();
        Self::signal_activity(&mut inner, &self.activity_tx);
        drop(inner);
        RequestGuard {
            state: Arc::clone(self),
        }
    }

    /// Transition `Running -> Parking` only when no request is in flight and
    /// the idle window has elapsed. Atomic with `enter`, so an arriving
    /// request either counts as in-flight or sees `Parking` and waits to wake.
    fn try_begin_park(&self, window: Duration) -> bool {
        let mut inner = lock(&self.inner);
        if inner.phase != WorkerState::Running || inner.in_flight != 0 {
            return false;
        }
        if inner.last_activity.elapsed() < window {
            return false;
        }
        inner.phase = WorkerState::Parking;
        self.phase_tx.send_replace(WorkerState::Parking);
        true
    }

    /// When the idle window closes, provided no request is in flight.
    /// `None` means wait for an activity or phase change instead of a deadline.
    fn park_deadline(&self, window: Duration) -> Option<Instant> {
        let inner = lock(&self.inner);
        if inner.phase != WorkerState::Running || inner.in_flight != 0 {
            return None;
        }
        Some(inner.last_activity + window)
    }

    fn snapshot(&self) -> WorkerSnapshot {
        let inner = lock(&self.inner);
        WorkerSnapshot {
            state: inner.phase,
            parks_total: inner.parks_total,
            wakes_total: inner.wakes_total,
            last_wake_seconds: inner.last_wake_seconds,
            sleeping: false,
        }
    }
}

/// Decrements the in-flight count and restarts the idle window on drop.
struct RequestGuard {
    state: Arc<IdleState>,
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        let mut inner = lock(&self.state.inner);
        inner.in_flight = inner.in_flight.saturating_sub(1);
        inner.last_activity = Instant::now();
        IdleState::signal_activity(&mut inner, &self.state.activity_tx);
    }
}

/// Shared cancellation registry for in-flight streams.
struct CancelRegistry {
    in_flight: Mutex<HashMap<u64, AbortHandle>>,
}

impl CancelTarget for CancelRegistry {
    fn cancel_generation(&self, target_id: u64) {
        if let Some(handle) = lock(&self.in_flight).remove(&target_id) {
            handle.abort();
        }
    }
}

/// Worker backed by a supervised `mlxcel-server` child.
pub struct MlxcelWorker {
    cfg: MlxcelConfig,
    client: reqwest::Client,
    status: Mutex<WorkerStatus>,
    child_pid: Arc<Mutex<Option<u32>>>,
    /// The generation of the child currently being supervised. `0` means no
    /// child. A stop request names a generation, so a request that outlives its
    /// child can never hit the replacement.
    generation: Arc<AtomicU64>,
    /// The generation a stop was requested for. `0` means none.
    stop_generation: Arc<AtomicU64>,
    /// Ping to the supervisor: "look at `stop_generation`".
    stop: Arc<Notify>,
    /// The supervisor has finished for good (every return path signals this).
    done: Arc<Notify>,
    cancel: Arc<CancelRegistry>,
    next_id: AtomicU64,
    shutdown: Arc<AtomicBool>,
    /// Watch mirror of `shutdown` so background tasks wait without polling.
    shutdown_tx: watch::Sender<bool>,
    /// Watch mirror of supervisor completion for background tasks.
    done_tx: watch::Sender<bool>,
    /// Last `is_sleeping` reported by the engine's `/health`, refreshed by the
    /// health monitor's existing probes.
    engine_sleeping: AtomicBool,
    /// In-flight count and idle lifecycle for front-side parking.
    idle: Arc<IdleState>,
    /// Serializes wake-ups so concurrent requests wait on one reload.
    wake_lock: AsyncMutex<()>,
}

/// Signal the supervisor's completion on every return path.
struct DoneGuard {
    done: Arc<Notify>,
    done_tx: watch::Sender<bool>,
    idle: Arc<IdleState>,
}

impl Drop for DoneGuard {
    fn drop(&mut self) {
        // Never leave a wake waiter stuck in `Waking` if supervision exits.
        self.idle.mark_running();
        self.done_tx.send_replace(true);
        self.done.notify_one();
    }
}

/// Stop one child: SIGTERM, wait `grace`, then SIGKILL.
///
/// Only the supervisor (the task that owns the `Child`) calls this, which is
/// what stops a stale stop request from signalling a recycled pid.
async fn stop_child(child: &mut tokio::process::Child, grace: Duration) {
    if let Some(pid) = child.id() {
        #[cfg(unix)]
        unsafe {
            libc::kill(pid as libc::pid_t, libc::SIGTERM);
        }
        #[cfg(not(unix))]
        let _ = pid;
        tracing::info!(pid, "asked the mlxcel sidecar to stop");
    }
    if tokio::time::timeout(grace, child.wait()).await.is_err() {
        tracing::error!("mlxcel sidecar did not exit within {grace:?}; killed");
        let _ = child.kill().await;
        let _ = child.wait().await;
    }
}

/// Outcome of one engine health-monitor probe.
enum ProbeFailure {
    /// `/health` did not answer healthy.
    Health(WorkerError),
    /// `/props` reports the failed-reload zombie: `/health` is 200 but the
    /// generation worker is unavailable.
    GenerationUnavailable(String),
}

impl ProbeFailure {
    fn reason(&self) -> String {
        match self {
            Self::Health(err) => err.to_string(),
            Self::GenerationUnavailable(detail) => {
                format!("engine reports generation unavailable: {detail}")
            }
        }
    }
}

/// Keys a `/props` payload may use to report a failed sleep-wake reload.
const RELOAD_ERROR_KEYS: [&str; 5] = [
    "reload_error",
    "last_reload_error",
    "sleep_reload_error",
    "wake_reload_error",
    "reload_failed",
];

/// Why `/props` says the engine cannot generate, if it does.
///
/// mlxcel 0.8.1 leaves `loaded` true after an idle-sleep wake reload fails, so
/// `/health` keeps answering 200 while `chat_unavailable` makes `/props` report
/// `capabilities.generation: false`. Normal sleep reports `is_sleeping: true`
/// and keeps `capabilities.generation: true`, so sleep is never a failure.
fn generation_unavailable_reason(body: &Value) -> Option<String> {
    if let Some(indicator) = reload_error_indicator(body) {
        return Some(format!("reload-error indicator present: {indicator}"));
    }
    let sleeping = body
        .get("is_sleeping")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let generation = body
        .pointer("/capabilities/generation")
        .and_then(Value::as_bool);
    if !sleeping && generation == Some(false) {
        return Some("capabilities.generation is false while the engine is awake".to_owned());
    }
    None
}

fn reload_error_indicator(body: &Value) -> Option<String> {
    fn present(key: &str, value: &Value) -> Option<String> {
        match value {
            Value::Bool(true) => Some(key.to_owned()),
            Value::String(text) if !text.trim().is_empty() => Some(format!("{key}={text}")),
            Value::Array(items) if !items.is_empty() => Some(key.to_owned()),
            Value::Object(map) if !map.is_empty() => Some(key.to_owned()),
            _ => None,
        }
    }
    for key in RELOAD_ERROR_KEYS {
        if let Some(value) = body.get(key)
            && let Some(found) = present(key, value)
        {
            return Some(found);
        }
    }
    if let Some(capabilities) = body.get("capabilities").and_then(Value::as_object) {
        for key in RELOAD_ERROR_KEYS {
            if let Some(value) = capabilities.get(key)
                && let Some(found) = present(key, value)
            {
                return Some(found);
            }
        }
    }
    None
}

impl MlxcelWorker {
    /// Start the worker. With `spawn` the child is supervised in the
    /// background; without it an already-running sidecar is assumed.
    pub fn start(cfg: MlxcelConfig) -> Arc<Self> {
        let worker = Arc::new(Self {
            cfg,
            client: reqwest::Client::new(),
            status: Mutex::new(WorkerStatus::Connecting),
            child_pid: Arc::new(Mutex::new(None)),
            generation: Arc::new(AtomicU64::new(0)),
            stop_generation: Arc::new(AtomicU64::new(0)),
            stop: Arc::new(Notify::new()),
            done: Arc::new(Notify::new()),
            shutdown_tx: watch::channel(false).0,
            done_tx: watch::channel(false).0,
            engine_sleeping: AtomicBool::new(false),
            cancel: Arc::new(CancelRegistry {
                in_flight: Mutex::new(HashMap::new()),
            }),
            next_id: AtomicU64::new(1),
            shutdown: Arc::new(AtomicBool::new(false)),
            idle: Arc::new(IdleState::new()),
            wake_lock: AsyncMutex::new(()),
        });
        if worker.cfg.spawn {
            Self::spawn_supervisor(&worker);
            if !worker.cfg.idle_park.is_zero() {
                Self::spawn_idle_task(&worker);
            }
        }
        // An externally managed engine is never assumed up: the monitor is what
        // turns `Connecting` into `Up` once it actually answers, and what keeps
        // asking afterwards.
        Self::spawn_monitor(&worker);
        worker
    }

    /// Ask supervision to stop the current child, for good.
    ///
    /// Called from the process shutdown path so an exit does not orphan a
    /// process holding 20 GB of model memory.
    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        self.shutdown_tx.send_replace(true);
        self.request_child_stop();
    }

    /// Stop the child and wait up to `timeout` for supervision to finish, then
    /// kill whatever is left.
    ///
    /// The engine drains live responses for 30 s on SIGTERM (its own default),
    /// so this is the bound the front server gives it before SIGKILL.
    pub async fn shutdown_and_wait(&self, timeout: Duration) {
        self.shutdown();
        if !self.cfg.spawn {
            return;
        }
        // Wait for the supervisor rather than the pid: the supervisor may be
        // between children (pid `None`) exactly when a restart is committed,
        // and returning early there would orphan the child it is about to own.
        let bound = timeout.saturating_add(self.cfg.watchdog_kill);
        if tokio::time::timeout(bound, self.done.notified())
            .await
            .is_ok()
        {
            tracing::info!("mlxcel sidecar stopped");
            return;
        }
        if let Some(pid) = *lock(&self.child_pid) {
            #[cfg(unix)]
            unsafe {
                libc::kill(pid as libc::pid_t, libc::SIGKILL);
            }
            tracing::error!(
                pid,
                "mlxcel supervision did not finish in time; killed the child"
            );
        }
    }

    /// Name the current child as the one to stop.
    ///
    /// The watchdog calls this; the supervisor decides whether to act on it.
    /// Without `shutdown`, the supervisor restarts the child afterwards.
    fn request_child_stop(&self) {
        let generation = self.generation.load(Ordering::SeqCst);
        if generation == 0 {
            return;
        }
        self.stop_generation.store(generation, Ordering::SeqCst);
        self.stop.notify_one();
    }

    fn set_status(&self, status: WorkerStatus) {
        *lock(&self.status) = status;
    }

    /// Register a newly spawned child and give it a fresh generation.
    fn register_child(&self, pid: u32) -> u64 {
        let generation = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        *lock(&self.child_pid) = Some(pid);
        generation
    }

    /// Retire the current child. Called before anything that could block, so a
    /// `/health` reader never sees a pid that is gone.
    fn clear_child(&self) {
        *lock(&self.child_pid) = None;
        self.generation.store(0, Ordering::SeqCst);
        self.stop_generation.store(0, Ordering::SeqCst);
    }

    /// Was a stop requested for `generation`?
    fn stop_requested_for(&self, generation: u64) -> bool {
        self.stop_generation.load(Ordering::SeqCst) == generation
    }

    /// The grace a child gets, chosen by who asked: a process shutdown lets the
    /// engine drain (its own 30 s), a watchdog restart gets the shorter bound.
    fn stop_grace(&self) -> Duration {
        if self.shutdown.load(Ordering::SeqCst) {
            self.cfg.stop_timeout
        } else {
            self.cfg.watchdog_kill
        }
    }

    /// Watch for an idle spawned child and park it (stop and hold) once the
    /// configured window has elapsed with no in-flight request.
    ///
    /// Sleeps until the idle deadline and wakes on a request-activity bump, a
    /// lifecycle transition, shutdown, or supervisor exit — never on a timer
    /// while running or parked.
    fn spawn_idle_task(worker: &Arc<Self>) {
        let weak: Weak<Self> = Arc::downgrade(worker);
        tokio::spawn(async move {
            loop {
                let Some(worker) = weak.upgrade() else {
                    return;
                };
                if worker.shutdown.load(Ordering::SeqCst) {
                    return;
                }
                let window = worker.cfg.idle_park;
                let mut phase_rx = worker.idle.phase_tx.subscribe();
                let mut activity_rx = worker.idle.activity_tx.subscribe();
                let mut shutdown_rx = worker.shutdown_tx.subscribe();
                let mut done_rx = worker.done_tx.subscribe();
                let phase = *phase_rx.borrow_and_update();
                if phase != WorkerState::Running {
                    // Parked/parking/waking owns the lifecycle; wait for a
                    // return to Running, shutdown or supervisor exit.
                    tokio::select! {
                        _ = phase_rx.wait_for(|p| *p == WorkerState::Running) => {}
                        _ = shutdown_rx.wait_for(|v| *v) => return,
                        _ = done_rx.wait_for(|v| *v) => return,
                    }
                    continue;
                }
                match worker.idle.park_deadline(window) {
                    Some(deadline) => {
                        let now = Instant::now();
                        if now >= deadline {
                            if worker.status().is_up() && worker.idle.try_begin_park(window) {
                                tracing::info!(
                                    idle_secs = window.as_secs_f64(),
                                    "mlxcel sidecar idle; parking the child"
                                );
                                worker.request_child_stop();
                                continue;
                            }
                            if worker.status().is_up() {
                                continue;
                            }
                            // Still loading (not up yet): wait for a status /
                            // activity / lifecycle change instead of spinning.
                            tokio::select! {
                                _ = activity_rx.changed() => {}
                                _ = phase_rx.changed() => {}
                                _ = shutdown_rx.wait_for(|v| *v) => return,
                                _ = done_rx.wait_for(|v| *v) => return,
                            }
                        } else {
                            tokio::select! {
                                _ = tokio::time::sleep(deadline - now) => {}
                                _ = activity_rx.changed() => {}
                                _ = phase_rx.changed() => {}
                                _ = shutdown_rx.wait_for(|v| *v) => return,
                                _ = done_rx.wait_for(|v| *v) => return,
                            }
                        }
                    }
                    None => {
                        // A request is in flight: wait for it to finish or for
                        // a lifecycle/shutdown change.
                        tokio::select! {
                            _ = activity_rx.changed() => {}
                            _ = phase_rx.changed() => {}
                            _ = shutdown_rx.wait_for(|v| *v) => return,
                            _ = done_rx.wait_for(|v| *v) => return,
                        }
                    }
                }
            }
        });
    }

    /// Make sure a spawned child is running before a GPU request is sent.
    ///
    /// In `Parked` this wakes the supervisor and waits for readiness, bounded
    /// by `MLXCEL_READY_TIMEOUT_SECS`; concurrent callers serialize on
    /// `wake_lock`, so they wait for the same reload instead of racing or
    /// failing with 503. With parking disabled this is a no-op and the caller
    /// keeps its existing status check.
    async fn ensure_awake(&self) -> Result<(), WorkerError> {
        if !self.cfg.spawn || self.cfg.idle_park.is_zero() {
            return Ok(());
        }
        let _serial = self.wake_lock.lock().await;
        loop {
            match self.idle.phase() {
                WorkerState::Running => {
                    if self.status().is_up() {
                        return Ok(());
                    }
                    return Err(WorkerError::Unavailable(self.status_note()));
                }
                WorkerState::Parking => {
                    // A request arrived while the child was still stopping:
                    // wait for the park to complete, then wake it.
                    let mut rx = self.idle.phase_tx.subscribe();
                    let _ = rx.wait_for(|p| *p != WorkerState::Parking).await;
                }
                WorkerState::Parked => {
                    if !self
                        .idle
                        .transition(WorkerState::Parked, WorkerState::Waking)
                    {
                        continue;
                    }
                    tracing::info!("mlxcel sidecar woken from idle park; reloading");
                    return self.await_wake().await;
                }
                WorkerState::Waking => return self.await_wake().await,
            }
        }
    }

    async fn await_wake(&self) -> Result<(), WorkerError> {
        let mut rx = self.idle.phase_tx.subscribe();
        let wait = rx.wait_for(|p| *p == WorkerState::Running);
        match tokio::time::timeout(self.cfg.ready_timeout, wait).await {
            Ok(Ok(_)) => {
                if self.status().is_up() {
                    Ok(())
                } else {
                    Err(WorkerError::Unavailable(self.status_note()))
                }
            }
            Ok(Err(_)) => Err(WorkerError::Unavailable(
                "mlxcel wake-up channel closed".to_owned(),
            )),
            Err(_) => Err(WorkerError::Unavailable(format!(
                "mlxcel sidecar did not become ready within {:?} after waking from idle park",
                self.cfg.ready_timeout
            ))),
        }
    }

    fn spawn_supervisor(worker: &Arc<Self>) {
        let weak: Weak<Self> = Arc::downgrade(worker);
        let done = Arc::clone(&worker.done);
        let done_tx = worker.done_tx.clone();
        let idle = Arc::clone(&worker.idle);
        tokio::spawn(async move {
            // `shutdown_and_wait` waits on this, not on the pid: a supervisor
            // between children has no pid, and returning early there would
            // orphan the child it is about to own.
            let _done = DoneGuard {
                done,
                done_tx,
                idle,
            };
            let mut backoff = Duration::from_millis(250);
            let mut startup_failures: u32 = 0;
            let mut port_conflicts: u32 = 0;
            loop {
                let Some(worker) = weak.upgrade() else {
                    return;
                };
                if worker.shutdown.load(Ordering::SeqCst) {
                    if worker.idle.phase() == WorkerState::Parked {
                        worker.set_status(WorkerStatus::Down {
                            since: SystemTime::now(),
                            reason: "supervision shutting down while parked".to_owned(),
                        });
                    }
                    return;
                }
                // Parked: the child is already stopped and the worker stays
                // serviceable. Hold here without respawning until a request
                // transitions `Parked -> Waking` (or shutdown arrives).
                if worker.idle.phase() == WorkerState::Parked {
                    let mut phase_rx = worker.idle.phase_tx.subscribe();
                    let mut shutdown_rx = worker.shutdown_tx.subscribe();
                    tokio::select! {
                        _ = phase_rx.wait_for(|p| *p != WorkerState::Parked) => {}
                        _ = shutdown_rx.wait_for(|v| *v) => {}
                    }
                    continue;
                }
                // mlxcel loads the checkpoint *before* it binds, so spawning
                // into a busy port costs a full 22.8 GB load per retry. Wait
                // for the port without loading anything.
                if let Err(reason) = port_available(worker.cfg.port) {
                    port_conflicts += 1;
                    worker.set_status(WorkerStatus::Down {
                        since: SystemTime::now(),
                        reason: reason.clone(),
                    });
                    if port_conflicts == 1 || port_conflicts.is_multiple_of(10) {
                        tracing::warn!(
                            %reason,
                            attempts = port_conflicts,
                            "waiting for the sidecar port"
                        );
                    }
                    worker.idle.mark_running();
                    if port_conflicts >= MAX_PORT_CONFLICTS {
                        tracing::error!(
                            %reason,
                            "giving up on the mlxcel sidecar: the port stayed busy"
                        );
                        return;
                    }
                    tokio::time::sleep(Duration::from_secs(1)).await;
                    continue;
                }
                port_conflicts = 0;
                // Initial start and crash restarts report `Connecting`; a wake
                // from idle park was already `Up` and stays serviceable while
                // the child reloads, so probes do not drain callers mid-wake.
                if worker.idle.phase() != WorkerState::Waking {
                    worker.set_status(WorkerStatus::Connecting);
                }
                let mut child = match worker.spawn_child() {
                    Ok(child) => child,
                    Err(err) => {
                        startup_failures += 1;
                        worker.set_status(WorkerStatus::Down {
                            since: SystemTime::now(),
                            reason: err.to_string(),
                        });
                        worker.idle.mark_running();
                        if startup_failures >= MAX_STARTUP_FAILURES {
                            tracing::error!(
                                failures = startup_failures,
                                "giving up on the mlxcel sidecar"
                            );
                            return;
                        }
                        tokio::time::sleep(backoff).await;
                        backoff = (backoff * 2).min(Duration::from_secs(5));
                        continue;
                    }
                };
                let generation = match child.id() {
                    Some(pid) => worker.register_child(pid),
                    None => {
                        // Gone before it could be registered: the next loop
                        // iteration's spawn attempt reports it.
                        startup_failures += 1;
                        worker.idle.mark_running();
                        if startup_failures >= MAX_STARTUP_FAILURES {
                            return;
                        }
                        tokio::time::sleep(backoff).await;
                        backoff = (backoff * 2).min(Duration::from_secs(5));
                        continue;
                    }
                };
                tracing::info!(
                    bin = %worker.cfg.bin.display(),
                    port = worker.cfg.port,
                    model = worker.cfg.model_path.as_deref().unwrap_or(""),
                    image_model = worker.cfg.image_model.as_deref().unwrap_or(""),
                    generation,
                    "mlxcel sidecar starting"
                );

                // A shutdown that arrived between the loop-top check and the
                // registration named no generation (`request_child_stop` had
                // none to name), so it left no permit to consume. Honour the
                // flag here or the supervisor would keep a child alive while
                // the process is trying to exit.
                if worker.shutdown.load(Ordering::SeqCst) {
                    worker.clear_child();
                    stop_child(&mut child, worker.stop_grace()).await;
                    worker.set_status(WorkerStatus::Down {
                        since: SystemTime::now(),
                        reason: "supervision stopped during startup".to_owned(),
                    });
                    return;
                }

                // Wait for readiness, but react to a stop request that names
                // THIS child. A request aimed at a previous generation is
                // ignored: signalling the replacement is the restart-thrash bug.
                let mut ready_fut = std::pin::pin!(worker.wait_ready());
                enum Startup {
                    Ready,
                    Exited(std::io::Result<std::process::ExitStatus>),
                    Failed(WorkerError),
                    Stop,
                }
                let startup = loop {
                    tokio::select! {
                        result = &mut ready_fut => break match result {
                            Ok(()) => Startup::Ready,
                            Err(err) => Startup::Failed(err),
                        },
                        status = child.wait() => break Startup::Exited(status),
                        _ = worker.stop.notified() => {
                            if worker.stop_requested_for(generation) {
                                break Startup::Stop;
                            }
                        }
                    }
                };

                match startup {
                    Startup::Ready => {
                        startup_failures = 0;
                        worker.set_status(WorkerStatus::Up);
                        worker.idle.startup_ready();
                        worker.idle.touch();
                        tracing::info!(port = worker.cfg.port, "mlxcel sidecar ready");
                        backoff = Duration::from_millis(250);
                        let requested = loop {
                            tokio::select! {
                                status = child.wait() => break Some(status),
                                _ = worker.stop.notified() => {
                                    if worker.stop_requested_for(generation) {
                                        break None;
                                    }
                                }
                            }
                        };
                        // Retire the child before anything that can block, so a
                        // `/health` reader never sees a pid that is gone.
                        worker.clear_child();
                        let parking = !worker.shutdown.load(Ordering::SeqCst)
                            && worker.idle.phase() == WorkerState::Parking;
                        if parking {
                            // Idle park: stop the child but keep the worker Up
                            // and serviceable; the supervisor holds in `Parked`
                            // until a request wakes it.
                            if requested.is_none() {
                                stop_child(&mut child, worker.stop_grace()).await;
                            }
                            worker
                                .idle
                                .transition(WorkerState::Parking, WorkerState::Parked);
                            tracing::info!(port = worker.cfg.port, "mlxcel sidecar parked");
                            continue;
                        }
                        match requested {
                            Some(status) => {
                                worker.set_status(WorkerStatus::Down {
                                    since: SystemTime::now(),
                                    reason: format!("mlxcel sidecar exited: {status:?}"),
                                });
                                tracing::warn!(?status, "mlxcel sidecar exited");
                            }
                            None => {
                                stop_child(&mut child, worker.stop_grace()).await;
                                worker.set_status(WorkerStatus::Down {
                                    since: SystemTime::now(),
                                    reason: "supervision stopped the sidecar".to_owned(),
                                });
                            }
                        }
                        if worker.shutdown.load(Ordering::SeqCst) {
                            return;
                        }
                    }
                    Startup::Exited(status) => {
                        worker.clear_child();
                        startup_failures += 1;
                        worker.set_status(WorkerStatus::Down {
                            since: SystemTime::now(),
                            reason: format!("mlxcel sidecar exited during startup: {status:?}"),
                        });
                        worker.idle.mark_running();
                        tracing::warn!(
                            ?status,
                            failures = startup_failures,
                            "mlxcel sidecar exited during startup"
                        );
                        if startup_failures >= MAX_STARTUP_FAILURES {
                            tracing::error!(
                                failures = startup_failures,
                                "giving up on the mlxcel sidecar"
                            );
                            return;
                        }
                    }
                    Startup::Failed(err) => {
                        worker.clear_child();
                        // A stop during startup kills at once; an ordinary
                        // readiness failure gets the same kill-at-once path the
                        // supervisor always used.
                        stop_child(&mut child, Duration::ZERO).await;
                        startup_failures += 1;
                        worker.set_status(WorkerStatus::Down {
                            since: SystemTime::now(),
                            reason: err.to_string(),
                        });
                        worker.idle.mark_running();
                        tracing::warn!(
                            error = %err,
                            failures = startup_failures,
                            "mlxcel sidecar failed to become ready"
                        );
                        if startup_failures >= MAX_STARTUP_FAILURES {
                            tracing::error!(
                                failures = startup_failures,
                                "giving up on the mlxcel sidecar; fix the port or the model path and restart"
                            );
                            return;
                        }
                    }
                    Startup::Stop => {
                        worker.clear_child();
                        let grace = worker.stop_grace();
                        stop_child(&mut child, grace).await;
                        let parking = !worker.shutdown.load(Ordering::SeqCst)
                            && worker.idle.phase() == WorkerState::Parking;
                        if parking {
                            worker
                                .idle
                                .transition(WorkerState::Parking, WorkerState::Parked);
                            tracing::info!(port = worker.cfg.port, "mlxcel sidecar parked");
                            continue;
                        }
                        worker.set_status(WorkerStatus::Down {
                            since: SystemTime::now(),
                            reason: "supervision stopped the sidecar during startup".to_owned(),
                        });
                        if worker.shutdown.load(Ordering::SeqCst) {
                            return;
                        }
                    }
                }
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(Duration::from_secs(5));
            }
        });
    }

    /// Watch the engine's `/health` for the whole process lifetime.
    ///
    /// Before the first success this is what turns `Connecting` into `Up` for an
    /// externally managed engine. After `Up` it is the only thing that notices an
    /// engine which is still alive but no longer answering: the supervisor sees
    /// only `child.wait()`, which a wedged process never returns.
    ///
    /// On a `/health`-healthy chat engine the probe also reads `/props` (a
    /// snapshot route that does not wake a sleeping engine). A failed
    /// sleep-wake reload in mlxcel 0.8.1 leaves `/health` at 200 while
    /// `capabilities.generation` turns false and `is_sleeping` is false — a
    /// zombie that would otherwise never be restarted. Normal sleep keeps
    /// `capabilities.generation` true, so `is_sleeping: true` is not a failure.
    ///
    /// On the failure threshold the status becomes `Down` and, for a spawned
    /// child, a stop is requested. The supervisor owns the `Child`, so it is the
    /// only task that signals it: it tries SIGTERM, waits the watchdog's grace,
    /// then SIGKILLs, and restarts — a child that ignores SIGTERM can no longer
    /// wedge the worker forever.
    fn spawn_monitor(worker: &Arc<Self>) {
        let weak: Weak<Self> = Arc::downgrade(worker);
        let mut shutdown_rx = worker.shutdown_tx.subscribe();
        tokio::spawn(async move {
            let mut failures: u32 = 0;
            loop {
                let Some(worker) = weak.upgrade() else {
                    return;
                };
                if worker.shutdown.load(Ordering::SeqCst) {
                    return;
                }
                if worker.idle.phase() != WorkerState::Running {
                    // Parked/parking/waking owns the child's lifecycle: a
                    // stopped child is intentional and must not be declared
                    // Down or restarted by the health watchdog. Wait for the
                    // worker to run again instead of polling.
                    failures = 0;
                    let mut phase_rx = worker.idle.phase_tx.subscribe();
                    tokio::select! {
                        _ = phase_rx.wait_for(|p| *p == WorkerState::Running) => {}
                        _ = shutdown_rx.wait_for(|v| *v) => return,
                    }
                    continue;
                }
                let was_up = worker.status().is_up();
                if worker.cfg.spawn && !was_up {
                    // The supervisor owns a spawned child's startup and
                    // restart, including its readiness probes. Probing here
                    // would duplicate those and could consume an engine's
                    // limited startup probe allowance; wait until the
                    // supervisor marks the child up.
                    failures = 0;
                    tokio::select! {
                        _ = tokio::time::sleep(Duration::from_millis(250)) => {}
                        _ = shutdown_rx.wait_for(|v| *v) => return,
                    }
                    continue;
                }
                let mut probe = match worker.ping().await {
                    Ok(()) => Ok(()),
                    Err(err) => Err(ProbeFailure::Health(err)),
                };
                if probe.is_ok()
                    && worker.cfg.is_chat_capable()
                    && worker.idle.phase() == WorkerState::Running
                {
                    probe = worker
                        .probe_generation()
                        .await
                        .map_err(ProbeFailure::GenerationUnavailable);
                }
                if worker.idle.phase() != WorkerState::Running {
                    // A park started while the probe was in flight; ignore its
                    // outcome and let the idle transition own the state.
                    failures = 0;
                    let mut phase_rx = worker.idle.phase_tx.subscribe();
                    tokio::select! {
                        _ = phase_rx.wait_for(|p| *p == WorkerState::Running) => {}
                        _ = shutdown_rx.wait_for(|v| *v) => return,
                    }
                    continue;
                }
                match probe {
                    Ok(()) => {
                        failures = 0;
                        if !was_up && !worker.cfg.spawn {
                            worker.set_status(WorkerStatus::Up);
                            tracing::info!(
                                port = worker.cfg.port,
                                "mlxcel engine answered; marked up"
                            );
                        }
                    }
                    Err(failure) => {
                        if was_up {
                            failures += 1;
                            if failures >= worker.cfg.health_failures {
                                let reason = format!(
                                    "health probe failed {failures} times: {}",
                                    failure.reason()
                                );
                                worker.set_status(WorkerStatus::Down {
                                    since: SystemTime::now(),
                                    reason,
                                });
                                match &failure {
                                    ProbeFailure::GenerationUnavailable(detail) => {
                                        if worker.cfg.spawn {
                                            tracing::warn!(
                                                port = worker.cfg.port,
                                                failures,
                                                detail = %detail,
                                                "engine reports generation unavailable; restarting child"
                                            );
                                        } else {
                                            tracing::warn!(
                                                port = worker.cfg.port,
                                                failures,
                                                detail = %detail,
                                                "engine reports generation unavailable; marking engine down"
                                            );
                                        }
                                    }
                                    ProbeFailure::Health(err) => {
                                        tracing::error!(
                                            failures,
                                            error = %err,
                                            "mlxcel stopped answering health probes"
                                        );
                                    }
                                }
                                if worker.cfg.spawn {
                                    worker.request_child_stop();
                                }
                                failures = 0;
                            }
                        }
                    }
                }

                let up_now = worker.status().is_up();
                let delay = if up_now {
                    if worker.cfg.health_interval.is_zero() {
                        return;
                    }
                    worker.cfg.health_interval
                } else {
                    // Reach an external engine quickly; for a spawned engine the
                    // supervisor owns startup, and a cheap probe costs nothing.
                    Duration::from_millis(250)
                };
                tokio::select! {
                    _ = tokio::time::sleep(delay) => {}
                    _ = shutdown_rx.wait_for(|v| *v) => return,
                }
            }
        });
    }

    /// Wait for the engine to answer, or for `timeout`. Test helper; the real
    /// readiness signal is [`WorkerStatus::Up`] via `/health/ready`.
    pub async fn await_up(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if self.status().is_up() {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        self.status().is_up()
    }

    fn spawn_child(&self) -> Result<Child, WorkerError> {
        let port = self.cfg.port.to_string();
        let max_payload = MAX_IMAGE_PAYLOAD_BYTES.to_string();
        let max_images = MAX_IMAGES.to_string();
        let mut command = Command::new(&self.cfg.bin);
        // Image-only hosts pass no `-m`: the engine then serves the image route
        // and nothing else (#2825).
        if let Some(model_path) = &self.cfg.model_path {
            command.arg("-m").arg(model_path);
        }
        command
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(&port)
            // One slot: the reference serves one generation at a time and the
            // batched default would split the KV window four ways.
            .arg("--parallel")
            .arg("1")
            // The HTTP layer owns the reasoning split; never duplicate it.
            .arg("--reasoning-alias-field")
            .arg("none")
            .arg("--max-images")
            .arg(&max_images)
            .arg("--max-image-payload-size")
            .arg(&max_payload)
            .kill_on_drop(true)
            // The sidecar logs a lot at load time; keep its stream out of this
            // process's log and give it its own level instead of inheriting a
            // debug setting meant for the HTTP layer.
            .stdout(sidecar_log_stdio())
            .stderr(sidecar_log_stdio())
            .env(
                "RUST_LOG",
                std::env::var("MLXCEL_LOG_LEVEL").unwrap_or_else(|_| "info".to_owned()),
            );
        if let Some(key) = &self.cfg.api_key {
            command.arg("--api-key").arg(key);
        }
        // Side checkpoints. The engine serves each on its own worker thread
        // beside the chat model in `-m`; a capability with no checkpoint is not
        // passed at all, so its route answers 501 rather than being advertised.
        if let Some(model) = &self.cfg.embedding_model {
            command.arg("--embedding-model").arg(model);
        }
        if let Some(model) = &self.cfg.reranker_model {
            command.arg("--reranker-model").arg(model);
        }
        // The image checkpoint. Present on an image-only host *instead of* `-m`,
        // and on a mixed host beside it; either way the engine mounts
        // `/v1/images/generations` for it and no route is invented here.
        if let Some(model) = &self.cfg.image_model {
            command.arg("--image-model").arg(model);
        }
        if let Some(secs) = self.cfg.sleep_idle_secs {
            command.arg("--sleep-idle-seconds").arg(secs.to_string());
        }
        command.spawn().map_err(|err| {
            WorkerError::Unavailable(format!("failed to spawn {}: {err}", self.cfg.bin.display()))
        })
    }

    async fn wait_ready(&self) -> Result<(), WorkerError> {
        let deadline = Instant::now() + self.cfg.ready_timeout;
        loop {
            if self.health().await.is_ok() {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(WorkerError::Unavailable(format!(
                    "mlxcel sidecar did not answer /health within {:?}",
                    self.cfg.ready_timeout
                )));
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    async fn health(&self) -> Result<(), WorkerError> {
        let request = self.get("/health")?.timeout(Duration::from_secs(2));
        let response = request.send().await.map_err(|err| {
            self.engine_sleeping.store(false, Ordering::Relaxed);
            WorkerError::Unavailable(format!("mlxcel /health request failed: {err}"))
        })?;
        let status = response.status();
        if status.is_success() {
            // Reuse the monitor's existing probe to cache the engine's own
            // `is_sleeping` report (`--sleep-idle-seconds`): no extra request,
            // no wake, and a body that omits the field reads as awake.
            let sleeping = match response.bytes().await {
                Ok(body) => serde_json::from_slice::<Value>(&body)
                    .ok()
                    .and_then(|value| value.get("is_sleeping").and_then(Value::as_bool))
                    .unwrap_or(false),
                Err(_) => false,
            };
            self.engine_sleeping.store(sleeping, Ordering::Relaxed);
            Ok(())
        } else {
            self.engine_sleeping.store(false, Ordering::Relaxed);
            Err(WorkerError::Unavailable(format!(
                "mlxcel /health returned {status}"
            )))
        }
    }

    /// Extra probe for a `/health`-healthy chat engine: ask `/props` whether
    /// generation is actually available.
    ///
    /// `/props` answers from engine snapshots and does not wake a sleeping
    /// engine, so calling it from the monitor cannot defeat
    /// `--sleep-idle-seconds`. The probe also refreshes the cached
    /// `is_sleeping` report. A `/props` request that cannot be completed is
    /// inconclusive (an older or non-mlxcel engine) and does not fail the
    /// health probe; only a definite failed-reload report does.
    async fn probe_generation(&self) -> Result<(), String> {
        let request = match self.get("/props") {
            Ok(request) => request.timeout(Duration::from_secs(2)),
            Err(err) => {
                tracing::debug!(error = %err, "mlxcel /props probe skipped");
                return Ok(());
            }
        };
        let response = match request.send().await {
            Ok(response) => response,
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "mlxcel /props probe failed; skipping generation check"
                );
                return Ok(());
            }
        };
        let status = response.status();
        if !status.is_success() {
            tracing::debug!(
                %status,
                "mlxcel /props answered with an error; skipping generation check"
            );
            return Ok(());
        }
        let body: Value = match response.json().await {
            Ok(body) => body,
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "mlxcel /props body unreadable; skipping generation check"
                );
                return Ok(());
            }
        };
        let sleeping = body
            .get("is_sleeping")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        // `/props` is the authoritative sleep report on mlxcel; keep `/health`
        // and `/metrics` in step with it.
        self.engine_sleeping.store(sleeping, Ordering::Relaxed);
        generation_unavailable_reason(&body).map_or(Ok(()), Err)
    }

    fn get(&self, path: &str) -> Result<reqwest::RequestBuilder, WorkerError> {
        let mut builder = self
            .client
            .get(format!("{}{path}", self.cfg.base_url))
            .timeout(Duration::from_secs(5));
        if let Some(key) = &self.cfg.api_key {
            builder = builder.bearer_auth(key);
        }
        Ok(builder)
    }

    fn post_chat(&self, body: Value) -> Result<reqwest::RequestBuilder, WorkerError> {
        let mut builder = self
            .client
            .post(format!("{}/v1/chat/completions", self.cfg.base_url))
            .json(&body);
        if let Some(key) = &self.cfg.api_key {
            builder = builder.bearer_auth(key);
        }
        Ok(builder)
    }

    /// `POST /tokenize` on the same client and with the same bearer as every
    /// other engine call. The engine answers `{"tokens":[id, ...]}`.
    fn post_tokenize(&self, body: Value) -> Result<reqwest::RequestBuilder, WorkerError> {
        let mut builder = self
            .client
            .post(format!("{}/tokenize", self.cfg.base_url))
            .json(&body);
        if let Some(key) = &self.cfg.api_key {
            builder = builder.bearer_auth(key);
        }
        Ok(builder)
    }

    fn model_record(&self, max_context_length: Option<u64>) -> ModelRecord {
        let owned_by = self
            .cfg
            .model_id
            .split('/')
            .next()
            .filter(|part| !part.is_empty() && self.cfg.model_id.contains('/'))
            .unwrap_or("local")
            .to_owned();
        ModelRecord {
            id: self.cfg.model_id.clone(),
            object: "model".to_owned(),
            created: now_unix(),
            owned_by,
            aliases: vec![model_alias(&self.cfg.model_id)],
            is_default: true,
            max_context_length,
            is_vlm: true,
        }
    }
}

#[async_trait]
impl Worker for MlxcelWorker {
    fn capabilities(&self) -> &[Capability] {
        &self.cfg.capabilities
    }

    /// Forward one non-chat request to the engine's own route.
    ///
    /// Two things happen here and nothing else. The `model` field is pinned to
    /// the checkpoint this server actually serves, because a caller names the
    /// model by repo id while the engine knows it by the name it was launched
    /// with. And the engine's answer — status, content type, body, including its
    /// own queue-full 503 — is carried back unaltered.
    async fn forward(
        &self,
        capability: Capability,
        request: EngineRequest,
    ) -> Result<EngineResponse, WorkerError> {
        let _in_flight = self.idle.enter();
        self.ensure_awake().await?;
        if !self.status().is_up() {
            return Err(WorkerError::Unavailable(self.status_note()));
        }
        let body = if capability.takes_json_model() {
            strip_model_field(capability, request.body)
        } else {
            request.body
        };
        let mut builder = self
            .client
            .post(format!("{}{}", self.cfg.base_url, capability.engine_path()))
            .body(body)
            .timeout(forward_timeout_for(
                capability,
                self.cfg.image_timeout,
                self.cfg.speech_timeout,
            ));
        if let Some(content_type) = request.content_type {
            builder = builder.header(reqwest::header::CONTENT_TYPE, content_type);
        }
        if let Some(key) = &self.cfg.api_key {
            builder = builder.bearer_auth(key);
        }
        let response = builder.send().await.map_err(|err| {
            WorkerError::Unavailable(format!(
                "mlxcel {} request failed: {err}",
                capability.engine_path()
            ))
        })?;
        let status = response.status().as_u16();
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let body = response.bytes().await.map_err(|err| {
            WorkerError::Unavailable(format!(
                "mlxcel {} body failed: {err}",
                capability.engine_path()
            ))
        })?;
        Ok(EngineResponse {
            status,
            content_type,
            body,
        })
    }

    async fn models(&self) -> Result<Vec<ModelRecord>, WorkerError> {
        // Outside `Running` the child is stopped, stopping, or still loading.
        // Report the configured model id so `/v1/models` and `/health` stay
        // green (a live GET during `Waking` would hit a child that is not
        // listening yet) and callers keep sending traffic that wakes the
        // worker.
        if self.idle.phase() != WorkerState::Running {
            return Ok(vec![self.model_record(None)]);
        }
        if !self.status().is_up() {
            return Err(WorkerError::Unavailable(self.status_note()));
        }
        let response =
            self.get("/v1/models")?.send().await.map_err(|err| {
                WorkerError::Unavailable(format!("mlxcel /v1/models failed: {err}"))
            })?;
        if !response.status().is_success() {
            return Err(WorkerError::Unavailable(format!(
                "mlxcel /v1/models returned {}",
                response.status()
            )));
        }
        let body: Value = response
            .json()
            .await
            .map_err(|err| WorkerError::Unavailable(format!("mlxcel /v1/models: {err}")))?;
        let max_context_length = body
            .pointer("/data/0/meta/n_ctx")
            .and_then(Value::as_u64)
            .filter(|value| *value > 0);
        Ok(vec![self.model_record(max_context_length)])
    }

    async fn generate(&self, req: GenerateRequest) -> Result<GenerateStream, WorkerError> {
        let in_flight = self.idle.enter();
        self.ensure_awake().await?;
        if !self.status().is_up() {
            return Err(WorkerError::Unavailable(self.status_note()));
        }
        let request = self.post_chat(chat_body(&req, &self.cfg.model_id))?;
        // Time-to-headers only. The engine streams the body after the headers,
        // and reqwest's own builder timeout would cover the body too, cutting a
        // legitimate long generation short.
        let response = tokio::time::timeout(self.cfg.generate_timeout, request.send())
            .await
            .map_err(|_| {
                WorkerError::Unavailable(format!(
                    "mlxcel did not answer within {:?} (MLXCEL_GENERATE_TIMEOUT_SECS)",
                    self.cfg.generate_timeout
                ))
            })?
            .map_err(|err| WorkerError::Unavailable(format!("mlxcel request failed: {err}")))?;

        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        // Bounded: a consumer that stops reading (a stalled client) then applies
        // TCP backpressure to the engine instead of growing this buffer without
        // limit.
        let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAPACITY);
        // Dropping this sender (normal exit or abort of the task) tells a
        // cancelled `GenerateStream` that the engine stream has actually
        // stopped, so it can release the GPU guard only then.
        let (done_tx, done_rx) = oneshot::channel();
        let cancel = Arc::clone(&self.cancel);
        let child_pid = Arc::clone(&self.child_pid);
        let status_code = response.status();
        let task = tokio::spawn(async move {
            let _completion = done_tx;
            if !status_code.is_success() {
                let error = response_error(response).await;
                let _ = tx.send(WorkerEvent::Error(error)).await;
                lock(&cancel.in_flight).remove(&id);
                return;
            }
            stream_response(id, response, tx, cancel, child_pid).await;
        });
        let handle = task.abort_handle();
        lock(&self.cancel.in_flight).insert(id, handle);
        // A very short stream can finish before the handle is registered.
        if task.is_finished() {
            lock(&self.cancel.in_flight).remove(&id);
        }

        Ok(GenerateStream::new(id, Some(self.cancel_handle()), rx)
            .with_idle_guard(in_flight)
            .with_completion(done_rx))
    }

    async fn ping(&self) -> Result<(), WorkerError> {
        self.health().await
    }

    async fn tokenize(&self, content: &str) -> Result<usize, WorkerError> {
        let _in_flight = self.idle.enter();
        // Tokenize is a metadata call and is not wrapped by the GPU lock, so
        // it must not trigger a model reload; while parked it answers as an
        // unavailable engine (the next generate/forward wakes the child).
        if !matches!(self.idle.phase(), WorkerState::Running) {
            return Err(WorkerError::Unavailable(
                "mlxcel sidecar is parked or waking".to_owned(),
            ));
        }
        if !self.status().is_up() {
            return Err(WorkerError::Unavailable(self.status_note()));
        }
        let request = self.post_tokenize(json!({ "content": content }))?;
        // `/tokenize` is a metadata call: the whole exchange (headers and body)
        // is bounded, unlike a generation's stream.
        let (status, body) = tokio::time::timeout(self.cfg.tokenize_timeout, async {
            let response = request.send().await?;
            let status = response.status();
            let body = response.text().await?;
            Ok::<_, reqwest::Error>((status, body))
        })
        .await
        .map_err(|_| {
            WorkerError::Unavailable(format!(
                "mlxcel /tokenize did not answer within {:?} (MLXCEL_TOKENIZE_TIMEOUT_SECS)",
                self.cfg.tokenize_timeout
            ))
        })?
        .map_err(|err| WorkerError::Unavailable(format!("mlxcel /tokenize failed: {err}")))?;
        if !status.is_success() {
            return Err(WorkerError::Protocol(format!(
                "mlxcel /tokenize returned {status}: {body}"
            )));
        }
        let body: Value = serde_json::from_str(&body)
            .map_err(|err| WorkerError::Protocol(format!("mlxcel /tokenize: {err}")))?;
        body.get("tokens")
            .and_then(Value::as_array)
            .map(Vec::len)
            .ok_or_else(|| {
                WorkerError::Protocol("mlxcel /tokenize: missing `tokens` array".to_owned())
            })
    }

    fn status(&self) -> WorkerStatus {
        lock(&self.status).clone()
    }

    fn snapshot(&self) -> WorkerSnapshot {
        let idle = self.idle.snapshot();
        let sleeping =
            idle.state == WorkerState::Running && self.engine_sleeping.load(Ordering::Relaxed);
        WorkerSnapshot { sleeping, ..idle }
    }

    fn in_flight_guard(&self) -> Option<Box<dyn Send + Sync>> {
        Some(Box::new(self.idle.enter()))
    }
}

impl MlxcelWorker {
    fn status_note(&self) -> String {
        match self.status() {
            WorkerStatus::Up => "mlxcel is not answering".to_owned(),
            WorkerStatus::Connecting => "mlxcel sidecar is loading the model".to_owned(),
            WorkerStatus::Down { reason, .. } => format!("mlxcel sidecar is down: {reason}"),
        }
    }

    fn cancel_handle(&self) -> Arc<dyn CancelTarget> {
        Arc::clone(&self.cancel) as Arc<dyn CancelTarget>
    }
}

/// Build the chat-completions body for one request.
///
/// Template knobs travel in `chat_template_kwargs`; the sidecar passes that map
/// to the checkpoint's Jinja template verbatim (`preserve_thinking`,
/// `reasoning_effort`, `enable_thinking`). Sampling parameters stay top-level.
pub fn chat_body(req: &GenerateRequest, model: &str) -> Value {
    let mut body = Map::new();
    body.insert(
        "model".to_owned(),
        json!(req.model.clone().unwrap_or_else(|| model.to_owned())),
    );
    body.insert("messages".to_owned(), Value::Array(req.messages.clone()));
    body.insert("stream".to_owned(), json!(true));
    body.insert("stream_options".to_owned(), json!({"include_usage": true}));

    let params: &GenerateParams = &req.params;
    if let Some(value) = params.max_tokens {
        body.insert("max_tokens".to_owned(), json!(value));
    }
    if let Some(value) = params.temperature {
        body.insert("temperature".to_owned(), json!(value));
    }
    if let Some(value) = params.repetition_penalty {
        body.insert("repetition_penalty".to_owned(), json!(value));
    }
    if let Some(value) = params.top_p {
        body.insert("top_p".to_owned(), json!(value));
    }
    if let Some(value) = params.top_k {
        body.insert("top_k".to_owned(), json!(value));
    }
    if let Some(value) = params.min_p {
        body.insert("min_p".to_owned(), json!(value));
    }
    if let Some(value) = &params.stop {
        body.insert(
            "stop".to_owned(),
            match value {
                StopSequence::Single(one) => json!(one),
                StopSequence::Multiple(many) => json!(many),
            },
        );
    }
    if let Some(tools) = &params.tools {
        body.insert("tools".to_owned(), Value::Array(tools.clone()));
    }
    if let Some(choice) = &params.tool_choice {
        // mlxcel honours "none" and "required" itself, so this is not filtered
        // (docs/tool-calling.md, P5).
        body.insert("tool_choice".to_owned(), choice.clone());
    }
    let mut kwargs = Map::new();
    if let Some(value) = params.enable_thinking {
        kwargs.insert("enable_thinking".to_owned(), json!(value));
    }
    if let Some(value) = &params.reasoning_effort {
        kwargs.insert("reasoning_effort".to_owned(), json!(value));
    }
    // Client-supplied template kwargs win over the synthesised knobs per key.
    // The sidecar hands the merged map to the checkpoint's Jinja template
    // verbatim. `response_format` is deliberately never forwarded: mlxcel
    // refuses `{"type":"json_object"}` with a 400 (same reference, P4).
    if let Some(client) = &params.chat_template_kwargs {
        for (key, value) in client {
            kwargs.insert(key.clone(), value.clone());
        }
    }
    if !kwargs.is_empty() {
        body.insert("chat_template_kwargs".to_owned(), Value::Object(kwargs));
    }
    Value::Object(body)
}

/// Normalise one `delta.tool_calls` array for the HTTP layer.
///
/// The engine's first fragment for an `index` carries `id`/`type`/name and the
/// rest carry only `function.arguments` text (`docs/tool-calling.md`,
/// P1), so every forwarded fragment gets an `index` — merging downstream is by
/// `index`. Nothing else is invented here: a continuation fragment must stay
/// id-less, or a client that takes the last id it saw would overwrite the real
/// one with a synthesised value. The id is minted once, at assembly time
/// (`http/chat.rs::tool_calls_json`). `arguments` must remain a JSON string: an
/// object here would be sent back on the next turn and the engine refuses it (P3).
fn normalize_tool_calls(calls: &[Value]) -> Vec<Value> {
    calls
        .iter()
        .enumerate()
        .filter_map(|(position, call)| {
            let mut object = call.as_object()?.clone();
            let index = object
                .get("index")
                .and_then(Value::as_u64)
                .unwrap_or(position as u64);
            object
                .entry("index".to_owned())
                .or_insert_with(|| json!(index));
            if let Some(function) = object.get_mut("function").and_then(Value::as_object_mut)
                && let Some(arguments) = function.get("arguments")
                && !arguments.is_string()
            {
                let compact =
                    serde_json::to_string(arguments).expect("a JSON value always serialises");
                function.insert("arguments".to_owned(), Value::String(compact));
            }
            Some(Value::Object(object))
        })
        .collect()
}

/// Map a non-2xx chat response onto the OpenAI error envelope.
async fn response_error(response: reqwest::Response) -> ApiError {
    let status = response.status();
    let body = response.text().await.unwrap_or_default();
    if let Ok(value) = serde_json::from_str::<Value>(&body)
        && let Some(error) = value.get("error")
    {
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("mlxcel request failed");
        let mut api = ApiError::new(status, message);
        if let Some(kind) = error.get("type").and_then(Value::as_str) {
            api = api.with_type(kind);
        }
        if let Some(code) = error.get("code") {
            let code = code
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| code.to_string());
            api = api.with_code(code);
        }
        return api;
    }
    ApiError::new(status, body)
}

/// Read one SSE response to completion, forwarding events and a synthesised
/// terminal `Done`.
async fn stream_response(
    id: u64,
    response: reqwest::Response,
    tx: mpsc::Sender<WorkerEvent>,
    cancel: Arc<CancelRegistry>,
    child_pid: Arc<Mutex<Option<u32>>>,
) {
    let started = Instant::now();
    let mut first_delta: Option<Duration> = None;
    let mut reasoning_deltas: u64 = 0;
    let mut usage_from_engine: Option<Value> = None;
    let mut finish_reason = String::from("stop");
    let mut saw_done = false;
    // Bytes, not `String`: a multibyte character can straddle two network
    // chunks, and decoding each chunk independently would turn it into U+FFFD
    // before the frame is complete. Only whole events are decoded.
    let mut pending: Vec<u8> = Vec::new();
    let mut carry_cr = false;
    let mut bytes = response.bytes_stream();

    while let Some(chunk) = bytes.next().await {
        let chunk = match chunk {
            Ok(chunk) => chunk,
            Err(err) => {
                let _ = tx
                    .send(WorkerEvent::Error(ApiError::service_unavailable(format!(
                        "mlxcel stream failed: {err}"
                    ))))
                    .await;
                lock(&cancel.in_flight).remove(&id);
                return;
            }
        };
        if carry_cr {
            pending.push(b'\r');
            carry_cr = false;
        }
        pending.extend_from_slice(&chunk);

        // SSE line endings are LF, CRLF or CR. Normalise to LF on bytes, but
        // hold a trailing CR back: it may be the first half of a CRLF pair.
        let mut normalised = Vec::with_capacity(pending.len());
        let mut index = 0;
        while index < pending.len() {
            if pending[index] == b'\r' {
                if index + 1 == pending.len() {
                    carry_cr = true;
                    index += 1;
                    continue;
                }
                normalised.push(b'\n');
                index += if pending[index + 1] == b'\n' { 2 } else { 1 };
            } else {
                normalised.push(pending[index]);
                index += 1;
            }
        }
        pending = normalised;

        while let Some(position) = pending.windows(2).position(|pair| pair == &b"\n\n"[..]) {
            let event = pending.drain(..position + 2).collect::<Vec<u8>>();
            let event = match String::from_utf8(event) {
                Ok(event) => event,
                Err(err) => {
                    let _ = tx
                        .send(WorkerEvent::Error(ApiError::internal(format!(
                            "mlxcel sent invalid UTF-8 in an SSE frame: {err}"
                        ))))
                        .await;
                    lock(&cancel.in_flight).remove(&id);
                    return;
                }
            };
            for line in event.lines() {
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim_start();
                if data == "[DONE]" {
                    saw_done = true;
                    continue;
                }
                let frame: Value = match serde_json::from_str(data) {
                    Ok(frame) => frame,
                    Err(err) => {
                        let _ = tx
                            .send(WorkerEvent::Error(ApiError::internal(format!(
                                "mlxcel sent a malformed SSE frame: {err}"
                            ))))
                            .await;
                        lock(&cancel.in_flight).remove(&id);
                        return;
                    }
                };
                if let Some(error) = frame.get("error") {
                    let message = error
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("mlxcel generation failed");
                    let _ = tx
                        .send(WorkerEvent::Error(ApiError::internal(message)))
                        .await;
                    lock(&cancel.in_flight).remove(&id);
                    return;
                }
                if let Some(choice) = frame.get("choices").and_then(|c| c.get(0)) {
                    if let Some(delta) = choice.get("delta") {
                        if let Some(text) = delta
                            .get("reasoning_content")
                            .and_then(Value::as_str)
                            .filter(|text| !text.is_empty())
                        {
                            if first_delta.is_none() {
                                first_delta = Some(started.elapsed());
                            }
                            reasoning_deltas += 1;
                            let event = WorkerEvent::Delta {
                                field: DeltaField::ReasoningContent,
                                text: text.to_owned(),
                            };
                            if tx.send(event).await.is_err() {
                                lock(&cancel.in_flight).remove(&id);
                                return;
                            }
                        }
                        if let Some(text) = delta
                            .get("content")
                            .and_then(Value::as_str)
                            .filter(|text| !text.is_empty())
                        {
                            if first_delta.is_none() {
                                first_delta = Some(started.elapsed());
                            }
                            let event = WorkerEvent::Delta {
                                field: DeltaField::Content,
                                text: text.to_owned(),
                            };
                            if tx.send(event).await.is_err() {
                                lock(&cancel.in_flight).remove(&id);
                                return;
                            }
                        }
                        if let Some(calls) = delta
                            .get("tool_calls")
                            .and_then(Value::as_array)
                            .filter(|calls| !calls.is_empty())
                        {
                            // A tool-only turn still has a first token: without
                            // this the frozen usage object reports null
                            // `ttft_ms`/`prompt_tps`/`completion_tps`.
                            if first_delta.is_none() {
                                first_delta = Some(started.elapsed());
                            }
                            let event = WorkerEvent::ToolCallDeltas {
                                calls: Value::Array(normalize_tool_calls(calls)),
                            };
                            if tx.send(event).await.is_err() {
                                lock(&cancel.in_flight).remove(&id);
                                return;
                            }
                        }
                    }
                    if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                        finish_reason = reason.to_owned();
                    }
                }
                if let Some(usage) = frame.get("usage").filter(|value| !value.is_null()) {
                    usage_from_engine = Some(usage.clone());
                }
            }
            if saw_done {
                break;
            }
        }
        if saw_done {
            break;
        }
    }

    if !saw_done {
        let _ = tx
            .send(WorkerEvent::Error(ApiError::service_unavailable(
                "mlxcel stream ended before [DONE]",
            )))
            .await;
        lock(&cancel.in_flight).remove(&id);
        return;
    }

    let usage = synth_usage(
        usage_from_engine.as_ref(),
        first_delta,
        started.elapsed(),
        reasoning_deltas,
    );
    let peak_memory_gb = lock(&child_pid)
        .as_ref()
        .copied()
        .and_then(lifetime_peak_gib);
    let _ = tx
        .send(WorkerEvent::Done {
            finish_reason,
            usage,
            peak_memory_gb,
        })
        .await;
    lock(&cancel.in_flight).remove(&id);
}

/// The exact key set the frozen usage contract requires.
fn synth_usage(
    engine: Option<&Value>,
    first_delta: Option<Duration>,
    total: Duration,
    reasoning_deltas: u64,
) -> Value {
    let prompt_tokens = engine
        .and_then(|value| value.get("prompt_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let completion_tokens = engine
        .and_then(|value| value.get("completion_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cached_tokens = engine
        .and_then(|value| value.pointer("/prompt_tokens_details/cached_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);

    let ttft_ms = first_delta.map(|delta| round1(delta.as_secs_f64() * 1000.0));
    let prompt_tps = first_delta.and_then(|delta| {
        let seconds = delta.as_secs_f64();
        (seconds > 0.0).then(|| round1(prompt_tokens as f64 / seconds))
    });
    let completion_tps = first_delta.and_then(|delta| {
        let seconds = total.saturating_sub(delta).as_secs_f64();
        (seconds > 0.0).then(|| round1(completion_tokens as f64 / seconds))
    });
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": cached_tokens},
        "completion_tokens_details": {"reasoning_tokens": reasoning_deltas},
        "ttft_ms": ttft_ms,
        "prompt_tps": prompt_tps,
        "completion_tps": completion_tps,
        "total_ms": round1(total.as_secs_f64() * 1000.0),
        "draft_acceptance": Value::Null,
    })
}

/// The short alias the Python registry derived from a model id.
///
/// Mirrors `ModelRegistry._create_alias`: lowercase the repo part, strip a
/// quantisation suffix, then strip a trailing `it` / `instruct`.
pub fn model_alias(model: &str) -> String {
    let part = model.rsplit('/').next().unwrap_or(model);
    let mut alias = part.to_ascii_lowercase();
    for suffix in ["bf16", "fp16", "int8", "8bit", "4bit", "q4", "q8"] {
        if let Some(stripped) = alias.strip_suffix(suffix) {
            alias = stripped.strip_suffix('-').unwrap_or(stripped).to_owned();
            break;
        }
    }
    for suffix in ["it", "instruct"] {
        if let Some(stripped) = alias.strip_suffix(suffix) {
            alias = stripped.strip_suffix('-').unwrap_or(stripped).to_owned();
        }
    }
    alias.trim_matches(|c| c == '-' || c == '_').to_owned()
}

/// True when the sidecar's loopback port can be bound.
fn port_available(port: u16) -> Result<(), String> {
    match std::net::TcpListener::bind(("127.0.0.1", port)) {
        Ok(listener) => {
            drop(listener);
            Ok(())
        }
        Err(err) => Err(format!(
            "cannot bind 127.0.0.1:{port} ({err}); another mlxcel-server may already be running"
        )),
    }
}

/// Append-only log destination for the sidecar, or inherit when unavailable.
fn sidecar_log_stdio() -> std::process::Stdio {
    let path =
        std::env::var("MLXCEL_LOG_FILE").unwrap_or_else(|_| "logs/mlxcel-sidecar.log".to_owned());
    if let Some(parent) = std::path::Path::new(&path).parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        Ok(file) => std::process::Stdio::from(file),
        Err(_) => std::process::Stdio::inherit(),
    }
}

fn round1(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(0)
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `ri_lifetime_max_phys_footprint` of the sidecar, in GiB.
#[cfg(target_os = "macos")]
fn lifetime_peak_gib(pid: u32) -> Option<f64> {
    // The kernel writes `sizeof(rusage_info_v4)` bytes at the address it is
    // given. The `rusage_info_t *` spelling suggests a pointer-to-pointer, but
    // the SDK and every Rust caller pass the struct's own address, cast.
    // Passing the address of a pointer variable instead lands the write in an
    // 8-byte stack slot and overruns the frame: reproduced as a release-only
    // SIGBUS with pc == lr == 0x27.
    let mut info = std::mem::MaybeUninit::<libc::rusage_info_v4>::uninit();
    let rc = unsafe {
        libc::proc_pid_rusage(
            pid as libc::c_int,
            libc::RUSAGE_INFO_V4,
            info.as_mut_ptr().cast(),
        )
    };
    if rc != 0 {
        return None;
    }
    let info = unsafe { info.assume_init() };
    let bytes = info.ri_lifetime_max_phys_footprint as f64;
    if bytes <= 0.0 {
        return None;
    }
    let gib = bytes / (1024.0 * 1024.0 * 1024.0);
    Some((gib * 100.0).round() / 100.0)
}

#[cfg(not(target_os = "macos"))]
fn lifetime_peak_gib(_pid: u32) -> Option<f64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config_with(pairs: &[(&str, &str)]) -> crate::config::Config {
        let env: std::collections::HashMap<String, String> = pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect();
        crate::config::Config::from_env(&env).expect("config parses")
    }

    #[test]
    fn an_image_only_host_passes_no_chat_checkpoint() {
        let cfg = MlxcelConfig::from_config(&config_with(&[
            ("MLXCEL_CAPABILITIES", "image"),
            ("MLXCEL_IMAGE_MODEL", "/models/moss-compact"),
        ]))
        .expect("mlxcel config");
        assert_eq!(cfg.model_path, None, "image-only means no `-m`");
        assert_eq!(cfg.image_model.as_deref(), Some("/models/moss-compact"));
        assert_eq!(cfg.model_id, "/models/moss-compact");
        assert_eq!(cfg.capabilities, vec![Capability::Image]);
    }

    #[test]
    fn idle_state_tracks_phase_counters_and_wake_duration() {
        let state = Arc::new(IdleState::new());
        assert_eq!(state.snapshot().state, WorkerState::Running);
        assert_eq!(state.snapshot().parks_total, 0);
        assert!(!state.try_begin_park(Duration::from_secs(60)));

        assert!(state.try_begin_park(Duration::ZERO));
        assert_eq!(state.snapshot().state, WorkerState::Parking);
        assert_eq!(state.snapshot().parks_total, 0);

        assert!(state.transition(WorkerState::Parking, WorkerState::Parked));
        assert_eq!(state.snapshot().state, WorkerState::Parked);
        assert_eq!(state.snapshot().parks_total, 1);

        assert!(state.transition(WorkerState::Parked, WorkerState::Waking));
        assert_eq!(state.snapshot().state, WorkerState::Waking);
        assert_eq!(state.snapshot().wakes_total, 1);
        assert_eq!(state.snapshot().last_wake_seconds, None);

        state.startup_ready();
        let snapshot = state.snapshot();
        assert_eq!(snapshot.state, WorkerState::Running);
        assert_eq!(snapshot.parks_total, 1);
        assert_eq!(snapshot.wakes_total, 1);
        assert!(snapshot.last_wake_seconds.expect("wake duration") >= 0.0);
    }

    #[test]
    fn a_failed_wake_records_no_duration() {
        let state = Arc::new(IdleState::new());
        assert!(state.try_begin_park(Duration::ZERO));
        assert!(state.transition(WorkerState::Parking, WorkerState::Parked));
        assert!(state.transition(WorkerState::Parked, WorkerState::Waking));

        state.mark_running();
        let snapshot = state.snapshot();
        assert_eq!(snapshot.state, WorkerState::Running);
        assert_eq!(snapshot.wakes_total, 1);
        assert_eq!(snapshot.last_wake_seconds, None);
    }

    #[tokio::test]
    async fn an_in_flight_request_blocks_parking_and_wakes_activity_waiters() {
        let state = Arc::new(IdleState::new());
        let mut activity = state.activity_tx.subscribe();
        let guard = state.enter();
        assert_eq!(state.park_deadline(Duration::ZERO), None);
        assert!(!state.try_begin_park(Duration::ZERO));

        drop(guard);
        tokio::time::timeout(Duration::from_secs(1), activity.changed())
            .await
            .expect("request completion notifies the idle task")
            .expect("activity channel open");
        assert!(state.park_deadline(Duration::ZERO).is_some());
    }

    #[test]
    fn idle_knobs_flow_from_config_into_the_worker_config() {
        let cfg = MlxcelConfig::from_config(&config_with(&[
            ("MODELS", "mlx-community/Qwen3-4B"),
            ("MLXCEL_SLEEP_IDLE_SECS", "42"),
            ("MLXCEL_IDLE_PARK_SECS", "90"),
        ]))
        .expect("mlxcel config");
        assert_eq!(cfg.sleep_idle_secs, Some(42));
        assert_eq!(cfg.idle_park, Duration::from_secs(90));

        let cfg =
            MlxcelConfig::from_config(&config_with(&[("MODELS", "m")])).expect("mlxcel config");
        assert_eq!(cfg.sleep_idle_secs, None);
        assert_eq!(cfg.idle_park, Duration::ZERO);
    }

    #[test]
    fn a_chat_host_still_carries_its_model_path() {
        let cfg = MlxcelConfig::from_config(&config_with(&[("MODELS", "mlx-community/Qwen3-4B")]))
            .expect("mlxcel config");
        assert_eq!(cfg.model_path.as_deref(), Some("mlx-community/Qwen3-4B"));
        assert_eq!(cfg.image_model, None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn peak_memory_probe_reads_the_kernel_struct() {
        // A wrong argument shape here writes the whole struct over the stack
        // frame; this test is the regression gate for that (run it in
        // release too, where the overrun corrupted the return address).
        // A test process is tiny, so the GiB value rounds to 0.0; what matters
        // is that the call answers instead of overrunning the frame.
        let gib = lifetime_peak_gib(std::process::id())
            .expect("proc_pid_rusage must answer for this process");
        assert!(gib.is_finite() && gib >= 0.0, "unexpected footprint: {gib}");
    }

    #[test]
    fn alias_matches_the_python_registry() {
        assert_eq!(model_alias("mlx-community/AREX-2-6bit"), "arex-2-6b");
        assert_eq!(
            model_alias("mlx-community/Qwen3-4B-AWQ-270m-it-bf16"),
            "qwen3-4b-awq-270m"
        );
        assert_eq!(model_alias("mlx-community/Qwen3-1.7B-8bit"), "qwen3-1.7b");
        assert_eq!(model_alias("local-model"), "local-model");
    }

    fn request(params: GenerateParams) -> GenerateRequest {
        GenerateRequest {
            model: None,
            messages: vec![json!({"role": "user", "content": "hi"})],
            params,
        }
    }

    #[test]
    fn chat_body_maps_sampling_and_template_knobs() {
        let body = chat_body(
            &request(GenerateParams {
                max_tokens: Some(64),
                temperature: Some(0.7),
                top_p: Some(0.95),
                top_k: Some(20),
                min_p: Some(0.05),
                enable_thinking: Some(false),
                reasoning_effort: Some("low".to_owned()),
                tools: Some(vec![json!({"type": "function"})]),
                stop: Some(StopSequence::Multiple(vec!["\n\n".to_owned()])),
                ..GenerateParams::default()
            }),
            "mlx-community/AREX-2-6bit",
        );
        assert_eq!(body["model"], json!("mlx-community/AREX-2-6bit"));
        assert_eq!(body["stream"], json!(true));
        assert_eq!(body["stream_options"]["include_usage"], json!(true));
        assert_eq!(body["max_tokens"], json!(64));
        assert_eq!(body["temperature"], json!(0.7));
        assert_eq!(body["top_p"], json!(0.95));
        assert_eq!(body["top_k"], json!(20));
        assert_eq!(body["min_p"], json!(0.05));
        assert_eq!(body["stop"], json!(["\n\n"]));
        assert_eq!(body["tools"], json!([{"type": "function"}]));
        assert_eq!(
            body["chat_template_kwargs"]["enable_thinking"],
            json!(false)
        );
        assert_eq!(
            body["chat_template_kwargs"]["reasoning_effort"],
            json!("low")
        );
    }

    #[test]
    fn minicpm5_request_forwards_enable_thinking_without_harmony_knobs() {
        // MiniCPM5's template reads `enable_thinking` (boolean), like the
        // Qwen dialect: the server forwards it as a chat_template_kwarg and
        // adds nothing gpt-oss/Harmony-specific of its own.
        let body = chat_body(
            &request(GenerateParams {
                enable_thinking: Some(false),
                ..GenerateParams::default()
            }),
            "openbmb/MiniCPM5-15B-A2.5B-MLX",
        );
        assert_eq!(body["model"], json!("openbmb/MiniCPM5-15B-A2.5B-MLX"));
        assert_eq!(
            body["chat_template_kwargs"],
            json!({"enable_thinking": false})
        );
    }

    #[test]
    fn chat_body_omits_unset_knobs() {
        let body = chat_body(&request(GenerateParams::default()), "m");
        assert!(body.get("chat_template_kwargs").is_none());
        assert!(body.get("stop").is_none());
        assert!(body.get("tools").is_none());
        assert!(body.get("max_tokens").is_none());
    }

    #[test]
    fn usage_has_the_frozen_key_set_and_measured_timings() {
        let engine = json!({
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "prompt_tokens_details": {"cached_tokens": 40},
        });
        let usage = synth_usage(
            Some(&engine),
            Some(Duration::from_millis(1000)),
            Duration::from_millis(3000),
            7,
        );
        let keys: Vec<&String> = usage.as_object().expect("object").keys().collect();
        let mut sorted = keys.clone();
        sorted.sort();
        assert_eq!(
            sorted,
            vec![
                "completion_tokens",
                "completion_tokens_details",
                "completion_tps",
                "draft_acceptance",
                "prompt_tokens",
                "prompt_tokens_details",
                "prompt_tps",
                "total_ms",
                "total_tokens",
                "ttft_ms",
            ]
        );
        assert_eq!(usage["prompt_tokens"], json!(100));
        assert_eq!(usage["completion_tokens"], json!(50));
        assert_eq!(usage["total_tokens"], json!(150));
        assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], json!(40));
        assert_eq!(
            usage["completion_tokens_details"]["reasoning_tokens"],
            json!(7)
        );
        assert_eq!(usage["ttft_ms"], json!(1000.0));
        assert_eq!(usage["prompt_tps"], json!(100.0));
        assert_eq!(usage["completion_tps"], json!(25.0));
        assert_eq!(usage["total_ms"], json!(3000.0));
        assert_eq!(usage["draft_acceptance"], Value::Null);
    }

    #[test]
    fn usage_without_a_first_token_reports_nulls() {
        let usage = synth_usage(None, None, Duration::from_millis(5), 0);
        assert_eq!(usage["ttft_ms"], Value::Null);
        assert_eq!(usage["prompt_tps"], Value::Null);
        assert_eq!(usage["completion_tps"], Value::Null);
        assert_eq!(usage["total_ms"], json!(5.0));
        assert_eq!(usage["prompt_tokens"], json!(0));
    }

    #[test]
    fn the_clients_model_id_is_dropped_so_the_served_checkpoint_answers() {
        let out = strip_model_field(
            Capability::Embedding,
            Bytes::from_static(br#"{"model":"BAAI/bge-m3","input":["x"]}"#),
        );
        let value = serde_json::from_slice::<Value>(&out).expect("json");
        assert!(
            value.get("model").is_none(),
            "the engine picks its own model"
        );
        assert_eq!(value["input"], json!(["x"]), "everything else survives");

        let out = strip_model_field(
            Capability::Rerank,
            Bytes::from_static(br#"{"model":17,"query":"q","documents":["a"]}"#),
        );
        let value = serde_json::from_slice::<Value>(&out).expect("json");
        assert!(value.get("model").is_none(), "a non-string id goes too");
        assert_eq!(value["query"], json!("q"));
    }

    #[test]
    fn bodies_the_rule_cannot_apply_to_are_passed_through_untouched() {
        let raw = Bytes::from_static(b"not json");
        assert_eq!(
            strip_model_field(Capability::Embedding, raw.clone()),
            raw,
            "an unparsable body is the engine's to reject"
        );

        let array = Bytes::from_static(b"[1,2,3]");
        assert_eq!(
            strip_model_field(Capability::Embedding, array.clone()),
            array,
            "a non-object body has no model field"
        );

        let without = Bytes::from_static(br#"{"input":["x"]}"#);
        assert_eq!(
            strip_model_field(Capability::Embedding, without.clone()),
            without,
            "a body with no model field is already correct"
        );
    }

    #[test]
    fn a_failed_reload_zombie_is_detected_from_props() {
        let body = json!({
            "is_sleeping": false,
            "capabilities": {"generation": false},
        });
        let reason = generation_unavailable_reason(&body).expect("zombie must be detected");
        assert!(reason.contains("generation"), "unexpected reason: {reason}");
    }

    #[test]
    fn normal_running_and_sleeping_engines_are_not_flagged() {
        let awake = json!({
            "is_sleeping": false,
            "capabilities": {"generation": true},
        });
        assert!(generation_unavailable_reason(&awake).is_none());

        let sleeping = json!({
            "is_sleeping": true,
            "capabilities": {"generation": true},
        });
        assert!(
            generation_unavailable_reason(&sleeping).is_none(),
            "normal sleep keeps generation available"
        );

        let without_capabilities = json!({"is_sleeping": false});
        assert!(
            generation_unavailable_reason(&without_capabilities).is_none(),
            "an extension key the engine does not report is not evidence of a zombie"
        );
    }

    #[test]
    fn a_reload_error_indicator_fails_the_probe() {
        let nested = json!({
            "is_sleeping": true,
            "capabilities": {"generation": true, "reload_error": "model load failed"},
        });
        let reason = generation_unavailable_reason(&nested).expect("nested indicator flagged");
        assert!(
            reason.contains("reload_error"),
            "unexpected reason: {reason}"
        );

        let top_level = json!({
            "is_sleeping": false,
            "reload_failed": true,
            "capabilities": {"generation": true},
        });
        assert!(generation_unavailable_reason(&top_level).is_some());

        let cleared = json!({
            "is_sleeping": false,
            "reload_error": "",
            "reload_failed": false,
            "capabilities": {"generation": true},
        });
        assert!(
            generation_unavailable_reason(&cleared).is_none(),
            "an empty or false indicator is not a reload failure"
        );
    }

    #[test]
    fn only_chat_hosts_run_the_generation_probe() {
        let chat = MlxcelConfig::from_config(&config_with(&[("MODELS", "mlx-community/Qwen3-4B")]))
            .expect("mlxcel config");
        assert!(chat.is_chat_capable());

        let speech = MlxcelConfig::from_config(&config_with(&[
            ("MODELS", "tts-model"),
            ("MLXCEL_CAPABILITIES", "speech"),
        ]))
        .expect("mlxcel config");
        assert!(!speech.is_chat_capable());

        let image = MlxcelConfig::from_config(&config_with(&[
            ("MLXCEL_CAPABILITIES", "image"),
            ("MLXCEL_IMAGE_MODEL", "/models/moss-compact"),
        ]))
        .expect("mlxcel config");
        assert!(!image.is_chat_capable());
    }
}
