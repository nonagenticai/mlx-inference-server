//! Async media jobs: a Postgres-backed queue for long-running GPU work.
//!
//! The synchronous surface (`/v1/ocr`, `/v1/images/generations`,
//! `/v1/audio/speech`) stays, bounded by the host budgets; the same work can be
//! submitted as a job (`POST /v1/jobs`), which records the request in Postgres,
//! runs it on this host under a per-kind ceiling, and stores the HTTP answer
//! (status, content type, base64 body) for `GET /v1/jobs/{id}`.
//!
//! `input` is the request body of the host's synchronous route for that kind:
//! the `/v1/ocr` body (`ocr`), the `/v1/images/generations` body (`image`),
//! the `/v1/audio/speech` body (`input`) or the legacy `/api/tts/synthesize`
//! body (`text`) for `speech`. The licence gate is enforced at the job
//! surface: `POST`, `GET` and `DELETE` call `LicenceGate::authorise` before
//! touching a row (a host with the gate disabled admits every caller, as the
//! sync routes do), the job row stores the admitted tenant, and reads and
//! cancels are scoped to that tenant. Execution does not re-present a token.
//!
//! One host serves one capability on its only GPU slot, so one worker task
//! claims jobs sequentially. The row is the source of truth: a host restart
//! fails in-flight (`running`) jobs and the next claim picks up `queued` ones.
//! A dedicated database + role belongs to this service (one service = one DB =
//! one user); `JOBS_DATABASE_URL` names it. No URL disables the job surface.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use sqlx::Row;
use sqlx::postgres::{PgPool, PgPoolOptions};

use crate::error::ApiError;
use crate::http::{AppState, audio, capabilities, ocr, tts_compat};

/// Job kinds this server knows how to run.
pub const KIND_OCR: &str = "ocr";
pub const KIND_IMAGE: &str = "image";
pub const KIND_SPEECH: &str = "speech";

/// `JOBS_RETENTION_SECS` default: how long an ended job stays readable.
pub const DEFAULT_RETENTION_SECS: u64 = 3_600;
/// Per-kind job ceilings (`JOBS_TIMEOUT_<KIND>_SECS`).
pub const DEFAULT_TIMEOUT_OCR_SECS: u64 = 900;
pub const DEFAULT_TIMEOUT_IMAGE_SECS: u64 = 1_320;
pub const DEFAULT_TIMEOUT_SPEECH_SECS: u64 = 210;

/// Largest stored result body read back from a handler.
const MAX_RESULT_BYTES: usize = 128 * 1024 * 1024;
/// Longest stored error text.
const MAX_ERROR_CHARS: usize = 2_000;
/// How often the idle worker also sweeps expired rows.
const CLEANUP_EVERY: Duration = Duration::from_secs(30);
/// How often the idle loop refreshes the job metrics from the database.
const METRICS_REFRESH: Duration = Duration::from_secs(5);

/// Idempotent schema: the service owns its database.
const SCHEMA_SQL: &str = "\
CREATE TABLE IF NOT EXISTS async_job (
    id text PRIMARY KEY DEFAULT (gen_random_uuid()::text),
    kind text NOT NULL,
    status text NOT NULL CHECK (status IN ('queued','running','succeeded','failed','cancelled')),
    input text NOT NULL,
    result text,
    error text,
    tenant_id text NOT NULL DEFAULT '',
    cancel_requested boolean NOT NULL DEFAULT false,
    created_at bigint NOT NULL,
    started_at bigint,
    finished_at bigint,
    expires_at bigint
);
ALTER TABLE async_job ADD COLUMN IF NOT EXISTS tenant_id text NOT NULL DEFAULT '';
CREATE INDEX IF NOT EXISTS async_job_claim_idx ON async_job (status, kind, created_at);
";

/// A claimed job row.
#[derive(Debug, Clone)]
pub struct ClaimedJob {
    pub id: String,
    pub kind: String,
    pub input: String,
}

/// A job as the HTTP surface shows it.
#[derive(Debug, Clone)]
pub struct JobView {
    pub id: String,
    pub kind: String,
    pub status: String,
    pub result: Option<String>,
    pub error: Option<String>,
    pub cancel_requested: bool,
    pub created_at: i64,
    pub started_at: Option<i64>,
    pub finished_at: Option<i64>,
}

impl JobView {
    pub fn to_json(&self) -> Value {
        let result = self
            .result
            .as_deref()
            .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
            .unwrap_or(Value::Null);
        json!({
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "result": result,
            "error": self.error,
            "cancel_requested": self.cancel_requested,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        })
    }
}

/// One kind's job state as `/metrics` renders it. Queue gauges come from a
/// database snapshot; the outcome counters count jobs THIS process finished.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct JobKindMetrics {
    pub queued: u64,
    pub running: u64,
    /// Age in seconds of the oldest `queued` row (0 when the queue is empty).
    pub oldest_queued_seconds: f64,
    pub succeeded_total: u64,
    pub failed_total: u64,
    pub cancelled_total: u64,
}

/// Async-job gauges and counters per kind, rendered by `GET /metrics`.
#[derive(Debug, Default)]
pub struct JobMetrics {
    kinds: std::sync::Mutex<std::collections::BTreeMap<String, JobKindMetrics>>,
}

impl JobMetrics {
    fn lock(
        &self,
    ) -> std::sync::MutexGuard<'_, std::collections::BTreeMap<String, JobKindMetrics>> {
        self.kinds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Replace the queue gauges with one database snapshot, keeping the
    /// in-process outcome counters of every kind already seen.
    pub async fn refresh(&self, pool: &PgPool, kinds: &[String]) -> Result<(), sqlx::Error> {
        let now = now_secs();
        let rows = sqlx::query(
            "SELECT kind, status, count(*)::bigint AS n, min(created_at) AS oldest
               FROM async_job
              WHERE status IN ('queued', 'running')
              GROUP BY kind, status",
        )
        .fetch_all(pool)
        .await?;
        let mut fresh: std::collections::BTreeMap<String, JobKindMetrics> = kinds
            .iter()
            .cloned()
            .map(|k| (k, JobKindMetrics::default()))
            .collect();
        for row in rows {
            let kind: String = row.try_get("kind")?;
            let status: String = row.try_get("status")?;
            let count: i64 = row.try_get("n")?;
            let oldest: Option<i64> = row.try_get("oldest")?;
            let entry = fresh.entry(kind).or_default();
            match status.as_str() {
                "queued" => {
                    entry.queued = count.max(0) as u64;
                    entry.oldest_queued_seconds =
                        oldest.map(|at| (now - at).max(0) as f64).unwrap_or(0.0);
                }
                "running" => entry.running = count.max(0) as u64,
                _ => {}
            }
        }
        let mut inner = self.lock();
        for (kind, entry) in fresh.iter_mut() {
            if let Some(prev) = inner.get(kind) {
                entry.succeeded_total = prev.succeeded_total;
                entry.failed_total = prev.failed_total;
                entry.cancelled_total = prev.cancelled_total;
            }
        }
        *inner = fresh;
        Ok(())
    }

    /// Count one finished job by the status the row was stored with.
    fn record_outcome(&self, kind: &str, stored_status: &str) {
        let mut inner = self.lock();
        let entry = inner.entry(kind.to_owned()).or_default();
        match stored_status {
            "succeeded" => entry.succeeded_total += 1,
            "cancelled" => entry.cancelled_total += 1,
            _ => entry.failed_total += 1,
        }
    }

    /// A copy of every kind's current values for the `/metrics` renderer.
    pub fn snapshot(&self) -> Vec<(String, JobKindMetrics)> {
        self.lock()
            .iter()
            .map(|(kind, m)| (kind.clone(), m.clone()))
            .collect()
    }
}

/// The job subsystem: pool, kinds this host claims, and ceilings.
pub struct Jobs {
    pool: PgPool,
    kinds: Vec<String>,
    retention: Duration,
    timeouts: HashMap<String, Duration>,
    metrics: Arc<JobMetrics>,
}

/// Read `JOBS_DATABASE_URL`, `ASYNC_JOBS_KINDS`, `JOBS_RETENTION_SECS` and the
/// per-kind ceilings from the environment. `Ok(None)` when jobs are disabled
/// (no database URL or no kinds).
pub async fn connect_from_env() -> Result<Option<Jobs>, String> {
    let url = std::env::var("JOBS_DATABASE_URL")
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty());
    let Some(url) = url else {
        return Ok(None);
    };
    let kinds = kinds_from_env();
    if kinds.is_empty() {
        tracing::warn!(
            "JOBS_DATABASE_URL is set but ASYNC_JOBS_KINDS names no kind (ocr|image|speech); async jobs disabled"
        );
        return Ok(None);
    }
    let retention = Duration::from_secs(env_secs("JOBS_RETENTION_SECS", DEFAULT_RETENTION_SECS));
    let mut timeouts = HashMap::new();
    timeouts.insert(
        KIND_OCR.to_owned(),
        Duration::from_secs(env_secs("JOBS_TIMEOUT_OCR_SECS", DEFAULT_TIMEOUT_OCR_SECS)),
    );
    timeouts.insert(
        KIND_IMAGE.to_owned(),
        Duration::from_secs(env_secs(
            "JOBS_TIMEOUT_IMAGE_SECS",
            DEFAULT_TIMEOUT_IMAGE_SECS,
        )),
    );
    timeouts.insert(
        KIND_SPEECH.to_owned(),
        Duration::from_secs(env_secs(
            "JOBS_TIMEOUT_SPEECH_SECS",
            DEFAULT_TIMEOUT_SPEECH_SECS,
        )),
    );
    let pool = PgPoolOptions::new()
        .max_connections(4)
        .connect(&url)
        .await
        .map_err(|err| format!("JOBS_DATABASE_URL connect failed: {err}"))?;
    sqlx::raw_sql(SCHEMA_SQL)
        .execute(&pool)
        .await
        .map_err(|err| format!("async_job schema failed: {err}"))?;
    Ok(Some(Jobs {
        pool,
        kinds,
        retention,
        timeouts,
        metrics: Arc::new(JobMetrics::default()),
    }))
}

fn kinds_from_env() -> Vec<String> {
    let raw = std::env::var("ASYNC_JOBS_KINDS").unwrap_or_default();
    let mut kinds: Vec<String> = raw
        .split(',')
        .map(|k| k.trim().to_ascii_lowercase())
        .filter(|k| matches!(k.as_str(), KIND_OCR | KIND_IMAGE | KIND_SPEECH))
        .collect();
    kinds.sort();
    kinds.dedup();
    kinds
}

fn env_secs(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(default)
}

fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

impl Jobs {
    pub fn kinds(&self) -> &[String] {
        &self.kinds
    }

    pub fn metrics(&self) -> &Arc<JobMetrics> {
        &self.metrics
    }

    pub fn timeout_for(&self, kind: &str) -> Duration {
        self.timeouts
            .get(kind)
            .copied()
            .unwrap_or(Duration::from_secs(DEFAULT_TIMEOUT_SPEECH_SECS))
    }

    /// Fail rows a previous process left `running` (they cannot finish) and
    /// leave `queued` rows for the claim loop.
    pub async fn recover(&self) -> Result<u64, sqlx::Error> {
        let now = now_secs();
        let expires = now + self.retention.as_secs() as i64;
        let result = sqlx::query(
            "UPDATE async_job
                SET status = 'failed',
                    error = COALESCE(error, 'host restarted before the job finished'),
                    finished_at = $1,
                    expires_at = $2
              WHERE status = 'running'",
        )
        .bind(now)
        .bind(expires)
        .execute(&self.pool)
        .await?;
        Ok(result.rows_affected())
    }

    pub async fn cleanup(&self) -> Result<u64, sqlx::Error> {
        let result =
            sqlx::query("DELETE FROM async_job WHERE expires_at IS NOT NULL AND expires_at < $1")
                .bind(now_secs())
                .execute(&self.pool)
                .await?;
        Ok(result.rows_affected())
    }

    pub async fn enqueue(
        &self,
        kind: &str,
        input: &str,
        tenant_id: &str,
    ) -> Result<String, sqlx::Error> {
        let now = now_secs();
        let row = sqlx::query(
            "INSERT INTO async_job (kind, input, status, created_at, tenant_id)
             VALUES ($1, $2, 'queued', $3, $4)
             RETURNING id",
        )
        .bind(kind)
        .bind(input)
        .bind(now)
        .bind(tenant_id)
        .fetch_one(&self.pool)
        .await?;
        row.try_get::<String, _>("id")
    }

    /// Read one job as `tenant_id` sees it: a row created by another tenant is
    /// indistinguishable from one that does not exist.
    pub async fn get(&self, id: &str, tenant_id: &str) -> Result<Option<JobView>, sqlx::Error> {
        let row = sqlx::query(
            "SELECT id, kind, status, result, error, cancel_requested,
                    created_at, started_at, finished_at
               FROM async_job
              WHERE id = $1 AND tenant_id = $2
                AND (expires_at IS NULL OR expires_at >= $3)",
        )
        .bind(id)
        .bind(tenant_id)
        .bind(now_secs())
        .fetch_optional(&self.pool)
        .await?;
        Ok(match row {
            Some(row) => Some(JobView {
                id: row.try_get("id")?,
                kind: row.try_get("kind")?,
                status: row.try_get("status")?,
                result: row.try_get("result")?,
                error: row.try_get("error")?,
                cancel_requested: row.try_get("cancel_requested")?,
                created_at: row.try_get("created_at")?,
                started_at: row.try_get("started_at")?,
                finished_at: row.try_get("finished_at")?,
            }),
            None => None,
        })
    }

    /// Cancel a queued job, or flag a running one for its worker to discard.
    /// Returns the job's view after the attempt (`None` when unknown, expired
    /// or owned by another tenant).
    pub async fn cancel(&self, id: &str, tenant_id: &str) -> Result<Option<JobView>, sqlx::Error> {
        let now = now_secs();
        let expires = now + self.retention.as_secs() as i64;
        sqlx::query(
            "UPDATE async_job
                SET status = 'cancelled', finished_at = $2, expires_at = $3
              WHERE id = $1 AND tenant_id = $4 AND status = 'queued'",
        )
        .bind(id)
        .bind(now)
        .bind(expires)
        .bind(tenant_id)
        .execute(&self.pool)
        .await?;
        sqlx::query(
            "UPDATE async_job SET cancel_requested = true
              WHERE id = $1 AND tenant_id = $2 AND status = 'running'",
        )
        .bind(id)
        .bind(tenant_id)
        .execute(&self.pool)
        .await?;
        self.get(id, tenant_id).await
    }

    /// Claim the oldest queued job of a configured kind, marking it running.
    pub async fn claim(&self) -> Result<Option<ClaimedJob>, sqlx::Error> {
        let row = sqlx::query(
            "UPDATE async_job
                SET status = 'running', started_at = $1
              WHERE id = (
                    SELECT id FROM async_job
                     WHERE status = 'queued' AND kind = ANY($2)
                     ORDER BY created_at
                     LIMIT 1
                     FOR UPDATE SKIP LOCKED
              )
             RETURNING id, kind, input",
        )
        .bind(now_secs())
        .bind(&self.kinds)
        .fetch_optional(&self.pool)
        .await?;
        Ok(match row {
            Some(row) => Some(ClaimedJob {
                id: row.try_get("id")?,
                kind: row.try_get("kind")?,
                input: row.try_get("input")?,
            }),
            None => None,
        })
    }

    /// Record the terminal state of a running job. A job the caller cancelled
    /// while it ran is stored `cancelled`, never as a success.
    pub async fn finish(
        &self,
        id: &str,
        status: &str,
        result: Option<&str>,
        error: Option<&str>,
    ) -> Result<Option<String>, sqlx::Error> {
        let now = now_secs();
        let expires = now + self.retention.as_secs() as i64;
        let row = sqlx::query(
            "UPDATE async_job
                SET status = CASE WHEN cancel_requested THEN 'cancelled' ELSE $2 END,
                    result = CASE WHEN cancel_requested THEN NULL ELSE $3 END,
                    error = CASE WHEN cancel_requested THEN 'cancelled by caller' ELSE $4 END,
                    finished_at = $5,
                    expires_at = $6
              WHERE id = $1 AND status = 'running'
             RETURNING status",
        )
        .bind(id)
        .bind(status)
        .bind(result)
        .bind(error)
        .bind(now)
        .bind(expires)
        .fetch_optional(&self.pool)
        .await?;
        Ok(match row {
            Some(row) => Some(row.try_get("status")?),
            None => None,
        })
    }

    /// Finish a job and count its stored outcome for `/metrics`.
    async fn record_finish(
        &self,
        job: &ClaimedJob,
        status: &str,
        result: Option<&str>,
        error: Option<&str>,
        context: &str,
    ) {
        match self.finish(&job.id, status, result, error).await {
            Ok(Some(stored)) => self.metrics.record_outcome(&job.kind, &stored),
            Ok(None) => {}
            Err(err) => tracing::error!(job = %job.id, error = %err, "{context}"),
        }
    }

    /// Run one claimed job under its kind's ceiling, call the same handler the
    /// synchronous route uses, and store the outcome.
    pub async fn run_claimed(self: &Arc<Self>, app: &AppState, job: ClaimedJob) {
        let timeout = self.timeout_for(&job.kind);
        let outcome = tokio::time::timeout(timeout, execute(app, &job.kind, &job.input)).await;
        match outcome {
            Err(_) => {
                let message = format!("job_timeout: did not finish within {timeout:?}");
                self.record_finish(
                    &job,
                    "failed",
                    None,
                    Some(&message),
                    "recording job timeout failed",
                )
                .await;
            }
            Ok(Err(message)) => {
                self.record_finish(
                    &job,
                    "failed",
                    None,
                    Some(&message),
                    "recording job failure failed",
                )
                .await;
            }
            Ok(Ok((status, content_type, body))) => {
                let encoded = STANDARD.encode(&body);
                let result = json!({
                    "status": status.as_u16(),
                    "content_type": content_type,
                    "body_base64": encoded,
                })
                .to_string();
                if status.is_success() {
                    self.record_finish(
                        &job,
                        "succeeded",
                        Some(&result),
                        None,
                        "recording job success failed",
                    )
                    .await;
                } else {
                    let text: String = String::from_utf8_lossy(&body)
                        .chars()
                        .take(MAX_ERROR_CHARS)
                        .collect();
                    let error = format!("HTTP {}: {text}", status.as_u16());
                    self.record_finish(
                        &job,
                        "failed",
                        Some(&result),
                        Some(&error),
                        "recording job failure failed",
                    )
                    .await;
                }
            }
        }
    }
}

/// Call the synchronous handler for `kind` and collect its answer.
#[allow(clippy::result_large_err)]
async fn execute(
    app: &AppState,
    kind: &str,
    input: &str,
) -> Result<(StatusCode, Option<String>, Bytes), String> {
    let response: Response = match kind {
        KIND_OCR => match ocr::run(app, input.as_bytes()).await {
            Ok(response) => response,
            Err(err) => err.into_response(),
        },
        KIND_IMAGE => {
            // The image handler forwards the request Content-Type to the engine
            // sidecar; a job has no caller headers, so name JSON explicitly.
            let mut headers = HeaderMap::new();
            headers.insert(
                header::CONTENT_TYPE,
                "application/json".parse().expect("static header"),
            );
            // The token was checked when the job was submitted.
            capabilities::image_generations_after_auth(
                app.clone(),
                headers,
                Bytes::from(input.to_owned()),
            )
            .await
        }
        KIND_SPEECH => speech_job(app, input).await,
        other => return Err(format!("unsupported job kind: {other}")),
    };
    let status = response.status();
    let content_type = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let bytes = axum::body::to_bytes(response.into_body(), MAX_RESULT_BYTES)
        .await
        .map_err(|err| format!("reading the job result failed: {err}"))?;
    Ok((status, content_type, bytes))
}

/// A speech job's input is the sync body of whichever speech dialect the
/// caller uses: `{input, voice, …}` for `/v1/audio/speech`, or `{text, voice,
/// …}` for the legacy narration contract `/api/tts/synthesize` (which answers
/// the JSON envelope carrying `audio_base64`, the shape the narration callers
/// read). The licence token was checked when the job was submitted, so the
/// work runs without re-presenting it.
async fn speech_job(app: &AppState, input: &str) -> Response {
    let value: Value = match serde_json::from_str(input) {
        Ok(value) => value,
        Err(err) => {
            return ApiError::invalid_request(format!("invalid speech job input: {err}"))
                .into_response();
        }
    };
    if value.get("input").is_some() {
        // The engine request forwards the caller's Content-Type to the engine
        // sidecar; a job has no caller headers, so name JSON explicitly.
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            "application/json".parse().expect("static header"),
        );
        audio::speech_after_auth(app.clone(), &headers, Bytes::from(input.to_owned())).await
    } else if value.get("text").is_some() {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            "application/json".parse().expect("static header"),
        );
        headers.insert(
            header::ACCEPT,
            "application/json".parse().expect("static header"),
        );
        tts_compat::synthesize_compat_after_auth(
            app.clone(),
            &headers,
            Bytes::from(input.to_owned()),
        )
        .await
    } else {
        ApiError::invalid_request(
            "speech job input must be a /v1/audio/speech body (input) or a /api/tts/synthesize body (text)",
        )
        .into_response()
    }
}

/// Start the job worker for this process. A no-op when jobs are disabled.
pub fn start(app: AppState) {
    let Some(jobs) = app.jobs.clone() else {
        return;
    };
    tokio::spawn(async move {
        if let Err(err) = jobs.recover().await {
            tracing::error!(error = %err, "async job recovery failed");
        }
        if let Err(err) = jobs.metrics.refresh(&jobs.pool, &jobs.kinds).await {
            tracing::warn!(error = %err, "async job metrics refresh failed");
        }
        let mut last_cleanup = std::time::Instant::now();
        let mut last_metrics = std::time::Instant::now();
        loop {
            if last_metrics.elapsed() >= METRICS_REFRESH {
                last_metrics = std::time::Instant::now();
                if let Err(err) = jobs.metrics.refresh(&jobs.pool, &jobs.kinds).await {
                    tracing::warn!(error = %err, "async job metrics refresh failed");
                }
            }
            match jobs.claim().await {
                Ok(Some(job)) => {
                    // The claim flipped queued -> running: refresh the gauges so
                    // a long job's `running` state shows while it runs.
                    if let Err(err) = jobs.metrics.refresh(&jobs.pool, &jobs.kinds).await {
                        tracing::warn!(error = %err, "async job metrics refresh failed");
                    }
                    jobs.run_claimed(&app, job).await;
                    if let Err(err) = jobs.metrics.refresh(&jobs.pool, &jobs.kinds).await {
                        tracing::warn!(error = %err, "async job metrics refresh failed");
                    }
                    last_metrics = std::time::Instant::now();
                }
                Ok(None) => {
                    if last_cleanup.elapsed() >= CLEANUP_EVERY {
                        last_cleanup = std::time::Instant::now();
                        if let Err(err) = jobs.cleanup().await {
                            tracing::warn!(error = %err, "async job cleanup failed");
                        }
                    }
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
                Err(err) => {
                    tracing::warn!(error = %err, "async job claim failed");
                    tokio::time::sleep(Duration::from_secs(1)).await;
                }
            }
        }
    });
}

/// Refuse the job surface on a host where the licence gate is not armed:
/// every job row is scoped to the licence's tenant, and only the armed gate
/// can prove one. Unarmed, a job would be written with an empty tenant and
/// read back by any caller — the hole mlx-inference-server#32 closed. Fail
/// closed instead.
fn unarmed_host() -> Response {
    ApiError::service_unavailable(
        "async jobs require the licence gate (W2V_LICENSE_GATE_ENABLED) on this host",
    )
    .with_code("license_unavailable")
    .into_response()
}

/// `POST /v1/jobs` — queue one job. Body: `{"kind": "<kind>", "input": {...}}`.
///
/// The licence gate runs before the row is written: an entitled caller's
/// tenant is stored with the job; a host with the gate disabled admits every
/// caller (tenant `""`), exactly like its sync routes.
pub async fn create(State(app): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let Some(jobs) = app.jobs.clone() else {
        return ApiError::service_unavailable("Async jobs are not configured on this host")
            .with_code("jobs_not_configured")
            .into_response();
    };
    if !app.licence.enabled() {
        return unarmed_host();
    }
    let identity = match app.licence.authorise(&headers).await {
        Ok(identity) => identity,
        Err(refusal) => return refusal,
    };
    let request: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(err) => {
            return ApiError::invalid_request(format!("invalid JSON body: {err}")).into_response();
        }
    };
    let kind = request
        .get("kind")
        .and_then(Value::as_str)
        .map(|k| k.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if !jobs.kinds().iter().any(|k| k == &kind) {
        return ApiError::invalid_request(format!(
            "kind must be one of this host's async job kinds: {}",
            jobs.kinds().join(", ")
        ))
        .with_code("invalid_kind")
        .with_param("kind")
        .into_response();
    }
    let input = match request.get("input") {
        Some(input) => input.clone(),
        None => {
            return ApiError::invalid_request("input is required")
                .with_code("invalid_input")
                .with_param("input")
                .into_response();
        }
    };
    let input_json = serde_json::to_string(&input).unwrap_or_else(|_| "null".to_owned());
    match jobs.enqueue(&kind, &input_json, &identity.tenant_id).await {
        Ok(id) => (
            StatusCode::ACCEPTED,
            axum::Json(json!({ "id": id, "kind": kind, "status": "queued" })),
        )
            .into_response(),
        Err(err) => {
            tracing::error!(error = %err, "enqueueing async job failed");
            ApiError::internal("the job could not be queued").into_response()
        }
    }
}

/// `GET /v1/jobs/{id}` — scoped to the admitted tenant.
pub async fn get(
    State(app): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    let Some(jobs) = app.jobs.clone() else {
        return ApiError::service_unavailable("Async jobs are not configured on this host")
            .with_code("jobs_not_configured")
            .into_response();
    };
    if !app.licence.enabled() {
        return unarmed_host();
    }
    let identity = match app.licence.authorise(&headers).await {
        Ok(identity) => identity,
        Err(refusal) => return refusal,
    };
    match jobs.get(&id, &identity.tenant_id).await {
        Ok(Some(view)) => axum::Json(view.to_json()).into_response(),
        Ok(None) => ApiError::not_found("no such job, or it has expired").into_response(),
        Err(err) => {
            tracing::error!(error = %err, "reading async job failed");
            ApiError::internal("the job could not be read").into_response()
        }
    }
}

/// `DELETE /v1/jobs/{id}` — cancel a queued job or flag a running one; scoped
/// to the admitted tenant.
pub async fn cancel(
    State(app): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    let Some(jobs) = app.jobs.clone() else {
        return ApiError::service_unavailable("Async jobs are not configured on this host")
            .with_code("jobs_not_configured")
            .into_response();
    };
    if !app.licence.enabled() {
        return unarmed_host();
    }
    let identity = match app.licence.authorise(&headers).await {
        Ok(identity) => identity,
        Err(refusal) => return refusal,
    };
    match jobs.cancel(&id, &identity.tenant_id).await {
        Ok(Some(view)) => axum::Json(view.to_json()).into_response(),
        Ok(None) => ApiError::not_found("no such job, or it has expired").into_response(),
        Err(err) => {
            tracing::error!(error = %err, "cancelling async job failed");
            ApiError::internal("the job could not be cancelled").into_response()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::capability::Capability;
    use crate::config::Config;
    use crate::http::audio::{WavFormat, build_wav};
    use crate::licence::{LicenceConfig, LicenceGate};
    use crate::worker::{EngineRequest, EngineResponse, Worker, WorkerError, WorkerStatus};

    const SAMPLES: usize = 240;

    struct SpeechWorker {
        calls: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl Worker for SpeechWorker {
        async fn models(&self) -> Result<Vec<crate::worker::ModelRecord>, WorkerError> {
            Ok(Vec::new())
        }
        async fn generate(
            &self,
            _req: crate::worker::GenerateRequest,
        ) -> Result<crate::worker::GenerateStream, WorkerError> {
            Err(WorkerError::Unavailable("not a chat worker".to_owned()))
        }
        fn capabilities(&self) -> &[Capability] {
            &[Capability::Speech, Capability::Image]
        }
        async fn ping(&self) -> Result<(), WorkerError> {
            Ok(())
        }
        fn status(&self) -> WorkerStatus {
            WorkerStatus::Up
        }
        async fn forward(
            &self,
            capability: Capability,
            request: EngineRequest,
        ) -> Result<EngineResponse, WorkerError> {
            assert!(matches!(capability, Capability::Speech | Capability::Image));
            assert_eq!(
                request.content_type.as_deref(),
                Some("application/json"),
                "the engine sidecar needs the JSON content type"
            );
            self.calls.fetch_add(1, Ordering::SeqCst);
            if capability == Capability::Image {
                return Ok(EngineResponse {
                    status: 200,
                    content_type: Some("application/json".to_owned()),
                    body: Bytes::from_static(br#"{"data":[{"b64_json":"AAAA"}]}"#),
                });
            }
            Ok(EngineResponse {
                status: 200,
                content_type: Some("audio/wav".to_owned()),
                body: Bytes::from(build_wav(
                    WavFormat {
                        channels: 1,
                        sample_rate: 24_000,
                        bits_per_sample: 16,
                    },
                    &vec![0u8; SAMPLES * 2],
                )),
            })
        }
        async fn forward_batch(
            &self,
            capability: Capability,
            requests: Vec<EngineRequest>,
        ) -> Result<Vec<EngineResponse>, WorkerError> {
            let mut out = Vec::with_capacity(requests.len());
            for request in requests {
                out.push(self.forward(capability, request).await?);
            }
            Ok(out)
        }
    }

    struct PassthroughMasterer;

    impl crate::audio::premaster::Masterer for PassthroughMasterer {
        fn master(
            &self,
            wav: &[u8],
            _sample_rate: u32,
            _target_lufs: f64,
        ) -> crate::audio::premaster::MasteredAudio {
            crate::audio::premaster::MasteredAudio {
                wav: wav.to_vec(),
                lufs: Some(-18.0),
                true_peak: Some(-1.5),
                degraded: None,
            }
        }
    }

    /// A speech host with the licence gate ARMED, exactly like the live TTS
    /// host: an anonymous sync request is refused, while a job executes.
    fn armed_state(worker: Arc<SpeechWorker>) -> AppState {
        let mut config = Config::from_env(&std::collections::HashMap::new()).expect("defaults");
        config.auth_enabled = false;
        let mut state = AppState::with_masterer(config, worker, Arc::new(PassthroughMasterer));
        state.licence = Arc::new(LicenceGate::new(LicenceConfig::for_test(
            "http://127.0.0.1:1/introspect".to_owned(),
            "http://127.0.0.1:1".to_owned(),
        )));
        state
    }

    #[tokio::test]
    async fn a_legacy_speech_job_answers_the_json_envelope_on_an_armed_host() {
        let worker = Arc::new(SpeechWorker {
            calls: AtomicUsize::new(0),
        });
        let state = armed_state(worker.clone());
        assert!(
            state.licence.authorise(&HeaderMap::new()).await.is_err(),
            "the armed gate must refuse an anonymous sync request"
        );
        let (status, content_type, body) =
            execute(&state, KIND_SPEECH, r#"{"text":"Hello there."}"#)
                .await
                .expect("speech job executes");
        assert_eq!(status, StatusCode::OK);
        assert_eq!(content_type.as_deref(), Some("application/json"));
        let envelope: Value = serde_json::from_slice(&body).expect("json envelope");
        assert!(
            envelope["audio_base64"]
                .as_str()
                .is_some_and(|encoded| !encoded.is_empty()),
            "the narration envelope carries audio_base64"
        );
        assert!(worker.calls.load(Ordering::SeqCst) >= 1);
    }

    #[tokio::test]
    async fn an_openai_speech_job_answers_wav_on_an_armed_host() {
        let worker = Arc::new(SpeechWorker {
            calls: AtomicUsize::new(0),
        });
        let state = armed_state(worker.clone());
        let (status, content_type, body) = execute(
            &state,
            KIND_SPEECH,
            r#"{"input":"Hello there.","voice":"af_heart"}"#,
        )
        .await
        .expect("speech job executes");
        assert_eq!(status, StatusCode::OK);
        assert_eq!(content_type.as_deref(), Some("audio/wav"));
        assert!(body.starts_with(b"RIFF"));
        assert_eq!(worker.calls.load(Ordering::SeqCst), 1);
    }

    /// IMGAUTH-5: the armed gate is not asked again when an admitted job runs.
    #[tokio::test]
    async fn an_image_job_answers_with_the_json_content_type_on_the_engine() {
        let worker = Arc::new(SpeechWorker {
            calls: AtomicUsize::new(0),
        });
        let state = armed_state(worker.clone());
        let (status, content_type, body) = execute(&state, KIND_IMAGE, r#"{"prompt":"a wave"}"#)
            .await
            .expect("image job executes");
        assert_eq!(status, StatusCode::OK);
        assert_eq!(content_type.as_deref(), Some("application/json"));
        let answer: Value = serde_json::from_slice(&body).expect("image json");
        assert!(answer["data"][0]["b64_json"].is_string());
        assert_eq!(worker.calls.load(Ordering::SeqCst), 1);
    }

    /// The DB-backed fixture: `JOBS_TEST_DATABASE_URL` names the Postgres the
    /// tenant-scoping tests run against. In CI it is required (a missing URL
    /// must not read as a green skip); a bare local `cargo test` without a
    /// database skips and says so.
    async fn test_jobs() -> Option<Jobs> {
        // The two DB tests run in parallel in one test binary; concurrent `CREATE TABLE IF
        // NOT EXISTS` races in Postgres (pg_type_typname_nsp_index), so the schema is applied
        // exactly once, behind a cell the tests await.
        static SCHEMA_READY: tokio::sync::OnceCell<()> = tokio::sync::OnceCell::const_new();
        let url = match std::env::var("JOBS_TEST_DATABASE_URL") {
            Ok(url) if !url.trim().is_empty() => url,
            _ => {
                assert!(
                    std::env::var_os("CI").is_none(),
                    "JOBS_TEST_DATABASE_URL must be set in CI (the tenant-scoping tests need Postgres)"
                );
                eprintln!("skipping DB-backed jobs tests: JOBS_TEST_DATABASE_URL is unset");
                return None;
            }
        };
        let pool = PgPoolOptions::new()
            .max_connections(2)
            .connect(&url)
            .await
            .expect("connect the test database");
        SCHEMA_READY
            .get_or_init(|| async {
                sqlx::raw_sql(SCHEMA_SQL)
                    .execute(&pool)
                    .await
                    .expect("apply the async_job schema");
            })
            .await;
        Some(Jobs {
            pool,
            kinds: vec![KIND_SPEECH.to_owned()],
            retention: Duration::from_secs(3600),
            timeouts: HashMap::from([(KIND_SPEECH.to_owned(), Duration::from_secs(30))]),
            metrics: Arc::new(JobMetrics::default()),
        })
    }

    fn licence_headers(token: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-tenant-id",
            format!("Bearer {token}").parse().expect("header value"),
        );
        headers
    }

    /// The edge shape: the licence credential in `Authorization` beside a bare
    /// `X-Tenant-Id` tenant claim (ext-authz injects it from the same licence).
    fn claimed_headers(token: &str, claim: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            "authorization",
            format!("Bearer {token}").parse().expect("header value"),
        );
        headers.insert("x-tenant-id", claim.parse().expect("header value"));
        headers
    }

    /// A licence introspection stub that maps each token to a tenant.
    async fn licence_stub() -> String {
        let app = axum::Router::new().route(
            "/license/introspect",
            axum::routing::post(|axum::Json(body): axum::Json<Value>| async move {
                let token = body["token"].as_str().unwrap_or_default();
                let tenant = match token {
                    "tok-a" => "tenant-a",
                    "tok-b" => "tenant-b",
                    _ => {
                        return axum::Json(json!({
                            "active": false,
                            "tenant_id": null,
                            "reason": "token_not_found"
                        }));
                    }
                };
                axum::Json(json!({
                    "active": true,
                    "tenant_id": tenant,
                    "status": "active",
                    "app": { "key": "speech" },
                    "expires_at": "2099-01-01T00:00:00Z"
                }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind the licence stub");
        let addr = listener.local_addr().expect("stub addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    async fn response_status_and_json(response: Response) -> (StatusCode, Value) {
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .expect("response body");
        let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, value)
    }

    /// Await a handler future and read its status and JSON body.
    async fn call(future: impl std::future::Future<Output = Response>) -> (StatusCode, Value) {
        response_status_and_json(future.await).await
    }

    #[tokio::test]
    async fn jobs_are_scoped_to_the_admitted_tenant() {
        let Some(jobs) = test_jobs().await else {
            return;
        };
        sqlx::query("DELETE FROM async_job WHERE tenant_id IN ('tenant-a', 'tenant-b')")
            .execute(&jobs.pool)
            .await
            .expect("clean the test rows");
        let worker = Arc::new(SpeechWorker {
            calls: AtomicUsize::new(0),
        });
        let mut state = armed_state(worker);
        let base = licence_stub().await;
        state.licence = Arc::new(LicenceGate::new(LicenceConfig::for_test(
            format!("{base}/license/introspect"),
            format!("{base}/licenses/active"),
        )));
        state.jobs = Some(Arc::new(jobs));
        let body = Bytes::from_static(br#"{"kind":"speech","input":{"text":"hello"}}"#);

        let (status, _) = call(create(State(state.clone()), HeaderMap::new(), body.clone())).await;
        assert_eq!(
            status,
            StatusCode::UNAUTHORIZED,
            "an armed host refuses an anonymous create before any row is written"
        );
        // IMGAUTH-4: the job surface is one gate for every kind.
        let (status, _) = call(create(
            State(state.clone()),
            licence_headers("tok-unknown"),
            body.clone(),
        ))
        .await;
        assert_eq!(
            status,
            StatusCode::UNAUTHORIZED,
            "an armed host refuses an unknown token"
        );

        let (status, created) = call(create(
            State(state.clone()),
            licence_headers("tok-a"),
            body.clone(),
        ))
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{created}");
        let id = created["id"].as_str().expect("the job id").to_owned();

        let (status, view) = call(get(
            State(state.clone()),
            licence_headers("tok-a"),
            Path(id.clone()),
        ))
        .await;
        assert_eq!(status, StatusCode::OK, "{view}");
        assert_eq!(view["status"], "queued");

        let (status, _) = call(get(
            State(state.clone()),
            licence_headers("tok-b"),
            Path(id.clone()),
        ))
        .await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "another tenant cannot read the job"
        );
        let (status, _) = call(cancel(
            State(state.clone()),
            licence_headers("tok-b"),
            Path(id.clone()),
        ))
        .await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "another tenant cannot cancel the job"
        );
        let (status, view) = call(get(
            State(state.clone()),
            licence_headers("tok-a"),
            Path(id.clone()),
        ))
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            view["status"], "queued",
            "the foreign cancel changed nothing"
        );

        let (status, _) = call(get(
            State(state.clone()),
            HeaderMap::new(),
            Path(id.clone()),
        ))
        .await;
        assert_eq!(
            status,
            StatusCode::UNAUTHORIZED,
            "an anonymous read is refused on an armed host"
        );

        // A bare X-Tenant-Id header is a claim, not a credential: beside the
        // credential it may only repeat the licence's own tenant.
        let claimed_other = claimed_headers("tok-a", "tenant-b");
        let (status, body) = call(get(State(state.clone()), claimed_other, Path(id.clone()))).await;
        assert_eq!(
            status,
            StatusCode::FORBIDDEN,
            "a bare claim naming another tenant is refused: {body}"
        );
        assert!(
            body["error"]["code"]
                .as_str()
                .unwrap_or_default()
                .contains("tenant_mismatch"),
            "the refusal names tenant_mismatch: {body}"
        );
        let claimed_own = claimed_headers("tok-a", "tenant-a");
        let (status, view) = call(get(State(state.clone()), claimed_own, Path(id.clone()))).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "a bare claim repeating the licence's tenant is admitted: {view}"
        );
        assert_eq!(view["id"], id);

        let (status, view) = call(cancel(
            State(state.clone()),
            licence_headers("tok-a"),
            Path(id.clone()),
        ))
        .await;
        assert_eq!(status, StatusCode::OK, "{view}");
        assert_eq!(view["status"], "cancelled");
    }

    #[tokio::test]
    async fn job_metrics_snapshot_the_queue_and_count_outcomes() {
        let Some(jobs) = test_jobs().await else {
            return;
        };
        sqlx::query("DELETE FROM async_job WHERE tenant_id = 'metrics-test'")
            .execute(&jobs.pool)
            .await
            .expect("clean the test rows");
        let id = jobs
            .enqueue(KIND_SPEECH, "{}", "metrics-test")
            .await
            .expect("enqueue a queued row");
        jobs.metrics
            .refresh(&jobs.pool, &jobs.kinds)
            .await
            .expect("refresh the job metrics");
        let snapshot = jobs.metrics.snapshot();
        let speech = snapshot
            .iter()
            .find(|(kind, _)| kind == KIND_SPEECH)
            .map(|(_, m)| m.clone())
            .expect("the host's kind is in the snapshot");
        assert!(speech.queued >= 1, "the queued row is counted: {speech:?}");
        assert!(
            speech.oldest_queued_seconds >= 0.0,
            "the oldest queued age is a real age"
        );
        // A bare future row so the finished counters can be asserted exactly on
        // a fresh metrics cell, independent of other tests' writes.
        let fresh = JobMetrics::default();
        fresh.record_outcome(KIND_SPEECH, "succeeded");
        fresh.record_outcome(KIND_SPEECH, "failed");
        fresh.record_outcome(KIND_SPEECH, "cancelled");
        let m = fresh.snapshot().remove(0).1;
        assert_eq!(
            (m.succeeded_total, m.failed_total, m.cancelled_total),
            (1, 1, 1)
        );
        sqlx::query("DELETE FROM async_job WHERE id = $1")
            .bind(&id)
            .execute(&jobs.pool)
            .await
            .expect("clean up the test row");
    }

    #[tokio::test]
    async fn an_unarmed_host_refuses_every_job_route() {
        let Some(jobs) = test_jobs().await else {
            return;
        };
        sqlx::query("DELETE FROM async_job WHERE tenant_id = ''")
            .execute(&jobs.pool)
            .await
            .expect("clean the test rows");
        let worker = Arc::new(SpeechWorker {
            calls: AtomicUsize::new(0),
        });
        let mut config = Config::from_env(&std::collections::HashMap::new()).expect("defaults");
        config.auth_enabled = false;
        let mut state = AppState::with_masterer(config, worker, Arc::new(PassthroughMasterer));
        state.licence = Arc::new(LicenceGate::new(LicenceConfig::disabled()));
        state.jobs = Some(Arc::new(jobs));
        let body = Bytes::from_static(br#"{"kind":"speech","input":{"text":"hello"}}"#);

        // The gate is off, so no licence — and therefore no tenant — can be
        // proven: the job surface fails closed instead of writing a row with
        // tenant "" that every caller could read.
        let (status, refused) = call(create(State(state.clone()), HeaderMap::new(), body)).await;
        assert_eq!(
            status,
            StatusCode::SERVICE_UNAVAILABLE,
            "an unarmed host refuses job creation: {refused}"
        );
        let (status, _) = call(get(
            State(state.clone()),
            licence_headers("tok-a"),
            Path("00000000-0000-0000-0000-000000000000".to_owned()),
        ))
        .await;
        assert_eq!(
            status,
            StatusCode::SERVICE_UNAVAILABLE,
            "an unarmed host refuses job reads"
        );
        let (status, _) = call(cancel(
            State(state.clone()),
            licence_headers("tok-a"),
            Path("00000000-0000-0000-0000-000000000000".to_owned()),
        ))
        .await;
        assert_eq!(
            status,
            StatusCode::SERVICE_UNAVAILABLE,
            "an unarmed host refuses job cancels"
        );
        let pool = &state.jobs.as_ref().expect("jobs").pool;
        let rows: i64 = sqlx::query_scalar("SELECT count(*) FROM async_job WHERE tenant_id = ''")
            .fetch_one(pool)
            .await
            .expect("count empty-tenant rows");
        assert_eq!(rows, 0, "an unarmed host never writes an ownerless row");
    }

    #[tokio::test]
    async fn a_speech_job_input_naming_neither_dialect_is_a_400() {
        let worker = Arc::new(SpeechWorker {
            calls: AtomicUsize::new(0),
        });
        let state = armed_state(worker.clone());
        let (status, _, body) = execute(&state, KIND_SPEECH, r#"{"voice":"af_heart"}"#)
            .await
            .expect("speech job executes");
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let error: Value = serde_json::from_slice(&body).expect("error json");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("/v1/audio/speech")
        );
        assert_eq!(worker.calls.load(Ordering::SeqCst), 0);
    }
}
