//! Prometheus text exposition for `/metrics`.
//!
//! Reference: `metrics_endpoint`. This is deliberately not the
//! `prometheus` crate's renderer: the reference hand-builds eighteen lines,
//! pins every HELP string verbatim, renders gauges with Python's
//! `f"{value:g}"` formatting and terminates the body with a newline.
//! `tests/contract/golden/metrics.json` is the byte-for-byte oracle.
//!
//! [`Metrics::record`] mirrors `record_usage`: monotonic counters for requests
//! and tokens, plus the last observed value of each gauge.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::stats::UsageRecord;
use crate::worker::{WorkerSnapshot, WorkerState};

/// Media type `PlainTextResponse(..., media_type=...)` sets in the reference.
pub const METRICS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Significant digits used by Python's default `format(value, "g")`.
const G_PRECISION: usize = 6;

/// Point-in-time gauges; the most recent observation wins, like `_last_gauges`.
#[derive(Debug, Default, Clone, Copy)]
struct Gauges {
    ttft_seconds: Option<f64>,
    completion_tps: Option<f64>,
    peak_memory_gb: Option<f64>,
}

/// Counters and gauges exported by `/metrics`.
#[derive(Debug, Default)]
pub struct Metrics {
    requests_total: AtomicU64,
    prompt_tokens_total: AtomicU64,
    completion_tokens_total: AtomicU64,
    gauges: Mutex<Gauges>,
}

impl Metrics {
    pub fn new() -> Self {
        Self::default()
    }

    /// Apply one completed request: bump the counters and refresh the gauges
    /// whose values are present (`record_usage` semantics).
    pub fn record(&self, record: &UsageRecord) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.prompt_tokens_total
            .fetch_add(record.prompt_tokens, Ordering::Relaxed);
        self.completion_tokens_total
            .fetch_add(record.completion_tokens, Ordering::Relaxed);

        let mut gauges = self.lock_gauges();
        if let Some(ttft_ms) = record.ttft_ms {
            gauges.ttft_seconds = Some(round_to(ttft_ms / 1000.0, 6));
        }
        if let Some(tps) = record.completion_tps {
            gauges.completion_tps = Some(tps);
        }
        if let Some(peak) = record.peak_memory_gb {
            gauges.peak_memory_gb = Some(peak);
        }
    }

    /// Render the Prometheus text body with the idle metrics at their default
    /// (running, zero) values.
    pub fn render(&self) -> String {
        self.render_with(&WorkerSnapshot::default())
    }

    /// Render the Prometheus text body plus the idle-park observability
    /// families, which follow the frozen reference families.
    pub fn render_with(&self, worker: &WorkerSnapshot) -> String {
        let gauges = *self.lock_gauges();
        let mut body = String::with_capacity(1_024);

        body.push_str("# HELP mlx_inference_requests_total Completed chat completion requests.\n");
        body.push_str("# TYPE mlx_inference_requests_total counter\n");
        let _ = writeln!(
            body,
            "mlx_inference_requests_total {}",
            self.requests_total.load(Ordering::Relaxed)
        );

        body.push_str("# HELP mlx_inference_prompt_tokens_total Prompt tokens processed.\n");
        body.push_str("# TYPE mlx_inference_prompt_tokens_total counter\n");
        let _ = writeln!(
            body,
            "mlx_inference_prompt_tokens_total {}",
            self.prompt_tokens_total.load(Ordering::Relaxed)
        );

        body.push_str("# HELP mlx_inference_completion_tokens_total Generated tokens.\n");
        body.push_str("# TYPE mlx_inference_completion_tokens_total counter\n");
        let _ = writeln!(
            body,
            "mlx_inference_completion_tokens_total {}",
            self.completion_tokens_total.load(Ordering::Relaxed)
        );

        body.push_str(
            "# HELP mlx_inference_ttft_seconds Time to first token of the last request.\n",
        );
        body.push_str("# TYPE mlx_inference_ttft_seconds gauge\n");
        let _ = writeln!(
            body,
            "mlx_inference_ttft_seconds {}",
            prometheus_value(gauges.ttft_seconds)
        );

        body.push_str(
            "# HELP mlx_inference_completion_tokens_per_second Generation speed of the last request.\n",
        );
        body.push_str("# TYPE mlx_inference_completion_tokens_per_second gauge\n");
        let _ = writeln!(
            body,
            "mlx_inference_completion_tokens_per_second {}",
            prometheus_value(gauges.completion_tps)
        );

        body.push_str("# HELP mlx_inference_peak_memory_gb Peak GPU memory of the last request.\n");
        body.push_str("# TYPE mlx_inference_peak_memory_gb gauge\n");
        let _ = writeln!(
            body,
            "mlx_inference_peak_memory_gb {}",
            prometheus_value(gauges.peak_memory_gb)
        );

        // Idle-park observability. Appended after the frozen reference families
        // so a reference-only consumer keeps reading the same prefix, while
        // operators can see parked/waking vs running on this host.
        let parked = u8::from(worker.state == WorkerState::Parked);
        body.push_str(
            "# HELP mlx_inference_worker_parked Whether the worker is idle-parked (1) or not (0); parked is true only while the engine child is stopped and held.\n",
        );
        body.push_str("# TYPE mlx_inference_worker_parked gauge\n");
        let _ = writeln!(body, "mlx_inference_worker_parked {parked}");

        body.push_str("# HELP mlx_inference_idle_parks_total Idle park cycles completed.\n");
        body.push_str("# TYPE mlx_inference_idle_parks_total counter\n");
        let _ = writeln!(
            body,
            "mlx_inference_idle_parks_total {}",
            worker.parks_total
        );

        body.push_str("# HELP mlx_inference_idle_wakes_total Wakes started from an idle park.\n");
        body.push_str("# TYPE mlx_inference_idle_wakes_total counter\n");
        let _ = writeln!(
            body,
            "mlx_inference_idle_wakes_total {}",
            worker.wakes_total
        );

        body.push_str(
            "# HELP mlx_inference_idle_wake_seconds Duration of the last completed idle-park wake in seconds.\n",
        );
        body.push_str("# TYPE mlx_inference_idle_wake_seconds gauge\n");
        let _ = writeln!(
            body,
            "mlx_inference_idle_wake_seconds {}",
            prometheus_value(worker.last_wake_seconds)
        );

        let sleeping = u8::from(worker.sleeping);
        body.push_str(
            "# HELP mlx_inference_worker_sleeping Whether the engine reports its chat batch worker sleeping (1) or not (0).\n",
        );
        body.push_str("# TYPE mlx_inference_worker_sleeping gauge\n");
        let _ = writeln!(body, "mlx_inference_worker_sleeping {sleeping}");

        body
    }

    /// Render the Prometheus body including the async-job families for a host
    /// with the job subsystem (`None` leaves the body byte-identical to a host
    /// without jobs — the golden `/metrics` contract).
    pub fn render_with_jobs(
        &self,
        worker: &WorkerSnapshot,
        jobs: Option<&[(String, crate::jobs::JobKindMetrics)]>,
    ) -> String {
        let mut body = self.render_with(worker);
        let Some(jobs) = jobs else {
            return body;
        };
        body.push_str(
            "# HELP mlx_inference_async_jobs Jobs currently queued or running, by kind and status.\n",
        );
        body.push_str("# TYPE mlx_inference_async_jobs gauge\n");
        for (kind, m) in jobs {
            let kind = label_value(kind);
            let _ = writeln!(
                body,
                "mlx_inference_async_jobs{{kind=\"{kind}\",status=\"queued\"}} {}",
                m.queued
            );
            let _ = writeln!(
                body,
                "mlx_inference_async_jobs{{kind=\"{kind}\",status=\"running\"}} {}",
                m.running
            );
        }
        body.push_str(
            "# HELP mlx_inference_async_oldest_queued_seconds Age in seconds of the oldest queued job, by kind (0 when none).\n",
        );
        body.push_str("# TYPE mlx_inference_async_oldest_queued_seconds gauge\n");
        for (kind, m) in jobs {
            let _ = writeln!(
                body,
                "mlx_inference_async_oldest_queued_seconds{{kind=\"{}\"}} {}",
                label_value(kind),
                format_g(m.oldest_queued_seconds)
            );
        }
        body.push_str(
            "# HELP mlx_inference_async_jobs_finished_total Jobs finished by this process, by kind and outcome.\n",
        );
        body.push_str("# TYPE mlx_inference_async_jobs_finished_total counter\n");
        for (kind, m) in jobs {
            let kind = label_value(kind);
            for (outcome, value) in [
                ("succeeded", m.succeeded_total),
                ("failed", m.failed_total),
                ("cancelled", m.cancelled_total),
            ] {
                let _ = writeln!(
                    body,
                    "mlx_inference_async_jobs_finished_total{{kind=\"{kind}\",outcome=\"{outcome}\"}} {value}"
                );
            }
        }
        body
    }

    /// Render the full `/metrics` body: the reference families, the idle-park
    /// families, the async-job families (`None` on a host without jobs) and the
    /// shared GPU-lock families (`None` on a host without `GPU_LOCK_FILE`).
    /// Every optional family is rendered ONLY when configured, so a host
    /// without that subsystem keeps the golden `/metrics` contract byte-exact.
    pub fn render_full(
        &self,
        worker: &WorkerSnapshot,
        jobs: Option<&[(String, crate::jobs::JobKindMetrics)]>,
        gpu_lock: Option<&crate::gpu_lock::GpuLockSnapshot>,
    ) -> String {
        let mut body = self.render_with_jobs(worker, jobs);
        let Some(lock) = gpu_lock else {
            return body;
        };
        body.push_str(
            "# HELP mlx_inference_gpu_lock_wait_seconds Time spent waiting for the shared cross-process GPU lock, in seconds.\n",
        );
        body.push_str("# TYPE mlx_inference_gpu_lock_wait_seconds histogram\n");
        for (bound, count) in &lock.wait_buckets {
            let _ = writeln!(
                body,
                "mlx_inference_gpu_lock_wait_seconds_bucket{{le=\"{}\"}} {count}",
                format_g(*bound)
            );
        }
        let _ = writeln!(
            body,
            "mlx_inference_gpu_lock_wait_seconds_bucket{{le=\"+Inf\"}} {}",
            lock.wait_seconds_count
        );
        let _ = writeln!(
            body,
            "mlx_inference_gpu_lock_wait_seconds_sum {}",
            format_g(lock.wait_seconds_sum)
        );
        let _ = writeln!(
            body,
            "mlx_inference_gpu_lock_wait_seconds_count {}",
            lock.wait_seconds_count
        );
        body.push_str(
            "# HELP mlx_inference_gpu_lock_timeouts_total Requests that gave up waiting for the shared GPU lock (503 gpu-busy).\n",
        );
        body.push_str("# TYPE mlx_inference_gpu_lock_timeouts_total counter\n");
        let _ = writeln!(
            body,
            "mlx_inference_gpu_lock_timeouts_total {}",
            lock.timeouts_total
        );
        body.push_str(
            "# HELP mlx_inference_gpu_lock_errors_total GPU lock open/lock failures; the request proceeded without the lock (fail open).\n",
        );
        body.push_str("# TYPE mlx_inference_gpu_lock_errors_total counter\n");
        let _ = writeln!(
            body,
            "mlx_inference_gpu_lock_errors_total {}",
            lock.errors_total
        );
        body
    }

    fn lock_gauges(&self) -> MutexGuard<'_, Gauges> {
        self.gauges.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// `_prometheus_value`: an unobserved gauge reads as zero, otherwise the value
/// is rendered exactly like Python's `f"{float(value):g}"`.
fn prometheus_value(value: Option<f64>) -> String {
    format_g(value.unwrap_or(0.0))
}

/// Escape a Prometheus label value (`\\`, `"`, newline).
fn label_value(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

/// Python's `round(value, decimals)` for a finite `f64`.
///
/// CPython rounds the decimal expansion correctly (ties to even); Rust's fixed
/// decimal formatting does the same, and going through the decimal text avoids
/// the `value * 10^n` scaling error at the last bit.
fn round_to(value: f64, decimals: usize) -> f64 {
    if !value.is_finite() {
        return value;
    }
    format!("{value:.decimals$}")
        .parse::<f64>()
        .unwrap_or(value)
}

/// `format(value, "g")` with Python's default precision of six significant
/// digits: the shorter of fixed and scientific notation, trailing zeros
/// stripped, exponent at least two digits with an explicit sign.
fn format_g(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            "-inf".to_owned()
        } else {
            "inf".to_owned()
        };
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0".to_owned()
        } else {
            "0".to_owned()
        };
    }

    // Rounding first matters at the precision boundary: 999999.5 becomes
    // 1.00000e6, which `%g` renders in scientific notation, not as 1000000.
    let scientific = format!("{:.*e}", G_PRECISION - 1, value);
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("LowerExp always renders an exponent");
    let exponent: i32 = exponent.parse().expect("LowerExp exponent is an integer");

    if exponent < -4 || exponent >= G_PRECISION as i32 {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!(
            "{}e{sign}{:02}",
            trim_fraction(mantissa),
            exponent.unsigned_abs()
        )
    } else {
        let decimals = (G_PRECISION as i32 - 1 - exponent).unsigned_abs() as usize;
        trim_fraction(&format!("{value:.decimals$}"))
    }
}

/// Drop a trailing fractional part (`100.000` → `100`) without touching a
/// value that has no decimal point (`999999` must stay `999999`).
fn trim_fraction(raw: &str) -> String {
    if !raw.contains('.') {
        return raw.to_owned();
    }
    raw.trim_end_matches('0').trim_end_matches('.').to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expected values captured from CPython `format(value, "g")`.
    #[test]
    fn g_format_matches_python() {
        for (value, expected) in [
            (0.0, "0"),
            (-0.0, "-0"),
            (0.8055, "0.8055"),
            (11.1, "11.1"),
            (21.6, "21.6"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (0.000099999999, "0.0001"),
            (1234567.0, "1.23457e+06"),
            (999999.5, "1e+06"),
            (100.0, "100"),
            (1.0, "1"),
            (1.5, "1.5"),
            (12.3456789, "12.3457"),
            (-11.1, "-11.1"),
            (0.123456789, "0.123457"),
            (999999.0, "999999"),
            (1000000.0, "1e+06"),
            (1e-7, "1e-07"),
        ] {
            assert_eq!(format_g(value), expected, "format_g({value})");
        }
    }

    #[test]
    fn unobserved_gauges_render_as_zero() {
        let body = Metrics::new().render();
        assert!(body.contains("\nmlx_inference_ttft_seconds 0\n"));
        assert!(body.contains("\nmlx_inference_completion_tokens_per_second 0\n"));
        assert!(body.contains("\nmlx_inference_peak_memory_gb 0\n"));
        assert!(body.contains("\nmlx_inference_worker_parked 0\n"));
        assert!(body.contains("\nmlx_inference_idle_parks_total 0\n"));
        assert!(body.contains("\nmlx_inference_idle_wakes_total 0\n"));
        assert!(body.contains("\nmlx_inference_idle_wake_seconds 0\n"));
        assert!(body.contains("\nmlx_inference_worker_sleeping 0\n"));
    }

    #[test]
    fn async_job_families_render_for_a_job_host() {
        use crate::jobs::JobKindMetrics;
        let metrics = Metrics::new();
        let jobs = vec![(
            "image".to_owned(),
            JobKindMetrics {
                queued: 2,
                running: 1,
                oldest_queued_seconds: 12.5,
                succeeded_total: 3,
                failed_total: 1,
                cancelled_total: 4,
            },
        )];
        let body = metrics.render_with_jobs(&WorkerSnapshot::default(), Some(&jobs));
        assert!(body.contains("mlx_inference_async_jobs{kind=\"image\",status=\"queued\"} 2\n"));
        assert!(body.contains("mlx_inference_async_jobs{kind=\"image\",status=\"running\"} 1\n"));
        assert!(body.contains("mlx_inference_async_oldest_queued_seconds{kind=\"image\"} 12.5\n"));
        assert!(body.contains(
            "mlx_inference_async_jobs_finished_total{kind=\"image\",outcome=\"succeeded\"} 3\n"
        ));
        assert!(body.contains(
            "mlx_inference_async_jobs_finished_total{kind=\"image\",outcome=\"failed\"} 1\n"
        ));
        assert!(body.contains(
            "mlx_inference_async_jobs_finished_total{kind=\"image\",outcome=\"cancelled\"} 4\n"
        ));
        // No jobs => the body is exactly the reference body.
        assert_eq!(
            metrics.render_with_jobs(&WorkerSnapshot::default(), None),
            metrics.render_with(&WorkerSnapshot::default())
        );
    }

    #[test]
    fn gpu_lock_families_render_only_when_a_lock_is_configured() {
        use crate::gpu_lock::GpuLockSnapshot;
        let metrics = Metrics::new();
        let worker = WorkerSnapshot::default();
        // No lock snapshot => byte-identical to the no-lock body.
        assert_eq!(
            metrics.render_full(&worker, None, None),
            metrics.render_with_jobs(&worker, None)
        );
        let snapshot = GpuLockSnapshot {
            wait_buckets: vec![(0.1, 1), (0.5, 2), (1.0, 2)],
            wait_seconds_sum: 0.75,
            wait_seconds_count: 2,
            timeouts_total: 1,
            errors_total: 3,
        };
        let body = metrics.render_full(&worker, None, Some(&snapshot));
        assert!(body.contains("mlx_inference_gpu_lock_wait_seconds_bucket{le=\"0.1\"} 1\n"));
        assert!(body.contains("mlx_inference_gpu_lock_wait_seconds_bucket{le=\"0.5\"} 2\n"));
        assert!(body.contains("mlx_inference_gpu_lock_wait_seconds_bucket{le=\"+Inf\"} 2\n"));
        assert!(body.contains("mlx_inference_gpu_lock_wait_seconds_sum 0.75\n"));
        assert!(body.contains("mlx_inference_gpu_lock_wait_seconds_count 2\n"));
        assert!(body.contains("mlx_inference_gpu_lock_timeouts_total 1\n"));
        assert!(body.contains("mlx_inference_gpu_lock_errors_total 3\n"));
        assert!(body.contains("# TYPE mlx_inference_gpu_lock_wait_seconds histogram\n"));
    }

    #[test]
    fn idle_metrics_render_from_the_worker_snapshot() {
        let snapshot = WorkerSnapshot {
            state: WorkerState::Parked,
            parks_total: 2,
            wakes_total: 1,
            last_wake_seconds: Some(1.5),
            sleeping: true,
        };
        let body = Metrics::new().render_with(&snapshot);
        assert!(body.contains("\nmlx_inference_worker_parked 1\n"));
        assert!(body.contains("\nmlx_inference_idle_parks_total 2\n"));
        assert!(body.contains("\nmlx_inference_idle_wakes_total 1\n"));
        assert!(body.contains("\nmlx_inference_idle_wake_seconds 1.5\n"));
        assert!(body.contains("\nmlx_inference_worker_sleeping 1\n"));

        let waking = WorkerSnapshot {
            state: WorkerState::Waking,
            ..snapshot
        };
        let body = Metrics::new().render_with(&waking);
        assert!(
            body.contains("\nmlx_inference_worker_parked 0\n"),
            "parked gauge is 0 while waking"
        );
    }
}
