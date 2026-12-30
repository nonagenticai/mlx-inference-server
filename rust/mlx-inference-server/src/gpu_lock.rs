//! Cross-process GPU admission through a shared advisory file lock.
//!
//! Every co-resident MLX service on a host shares one Metal GPU. Two services
//! generating at the same time each run several times slower than either would
//! alone (measured: a 2 s SVG render became 12.5 s while another MLX process
//! saturated the GPU). When `GPU_LOCK_FILE` names a file on the host, each
//! generation or forwarded capability request holds an exclusive `flock` on
//! that file for the duration of the GPU work, so services that name the same
//! file serialize instead of fighting for the GPU.
//!
//! The lock is advisory and optional: unset or empty `GPU_LOCK_FILE` disables
//! it entirely. If the lock file cannot be opened or locked, the request is
//! allowed to proceed (fail open) so a broken path cannot take inference down;
//! the failure is logged.
//!
//! `GPU_LOCK_WAIT_SECS` bounds the wait (default 300 s, `0` means try once and
//! reject immediately). A timed-out wait becomes `WorkerError::GpuBusy`, which
//! every HTTP surface renders as a 503 that keeps the gpu-busy reason and
//! carries `Retry-After: 30` (a timed-out speech request returns a 504 for the
//! overall `TTS_REQUEST_TIMEOUT_SECS` budget instead). A cancelled/timed-out
//! generation stream holds its guard until its background task has stopped.
//!
//! Waiters inside one process have two priorities ([`GpuPriority`]). While an
//! interactive request waits, normal requests leave a released lock to it. The
//! running holder is never interrupted, and other processes on the host compete
//! for the file as before.

use std::fmt;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use tracing::{debug, warn};

/// Environment variable naming the shared lock file. Unset/empty disables it.
pub const FILE_ENV: &str = "GPU_LOCK_FILE";
/// Environment variable holding the bounded wait, in whole seconds.
pub const WAIT_ENV: &str = "GPU_LOCK_WAIT_SECS";
/// Wait used when [`WAIT_ENV`] is absent or unparseable.
pub const DEFAULT_WAIT_SECS: u64 = 300;

/// Upper bounds (seconds) of the GPU-lock wait histogram buckets. They line up
/// with the caller budgets the lock sits inside: the 60 s mini2 lock wait, the
/// 300 s host default, and the 600 s+ image/SVG ceilings.
pub const WAIT_BUCKETS: &[f64] = &[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0];

/// Point-in-time GPU-lock observability for `/metrics`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuLockSnapshot {
    /// Cumulative bucket counts: `(upper_bound_seconds, count)` for each of
    /// [`WAIT_BUCKETS`]. The `+Inf` bucket is [`Self::wait_seconds_count`].
    pub wait_buckets: Vec<(f64, u64)>,
    pub wait_seconds_sum: f64,
    pub wait_seconds_count: u64,
    pub timeouts_total: u64,
    pub errors_total: u64,
}

#[derive(Debug, Default)]
struct LockCounters {
    buckets: [u64; WAIT_BUCKETS.len()],
    wait_seconds_sum: f64,
    wait_seconds_count: u64,
    timeouts_total: u64,
    errors_total: u64,
}

#[derive(Debug, Default)]
struct GpuLockMetrics {
    inner: Mutex<LockCounters>,
}

impl GpuLockMetrics {
    fn lock(&self) -> MutexGuard<'_, LockCounters> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Record one completed acquisition wait (acquired or timed out).
    fn record_wait(&self, waited: Duration) {
        let secs = waited.as_secs_f64();
        let mut counters = self.lock();
        counters.wait_seconds_sum += secs;
        counters.wait_seconds_count = counters.wait_seconds_count.saturating_add(1);
        for (index, bound) in WAIT_BUCKETS.iter().enumerate() {
            if secs <= *bound {
                counters.buckets[index] = counters.buckets[index].saturating_add(1);
            }
        }
    }

    fn record_timeout(&self, waited: Duration) {
        {
            let mut counters = self.lock();
            counters.timeouts_total = counters.timeouts_total.saturating_add(1);
        }
        self.record_wait(waited);
    }

    fn record_error(&self) {
        let mut counters = self.lock();
        counters.errors_total = counters.errors_total.saturating_add(1);
    }

    fn snapshot(&self) -> GpuLockSnapshot {
        let counters = self.lock();
        GpuLockSnapshot {
            wait_buckets: WAIT_BUCKETS
                .iter()
                .copied()
                .zip(counters.buckets.iter().copied())
                .collect(),
            wait_seconds_sum: counters.wait_seconds_sum,
            wait_seconds_count: counters.wait_seconds_count,
            timeouts_total: counters.timeouts_total,
            errors_total: counters.errors_total,
        }
    }
}

/// Order in which this process's waiters take a released GPU lock.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GpuPriority {
    /// Batch and default traffic.
    #[default]
    Normal,
    /// A caller with a short answer budget: goes ahead of every waiting
    /// [`GpuPriority::Normal`] request.
    Interactive,
}

/// Counts one waiting interactive request until it acquires, times out or is
/// cancelled (its future dropped).
struct InteractiveTicket<'a>(&'a AtomicUsize);

impl<'a> InteractiveTicket<'a> {
    fn new(waiting: &'a AtomicUsize) -> Self {
        waiting.fetch_add(1, Ordering::SeqCst);
        Self(waiting)
    }
}

impl Drop for InteractiveTicket<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A host-wide advisory GPU lock, optionally disabled.
#[derive(Debug, Clone)]
pub struct GpuLock {
    path: Option<PathBuf>,
    wait: Duration,
    metrics: Arc<GpuLockMetrics>,
    interactive_waiting: Arc<AtomicUsize>,
}

impl GpuLock {
    /// A disabled lock: [`Self::acquire`] always returns `None` immediately.
    pub fn disabled() -> Self {
        Self {
            path: None,
            wait: Duration::ZERO,
            metrics: Arc::new(GpuLockMetrics::default()),
            interactive_waiting: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// A lock on `path` waiting at most `wait` for the holder to release it.
    pub fn new(path: impl Into<PathBuf>, wait: Duration) -> Self {
        Self {
            path: Some(path.into()),
            wait,
            metrics: Arc::new(GpuLockMetrics::default()),
            interactive_waiting: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Configure from the process environment.
    pub fn from_env() -> Self {
        let path = std::env::var(FILE_ENV).ok();
        let wait = std::env::var(WAIT_ENV).ok();
        Self::from_env_value(path.as_deref(), wait.as_deref())
    }

    /// [`Self::from_env`] with the variables split out for tests.
    pub fn from_env_value(path: Option<&str>, wait: Option<&str>) -> Self {
        let path = path
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from);
        let wait_secs = wait
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .and_then(|value| match value.parse::<u64>() {
                Ok(secs) => Some(secs),
                Err(err) => {
                    warn!(
                        "ignoring invalid {} value {:?}: {}; using {} s",
                        WAIT_ENV, value, err, DEFAULT_WAIT_SECS
                    );
                    None
                }
            })
            .unwrap_or(DEFAULT_WAIT_SECS);
        Self {
            path,
            wait: Duration::from_secs(wait_secs),
            metrics: Arc::new(GpuLockMetrics::default()),
            interactive_waiting: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// `/metrics` snapshot of the wait histogram and timeout/error counters.
    /// `None` when the lock is disabled (unset `GPU_LOCK_FILE`), so a host
    /// without a cross-process lock keeps the golden `/metrics` body.
    pub fn snapshot(&self) -> Option<GpuLockSnapshot> {
        self.enabled().then(|| self.metrics.snapshot())
    }

    /// Whether cross-process serialization is enabled.
    pub fn enabled(&self) -> bool {
        self.path.is_some()
    }

    /// The bounded wait this lock grants.
    pub fn wait_timeout(&self) -> Duration {
        self.wait
    }

    /// Acquire the shared lock, waiting at most [`Self::wait_timeout`].
    ///
    /// `Ok(None)` means the lock is disabled (or failed open) and the caller
    /// should proceed without it; `Ok(Some(guard))` holds the lock until the
    /// guard is dropped. A `GpuLockTimeout` is the bounded wait expiring.
    pub async fn acquire(&self) -> Result<Option<GpuLockGuard>, GpuLockTimeout> {
        self.acquire_with(GpuPriority::Normal).await
    }

    /// [`Self::acquire`] at `priority`. A normal request does not try the lock
    /// while an interactive one waits; its own bounded wait keeps running.
    pub async fn acquire_with(
        &self,
        priority: GpuPriority,
    ) -> Result<Option<GpuLockGuard>, GpuLockTimeout> {
        let Some(path) = &self.path else {
            return Ok(None);
        };
        let _ticket = (priority == GpuPriority::Interactive)
            .then(|| InteractiveTicket::new(&self.interactive_waiting));
        let started = Instant::now();
        let deadline = started + self.wait;
        loop {
            let yields = priority == GpuPriority::Normal
                && self.interactive_waiting.load(Ordering::SeqCst) > 0;
            let attempt = if yields {
                Ok(None)
            } else {
                open_and_try_lock(path)
            };
            match attempt {
                Ok(Some(file)) => {
                    self.metrics.record_wait(started.elapsed());
                    debug!(path = %path.display(), "acquired cross-process GPU lock");
                    return Ok(Some(GpuLockGuard { _file: file }));
                }
                Ok(None) => {
                    if Instant::now() >= deadline {
                        self.metrics.record_timeout(started.elapsed());
                        return Err(GpuLockTimeout {
                            path: path.clone(),
                            waited_secs: self.wait.as_secs(),
                        });
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                Err(err) => {
                    self.metrics.record_error();
                    warn!(
                        path = %path.display(),
                        error = %err,
                        "cannot use cross-process GPU lock; proceeding without it"
                    );
                    return Ok(None);
                }
            }
        }
    }
}

/// The shared lock was held for the whole bounded wait.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuLockTimeout {
    pub path: PathBuf,
    pub waited_secs: u64,
}

impl fmt::Display for GpuLockTimeout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "gpu busy: another MLX service holds {} (waited {} s)",
            self.path.display(),
            self.waited_secs
        )
    }
}

impl std::error::Error for GpuLockTimeout {}

/// Holds the exclusive advisory lock until dropped.
#[must_use = "dropping the guard releases the cross-process GPU lock"]
#[derive(Debug)]
pub struct GpuLockGuard {
    _file: File,
}

impl Drop for GpuLockGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            // Closing the descriptor also releases the lock; LOCK_UN makes the
            // intent explicit and avoids waiting on the next close.
            unsafe {
                libc::flock(self._file.as_raw_fd(), libc::LOCK_UN);
            }
        }
    }
}

/// Open `path` and try a non-blocking exclusive lock.
///
/// `Ok(Some(file))` = acquired; `Ok(None)` = held by someone else;
/// `Err(message)` = path/permission/syscall failure (caller fails open).
fn open_and_try_lock(path: &Path) -> Result<Option<File>, String> {
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)
        .map_err(|err| format!("open: {err}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            return Ok(Some(file));
        }
        let err = std::io::Error::last_os_error();
        let raw = err.raw_os_error();
        if raw == Some(libc::EWOULDBLOCK) || raw == Some(libc::EAGAIN) {
            return Ok(None);
        }
        Err(format!("flock: {err}"))
    }
    #[cfg(not(unix))]
    {
        Ok(Some(file))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_or_empty_path_disables_the_lock() {
        assert!(!GpuLock::from_env_value(None, None).enabled());
        assert!(!GpuLock::from_env_value(Some("   "), None).enabled());
        let lock = GpuLock::from_env_value(Some("/tmp/x.lock"), Some("12"));
        assert!(lock.enabled());
        assert_eq!(lock.wait_timeout(), Duration::from_secs(12));
    }

    #[test]
    fn invalid_wait_falls_back_to_the_default() {
        let lock = GpuLock::from_env_value(Some("/tmp/x.lock"), Some("soon"));
        assert_eq!(lock.wait_timeout(), Duration::from_secs(DEFAULT_WAIT_SECS));
        let zero = GpuLock::from_env_value(Some("/tmp/x.lock"), Some("0"));
        assert_eq!(zero.wait_timeout(), Duration::ZERO);
    }

    #[tokio::test]
    async fn disabled_lock_never_blocks() {
        let lock = GpuLock::disabled();
        assert!(lock.acquire().await.expect("no error").is_none());
    }

    #[tokio::test]
    async fn second_holder_waits_until_the_first_guard_drops() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("gpu.lock");
        let first = GpuLock::new(&path, Duration::from_secs(1));
        let second = GpuLock::new(&path, Duration::from_secs(0));

        let guard = first
            .acquire()
            .await
            .expect("first acquires")
            .expect("guard");
        let err = second.acquire().await.expect_err("held by first");
        assert_eq!(err.waited_secs, 0);
        drop(guard);
        assert!(second.acquire().await.expect("second acquires").is_some());
    }

    #[tokio::test]
    async fn waiter_is_released_when_the_holder_drops() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("gpu.lock");
        let first = GpuLock::new(&path, Duration::from_secs(1));
        let second = GpuLock::new(&path, Duration::from_secs(2));
        let guard = first
            .acquire()
            .await
            .expect("first acquires")
            .expect("guard");

        let waiter = tokio::spawn(async move { second.acquire().await });
        tokio::time::sleep(Duration::from_millis(120)).await;
        drop(guard);
        let acquired = waiter.await.expect("join").expect("eventually acquired");
        assert!(acquired.is_some());
    }

    /// GPUPRIO-1: normal waiters queue first, the interactive one arrives last
    /// and is still served first.
    #[tokio::test]
    async fn an_interactive_waiter_goes_ahead_of_waiting_normal_requests() {
        let dir = tempfile::tempdir().expect("tempdir");
        let lock = GpuLock::new(dir.path().join("gpu.lock"), Duration::from_secs(10));
        let held = lock.acquire().await.expect("acquires").expect("guard");
        let order = Arc::new(Mutex::new(Vec::new()));

        let mut waiters = Vec::new();
        for priority in [
            GpuPriority::Normal,
            GpuPriority::Normal,
            GpuPriority::Normal,
            GpuPriority::Interactive,
        ] {
            let (lock, order) = (lock.clone(), Arc::clone(&order));
            waiters.push(tokio::spawn(async move {
                let guard = lock.acquire_with(priority).await.expect("acquires");
                order.lock().expect("order").push(priority);
                tokio::time::sleep(Duration::from_millis(5)).await;
                drop(guard);
            }));
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        drop(held);
        for waiter in waiters {
            waiter.await.expect("join");
        }

        let order = order.lock().expect("order");
        assert_eq!(order.len(), 4, "every request is served");
        assert_eq!(order[0], GpuPriority::Interactive);
    }

    /// GPUPRIO-2: a waiting interactive request that times out or is cancelled
    /// stops holding normal requests back.
    #[tokio::test]
    async fn an_interactive_waiter_that_gives_up_releases_normal_requests() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("gpu.lock");
        let lock = GpuLock::new(&path, Duration::from_millis(80));
        let held = lock.acquire().await.expect("acquires").expect("guard");

        lock.acquire_with(GpuPriority::Interactive)
            .await
            .expect_err("timed out");
        assert_eq!(lock.interactive_waiting.load(Ordering::SeqCst), 0);

        let cancelled = tokio::time::timeout(
            Duration::from_millis(10),
            lock.acquire_with(GpuPriority::Interactive),
        )
        .await;
        assert!(cancelled.is_err(), "the caller went away while waiting");
        assert_eq!(lock.interactive_waiting.load(Ordering::SeqCst), 0);

        drop(held);
        assert!(lock.acquire().await.expect("normal acquires").is_some());
    }

    #[test]
    fn a_disabled_lock_has_no_metrics_snapshot() {
        assert!(GpuLock::disabled().snapshot().is_none());
        assert!(
            GpuLock::from_env_value(None, None).snapshot().is_none(),
            "unset GPU_LOCK_FILE keeps /metrics byte-identical"
        );
    }

    #[tokio::test]
    async fn acquisitions_and_timeouts_are_counted() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("gpu.lock");
        let first = GpuLock::new(&path, Duration::from_secs(1));
        let second = GpuLock::new(&path, Duration::from_millis(120));

        let guard = first
            .acquire()
            .await
            .expect("first acquires")
            .expect("guard");
        let first_snapshot = first.snapshot().expect("enabled lock has a snapshot");
        assert_eq!(first_snapshot.wait_seconds_count, 1);
        assert_eq!(first_snapshot.timeouts_total, 0);
        assert_eq!(first_snapshot.errors_total, 0);
        assert_eq!(first_snapshot.wait_buckets.len(), WAIT_BUCKETS.len());
        assert_eq!(
            first_snapshot.wait_buckets.last().expect("last bucket").1,
            1
        );

        // The second lock is held by the first: its bounded wait expires.
        let err = second.acquire().await.expect_err("held by first");
        assert_eq!(err.waited_secs, 0);
        let second_snapshot = second.snapshot().expect("enabled lock has a snapshot");
        assert_eq!(second_snapshot.wait_seconds_count, 1);
        assert_eq!(second_snapshot.timeouts_total, 1);
        assert!(second_snapshot.wait_seconds_sum >= 0.1);
        assert_eq!(
            second_snapshot.wait_buckets[0].1, 0,
            "120 ms wait is not <= 0.1 s"
        );
        assert_eq!(
            second_snapshot.wait_buckets[1].1, 1,
            "120 ms wait is <= 0.5 s"
        );

        // Once released the original holder's next acquisition succeeds.
        drop(guard);
        assert!(first.acquire().await.expect("acquires").is_some());
        // The second lock's own metrics are still its own; the first shares
        // the lock's Arc with its clones.
        let first_again = first.snapshot().expect("snapshot");
        assert_eq!(first_again.wait_seconds_count, 2);
        assert_eq!(first_again.timeouts_total, 0);
    }

    #[test]
    fn an_unusable_lock_path_counts_an_error_and_fails_open() {
        // A directory cannot be opened as a lock file: fail open, count the error.
        let dir = tempfile::tempdir().expect("tempdir");
        let lock = GpuLock::new(dir.path(), Duration::from_secs(1));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("runtime");
        let outcome = runtime.block_on(lock.acquire());
        assert!(outcome.expect("fails open").is_none());
        let snapshot = lock.snapshot().expect("snapshot");
        assert_eq!(snapshot.errors_total, 1);
        assert_eq!(snapshot.wait_seconds_count, 0);
    }
}
