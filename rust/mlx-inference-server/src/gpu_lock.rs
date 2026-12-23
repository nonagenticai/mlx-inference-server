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

use std::fmt;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use tracing::{debug, warn};

/// Environment variable naming the shared lock file. Unset/empty disables it.
pub const FILE_ENV: &str = "GPU_LOCK_FILE";
/// Environment variable holding the bounded wait, in whole seconds.
pub const WAIT_ENV: &str = "GPU_LOCK_WAIT_SECS";
/// Wait used when [`WAIT_ENV`] is absent or unparseable.
pub const DEFAULT_WAIT_SECS: u64 = 300;

/// A host-wide advisory GPU lock, optionally disabled.
#[derive(Debug, Clone)]
pub struct GpuLock {
    path: Option<PathBuf>,
    wait: Duration,
}

impl GpuLock {
    /// A disabled lock: [`Self::acquire`] always returns `None` immediately.
    pub fn disabled() -> Self {
        Self {
            path: None,
            wait: Duration::ZERO,
        }
    }

    /// A lock on `path` waiting at most `wait` for the holder to release it.
    pub fn new(path: impl Into<PathBuf>, wait: Duration) -> Self {
        Self {
            path: Some(path.into()),
            wait,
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
        }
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
        let Some(path) = &self.path else {
            return Ok(None);
        };
        let deadline = Instant::now() + self.wait;
        loop {
            match open_and_try_lock(path) {
                Ok(Some(file)) => {
                    debug!(path = %path.display(), "acquired cross-process GPU lock");
                    return Ok(Some(GpuLockGuard { _file: file }));
                }
                Ok(None) => {
                    if Instant::now() >= deadline {
                        return Err(GpuLockTimeout {
                            path: path.clone(),
                            waited_secs: self.wait.as_secs(),
                        });
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                Err(err) => {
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
}
