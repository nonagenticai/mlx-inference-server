//! Process-level supervision: the watchdog has to stop an engine that ignores
//! SIGTERM, the supervisor has to restart it, and a process shutdown has to
//! leave no child behind.
//!
//! The engine is the `mlxcel-test-stub` bin target: it answers two health probes
//! then 500s, and it ignores SIGTERM. Everything else here is the real worker.

#![cfg(unix)]

use std::collections::HashMap;
use std::time::{Duration, Instant};

use mlx_inference_server::config::Config;
use mlx_inference_server::worker::Worker;
use mlx_inference_server::worker::mlxcel::{MlxcelConfig, MlxcelWorker};

fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind a probe port");
    listener.local_addr().expect("address").port()
}

fn stub_path() -> String {
    env!("CARGO_BIN_EXE_mlxcel-test-stub").to_owned()
}

/// A spawned-engine worker pointed at the stub.
fn worker(engine_port: u16, stop_timeout_secs: u64) -> std::sync::Arc<MlxcelWorker> {
    let mut env: HashMap<String, String> = HashMap::new();
    for (key, value) in [
        ("AUTH_ENABLED", "false".to_owned()),
        ("MODELS", "test-model".to_owned()),
        ("DEFAULT_MODEL", "test-model".to_owned()),
        ("MLXCEL_CAPABILITIES", "chat".to_owned()),
        ("MLXCEL_MODEL", "test-model".to_owned()),
        ("MLXCEL_BIN", stub_path()),
        ("MLXCEL_PORT", engine_port.to_string()),
        ("MLXCEL_SPAWN", "true".to_owned()),
        ("MLXCEL_READY_TIMEOUT_SECS", "10".to_owned()),
        ("MLXCEL_HEALTH_INTERVAL_SECS", "1".to_owned()),
        ("MLXCEL_HEALTH_FAILURES", "1".to_owned()),
        ("MLXCEL_WATCHDOG_KILL_SECS", "1".to_owned()),
        ("MLXCEL_STOP_TIMEOUT_SECS", stop_timeout_secs.to_string()),
        ("LOG_LEVEL", "warn".to_owned()),
    ] {
        env.insert(key.to_owned(), value);
    }
    let config = Config::from_env(&env).expect("test config is valid");
    MlxcelWorker::start(MlxcelConfig::from_config(&config).expect("worker config"))
}

fn pid_file(engine_port: u16) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("mlxcel-stub-{engine_port}.pid"))
}

fn read_pid(engine_port: u16) -> u32 {
    std::fs::read_to_string(pid_file(engine_port))
        .expect("the stub writes its pid")
        .trim()
        .parse()
        .expect("pid is a number")
}

fn is_alive(pid: u32) -> bool {
    // `kill(pid, 0)` probes existence without signalling.
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    if rc == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
}

async fn wait_for(condition: impl Fn() -> bool, bound: Duration, what: &str) {
    let deadline = Instant::now() + bound;
    while Instant::now() < deadline {
        if condition() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("timed out waiting for {what}");
}

#[tokio::test]
async fn the_watchdog_kills_an_engine_that_ignores_sigterm_and_restarts_it() {
    let engine_port = free_port();
    let _ = std::fs::remove_file(pid_file(engine_port));
    let worker = worker(engine_port, 1);

    assert!(
        worker.await_up(Duration::from_secs(10)).await,
        "the stub answers health and the worker comes up"
    );
    let first_pid = read_pid(engine_port);

    // The stub 500s after two probes, the watchdog declares it down, SIGTERM is
    // ignored, and the supervisor has to escalate.
    wait_for(
        || !worker.status().is_up(),
        Duration::from_secs(15),
        "the watchdog to declare the engine down",
    )
    .await;
    wait_for(
        || worker.status().is_up(),
        Duration::from_secs(15),
        "the supervisor to restart the engine",
    )
    .await;

    let second_pid = read_pid(engine_port);
    assert_ne!(first_pid, second_pid, "a new child replaced the wedged one");
    wait_for(
        || !is_alive(first_pid),
        Duration::from_secs(5),
        "the SIGTERM-ignoring child to be killed",
    )
    .await;

    worker.shutdown_and_wait(Duration::from_secs(10)).await;
    let _ = std::fs::remove_file(pid_file(engine_port));
}

#[tokio::test]
async fn a_process_shutdown_leaves_no_child_behind() {
    let engine_port = free_port();
    let _ = std::fs::remove_file(pid_file(engine_port));
    let worker = worker(engine_port, 1);

    assert!(
        worker.await_up(Duration::from_secs(10)).await,
        "the stub answers health and the worker comes up"
    );
    let pid = read_pid(engine_port);

    let started = Instant::now();
    worker.shutdown_and_wait(Duration::from_secs(5)).await;
    let elapsed = started.elapsed();

    // SIGTERM is ignored, so this is the stop-timeout (1 s) plus the SIGKILL.
    assert!(
        elapsed < Duration::from_secs(4),
        "shutdown finished inside its bound ({elapsed:?})"
    );
    wait_for(
        || !is_alive(pid),
        Duration::from_secs(5),
        "the engine child to be gone",
    )
    .await;
    let _ = std::fs::remove_file(pid_file(engine_port));
}
