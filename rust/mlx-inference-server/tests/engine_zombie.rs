//! Front-side detection of mlxcel's failed-reload zombie in a spawned child.
//!
//! mlxcel 0.8.1 leaves `loaded = true` when an idle-sleep wake reload fails,
//! so `/health` keeps answering 200 while `/props` reports
//! `capabilities.generation: false` and `is_sleeping: false`. The health monitor
//! must notice that on a chat engine and have the supervisor replace the child.

#![cfg(unix)]

use std::collections::HashMap;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use mlx_inference_server::config::Config;
use mlx_inference_server::worker::mlxcel::{MlxcelConfig, MlxcelWorker};
use mlx_inference_server::worker::{Worker, WorkerStatus};

fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind a probe port");
    listener.local_addr().expect("address").port()
}

fn stub_path() -> String {
    env!("CARGO_BIN_EXE_mlxcel-test-stub").to_owned()
}

fn pid_file(port: u16) -> PathBuf {
    std::env::temp_dir().join(format!("mlxcel-stub-{port}.pid"))
}

fn read_pid(port: u16) -> u32 {
    std::fs::read_to_string(pid_file(port))
        .expect("the stub writes its pid")
        .trim()
        .parse()
        .expect("pid is a number")
}

fn is_alive(pid: u32) -> bool {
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
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("timed out waiting for {what}");
}

#[tokio::test]
async fn the_monitor_restarts_a_spawned_child_whose_reload_failed() {
    let port = free_port();
    let _ = std::fs::remove_file(pid_file(port));
    let dir = tempfile::tempdir().expect("tempdir");
    let health_file = dir.path().join("health");
    std::fs::write(&health_file, "ok").expect("write control file");
    let script = dir.path().join("engine.sh");
    let script_body = format!(
        "#!/bin/sh\nexport MLXCEL_STUB_HEALTH_OK=1\nexport MLXCEL_STUB_IGNORE_SIGTERM=0\nexport MLXCEL_STUB_HEALTH_FILE='{}'\nexec '{}' \"$@\"\n",
        health_file.display(),
        stub_path()
    );
    std::fs::write(&script, script_body).expect("write wrapper");
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
        .expect("chmod wrapper");

    let mut env: HashMap<String, String> = HashMap::new();
    for (key, value) in [
        ("AUTH_ENABLED", "false".to_owned()),
        ("MODELS", "test-model".to_owned()),
        ("DEFAULT_MODEL", "test-model".to_owned()),
        ("MLXCEL_CAPABILITIES", "chat".to_owned()),
        ("MLXCEL_MODEL", "test-model".to_owned()),
        ("MLXCEL_BIN", script.display().to_string()),
        ("MLXCEL_PORT", port.to_string()),
        ("MLXCEL_SPAWN", "true".to_owned()),
        ("MLXCEL_READY_TIMEOUT_SECS", "10".to_owned()),
        ("MLXCEL_HEALTH_INTERVAL_SECS", "1".to_owned()),
        ("MLXCEL_HEALTH_FAILURES", "1".to_owned()),
        ("MLXCEL_WATCHDOG_KILL_SECS", "1".to_owned()),
        ("MLXCEL_STOP_TIMEOUT_SECS", "2".to_owned()),
        ("LOG_LEVEL", "warn".to_owned()),
    ] {
        env.insert(key.to_owned(), value);
    }
    let config = Config::from_env(&env).expect("test config is valid");
    let worker = MlxcelWorker::start(MlxcelConfig::from_config(&config).expect("worker config"));
    assert!(
        worker.await_up(Duration::from_secs(10)).await,
        "the stub engine never came up"
    );
    let first_pid = read_pid(port);
    assert!(is_alive(first_pid));

    // `/health` still answers 200, `/props` reports generation unavailable.
    std::fs::write(&health_file, "zombie").expect("write zombie control");
    wait_for(
        || !worker.status().is_up(),
        Duration::from_secs(10),
        "the monitor to declare the zombie engine down",
    )
    .await;
    assert!(
        matches!(worker.status(), WorkerStatus::Down { .. }),
        "the zombie must leave Up: {:?}",
        worker.status()
    );

    // `/health` stayed 200 throughout, so only the failed-reload detection could
    // have marked the engine down. Let the replacement child be healthy and
    // prove the supervisor replaces the zombie.
    std::fs::write(&health_file, "ok").expect("write healthy control");
    wait_for(
        || worker.status().is_up() && read_pid(port) != first_pid,
        Duration::from_secs(15),
        "the supervisor to replace the zombie child",
    )
    .await;
    wait_for(
        || !is_alive(first_pid),
        Duration::from_secs(5),
        "the zombie child to exit",
    )
    .await;
    assert!(is_alive(read_pid(port)));

    worker.shutdown_and_wait(Duration::from_secs(5)).await;
    let _ = std::fs::remove_file(pid_file(port));
}
