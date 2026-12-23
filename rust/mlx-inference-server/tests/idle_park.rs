//! Front-side idle park/wake for spawned `mlxcel` children.
//!
//! Uses the `mlxcel-test-stub` bin target in healthy mode (via a per-test
//! wrapper script so env vars stay isolated between parallel tests): it stays
//! healthy until a control file says `fail`, and exits on SIGTERM.

#![cfg(unix)]

use std::collections::HashMap;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use mlx_inference_server::capability::Capability;
use mlx_inference_server::config::Config;
use mlx_inference_server::http::{AppState, router};
use mlx_inference_server::worker::mlxcel::{MlxcelConfig, MlxcelWorker};
use mlx_inference_server::worker::{
    EngineRequest, GenerateParams, GenerateRequest, GenerateStream, Worker, WorkerError,
    WorkerEvent,
};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio_stream::StreamExt;
use tower::ServiceExt;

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

fn args_file(port: u16) -> PathBuf {
    std::env::temp_dir().join(format!("mlxcel-stub-{port}.args"))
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

struct TestEngine {
    port: u16,
    dir: TempDir,
    health_file: PathBuf,
    worker: Arc<MlxcelWorker>,
    config: Config,
}

impl TestEngine {
    fn spawn(idle_park: Duration) -> Self {
        Self::spawn_with(idle_park, Duration::from_secs(10), None)
    }

    fn spawn_with(
        idle_park: Duration,
        ready_timeout: Duration,
        sleep_idle_secs: Option<u64>,
    ) -> Self {
        let port = free_port();
        let _ = std::fs::remove_file(pid_file(port));
        let _ = std::fs::remove_file(args_file(port));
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
            ("MLXCEL_HEALTH_FAILURES", "2".to_owned()),
            ("MLXCEL_WATCHDOG_KILL_SECS", "1".to_owned()),
            ("MLXCEL_STOP_TIMEOUT_SECS", "2".to_owned()),
            ("LOG_LEVEL", "warn".to_owned()),
        ] {
            env.insert(key.to_owned(), value.to_owned());
        }
        let config = Config::from_env(&env).expect("test config is valid");
        let mut worker_config = MlxcelConfig::from_config(&config).expect("worker config");
        worker_config.idle_park = idle_park;
        worker_config.ready_timeout = ready_timeout;
        worker_config.sleep_idle_secs = sleep_idle_secs;
        let worker = MlxcelWorker::start(worker_config);
        Self {
            port,
            dir,
            health_file,
            worker,
            config,
        }
    }

    async fn up(&self) -> u32 {
        assert!(
            self.worker.await_up(Duration::from_secs(10)).await,
            "the stub engine never came up"
        );
        read_pid(self.port)
    }

    fn set_health(&self, value: &str) {
        std::fs::write(&self.health_file, value).expect("write control file");
    }

    async fn wait_parked(&self, pid: u32) {
        wait_for(
            || !is_alive(pid),
            Duration::from_secs(8),
            "the idle child to be stopped",
        )
        .await;
    }

    async fn cleanup(&self) {
        self.worker.shutdown_and_wait(Duration::from_secs(5)).await;
        let _ = std::fs::remove_file(pid_file(self.port));
        let _ = std::fs::remove_file(args_file(self.port));
        let _ = &self.dir;
    }
}

fn generate_request() -> GenerateRequest {
    GenerateRequest {
        model: Some("test-model".to_owned()),
        messages: vec![json!({"role": "user", "content": "hi"})],
        params: GenerateParams::default(),
    }
}

async fn drain(mut stream: GenerateStream) -> Vec<WorkerEvent> {
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event);
    }
    events
}

async fn get_path(app: axum::Router, path: &str) -> axum::response::Response {
    app.oneshot(
        Request::builder()
            .method("GET")
            .uri(path)
            .body(Body::empty())
            .expect("request builds"),
    )
    .await
    .expect("router answers")
}

async fn body_json(response: axum::response::Response) -> Value {
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body collects")
        .to_bytes();
    serde_json::from_slice(&bytes).expect("body is JSON")
}

#[tokio::test]
async fn an_idle_child_is_parked_and_health_and_readiness_stay_green() {
    let engine = TestEngine::spawn(Duration::from_millis(200));
    let pid = engine.up().await;
    assert!(is_alive(pid));

    engine.wait_parked(pid).await;
    assert_eq!(
        read_pid(engine.port),
        pid,
        "no replacement child was spawned"
    );

    let app = router(AppState::new(
        engine.config.clone(),
        Arc::clone(&engine.worker) as Arc<dyn Worker>,
    ));
    let response = get_path(app.clone(), "/health/ready").await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(body_json(response).await, json!({"ready": true}));

    let response = get_path(app, "/health").await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["status"], "healthy");
    assert_eq!(body["models_loaded"], json!(["test-model"]));

    engine.cleanup().await;
}

#[tokio::test]
async fn a_parked_child_is_not_respawned_until_a_request_wakes_it() {
    let engine = TestEngine::spawn(Duration::from_millis(150));
    let pid = engine.up().await;
    engine.wait_parked(pid).await;

    // Several idle windows pass with no request: the parked child stays dead
    // and no replacement is spawned.
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert!(!is_alive(pid), "parked child stays stopped");
    assert_eq!(
        read_pid(engine.port),
        pid,
        "the supervisor must not respawn while parked"
    );

    engine.cleanup().await;
}

#[tokio::test]
async fn a_generate_request_wakes_a_parked_child_and_concurrent_callers_wait() {
    let engine = TestEngine::spawn(Duration::from_millis(150));
    let first_pid = engine.up().await;
    engine.wait_parked(first_pid).await;

    let (a, b) = tokio::join!(
        async {
            let stream = engine.worker.generate(generate_request()).await?;
            Ok::<_, WorkerError>(drain(stream).await)
        },
        async {
            let stream = engine.worker.generate(generate_request()).await?;
            Ok::<_, WorkerError>(drain(stream).await)
        },
    );
    for result in [a, b] {
        let events = result.expect("a concurrent wake request must not fail with 503");
        assert!(
            events
                .iter()
                .any(|event| matches!(event, WorkerEvent::Done { .. })),
            "generation completed after wake: {events:?}"
        );
    }

    let second_pid = read_pid(engine.port);
    assert_ne!(
        second_pid, first_pid,
        "a fresh child served the woken request"
    );
    assert!(is_alive(second_pid));
    assert!(engine.worker.status().is_up());

    engine.cleanup().await;
}

#[tokio::test]
async fn a_forward_request_wakes_a_parked_child() {
    let engine = TestEngine::spawn(Duration::from_millis(150));
    let first_pid = engine.up().await;
    engine.wait_parked(first_pid).await;

    let response = engine
        .worker
        .forward(
            Capability::Image,
            EngineRequest {
                content_type: Some("application/json".to_owned()),
                body: axum::body::Bytes::from_static(br#"{"prompt":"a cat"}"#),
            },
        )
        .await
        .expect("forward wakes the parked child");
    assert_eq!(response.status, 200);
    let second_pid = read_pid(engine.port);
    assert_ne!(second_pid, first_pid);
    assert!(is_alive(second_pid));

    engine.cleanup().await;
}

#[tokio::test]
async fn a_child_with_an_in_flight_stream_is_not_parked() {
    let engine = TestEngine::spawn(Duration::from_millis(150));
    let pid = engine.up().await;

    // Hold the stream (and its in-flight guard) without dropping it.
    let stream = engine
        .worker
        .generate(generate_request())
        .await
        .expect("generation starts");

    // Well past the idle window: the child must still be running.
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(is_alive(pid), "no park while a generation stream is held");
    assert_eq!(read_pid(engine.port), pid);

    drop(stream);
    engine.wait_parked(pid).await;
    engine.cleanup().await;
}

#[tokio::test]
async fn a_failed_wake_surfaces_unavailable() {
    let engine =
        TestEngine::spawn_with(Duration::from_millis(150), Duration::from_millis(400), None);
    let pid = engine.up().await;
    engine.wait_parked(pid).await;

    // The next spawn never becomes healthy.
    engine.set_health("fail");
    let error = match engine.worker.generate(generate_request()).await {
        Ok(_) => panic!("a failed wake must not return a stream"),
        Err(error) => error,
    };
    assert!(
        matches!(error, WorkerError::Unavailable(_)),
        "failed wake surfaces Unavailable: {error:?}"
    );

    engine.cleanup().await;
}

#[tokio::test]
async fn the_sleep_idle_flag_is_forwarded_to_the_engine() {
    let engine = TestEngine::spawn_with(Duration::ZERO, Duration::from_secs(10), Some(120));
    let _pid = engine.up().await;
    let args = std::fs::read_to_string(args_file(engine.port)).expect("stub wrote its argv");
    let args: Vec<&str> = args.lines().collect();
    let position = args
        .iter()
        .position(|arg| *arg == "--sleep-idle-seconds")
        .unwrap_or_else(|| panic!("sleep-idle flag missing from argv: {args:?}"));
    assert_eq!(args.get(position + 1), Some(&"120"));

    engine.cleanup().await;
}
