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
use mlx_inference_server::gpu_lock::{GpuLock, GpuPriority};
use mlx_inference_server::http::{AppState, router};
use mlx_inference_server::worker::mlxcel::{MlxcelConfig, MlxcelWorker};
use mlx_inference_server::worker::{
    EngineRequest, GenerateParams, GenerateRequest, GenerateStream, GpuLockedWorker, Worker,
    WorkerError, WorkerEvent, WorkerState,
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
        Self::spawn_with_env(idle_park, ready_timeout, sleep_idle_secs, &[])
    }

    fn spawn_with_env(
        idle_park: Duration,
        ready_timeout: Duration,
        sleep_idle_secs: Option<u64>,
        extra_env: &[(&str, &str)],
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
        for (key, value) in extra_env {
            env.insert((*key).to_owned(), (*value).to_owned());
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
            || !is_alive(pid) && self.worker.snapshot().state == WorkerState::Parked,
            Duration::from_secs(8),
            "the idle child to be parked",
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

async fn post_json(
    app: axum::Router,
    path: &str,
    headers: &[(&str, &str)],
    body: &'static str,
) -> axum::response::Response {
    let mut builder = Request::builder().method("POST").uri(path);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    app.oneshot(
        builder
            .header("content-type", "application/json")
            .body(Body::from(body))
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

async fn body_text(response: axum::response::Response) -> String {
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body collects")
        .to_bytes();
    String::from_utf8(bytes.to_vec()).expect("body is UTF-8")
}

/// Read one sample's value out of a Prometheus text body.
fn metric_value(body: &str, name: &str) -> f64 {
    for line in body.lines() {
        if let Some(rest) = line.strip_prefix(name)
            && let Some(value) = rest.strip_prefix(' ')
        {
            return value.trim().parse().expect("metric value is a number");
        }
    }
    panic!("metric {name} missing from body:\n{body}");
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

    let response = get_path(app.clone(), "/health").await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["status"], "healthy");
    assert_eq!(body["models_loaded"], json!(["test-model"]));
    assert_eq!(body["worker_state"], "parked");
    assert_eq!(body["parked"], true);
    assert_eq!(body["is_sleeping"], false);

    let response = get_path(app, "/metrics").await;
    assert_eq!(response.status(), StatusCode::OK);
    let metrics = body_text(response).await;
    assert_eq!(metric_value(&metrics, "mlx_inference_worker_parked"), 1.0);
    assert_eq!(
        metric_value(&metrics, "mlx_inference_idle_parks_total"),
        1.0
    );
    assert_eq!(
        metric_value(&metrics, "mlx_inference_idle_wakes_total"),
        0.0
    );
    assert_eq!(
        metric_value(&metrics, "mlx_inference_idle_wake_seconds"),
        0.0
    );
    assert_eq!(metric_value(&metrics, "mlx_inference_worker_sleeping"), 0.0);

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

    let (a, b) = tokio::time::timeout(Duration::from_secs(4), async {
        tokio::join!(
            async {
                let stream = engine.worker.generate(generate_request()).await?;
                Ok::<_, WorkerError>(drain(stream).await)
            },
            async {
                let stream = engine.worker.generate(generate_request()).await?;
                Ok::<_, WorkerError>(drain(stream).await)
            },
        )
    })
    .await
    .expect("a parked worker wakes promptly without polling");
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
    let snapshot = engine.worker.snapshot();
    assert_eq!(snapshot.state, WorkerState::Running);
    assert_eq!(snapshot.parks_total, 1);
    assert_eq!(snapshot.wakes_total, 1);
    assert!(
        snapshot.last_wake_seconds.expect("wake duration recorded") > 0.0,
        "a completed wake records its duration"
    );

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
                priority: GpuPriority::Normal,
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

#[tokio::test]
async fn the_sleep_idle_flag_is_omitted_when_unset() {
    let engine = TestEngine::spawn_with(Duration::ZERO, Duration::from_secs(10), None);
    let _pid = engine.up().await;
    let args = std::fs::read_to_string(args_file(engine.port)).expect("stub wrote its argv");
    assert!(
        !args.lines().any(|arg| arg == "--sleep-idle-seconds"),
        "an unset sleep-idle knob must not be forwarded: {args}"
    );
    assert!(
        !args.contains("--sleep-idle-seconds"),
        "no partial flag either: {args}"
    );

    engine.cleanup().await;
}

#[tokio::test]
async fn engine_sleeping_is_cached_from_the_health_monitor_probes() {
    let engine = TestEngine::spawn(Duration::ZERO);
    let _pid = engine.up().await;
    assert!(!engine.worker.snapshot().sleeping, "awake by default");

    let app = router(AppState::new(
        engine.config.clone(),
        Arc::clone(&engine.worker) as Arc<dyn Worker>,
    ));

    engine.set_health("sleeping");
    wait_for(
        || engine.worker.snapshot().sleeping,
        Duration::from_secs(6),
        "the monitor to cache is_sleeping",
    )
    .await;
    let response = get_path(app.clone(), "/health").await;
    let body = body_json(response).await;
    assert_eq!(body["is_sleeping"], true);

    let response = get_path(app.clone(), "/metrics").await;
    let metrics = body_text(response).await;
    assert_eq!(metric_value(&metrics, "mlx_inference_worker_sleeping"), 1.0);

    engine.set_health("ok");
    wait_for(
        || !engine.worker.snapshot().sleeping,
        Duration::from_secs(6),
        "the monitor to observe the engine awake again",
    )
    .await;
    let response = get_path(app, "/health").await;
    let body = body_json(response).await;
    assert_eq!(body["is_sleeping"], false);

    engine.cleanup().await;
}

/// Drive a parked worker into `Waking` with the replacement child unable to
/// become healthy, then assert `/health`, `/health/ready` and `/v1/models` stay
/// green for the whole wake window. Once the engine recovers, the wake request
/// itself completes.
async fn assert_serviceable_during_waking(engine: &TestEngine, model_id: &str, capability: &str) {
    let first_pid = engine.up().await;
    engine.wait_parked(first_pid).await;

    // Keep the replacement child unhealthy so the worker stays in Waking.
    engine.set_health("fail");
    let wake = {
        let worker = Arc::clone(&engine.worker);
        tokio::spawn(async move { worker.generate(generate_request()).await })
    };
    wait_for(
        || read_pid(engine.port) != first_pid,
        Duration::from_secs(5),
        "the waking replacement child to spawn",
    )
    .await;

    let app = router(AppState::new(
        engine.config.clone(),
        Arc::clone(&engine.worker) as Arc<dyn Worker>,
    ));

    let response = get_path(app.clone(), "/health").await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(
        body["status"], "healthy",
        "chat/image host healthy in Waking"
    );
    assert_eq!(body["models_loaded"], json!([model_id]));
    assert_eq!(body["default_model"], json!(model_id));
    assert_eq!(body["capabilities"][capability], json!("up"));
    assert_eq!(body["worker_state"], "waking");
    assert_eq!(body["parked"], false);

    let response = get_path(app.clone(), "/health/ready").await;
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "readiness stays 200 while waking"
    );
    assert_eq!(body_json(response).await, json!({"ready": true}));

    let response = get_path(app.clone(), "/v1/models").await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["data"][0]["id"], json!(model_id));

    let response = get_path(app.clone(), "/metrics").await;
    assert_eq!(response.status(), StatusCode::OK);
    let metrics = body_text(response).await;
    assert_eq!(metric_value(&metrics, "mlx_inference_worker_parked"), 0.0);
    assert_eq!(
        metric_value(&metrics, "mlx_inference_idle_parks_total"),
        1.0
    );
    assert_eq!(
        metric_value(&metrics, "mlx_inference_idle_wakes_total"),
        1.0
    );

    // Let the wake finish and prove the request that woke it still completes.
    engine.set_health("ok");
    let stream = tokio::time::timeout(Duration::from_secs(8), wake)
        .await
        .expect("wake completes after the engine becomes healthy")
        .expect("join")
        .expect("the waking request succeeds");
    let events = drain(stream).await;
    assert!(
        events
            .iter()
            .any(|event| matches!(event, WorkerEvent::Done { .. })),
        "the waking request generated after the reload: {events:?}"
    );
    let second_pid = read_pid(engine.port);
    assert_ne!(second_pid, first_pid);
    assert!(is_alive(second_pid));
    assert!(engine.worker.status().is_up());

    let response = get_path(app.clone(), "/health").await;
    let body = body_json(response).await;
    assert_eq!(body["worker_state"], "running");
    assert_eq!(body["parked"], false);

    let response = get_path(app, "/metrics").await;
    let metrics = body_text(response).await;
    assert_eq!(metric_value(&metrics, "mlx_inference_worker_parked"), 0.0);
    assert_eq!(
        metric_value(&metrics, "mlx_inference_idle_parks_total"),
        1.0
    );
    assert_eq!(
        metric_value(&metrics, "mlx_inference_idle_wakes_total"),
        1.0
    );
    assert!(
        metric_value(&metrics, "mlx_inference_idle_wake_seconds") > 0.0,
        "the completed wake duration is exposed"
    );

    engine.cleanup().await;
}

#[tokio::test]
async fn a_chat_host_stays_healthy_and_ready_while_waking() {
    let engine = TestEngine::spawn_with(Duration::from_millis(150), Duration::from_secs(5), None);
    assert_serviceable_during_waking(&engine, "test-model", "chat").await;
}

#[tokio::test]
async fn an_image_only_host_stays_healthy_and_ready_while_waking() {
    let engine = TestEngine::spawn_with_env(
        Duration::from_millis(150),
        Duration::from_secs(5),
        None,
        &[
            ("MLXCEL_CAPABILITIES", "image"),
            ("MLXCEL_IMAGE_MODEL", "test-image-model"),
        ],
    );
    assert_serviceable_during_waking(&engine, "test-image-model", "image").await;
}

#[tokio::test]
async fn a_request_resets_the_idle_timer() {
    let engine = TestEngine::spawn(Duration::from_millis(600));
    let pid = engine.up().await;

    // Let most of the idle window pass, then serve a request.
    tokio::time::sleep(Duration::from_millis(350)).await;
    let stream = engine
        .worker
        .generate(generate_request())
        .await
        .expect("generation starts");
    let _ = drain(stream).await;

    // The original window has now elapsed, but the request restarted it: the
    // child must still be running until a full fresh window goes idle.
    tokio::time::sleep(Duration::from_millis(450)).await;
    assert!(is_alive(pid), "the request reset the idle timer");
    assert_eq!(read_pid(engine.port), pid);

    engine.wait_parked(pid).await;
    engine.cleanup().await;
}

#[tokio::test]
async fn shutdown_while_parked_stops_supervision_without_respawning() {
    let engine = TestEngine::spawn(Duration::from_millis(150));
    let pid = engine.up().await;
    engine.wait_parked(pid).await;

    tokio::time::timeout(
        Duration::from_secs(5),
        engine.worker.shutdown_and_wait(Duration::from_secs(5)),
    )
    .await
    .expect("shutdown returns while parked");
    assert!(
        !engine.worker.status().is_up(),
        "shutdown leaves the worker down"
    );

    tokio::time::sleep(Duration::from_millis(400)).await;
    assert!(!is_alive(pid), "the parked child stays stopped");
    assert_eq!(
        read_pid(engine.port),
        pid,
        "no replacement child is spawned after shutdown"
    );

    let _ = std::fs::remove_file(pid_file(engine.port));
    let _ = std::fs::remove_file(args_file(engine.port));
    let _ = &engine.dir;
}

#[tokio::test]
async fn a_failed_wake_is_retried_and_recovers() {
    let engine =
        TestEngine::spawn_with(Duration::from_millis(150), Duration::from_millis(350), None);
    let first_pid = engine.up().await;
    engine.wait_parked(first_pid).await;

    engine.set_health("fail");
    let error = match engine.worker.generate(generate_request()).await {
        Ok(_) => panic!("a failed wake must not return a stream"),
        Err(error) => error,
    };
    assert!(matches!(error, WorkerError::Unavailable(_)));

    // The engine recovers; the supervisor's own retry brings it back up, and a
    // later request succeeds without another explicit wake.
    engine.set_health("ok");
    let deadline = Instant::now() + Duration::from_secs(8);
    let stream = loop {
        match engine.worker.generate(generate_request()).await {
            Ok(stream) => break stream,
            Err(_) if Instant::now() < deadline => {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            Err(err) => panic!("worker did not recover after a failed wake: {err:?}"),
        }
    };
    let events = drain(stream).await;
    assert!(
        events
            .iter()
            .any(|event| matches!(event, WorkerEvent::Done { .. })),
        "a retried wake eventually generates: {events:?}"
    );
    assert!(engine.worker.status().is_up());
    let recovered_pid = read_pid(engine.port);
    assert_ne!(recovered_pid, first_pid);
    assert!(is_alive(recovered_pid));

    engine.cleanup().await;
}

#[tokio::test]
async fn spawn_false_ignores_the_idle_park_knob() {
    let port = free_port();
    let _ = std::fs::remove_file(pid_file(port));
    let _ = std::fs::remove_file(args_file(port));
    let dir = tempfile::tempdir().expect("tempdir");
    let health_file = dir.path().join("health");
    std::fs::write(&health_file, "ok").expect("write control file");
    let mut external = std::process::Command::new(stub_path())
        .arg("--port")
        .arg(port.to_string())
        .env("MLXCEL_STUB_HEALTH_OK", "1")
        .env("MLXCEL_STUB_IGNORE_SIGTERM", "0")
        .env("MLXCEL_STUB_HEALTH_FILE", &health_file)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("external stub starts");
    let external_pid = external.id();
    wait_for(
        || {
            std::fs::read_to_string(pid_file(port))
                .map(|pid| pid.trim() == external_pid.to_string())
                .unwrap_or(false)
        },
        Duration::from_secs(5),
        "the external stub to write its pid",
    )
    .await;

    let stub_arg = stub_path();
    let port_arg = port.to_string();
    let mut env: HashMap<String, String> = HashMap::new();
    for (key, value) in [
        ("AUTH_ENABLED", "false"),
        ("MODELS", "test-model"),
        ("MLXCEL_CAPABILITIES", "chat"),
        ("MLXCEL_MODEL", "test-model"),
        ("MLXCEL_BIN", stub_arg.as_str()),
        ("MLXCEL_PORT", port_arg.as_str()),
        ("MLXCEL_SPAWN", "false"),
        ("LOG_LEVEL", "warn"),
    ] {
        env.insert(key.to_owned(), value.to_owned());
    }
    let config = Config::from_env(&env).expect("test config is valid");
    let mut worker_config = MlxcelConfig::from_config(&config).expect("worker config");
    assert!(!worker_config.spawn);
    // Bypass parse-time validation on purpose: the worker itself must ignore a
    // park window for an externally managed engine.
    worker_config.idle_park = Duration::from_millis(150);
    let worker = MlxcelWorker::start(worker_config);
    assert!(
        worker.await_up(Duration::from_secs(5)).await,
        "external engine comes up"
    );

    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(is_alive(external_pid), "external engine must not be parked");
    assert_eq!(
        read_pid(port),
        external_pid,
        "no replacement child was spawned"
    );
    assert!(worker.status().is_up());

    worker.shutdown();
    let _ = external.kill();
    let _ = external.wait();
    let _ = std::fs::remove_file(pid_file(port));
    let _ = std::fs::remove_file(args_file(port));
}

#[tokio::test]
async fn tokenize_while_parked_is_503_and_does_not_wake() {
    let engine = TestEngine::spawn(Duration::from_millis(150));
    let pid = engine.up().await;
    engine.wait_parked(pid).await;

    let error = engine
        .worker
        .tokenize("hello")
        .await
        .expect_err("tokenize does not wake a parked child");
    assert!(
        matches!(error, WorkerError::Unavailable(_)),
        "parked tokenize is unavailable: {error:?}"
    );
    assert!(!is_alive(pid));
    assert_eq!(
        read_pid(engine.port),
        pid,
        "tokenize must not respawn the parked child"
    );

    let app = router(AppState::new(
        engine.config.clone(),
        Arc::clone(&engine.worker) as Arc<dyn Worker>,
    ));
    let response = post_json(
        app,
        "/v1/messages/count_tokens",
        &[("anthropic-version", "2023-06-01")],
        r#"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = body_json(response).await;
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "overloaded_error");

    engine.cleanup().await;
}

#[tokio::test]
async fn a_request_waiting_on_the_gpu_lock_keeps_the_child_running() {
    let engine = TestEngine::spawn(Duration::from_millis(150));
    let pid = engine.up().await;

    let dir = tempfile::tempdir().expect("tempdir");
    let lock_path = dir.path().join("gpu.lock");
    let holder = GpuLock::new(&lock_path, Duration::from_secs(1))
        .acquire()
        .await
        .expect("lock acquires")
        .expect("lock guard");

    let locked: Arc<dyn Worker> = Arc::new(GpuLockedWorker::new(
        Arc::clone(&engine.worker) as Arc<dyn Worker>,
        GpuLock::new(&lock_path, Duration::from_secs(5)),
    ));
    let request = tokio::spawn(async move {
        let stream = locked.generate(generate_request()).await?;
        Ok::<_, WorkerError>(drain(stream).await)
    });

    // The request is queued behind another service's GPU job. Well past the
    // idle window the child must still be running: the in-flight guard was
    // entered before the lock wait.
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(
        is_alive(pid),
        "waiting on the GPU lock must prevent idle park"
    );
    assert_eq!(read_pid(engine.port), pid);

    drop(holder);
    let events = tokio::time::timeout(Duration::from_secs(5), request)
        .await
        .expect("request finishes after the lock is released")
        .expect("join")
        .expect("generation succeeds");
    assert!(
        events
            .iter()
            .any(|event| matches!(event, WorkerEvent::Done { .. }))
    );

    engine.cleanup().await;
}
