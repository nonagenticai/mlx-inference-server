//! When the shared GPU lock stays busy past its bounded wait, every HTTP
//! surface reports the gpu-busy reason as a 503 with a sensible `Retry-After`
//! hint — never "No models loaded" and never the old 1 s retry hint.

#![cfg(unix)]

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::Router;
use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, Request, StatusCode, header};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use mlx_inference_server::capability::Capability;
use mlx_inference_server::config::Config;
use mlx_inference_server::gpu_lock::GpuLock;
use mlx_inference_server::http::{AppState, router};
use mlx_inference_server::worker::{
    EngineRequest, EngineResponse, GenerateRequest, GenerateStream, GpuLockedWorker, ModelRecord,
    Worker, WorkerError, WorkerStatus,
};

static ALL_CAPS: [Capability; 6] = Capability::ALL;
const RETRY_AFTER: &str = "30";

struct BlockedWorker;

#[async_trait]
impl Worker for BlockedWorker {
    async fn models(&self) -> Result<Vec<ModelRecord>, WorkerError> {
        Ok(vec![ModelRecord {
            id: "mlx-community/AREX-2-6bit".to_owned(),
            object: "model".to_owned(),
            created: 0,
            owned_by: "mlx-community".to_owned(),
            aliases: vec!["arex-2-6b".to_owned()],
            is_default: true,
            max_context_length: Some(262_144),
            is_vlm: true,
        }])
    }

    async fn generate(&self, _req: GenerateRequest) -> Result<GenerateStream, WorkerError> {
        Err(WorkerError::Unavailable(
            "the lock should have failed before the engine was called".to_owned(),
        ))
    }

    fn capabilities(&self) -> &[Capability] {
        &ALL_CAPS
    }

    async fn forward(
        &self,
        _capability: Capability,
        _request: EngineRequest,
    ) -> Result<EngineResponse, WorkerError> {
        Err(WorkerError::Unavailable(
            "the lock should have failed before the engine was called".to_owned(),
        ))
    }

    async fn ping(&self) -> Result<(), WorkerError> {
        Ok(())
    }

    fn status(&self) -> WorkerStatus {
        WorkerStatus::Up
    }
}

fn test_config() -> Config {
    let mut env = HashMap::new();
    env.insert("AUTH_ENABLED".to_owned(), "false".to_owned());
    let mut config = Config::from_env(&env).expect("test config is valid");
    config.mlxcel_capabilities = ALL_CAPS.to_vec();
    config.tts_request_timeout = Duration::from_secs(2);
    config
}

fn app(lock_path: &std::path::Path) -> Router {
    // The inner worker holds the real lock; `AppState::new` adds its own
    // (disabled when GPU_LOCK_FILE is unset) wrapper for the rest of the tests.
    let inner = Arc::new(GpuLockedWorker::new(
        Arc::new(BlockedWorker),
        GpuLock::new(lock_path, Duration::ZERO),
    ));
    router(AppState::new(test_config(), inner))
}

async fn post(
    app: Router,
    path: &str,
    headers: &[(&str, &str)],
    body: impl Into<Body>,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let mut builder = Request::builder()
        .method("POST")
        .uri(path)
        .header(header::CONTENT_TYPE, "application/json");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let response = app
        .oneshot(builder.body(body.into()).expect("request builds"))
        .await
        .expect("router answers");
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body collects")
        .to_bytes()
        .to_vec();
    (status, headers, bytes)
}

fn assert_gpu_busy(status: StatusCode, headers: &HeaderMap, body: &[u8]) {
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body: {body:?}");
    assert_eq!(
        headers
            .get(header::RETRY_AFTER)
            .and_then(|value| value.to_str().ok()),
        Some(RETRY_AFTER),
        "a gpu-busy 503 carries the engine-availability retry hint"
    );
    let text = String::from_utf8_lossy(body);
    assert!(
        text.to_ascii_lowercase().contains("gpu busy"),
        "the reason must survive: {text}"
    );
    assert!(
        !text.contains("No models loaded"),
        "a busy GPU is not 'no models loaded': {text}"
    );
}

fn png_data_url() -> String {
    let mut png = Vec::new();
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    png.extend_from_slice(&13u32.to_be_bytes());
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&40u32.to_be_bytes());
    png.extend_from_slice(&30u32.to_be_bytes());
    format!("data:image/png;base64,{}", STANDARD.encode(&png))
}

#[tokio::test]
async fn chat_shaped_routes_report_gpu_busy_with_retry_after() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("gpu.lock");
    let _held = GpuLock::new(&path, Duration::from_millis(200))
        .acquire()
        .await
        .expect("acquire")
        .expect("guard");

    let (status, headers, body) = post(
        app(&path),
        "/v1/chat/completions",
        &[],
        json!({
            "model": "mlx-community/AREX-2-6bit",
            "messages": [{"role": "user", "content": "hi"}],
        })
        .to_string(),
    )
    .await;
    assert_gpu_busy(status, &headers, &body);

    let (status, headers, body) = post(
        app(&path),
        "/v1/completions",
        &[],
        json!({"model": "mlx-community/AREX-2-6bit", "prompt": "hi"}).to_string(),
    )
    .await;
    assert_gpu_busy(status, &headers, &body);

    let (status, headers, body) = post(
        app(&path),
        "/v1/ocr",
        &[],
        json!({"document": {"type": "image_url", "image_url": png_data_url()}}).to_string(),
    )
    .await;
    assert_gpu_busy(status, &headers, &body);

    let (status, headers, body) = post(
        app(&path),
        "/v1/messages",
        &[("anthropic-version", "2023-06-01")],
        json!({
            "model": "mlx-community/AREX-2-6bit",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
        })
        .to_string(),
    )
    .await;
    assert_gpu_busy(status, &headers, &body);
    let parsed: Value = serde_json::from_slice(&body).expect("anthropic error envelope");
    assert_eq!(parsed["type"], "error");
    assert_eq!(parsed["error"]["type"], "overloaded_error");
}

#[tokio::test]
async fn capability_routes_report_gpu_busy_with_retry_after() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("gpu.lock");
    let _held = GpuLock::new(&path, Duration::from_millis(200))
        .acquire()
        .await
        .expect("acquire")
        .expect("guard");

    for (route, body) in [
        ("/v1/audio/speech", json!({"input": "Hello."}).to_string()),
        ("/api/tts/synthesize", json!({"text": "Hello."}).to_string()),
        (
            "/v1/images/generations",
            json!({"prompt": "a lighthouse"}).to_string(),
        ),
        (
            "/v1/embeddings",
            json!({"model": "x", "input": "hello"}).to_string(),
        ),
        (
            "/v1/audio/transcriptions",
            "multipart-form-bytes".to_owned(),
        ),
    ] {
        let (status, headers, response_body) = post(app(&path), route, &[], body).await;
        assert_gpu_busy(status, &headers, &response_body);
    }
}

#[tokio::test]
async fn an_unreachable_engine_is_a_503_with_retry_after_and_reason() {
    let worker = Arc::new(BlockedWorker);
    let response = router(AppState::new(test_config(), worker))
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "mlx-community/AREX-2-6bit",
                        "messages": [{"role": "user", "content": "hi"}],
                    })
                    .to_string(),
                ))
                .expect("request builds"),
        )
        .await
        .expect("router answers");
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        response
            .headers()
            .get(header::RETRY_AFTER)
            .and_then(|value| value.to_str().ok()),
        Some(RETRY_AFTER)
    );
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body collects")
        .to_bytes();
    let text = String::from_utf8_lossy(&bytes);
    assert!(
        text.contains("the lock should have failed before"),
        "the engine reason is preserved: {text}"
    );
}
