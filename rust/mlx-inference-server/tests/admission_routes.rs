//! The single generation slot is visible on every generation surface.
//!
//! The engine runs `--parallel 1` and queues silently, so an unguarded route
//! answers 200 while the second caller waits behind the first (measured 18 s on
//! 2026-11-07). These tests pin the honest answer: the slot is taken, a
//! streaming body holds it to its last frame, and a request that cannot get it
//! is a 429 with `Retry-After`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt;

use mlx_inference_server::config::Config;
use mlx_inference_server::http::admission::Admission;
use mlx_inference_server::http::{AppState, router};
use mlx_inference_server::worker::{
    GenerateRequest, GenerateStream, ModelRecord, Worker, WorkerError, WorkerEvent, WorkerStatus,
};

/// A worker whose generation never produces an event: the stream stays open so
/// the response body lives until the test drops it.
struct PendingWorker {
    senders: Mutex<Vec<mpsc::UnboundedSender<WorkerEvent>>>,
}

impl PendingWorker {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            senders: Mutex::new(Vec::new()),
        })
    }
}

#[async_trait]
impl Worker for PendingWorker {
    async fn models(&self) -> Result<Vec<ModelRecord>, WorkerError> {
        Ok(vec![record()])
    }

    async fn generate(&self, _req: GenerateRequest) -> Result<GenerateStream, WorkerError> {
        let (tx, rx) = mpsc::unbounded_channel();
        self.senders.lock().expect("senders").push(tx);
        Ok(GenerateStream::new(0, None, rx))
    }

    async fn ping(&self) -> Result<(), WorkerError> {
        Ok(())
    }

    fn status(&self) -> WorkerStatus {
        WorkerStatus::Up
    }
}

fn record() -> ModelRecord {
    ModelRecord {
        id: "mlx-community/AREX-2-6bit".to_owned(),
        object: "model".to_owned(),
        created: 0,
        owned_by: "mlx-community".to_owned(),
        aliases: Vec::new(),
        is_default: true,
        max_context_length: Some(262_144),
        is_vlm: false,
    }
}

fn test_config() -> Config {
    let mut env = HashMap::new();
    env.insert("AUTH_ENABLED".to_owned(), "false".to_owned());
    Config::from_env(&env).expect("test config is valid")
}

/// The app with a private, never-waiting gate, so no test mutates the
/// process-global one.
fn app(worker: Arc<PendingWorker>, admission: Arc<Admission>) -> Router {
    let mut state = AppState::new(test_config(), worker);
    state.admission = admission;
    router(state)
}

fn chat_request(stream: bool) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "mlx-community/AREX-2-6bit",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": stream
            })
            .to_string(),
        ))
        .expect("request builds")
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
async fn chat_is_429_with_retry_after_when_the_slot_is_held() {
    let worker = PendingWorker::new();
    let gate = Arc::new(Admission::new(Duration::ZERO));
    let held = gate.acquire().await.expect("the slot is free");
    let app = app(worker, Arc::clone(&gate));

    let response = app.oneshot(chat_request(true)).await.expect("answers");
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    let retry_after = response.headers()[header::RETRY_AFTER]
        .to_str()
        .expect("retry-after")
        .to_owned();
    assert_eq!(retry_after, "1", "a zero wait still asks for a real retry");
    let body = body_json(response).await;
    assert_eq!(body["error"]["type"], "rate_limit_error");
    assert_eq!(body["error"]["code"], "429");

    drop(held);
}

#[tokio::test]
async fn a_streaming_body_holds_the_slot_until_it_is_dropped() {
    let worker = PendingWorker::new();
    let gate = Arc::new(Admission::new(Duration::ZERO));

    let first = app(Arc::clone(&worker), Arc::clone(&gate))
        .oneshot(chat_request(true))
        .await
        .expect("answers");
    assert_eq!(first.status(), StatusCode::OK, "the slot was free");

    let second = app(Arc::clone(&worker), Arc::clone(&gate))
        .oneshot(chat_request(true))
        .await
        .expect("answers");
    assert_eq!(
        second.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "the streaming body still owns the slot"
    );

    drop(first);
    let third = app(worker, gate)
        .oneshot(chat_request(true))
        .await
        .expect("answers");
    assert_eq!(
        third.status(),
        StatusCode::OK,
        "dropping the body released the slot"
    );
}

#[tokio::test]
async fn anthropic_overload_is_529_with_retry_after() {
    let worker = PendingWorker::new();
    let gate = Arc::new(Admission::new(Duration::ZERO));
    let held = gate.acquire().await.expect("the slot is free");
    let app = app(worker, gate);

    let request = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .header("anthropic-version", "2023-06-01")
        .body(Body::from(
            json!({
                "model": "mlx-community/AREX-2-6bit",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}]
            })
            .to_string(),
        ))
        .expect("request builds");
    let response = app.oneshot(request).await.expect("answers");
    assert_eq!(response.status(), StatusCode::from_u16(529).unwrap());
    assert!(response.headers().contains_key(header::RETRY_AFTER));
    let body = body_json(response).await;
    assert_eq!(body["error"]["type"], "overloaded_error");

    drop(held);
}
