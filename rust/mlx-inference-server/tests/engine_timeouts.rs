//! Engine calls are bounded: a peer that accepts a connection and never answers
//! must not pin a request forever.
//!
//! `generate` bounds time-to-headers only — the stream itself is not cut — so
//! the fake engine here answers `/health` and then never writes a response to
//! the generation or tokenize routes.

#![cfg(unix)]

use std::time::Duration;

use axum::Json;
use axum::Router;
use axum::routing::{get, post};
use serde_json::{Value, json};

use mlx_inference_server::worker::mlxcel::{MlxcelConfig, MlxcelWorker};
use mlx_inference_server::worker::{GenerateParams, GenerateRequest, Worker};

async fn health() -> &'static str {
    r#"{"status":"ok"}"#
}

async fn models() -> Json<Value> {
    Json(json!({"data": [{"id": "test-model", "meta": {"n_ctx": 4096}}]}))
}

/// Accept the request and never answer it.
async fn never_answers() -> &'static str {
    tokio::time::sleep(Duration::from_secs(60)).await;
    "{}"
}

async fn start_engine() -> String {
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(never_answers))
        .route("/tokenize", post(never_answers));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind the fake engine");
    let port = listener.local_addr().expect("address").port();
    tokio::spawn(async move {
        axum::serve(listener, app)
            .await
            .expect("fake engine serves");
    });
    format!("http://127.0.0.1:{port}")
}

fn worker(base_url: String) -> std::sync::Arc<MlxcelWorker> {
    let mut config = MlxcelConfig::for_test(base_url, "test-model");
    config.generate_timeout = Duration::from_millis(200);
    config.tokenize_timeout = Duration::from_millis(200);
    MlxcelWorker::start(config)
}

#[tokio::test]
async fn generate_gives_up_when_the_engine_never_sends_headers() {
    let worker = worker(start_engine().await);
    assert!(
        worker.await_up(Duration::from_secs(5)).await,
        "the engine answers health"
    );

    let started = std::time::Instant::now();
    // `expect_err` needs `GenerateStream: Debug`; `err()` does not.
    let err = worker
        .generate(GenerateRequest {
            model: Some("test-model".to_owned()),
            messages: vec![json!({"role": "user", "content": "hi"})],
            params: GenerateParams::default(),
        })
        .await
        .err()
        .expect("a silent engine must fail the request");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "the bound fired ({:?})",
        started.elapsed()
    );
    let text = format!("{err:?}");
    assert!(
        text.contains("MLXCEL_GENERATE_TIMEOUT_SECS"),
        "the error names the knob: {text}"
    );
}

#[tokio::test]
async fn tokenize_gives_up_when_the_engine_never_answers() {
    let worker = worker(start_engine().await);
    assert!(
        worker.await_up(Duration::from_secs(5)).await,
        "the engine answers health"
    );

    let started = std::time::Instant::now();
    let err = worker
        .tokenize("hello")
        .await
        .expect_err("a silent engine must fail the call");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "the bound fired ({:?})",
        started.elapsed()
    );
    let text = format!("{err:?}");
    assert!(
        text.contains("MLXCEL_TOKENIZE_TIMEOUT_SECS"),
        "the error names the knob: {text}"
    );
}
