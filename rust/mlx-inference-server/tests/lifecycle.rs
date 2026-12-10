//! End-to-end process lifecycle: SIGTERM drains an in-flight stream.
//!
//! This spawns the real binary (Cargo builds it for integration tests) against
//! an in-process fake engine. The server used to stop the engine, sleep 300 ms
//! and `process::exit(0)`, which cut a streaming response the engine was still
//! writing. `SHUTDOWN_GRACE_SECS` is the bound the response now gets.

#![cfg(unix)]

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use tokio_stream::StreamExt;

#[derive(Clone)]
struct Engine;

async fn health() -> &'static str {
    r#"{"status":"ok"}"#
}

async fn models() -> Json<Value> {
    Json(json!({"data": [{"id": "test-model", "meta": {"n_ctx": 4096}}]}))
}

async fn chat(State(_engine): State<Engine>) -> Response {
    // `(delay_ms, bytes)`: the second frame is written after the signal lands.
    let script: Vec<(u64, &'static [u8])> = vec![
        (
            0,
            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"first\"},\"finish_reason\":null}]}\n\n",
        ),
        (
            1200,
            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"second\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        ),
    ];
    let stream = tokio_stream::iter(script).then(|(delay_ms, bytes)| async move {
        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
        Ok::<axum::body::Bytes, std::io::Error>(axum::body::Bytes::from_static(bytes))
    });
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(Body::from_stream(stream))
        .expect("sse response")
}

async fn start_engine() -> u16 {
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .with_state(Engine);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind fake engine");
    let port = listener.local_addr().expect("address").port();
    tokio::spawn(async move {
        axum::serve(listener, app)
            .await
            .expect("fake engine serves");
    });
    port
}

fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind a probe port");
    let port = listener.local_addr().expect("address").port();
    drop(listener);
    port
}

fn static_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../static")
}

#[tokio::test]
async fn sigterm_drains_the_in_flight_stream_and_exits_zero() {
    let engine_port = start_engine().await;
    let server_port = free_port();

    let mut env: HashMap<String, String> = HashMap::new();
    env.insert("PORT".to_owned(), server_port.to_string());
    env.insert("HOST".to_owned(), "127.0.0.1".to_owned());
    env.insert("AUTH_ENABLED".to_owned(), "false".to_owned());
    env.insert("MLXCEL_SPAWN".to_owned(), "false".to_owned());
    env.insert("MLXCEL_PORT".to_owned(), engine_port.to_string());
    env.insert("MODELS".to_owned(), "test-model".to_owned());
    env.insert("MLXCEL_MODEL".to_owned(), "test-model".to_owned());
    env.insert("MLXCEL_CAPABILITIES".to_owned(), "chat".to_owned());
    env.insert("MLXCEL_HEALTH_INTERVAL_SECS".to_owned(), "0".to_owned());
    env.insert("SHUTDOWN_GRACE_SECS".to_owned(), "10".to_owned());
    env.insert("MLXCEL_STOP_TIMEOUT_SECS".to_owned(), "2".to_owned());
    env.insert("STATIC_DIR".to_owned(), static_dir().display().to_string());
    env.insert("LOG_LEVEL".to_owned(), "warn".to_owned());

    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_mlx-inference-server"))
        .envs(&env)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("the server binary starts");

    let client = reqwest::Client::new();
    let base = format!("http://127.0.0.1:{server_port}");
    let ready = tokio::time::timeout(Duration::from_secs(20), async {
        loop {
            match client.get(format!("{base}/health/ready")).send().await {
                Ok(response) if response.status().is_success() => return,
                _ => tokio::time::sleep(Duration::from_millis(50)).await,
            }
        }
    })
    .await;
    assert!(ready.is_ok(), "the server never became ready");

    let response = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        }))
        .send()
        .await
        .expect("stream opens");
    assert_eq!(response.status(), StatusCode::OK);
    let mut stream = response.bytes_stream();

    // Read until the first content frame. The front's first SSE chunk is its
    // own role frame, so the first network read is not the first content.
    let mut head: Vec<u8> = Vec::new();
    tokio::time::timeout(Duration::from_secs(5), async {
        while !String::from_utf8_lossy(&head).contains("first") {
            match stream.next().await {
                Some(Ok(chunk)) => head.extend_from_slice(&chunk),
                Some(Err(err)) => panic!("stream error before content: {err}"),
                None => panic!("stream ended before any content"),
            }
        }
    })
    .await
    .expect("the first content frame arrives");

    // Signal while the engine is still writing the second frame.
    let pid = child.id().expect("server pid") as libc::pid_t;
    unsafe {
        libc::kill(pid, libc::SIGTERM);
    }

    let mut tail = head;
    tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(chunk) = stream.next().await {
            tail.extend_from_slice(&chunk.expect("stream survives"));
        }
    })
    .await
    .expect("the drain completes instead of cutting the connection");
    let text = String::from_utf8_lossy(&tail);
    assert!(
        text.contains("second"),
        "the frame written after SIGTERM arrived: {text}"
    );
    assert!(text.contains("[DONE]"), "the stream terminates: {text}");

    let status = tokio::time::timeout(Duration::from_secs(10), child.wait())
        .await
        .expect("the process exits within the bound")
        .expect("wait succeeds");
    assert!(status.success(), "exit status: {status:?}");
}
