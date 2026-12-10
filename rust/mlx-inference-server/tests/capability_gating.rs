//! `MLXCEL_CAPABILITIES` decides which generation surfaces exist.
//!
//! README: "A capability the host does not name is a 404, not a route that
//! fails later." Chat-shaped routes (chat, completions, messages, OCR) follow
//! the same rule; metadata routes (`/v1/models`, count_tokens) stay mounted.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use tower::ServiceExt;

use mlx_inference_server::capability::Capability;
use mlx_inference_server::config::Config;
use mlx_inference_server::http::{AppState, router};
use mlx_inference_server::worker::{
    GenerateRequest, GenerateStream, ModelRecord, Worker, WorkerError, WorkerStatus,
};

struct StubWorker {
    capabilities: Vec<Capability>,
}

#[async_trait]
impl Worker for StubWorker {
    async fn models(&self) -> Result<Vec<ModelRecord>, WorkerError> {
        Ok(vec![ModelRecord {
            id: "mlx-community/AREX-2-6bit".to_owned(),
            object: "model".to_owned(),
            created: 0,
            owned_by: "mlx-community".to_owned(),
            aliases: Vec::new(),
            is_default: true,
            max_context_length: None,
            is_vlm: false,
        }])
    }

    async fn generate(&self, _req: GenerateRequest) -> Result<GenerateStream, WorkerError> {
        Err(WorkerError::Unavailable("stub".to_owned()))
    }

    async fn ping(&self) -> Result<(), WorkerError> {
        Ok(())
    }

    fn capabilities(&self) -> &[Capability] {
        &self.capabilities
    }

    fn status(&self) -> WorkerStatus {
        WorkerStatus::Up
    }
}

fn config(pairs: &[(&str, &str)]) -> Config {
    let mut env: HashMap<String, String> = HashMap::new();
    env.insert("AUTH_ENABLED".to_owned(), "false".to_owned());
    for (key, value) in pairs {
        env.insert((*key).to_owned(), (*value).to_owned());
    }
    Config::from_env(&env).expect("test config is valid")
}

fn app(config: Config, capabilities: Vec<Capability>) -> Router {
    router(AppState::new(config, Arc::new(StubWorker { capabilities })))
}

async fn post(app: Router, path: &str) -> StatusCode {
    app.oneshot(
        Request::builder()
            .method("POST")
            .uri(path)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::empty())
            .expect("request builds"),
    )
    .await
    .expect("router answers")
    .status()
}

/// An image-only host (mini1's `image` role) serves no chat surface at all.
#[tokio::test]
async fn image_host_has_no_chat_routes() {
    let config = config(&[
        ("MLXCEL_CAPABILITIES", "image"),
        ("MLXCEL_IMAGE_MODEL", "/models/moss"),
    ]);
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/messages",
        "/v1/ocr",
    ] {
        let status = post(app(config.clone(), vec![Capability::Image]), path).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{path} must not be mounted");
    }
    // The metadata surface is not a generation: it stays.
    let status = post(
        app(config, vec![Capability::Image]),
        "/v1/messages/count_tokens",
    )
    .await;
    assert_ne!(status, StatusCode::NOT_FOUND);
}

/// A chat host keeps every generation surface, and a speech host has no chat.
#[tokio::test]
async fn chat_host_is_mounted_and_speech_host_is_not() {
    let chat = config(&[]);
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/messages",
        "/v1/ocr",
    ] {
        let status = post(app(chat.clone(), vec![Capability::Chat]), path).await;
        assert_ne!(status, StatusCode::NOT_FOUND, "{path} is chat-shaped");
    }

    let speech = config(&[("MLXCEL_CAPABILITIES", "speech")]);
    for path in ["/v1/chat/completions", "/v1/completions", "/v1/messages"] {
        let status = post(app(speech.clone(), vec![Capability::Speech]), path).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{path} on a speech host");
    }
}
