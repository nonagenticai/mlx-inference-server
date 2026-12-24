//! Process entry point: parse configuration, initialise tracing, spawn the
//! worker client, serve HTTP.

use std::collections::HashMap;

use std::sync::Arc;

use clap::Parser;
use mlx_inference_server::config::Config;
use mlx_inference_server::http::{AppState, router};
use mlx_inference_server::worker::Worker;
use mlx_inference_server::worker::mlxcel::{MlxcelConfig, MlxcelWorker};

#[derive(Debug, Parser)]
#[command(
    name = "mlx-inference-server",
    version,
    about = "Rust HTTP front end for the MLX inference worker"
)]
struct Args {
    /// Override PORT.
    #[arg(long)]
    port: Option<u16>,
    /// Override HOST.
    #[arg(long)]
    host: Option<String>,
    /// Override LOG_LEVEL (also accepts RUST_LOG).
    #[arg(long = "log-level")]
    log_level: Option<String>,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let mut env: HashMap<String, String> = std::env::vars().collect();
    if let Some(port) = args.port {
        env.insert("PORT".to_owned(), port.to_string());
    }
    if let Some(host) = args.host {
        env.insert("HOST".to_owned(), host);
    }
    if let Some(log_level) = args.log_level {
        env.insert("LOG_LEVEL".to_owned(), log_level);
    }

    let config = Config::from_env(&env)?;
    mlx_inference_server::logging::init_tracing(&config.log_level);

    // Bind before the engine is spawned: a busy port is a routine startup
    // failure, and paying for a 20 GB model load (then unwinding it) to discover
    // it is waste the old order invited.
    let addr = config.bind_addr();
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!(%addr, "mlx-inference-server listening");

    // Returns immediately: a cold model load takes minutes, and /health must
    // answer while it happens.
    let mlxcel = MlxcelConfig::from_config(&config)?;
    tracing::info!(
        bin = %mlxcel.bin.display(),
        port = mlxcel.port,
        // Empty on an image-only host, which passes `--image-model` and no `-m`.
        model = mlxcel.model_path.as_deref().unwrap_or(""),
        image_model = mlxcel.image_model.as_deref().unwrap_or(""),
        "mlxcel worker starting"
    );
    let worker = MlxcelWorker::start(mlxcel);
    // The sidecar holds ~20 GB; do not orphan it on Ctrl-C or SIGTERM. It is
    // stopped only after the HTTP surface has drained.
    let shutdown_handle = Arc::clone(&worker);
    let worker: Arc<dyn Worker> = worker;

    let mut state = AppState::new(config.clone(), worker);
    match mlx_inference_server::jobs::connect_from_env().await {
        Ok(Some(jobs)) => {
            tracing::info!(kinds = ?jobs.kinds(), "async jobs enabled");
            state = state.with_jobs(Some(Arc::new(jobs)));
        }
        Ok(None) => {}
        Err(err) => tracing::error!(error = %err, "async jobs disabled (sync routes unaffected)"),
    }
    mlx_inference_server::jobs::start(state.clone());
    let app = router(state);

    // Phase 1: stop accepting and let in-flight responses finish, bounded by
    // SHUTDOWN_GRACE_SECS. Phase 2: stop the engine and wait for it to exit.
    // `with_connect_info` is what makes the peer address available to the auth
    // middleware's TRUSTED_CIDRS bypass. Without it every request looks like it
    // came from nowhere, and a loopback client is challenged for a token.
    let grace = config.shutdown_grace;
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let (deadline_tx, deadline_rx) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(async move {
        shutdown_signal().await;
        tracing::info!(?grace, "shutdown signal received; draining");
        let _ = stop_tx.send(());
        if !grace.is_zero() {
            tokio::time::sleep(grace).await;
        }
        let _ = deadline_tx.send(());
    });

    let serve = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .with_graceful_shutdown(async move {
        let _ = stop_rx.await;
    });
    // `with_graceful_shutdown` returns a type that is `IntoFuture`, not `Future`,
    // so it is awaited inside a pinned async block a `select!` can poll.
    let serve = async move { serve.await };
    tokio::pin!(serve);
    let serve_result: std::io::Result<()> = tokio::select! {
        result = &mut serve => result,
        _ = async { let _ = deadline_rx.await; } => {
            tracing::warn!(
                ?grace,
                "shutdown drain deadline reached; stopping the engine under the remaining responses"
            );
            // Stopping the engine is what actually ends the streams: the engine
            // closes their bodies. Draining the serve future afterwards is
            // bounded by the engine's own stop budget, so the process exits
            // inside the documented window instead of logging a cut it never
            // made.
            shutdown_handle.shutdown();
            match tokio::time::timeout(config.mlxcel_stop_timeout, &mut serve).await {
                Ok(result) => result,
                Err(_) => {
                    tracing::warn!(
                        "connections did not finish after the engine stopped; dropping them"
                    );
                    Ok(())
                }
            }
        }
    };

    // Cleanup runs on the error path too: a serve failure must not orphan the
    // engine child.
    shutdown_handle
        .shutdown_and_wait(config.mlxcel_stop_timeout)
        .await;
    serve_result?;
    Ok(())
}

/// Wait for Ctrl-C or SIGTERM, so the supervised engine can be stopped.
async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let Ok(mut term) = signal(SignalKind::terminate()) else {
            let _ = tokio::signal::ctrl_c().await;
            return;
        };
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
