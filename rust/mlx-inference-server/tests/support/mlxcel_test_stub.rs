//! Test fixture: a fake `mlxcel` engine for the supervision tests.
//!
//! It answers `/health` with 200 for its first two probes, then 500s, and it
//! ignores SIGTERM. That shape is what lets a test watch the front's watchdog
//! declare the engine down, fail to stop it with SIGTERM, escalate to SIGKILL,
//! and restart it.
//!
//! It is a bin target rather than an example so `CARGO_BIN_EXE_<name>` names it
//! for the integration tests. Nothing in the server path uses it.
//!
//! It writes its pid to `<temp>/mlxcel-stub-<port>.pid` so a test can prove the
//! process is gone afterwards; the port is unique per test run.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Health probes answered 200 before the engine "wedges" and 500s.
const HEALTH_OK: usize = 2;

fn main() {
    // The whole point of the fixture: a child that will not go quietly.
    unsafe {
        libc::signal(libc::SIGTERM, libc::SIG_IGN);
    }

    let mut port: u16 = 8996;
    let args: Vec<String> = std::env::args().collect();
    let mut index = 0;
    while index < args.len() {
        if args[index] == "--port"
            && let Some(value) = args.get(index + 1)
        {
            port = value.parse().unwrap_or(port);
        }
        index += 1;
    }

    let pid_file = std::env::temp_dir().join(format!("mlxcel-stub-{port}.pid"));
    let _ = std::fs::write(&pid_file, std::process::id().to_string());

    let listener = TcpListener::bind(("127.0.0.1", port)).expect("the stub binds its port");
    let served = AtomicUsize::new(0);
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else {
            continue;
        };
        let mut buffer = [0u8; 1024];
        let _ = stream.read(&mut buffer);
        let request = String::from_utf8_lossy(&buffer);
        let path = request.split_whitespace().nth(1).unwrap_or("/");
        let (status, body) = match path {
            "/health" => {
                let n = served.fetch_add(1, Ordering::SeqCst);
                if n < HEALTH_OK {
                    ("200 OK", r#"{"status":"ok"}"#)
                } else {
                    ("500 Internal Server Error", r#"{"status":"error"}"#)
                }
            }
            "/v1/models" => (
                "200 OK",
                r#"{"data":[{"id":"test-model","meta":{"n_ctx":4096}}]}"#,
            ),
            _ => ("404 Not Found", "{}"),
        };
        let response = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(response.as_bytes());
    }
}
