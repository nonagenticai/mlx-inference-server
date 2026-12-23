//! Test fixture: a fake `mlxcel` engine for the supervision and idle-park tests.
//!
//! Default mode: it answers `/health` with 200 for its first two probes, then
//! 500s, and it ignores SIGTERM. That shape is what lets a test watch the
//! front's watchdog declare the engine down, fail to stop it with SIGTERM,
//! escalate to SIGKILL, and restart it.
//!
//! Idle-park mode (`MLXCEL_STUB_HEALTH_OK=1`, `MLXCEL_STUB_IGNORE_SIGTERM=0`):
//! `/health` stays 200 unless `MLXCEL_STUB_HEALTH_FILE` names a file whose
//! contents are `fail`, and SIGTERM terminates the child normally. The same
//! control file drives `/props`: `zombie` reports `capabilities.generation:
//! false` while awake (the failed sleep-wake reload), `sleeping` reports
//! `is_sleeping: true` with generation available, and `ok` reports running with
//! generation available. It also answers `/v1/models`, `/v1/chat/completions`,
//! `/tokenize` and generic POST routes so the worker's generate/forward paths
//! work end to end.
//!
//! It is a bin target rather than an example so `CARGO_BIN_EXE_<name>` names it
//! for the integration tests. Nothing in the server path uses it.
//!
//! It writes its pid to `<temp>/mlxcel-stub-<port>.pid` and its argv to
//! `<temp>/mlxcel-stub-<port>.args` so a test can prove the process lifecycle
//! and the spawn flags.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Health probes answered 200 before the engine "wedges" and 500s.
const HEALTH_OK: usize = 2;

fn main() {
    let ignore_sigterm = std::env::var("MLXCEL_STUB_IGNORE_SIGTERM")
        .map(|value| value != "0" && !value.eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    if ignore_sigterm {
        // The whole point of the wedge fixture: a child that will not go quietly.
        unsafe {
            libc::signal(libc::SIGTERM, libc::SIG_IGN);
        }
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
    let args_file = std::env::temp_dir().join(format!("mlxcel-stub-{port}.args"));
    let _ = std::fs::write(&args_file, args.join("\n"));

    let health_ok_mode = std::env::var("MLXCEL_STUB_HEALTH_OK")
        .map(|value| value == "1" || value.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let health_file = std::env::var("MLXCEL_STUB_HEALTH_FILE").ok();

    let listener = TcpListener::bind(("127.0.0.1", port)).expect("the stub binds its port");
    let served = AtomicUsize::new(0);
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else {
            continue;
        };
        let request = read_request(&mut stream);
        let mut lines = request.lines();
        let request_line = lines.next().unwrap_or("");
        let method = request_line.split_whitespace().next().unwrap_or("GET");
        let path = request_line.split_whitespace().nth(1).unwrap_or("/");
        let (status, content_type, body) = match path {
            "/health" => {
                let (ok, sleeping) = if health_ok_mode {
                    match &health_file {
                        Some(path) => match std::fs::read_to_string(path) {
                            Ok(control) => {
                                let control = control.trim();
                                (control != "fail", control == "sleeping")
                            }
                            Err(_) => (true, false),
                        },
                        None => (true, false),
                    }
                } else {
                    (served.fetch_add(1, Ordering::SeqCst) < HEALTH_OK, false)
                };
                if ok {
                    let body = if sleeping {
                        r#"{"status":"ok","is_sleeping":true}"#.to_owned()
                    } else {
                        r#"{"status":"ok"}"#.to_owned()
                    };
                    ("200 OK", "application/json", body)
                } else {
                    (
                        "500 Internal Server Error",
                        "application/json",
                        r#"{"status":"error"}"#.to_owned(),
                    )
                }
            }
            "/props" => {
                // `zombie` is mlxcel 0.8.1's failed sleep-wake reload: `/health`
                // still answers 200, `is_sleeping` is false and generation is
                // unavailable. `sleeping` keeps generation available.
                let (generation, sleeping) = if health_ok_mode {
                    match &health_file {
                        Some(path) => match std::fs::read_to_string(path) {
                            Ok(control) => {
                                let control = control.trim();
                                (control != "zombie", control == "sleeping")
                            }
                            Err(_) => (true, false),
                        },
                        None => (true, false),
                    }
                } else {
                    (true, false)
                };
                (
                    "200 OK",
                    "application/json",
                    format!(
                        r#"{{"is_sleeping":{sleeping},"capabilities":{{"generation":{generation}}}}}"#
                    ),
                )
            }
            "/v1/models" => (
                "200 OK",
                "application/json",
                r#"{"data":[{"id":"test-model","meta":{"n_ctx":4096}}]}"#.to_owned(),
            ),
            "/v1/chat/completions" => (
                "200 OK",
                "text/event-stream",
                concat!(
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n",
                    "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1,\"total_tokens\":2,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\n",
                    "data: [DONE]\n\n",
                )
                .to_owned(),
            ),
            "/tokenize" => (
                "200 OK",
                "application/json",
                r#"{"tokens":[1,2,3]}"#.to_owned(),
            ),
            _ if method == "POST" => (
                "200 OK",
                "application/json",
                r#"{"ok":true}"#.to_owned(),
            ),
            _ => ("404 Not Found", "application/json", "{}".to_owned()),
        };
        let response = format!(
            "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(response.as_bytes());
    }
}

/// Read one HTTP request: headers plus any Content-Length body bytes.
fn read_request(stream: &mut std::net::TcpStream) -> String {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut content_length = 0usize;
    loop {
        let n = match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        buffer.extend_from_slice(&chunk[..n]);
        if header_end.is_none()
            && let Some(position) = buffer.windows(4).position(|window| window == b"\r\n\r\n")
        {
            header_end = Some(position + 4);
            let headers = String::from_utf8_lossy(&buffer[..position]);
            for line in headers.lines() {
                let lower = line.to_ascii_lowercase();
                if let Some(value) = lower.strip_prefix("content-length:") {
                    content_length = value.trim().parse().unwrap_or(0);
                }
            }
        }
        if let Some(end) = header_end
            && buffer.len() >= end + content_length
        {
            break;
        }
    }
    String::from_utf8_lossy(&buffer).into_owned()
}
