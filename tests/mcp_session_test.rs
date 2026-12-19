//! Tests for the MCP client's stale-session recovery (src/mcp.rs).
//!
//! These exercise `Hub::call` against a tiny in-process mock MCP server (std only — no new
//! dependencies) to prove:
//!   1. a healthy connection works and caches the session id (no retry on success),
//!   2. a 404 "session expired" is retried once on a fresh connection and the call succeeds,
//!   3. a server that keeps rejecting the session fails loudly after exactly one retry,
//!   4. a 404 on `initialize` (wrong URL, no session sent) is NOT retried — it fails immediately.
//!
//! The mock speaks just enough of the MCP Streamable-HTTP transport: `initialize` (issues a
//! session id), `notifications/initialized`, `tools/list`, and `tools/call`.

use rusting_strata::mcp;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

/// Behaviour knob for the mock server's `tools/call` handling.
#[derive(Clone, Copy, PartialEq)]
enum CallMode {
    /// Always answer 200 with a successful tool result.
    Ok,
    /// Reject the first call with 404 (stale session), then succeed after the client re-initialises.
    ExpireOnce,
    /// Always reject with 404, even after re-initialising.
    ExpireForever,
}

struct Mock {
    /// Number of `initialize` requests that reached the 200 path (each issues a fresh session id).
    init_count: AtomicUsize,
    /// Number of `tools/call` requests received (any response).
    call_count: AtomicUsize,
    mode: CallMode,
    /// When true, `initialize` returns 404 (simulates a wrong URL / dead endpoint).
    init_404: std::sync::atomic::AtomicBool,
}

impl Mock {
    fn new(mode: CallMode) -> Arc<Mock> {
        Arc::new(Mock {
            init_count: AtomicUsize::new(0),
            call_count: AtomicUsize::new(0),
            mode,
            init_404: std::sync::atomic::AtomicBool::new(false),
        })
    }
}

/// Read one HTTP request: request line, headers, and body. Returns (method, headers, body-string).
fn read_request(stream: &mut TcpStream) -> Option<(String, Vec<(String, String)>, String)> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut line = String::new();
    let mut headers = Vec::new();
    let mut content_length = 0usize;
    let mut method = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line).ok()? == 0 {
            return None;
        }
        let t = line.trim_end();
        if t.is_empty() {
            break;
        }
        if let Some((k, v)) = t.split_once(':') {
            let k = k.trim().to_ascii_lowercase();
            let v = v.trim().to_string();
            if k == "content-length" {
                content_length = v.parse().unwrap_or(0);
            }
            headers.push((k, v));
        } else if headers.is_empty() {
            method = t.split_whitespace().next().unwrap_or("").to_string();
        }
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body).ok()?;
    }
    Some((method, headers, String::from_utf8_lossy(&body).to_string()))
}

fn write_response(stream: &mut TcpStream, status: &str, session: Option<&str>, body: &str) {
    let mut resp = format!("HTTP/1.1 {status}\r\nContent-Type: application/json\r\n");
    if let Some(s) = session {
        resp.push_str(&format!("Mcp-Session-Id: {s}\r\n"));
    }
    resp.push_str(&format!("Content-Length: {}\r\nConnection: close\r\n\r\n", body.len()));
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

/// Run the mock server on an ephemeral port; returns the bound URL. Handles one connection per request.
fn spawn_mock(mock: Arc<Mock>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().unwrap();
    thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(s) => s,
                Err(_) => break,
            };
            let Some((_method, headers, body)) = read_request(&mut stream) else { continue };
            let get_header = |name: &str| headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.clone());
            let sent_session = get_header("mcp-session-id");
            let v: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
            let req_id = v.get("id").and_then(|i| i.as_u64()).unwrap_or(0);
            let m = v.get("method").and_then(|m| m.as_str()).unwrap_or("");

            match m {
                "initialize" => {
                    if mock.init_404.load(Ordering::SeqCst) {
                        write_response(&mut stream, "404 Not Found", None, "{}");
                        continue;
                    }
                    let n = mock.init_count.fetch_add(1, Ordering::SeqCst) + 1;
                    let sid = format!("session-{n}");
                    let result = serde_json::json!({
                        "protocolVersion": "2025-03-26",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "mock", "version": "0.0.0"}
                    });
                    let out = serde_json::json!({"jsonrpc": "2.0", "id": req_id, "result": result}).to_string();
                    write_response(&mut stream, "200 OK", Some(&sid), &out);
                }
                "notifications/initialized" => {
                    write_response(&mut stream, "202 Accepted", None, "");
                }
                "tools/list" => {
                    let result = serde_json::json!({"tools": [{"name": "echo", "description": "echo", "inputSchema": {"type": "object"}}]});
                    let out = serde_json::json!({"jsonrpc": "2.0", "id": req_id, "result": result}).to_string();
                    write_response(&mut stream, "200 OK", sent_session.as_deref(), &out);
                }
                "tools/call" => {
                    let n = mock.call_count.fetch_add(1, Ordering::SeqCst) + 1;
                    let ok_body = |id: u64, n: usize| {
                        let result = serde_json::json!({"content": [{"type": "text", "text": format!("ok-{n}")}], "isError": false});
                        serde_json::json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string()
                    };
                    match mock.mode {
                        CallMode::Ok => {
                            write_response(&mut stream, "200 OK", sent_session.as_deref(), &ok_body(req_id, n));
                        }
                        CallMode::ExpireOnce => {
                            if n == 1 {
                                write_response(&mut stream, "404 Not Found", None, "{}");
                            } else {
                                write_response(&mut stream, "200 OK", sent_session.as_deref(), &ok_body(req_id, n));
                            }
                        }
                        CallMode::ExpireForever => {
                            write_response(&mut stream, "404 Not Found", None, "{}");
                        }
                    }
                }
                _ => {
                    write_response(&mut stream, "200 OK", sent_session.as_deref(), "{}");
                }
            }
            let _ = stream.flush();
        }
    });
    format!("http://{addr}/mcp")
}

fn write_config(url: &str, dir: &std::path::Path) -> std::path::PathBuf {
    let cfg = serde_json::json!({"mcpServers": {"mock": {"url": url}}});
    let p = dir.join("mcp.json");
    std::fs::write(&p, cfg.to_string()).unwrap();
    p
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("strata_mcp_test_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn healthy_connection_works_and_caches_session() {
    let mock = Mock::new(CallMode::Ok);
    let url = spawn_mock(mock.clone());
    let dir = temp_dir("healthy");
    let hub = mcp::Hub::new(write_config(&url, &dir));

    let r = hub.call("mock", "echo", serde_json::json!({})).expect("call should succeed");
    assert_eq!(r["is_error"], false);
    assert!(r["content"].as_str().unwrap().starts_with("ok-"), "got {}", r["content"]);

    // Second call reuses the cached session: no new initialize, only one extra tools/call.
    let r2 = hub.call("mock", "echo", serde_json::json!({})).expect("second call");
    assert_eq!(r2["is_error"], false);
    assert_eq!(mock.init_count.load(Ordering::SeqCst), 1, "session should be cached, no re-init");
    assert_eq!(mock.call_count.load(Ordering::SeqCst), 2, "two tool calls total");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stale_session_404_is_retried_once_and_succeeds() {
    let mock = Mock::new(CallMode::ExpireOnce);
    let url = spawn_mock(mock.clone());
    let dir = temp_dir("expire_once");
    let hub = mcp::Hub::new(write_config(&url, &dir));

    // First call: server issues a session, then the first tools/call 404s. The client must
    // drop the session, re-initialise, and retry — the call ultimately succeeds.
    let r = hub.call("mock", "echo", serde_json::json!({})).expect("call should recover and succeed");
    assert_eq!(r["is_error"], false);
    assert!(r["content"].as_str().unwrap().starts_with("ok-"), "got {}", r["content"]);

    // Two initializes: the original + one after the 404. Two tool calls: the 404'd one + the retry.
    assert_eq!(mock.init_count.load(Ordering::SeqCst), 2, "should re-initialise once after 404");
    assert_eq!(mock.call_count.load(Ordering::SeqCst), 2, "one failed call + one retry");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn persistent_404_fails_loudly_after_single_retry() {
    let mock = Mock::new(CallMode::ExpireForever);
    let url = spawn_mock(mock.clone());
    let dir = temp_dir("expire_forever");
    let hub = mcp::Hub::new(write_config(&url, &dir));

    let err = hub.call("mock", "echo", serde_json::json!({})).expect_err("should fail after one retry");
    let msg = format!("{err:#}");
    assert!(msg.contains("rejected the session again"), "error should explain repeated rejection: {msg}");

    // Exactly one retry: two initializes (original + retry), two tool calls (both 404).
    assert_eq!(mock.init_count.load(Ordering::SeqCst), 2, "exactly one re-init");
    assert_eq!(mock.call_count.load(Ordering::SeqCst), 2, "exactly one retry, not a loop");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wrong_url_404_on_initialize_is_not_retried() {
    // init_404 makes `initialize` itself 404 — this is a wrong URL, not a stale session.
    // The client must NOT retry-loop; it should fail on the first initialize.
    let mock = Mock::new(CallMode::Ok);
    mock.init_404.store(true, Ordering::SeqCst);
    let url = spawn_mock(mock.clone());
    let dir = temp_dir("bad_url");
    let hub = mcp::Hub::new(write_config(&url, &dir));

    let err = hub.call("mock", "echo", serde_json::json!({})).expect_err("wrong URL should fail");
    let msg = format!("{err:#}");
    assert!(msg.contains("404"), "error should mention the HTTP status: {msg}");
    // No successful initialize ever counted; no retry, no tool call attempted.
    assert_eq!(mock.init_count.load(Ordering::SeqCst), 0, "initialize 404'd; must not loop");
    assert_eq!(mock.call_count.load(Ordering::SeqCst), 0, "no tool call should be attempted");
    let _ = std::fs::remove_dir_all(&dir);
}
