//! Model Context Protocol client for the chat page: starts the servers of an `mcpServers` config file (stdio
//! commands or streamable-HTTP addresses), lists their tools and calls them. Only tools; no resources, prompts,
//! sampling or OAuth.
use anyhow::{Context, anyhow, bail};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

const VERSION: &str = "2025-06-18";
const SUPPORTED_VERSIONS: &[&str] = &[VERSION, "2025-03-26", "2024-11-05"];
const MAX_TOOLS: usize = 1000;
const MAX_TOOL_PAGES: usize = 100;

#[derive(Clone, Debug, PartialEq)]
pub enum Spec {
    Stdio { command: String, args: Vec<String>, env: Vec<(String, String)> },
    Http { url: String, headers: Vec<(String, String)> },
}

/// The servers of a config file in the format other MCP clients use:
/// `{"mcpServers": {"name": {"command", "args", "env"} | {"url", "headers"}}}`, in key order.
pub fn parse(text: &str) -> anyhow::Result<Vec<(String, Spec)>> {
    // serde_json is built without `preserve_order`, so the servers come out in key order.
    let v: Value = serde_json::from_str(text).context("MCP config is not JSON")?;
    let strs = |v: &Value| -> Vec<(String, String)> {
        v.as_object().into_iter().flatten().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect()
    };
    let mut out = Vec::new();
    for (name, s) in v["mcpServers"].as_object().into_iter().flatten() {
        out.push((name.clone(), match (s["command"].as_str(), s["url"].as_str()) {
            (Some(c), _) => Spec::Stdio { command: c.into(), env: strs(&s["env"]),
                args: s["args"].as_array().into_iter().flatten().filter_map(|a| a.as_str().map(String::from)).collect() },
            (None, Some(u)) if u.starts_with("http://") || u.starts_with("https://") => Spec::Http { url: u.into(), headers: strs(&s["headers"]) },
            (None, Some(u)) => bail!("MCP server {name:?}: url {u:?} is not http or https"),
            _ => bail!("MCP server {name:?} has neither \"command\" nor \"url\""),
        }));
    }
    Ok(out)
}

/// Seconds to wait for one answer [default 120; `STRATA_MCP_TIMEOUT`]. The first start of an `npx`/`uvx` server
/// downloads its package, so the default is long.
fn timeout() -> Duration {
    Duration::from_secs(std::env::var("STRATA_MCP_TIMEOUT").ok().and_then(|s| s.parse().ok()).unwrap_or(120))
}

enum Conn {
    /// `rx` carries the child's stdout lines from a reader thread, so a read can time out.
    Stdio { child: std::process::Child, stdin: std::process::ChildStdin, rx: Receiver<String> },
    Http { agent: ureq::Agent, url: String, headers: Vec<(String, String)>, session: Option<String>, protocol: String },
}

/// Tags an `anyhow::Error` produced in `Conn::send` as "the server rejected our session id", so `rpc_inner` can
/// re-surface it as `RpcErr::SessionExpired` (which `send` cannot return directly — it yields `anyhow::Error`).
#[derive(Debug)]
struct SessionExpiredMarker;

impl std::fmt::Display for SessionExpiredMarker {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("MCP session rejected by the server")
    }
}

impl std::error::Error for SessionExpiredMarker {}

enum RpcErr {
    Remote(String),
    Transport(anyhow::Error),
    /// The server rejected our cached `Mcp-Session-Id` (HTTP 404, or 400 while a session was sent): per the MCP
    /// Streamable-HTTP transport this means the session expired or the server restarted. Only raised when a session
    /// id was actually sent, so a wrong URL (404 on `initialize`, which carries no session) stays a plain transport error.
    SessionExpired,
}

impl From<RpcErr> for anyhow::Error {
    fn from(e: RpcErr) -> Self {
        match e {
            RpcErr::Remote(m) => anyhow!("{m}"),
            RpcErr::Transport(e) => e,
            RpcErr::SessionExpired => anyhow!("the MCP server rejected the session (it expired or restarted)"),
        }
    }
}

fn pick_response(v: Value, id: u64) -> Option<Value> {
    let matches = |m: &Value| m.is_object() && m["id"] == id && m.get("method").is_none();
    match v {
        Value::Array(items) => items.into_iter().find(matches),
        other if matches(&other) => Some(other),
        _ => None,
    }
}

impl Drop for Conn {
    fn drop(&mut self) {
        if let Conn::Stdio { child, .. } = self { let _ = child.kill(); let _ = child.wait(); }
    }
}

impl Conn {
    fn open(spec: &Spec) -> anyhow::Result<Conn> {
        let mut c = match spec {
            Spec::Stdio { command, args, env } => {
                // Windows starts `npx`/`uvx` through their .cmd shims, which only cmd.exe resolves.
                let mut p = if cfg!(windows) { let mut p = std::process::Command::new("cmd"); p.arg("/c").arg(command); p } else { std::process::Command::new(command) };
                let mut child = p.args(args).envs(env.iter().cloned()).stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::null()).spawn().with_context(|| format!("start {command}"))?;
                let (stdin, out) = (child.stdin.take().unwrap(), child.stdout.take().unwrap());
                let (tx, rx) = std::sync::mpsc::channel();
                // Ends when the child closes stdout or the receiver is dropped. Lines are not capped: the command comes
                // from the owner's config file and already runs with the owner's rights.
                std::thread::spawn(move || { for l in BufReader::new(out).lines().map_while(Result::ok) { if tx.send(l).is_err() { break; } } });
                Conn::Stdio { child, stdin, rx }
            }
            Spec::Http { url, headers } => {
                let t = Some(timeout());
                let agent = ureq::Agent::config_builder().timeout_connect(Some(Duration::from_secs(30))).timeout_global(t).http_status_as_error(false).build().into();
                Conn::Http { agent, url: url.clone(), headers: headers.clone(), session: None, protocol: VERSION.into() }
            }
        };
        let init = c.rpc(1, "initialize", json!({"protocolVersion": VERSION, "capabilities": {}, "clientInfo": {"name": "rustingstrata", "version": env!("CARGO_PKG_VERSION")}}))?;
        if let Some(v) = init.get("protocolVersion").filter(|v| !v.is_null()) {
            let Some(v) = v.as_str().filter(|s| SUPPORTED_VERSIONS.contains(s)) else {
                bail!("unsupported MCP protocolVersion {v}");
            };
            if let Conn::Http { protocol, .. } = &mut c { *protocol = v.to_string(); }
        }
        c.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}), None)?;
        Ok(c)
    }

    /// Sends one message. Over HTTP the answer to request `id` comes back in the response (JSON or an event stream).
    fn send(&mut self, m: &Value, id: Option<u64>) -> anyhow::Result<Option<Value>> {
        match self {
            Conn::Stdio { stdin, .. } => { writeln!(stdin, "{m}")?; stdin.flush()?; Ok(None) }
            Conn::Http { agent, url, headers, session, protocol } => {
                let mut r = agent.post(url.as_str()).header("Content-Type", "application/json").header("Accept", "application/json, text/event-stream")
                    .header("MCP-Protocol-Version", protocol.as_str());
                for (k, v) in headers.iter() { r = r.header(k.as_str(), v.as_str()); }
                if let Some(s) = session.as_deref() { r = r.header("Mcp-Session-Id", s); }
                let resp = r.send(m.to_string()).with_context(|| format!("POST {url}"))?;
                let status = resp.status().as_u16();
                if status >= 400 {
                    // A 404 (or a 400) while we hold a session id means the server lost or rejected it — the MCP
                    // Streamable-HTTP signal to re-initialise. Tag the error so rpc_inner can turn it into
                    // RpcErr::SessionExpired and Hub::call can retry once. A 404 with no session (a wrong URL, which
                    // fails `initialize`) is an ordinary transport error and is not retried.
                    if session.is_some() && (status == 404 || status == 400) {
                        return Err(anyhow::Error::new(SessionExpiredMarker).context(format!("{url} answered HTTP {status}")));
                    }
                    bail!("{url} answered HTTP {status}");
                }
                if let Some(s) = resp.headers().get("mcp-session-id").and_then(|s| s.to_str().ok()).filter(|s| !s.is_empty()) {
                    *session = Some(s.to_string());
                }
                let stream = resp.headers().get("content-type").and_then(|c| c.to_str().ok())
                    .is_some_and(|c| c.split(';').next().is_some_and(|t| t.trim().eq_ignore_ascii_case("text/event-stream")));
                let Some(id) = id else { return Ok(None) };
                // ponytail: a 16 MB cap on one answer (JSON or event stream), so a remote server cannot fill the
                // memory; raise it when a tool legitimately returns more.
                let body = resp.into_body().into_reader().take(16 << 20);
                if !stream {
                    let mut b = String::new();
                    { body }.read_to_string(&mut b)?;
                    let v: Value = serde_json::from_str(&b).context("MCP answer is not JSON")?;
                    return pick_response(v, id).map(Some).ok_or_else(|| anyhow!("{url}: answer did not match request {id}"));
                }
                let mut data = Vec::<String>::new();
                let flush = |data: &mut Vec<String>| -> Option<Value> {
                    if data.is_empty() { return None; }
                    let payload = data.join("\n");
                    data.clear();
                    serde_json::from_str::<Value>(&payload).ok().and_then(|v| pick_response(v, id))
                };
                for l in BufReader::new(body).lines() {
                    let l = l?;
                    if l.is_empty() {
                        if let Some(v) = flush(&mut data) { return Ok(Some(v)); }
                    } else if let Some(d) = l.strip_prefix("data:") {
                        data.push(d.strip_prefix(' ').unwrap_or(d).to_string());
                    } else if l == "data" {
                        data.push(String::new());
                    }
                }
                if let Some(v) = flush(&mut data) { return Ok(Some(v)); }
                bail!("{url}: the stream ended without an answer")
            }
        }
    }

    /// One request and its result. Server requests that arrive meanwhile are answered (`ping`) or refused.
    fn rpc_inner(&mut self, id: u64, method: &str, params: Value) -> Result<Value, RpcErr> {
        let direct = self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}), Some(id))
            .map_err(|e| if e.downcast_ref::<SessionExpiredMarker>().is_some() { RpcErr::SessionExpired } else { RpcErr::Transport(e) })?;
        let end = std::time::Instant::now() + timeout();
        let v = match direct {
            Some(v) => v,
            None => loop {
                let Conn::Stdio { rx, .. } = self else { unreachable!() };
                let l = match rx.recv_timeout(end.saturating_duration_since(std::time::Instant::now())) {
                    Ok(l) => l,
                    Err(RecvTimeoutError::Timeout) => return Err(RpcErr::Transport(anyhow!("no answer to {method} in {} s", timeout().as_secs()))),
                    Err(RecvTimeoutError::Disconnected) => return Err(RpcErr::Transport(anyhow!("the server exited during {method}"))),
                };
                // Servers may print other lines on stdout; anything that is not a JSON object is skipped.
                let Ok(v) = serde_json::from_str::<Value>(&l) else { continue };
                if v.get("method").is_some() {
                    if !v["id"].is_null() {
                        let a = if v["method"] == "ping" { json!({"jsonrpc": "2.0", "id": v["id"], "result": {}}) }
                            else { json!({"jsonrpc": "2.0", "id": v["id"], "error": {"code": -32601, "message": "not supported"}}) };
                        self.send(&a, None).map_err(RpcErr::Transport)?;
                    }
                    continue;
                }
                if let Some(v) = pick_response(v, id) { break v; }
            },
        };
        if let Some(e) = v.get("error").filter(|e| !e.is_null()) {
            let msg = e.get("message").and_then(Value::as_str).or_else(|| e.as_str()).unwrap_or("MCP error");
            return Err(RpcErr::Remote(msg.to_string()));
        }
        Ok(v["result"].clone())
    }

    fn rpc(&mut self, id: u64, method: &str, params: Value) -> anyhow::Result<Value> {
        self.rpc_inner(id, method, params).map_err(Into::into)
    }
}

struct Server { spec: Spec, conn: Option<Conn>, next: u64, tools: Vec<Value>, error: Option<String> }

impl Server {
    /// Starts the server and reads its tool list, unless it is already up.
    fn up(&mut self) -> anyhow::Result<()> {
        if self.conn.is_some() { return Ok(()); }
        let mut c = Conn::open(&self.spec)?;
        let (mut tools, mut cursor, mut seen) = (Vec::new(), None::<String>, std::collections::HashSet::new());
        // ponytail: caps retained tools (1000) and pagination depth (100 pages) accumulated across `tools/list`
        // responses (per-response HTTP bytes are capped separately in `Conn::send`); exceeding either limit or
        // repeating a cursor fails loudly instead of silently returning a partial list.
        let mut pages = 0;
        loop {
            pages += 1;
            self.next += 1;
            let params = cursor.as_deref().map_or(json!({}), |c| json!({"cursor": c}));
            let r = c.rpc(self.next, "tools/list", params)?;
            let page = r["tools"].as_array().map(Vec::as_slice).unwrap_or(&[]);
            if tools.len().saturating_add(page.len()) > MAX_TOOLS {
                bail!("tools/list exceeded {MAX_TOOLS} tools");
            }
            tools.extend(page.iter().map(|t| json!({"name": t["name"], "description": t["description"], "inputSchema": t["inputSchema"]})));
            let Some(next) = r["nextCursor"].as_str().filter(|s| !s.is_empty()) else { break; };
            let next = next.to_string();
            if !seen.insert(next.clone()) {
                bail!("tools/list repeated pagination cursor {next:?}");
            }
            if pages >= MAX_TOOL_PAGES {
                bail!("tools/list exceeded {MAX_TOOL_PAGES} pages");
            }
            cursor = Some(next);
        }
        (self.conn, self.tools) = (Some(c), tools);
        Ok(())
    }
}

/// Server startup status for detached-thread tracking.
#[derive(Clone, Debug)]
enum ServerStatus {
    Starting,
    Ready(Vec<Value>),
    Failed(String),
}

/// All servers of one config file. Each server has its own lock: a slow tool blocks only its own server (the name
/// is kept outside that lock so finding a server never waits for a running call).
pub struct Hub {
    path: PathBuf,
    servers: Mutex<Vec<(String, std::sync::Arc<Mutex<Server>>)>>,
    loaded: Mutex<bool>,
    error: Mutex<Option<String>>,
    /// Tracks async startup progress of detached threads. Hub::list() polls this
    /// with a timeout instead of blocking on std::thread::scope (which cannot cancel).
    status: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<String, ServerStatus>>>,
}

impl Hub {
    pub fn new(path: PathBuf) -> Hub {
        Hub {
            path,
            servers: Default::default(),
            loaded: Default::default(),
            error: Default::default(),
            status: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
        }
    }

    /// Reads the file on first use (and again on `reload`, which also stops the running servers).
    fn load(&self, reload: bool) {
        let mut loaded = self.loaded.lock().unwrap();
        if *loaded && !reload { return; }
        *loaded = true;
        let r = match std::fs::read_to_string(&self.path) {
            Ok(t) => parse(&t),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
            Err(e) => Err(anyhow!("{}: {e}", self.path.display())),
        };
        *self.error.lock().unwrap() = r.as_ref().err().map(|e| format!("{e:#}"));
        *self.servers.lock().unwrap() = r.unwrap_or_default().into_iter()
            .map(|(name, spec)| (name, std::sync::Arc::new(Mutex::new(Server { spec, conn: None, next: 1, tools: Vec::new(), error: None })))).collect();
    }

    /// The servers with their tools (starting those not yet up, in parallel) and, per server, why it failed.
    ///
    /// Option D: detached threads + status polling. Instead of std::thread::scope (which blocks until ALL
    /// threads finish and cannot cancel them), we spawn detached threads that own Arc clones and update a
    /// shared status map. Hub::list() polls the map with a timeout and returns regardless of thread state.
    /// Stuck threads leak (they hold the per-server mutex), but the hub stays responsive. Reload creates
    /// fresh servers with new mutexes, effectively abandoning the stuck threads.
    pub fn list(&self, reload: bool) -> Value {
        self.load(reload);
        let servers = self.servers.lock().unwrap().clone();
        let timeout_dur = timeout();

        // Reset status map for this call
        {
            let mut status = self.status.lock().unwrap();
            status.clear();
            for (name, _) in &servers {
                status.insert(name.clone(), ServerStatus::Starting);
            }
        }

        // Spawn detached threads — each owns an Arc clone of the server and the status map.
        // These threads are NOT joined; they run independently and update the status map.
        for (name, s) in &servers {
            let s = s.clone();
            let status = self.status.clone();
            let name = name.clone();
            std::thread::spawn(move || {
                // Try to lock; if another thread holds it (e.g. from a previous stuck call),
                // we'll time out on the status poll below anyway.
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut s = s.lock().unwrap();
                    s.error = s.up().err().map(|e| format!("{e:#}"));
                    (s.tools.clone(), s.error.clone())
                }));
                let mut status = status.lock().unwrap();
                match result {
                    Ok((tools, error)) => {
                        if let Some(err) = error {
                            status.insert(name, ServerStatus::Failed(err));
                        } else {
                            status.insert(name, ServerStatus::Ready(tools));
                        }
                    }
                    Err(_) => {
                        status.insert(name, ServerStatus::Failed("server panicked during startup".to_string()));
                    }
                }
            });
        }

        // Poll the status map with a timeout. Return as soon as all servers have a
        // terminal status (Ready or Failed), or the timeout expires.
        let deadline = std::time::Instant::now() + timeout_dur;
        loop {
            let all_done = {
                let status = self.status.lock().unwrap();
                servers.iter().all(|(name, _)| {
                    matches!(status.get(name), Some(ServerStatus::Ready(_)) | Some(ServerStatus::Failed(_)))
                })
            };
            if all_done || std::time::Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }

        // Build the response from the status map (synchronous, local state).
        // For servers that finished, use their tools/error. For still-starting ones,
        // report them as starting (the client will retry).
        let status = self.status.lock().unwrap();
        let list: Vec<_> = servers.iter().map(|(name, _)| {
            match status.get(name) {
                Some(ServerStatus::Ready(tools)) => json!({"name": name, "error": null, "tools": tools}),
                Some(ServerStatus::Failed(err)) => json!({"name": name, "error": err, "tools": []}),
                Some(ServerStatus::Starting) | None => {
                    json!({"name": name, "error": "server still starting (timeout reached)", "tools": []})
                }
            }
        }).collect();

        json!({"path": self.path, "error": *self.error.lock().unwrap(), "servers": list})
    }

    /// Calls `tool` on `server`. A protocol failure (or a timeout) is an error and drops the connection, so the next
    /// call starts the server again; a tool's own failure comes back as `is_error` for the model to read.
    ///
    /// If the server rejected our cached session (it expired or restarted, answered HTTP 404), the call is retried
    /// once on a freshly initialised connection. This is safe from double execution: a 404 means the server turned
    /// the request away before dispatching the tool, so the tool never ran. The whole call holds this server's lock,
    /// so no other call can interleave with the retry.
    pub fn call(&self, server: &str, tool: &str, args: Value) -> anyhow::Result<Value> {
        self.load(false);
        let s = self.servers.lock().unwrap().iter().find(|(n, _)| n == server).map(|(_, s)| s.clone()).with_context(|| format!("no MCP server {server:?}"))?;
        let mut s = s.lock().unwrap();
        let mut retried = false;
        let r = loop {
            s.up()?;
            s.next += 1;
            let id = s.next;
            match s.conn.as_mut().unwrap().rpc_inner(id, "tools/call", json!({"name": tool, "arguments": args.clone()})) {
                Ok(r) => break r,
                // "unknown tool" and the like leave the connection usable; transport or protocol failures do not.
                Err(RpcErr::Remote(m)) => bail!("{m}"),
                Err(RpcErr::SessionExpired) if !retried => {
                    // The session is gone (server restarted). Drop it, re-initialise, and try the call once more.
                    retried = true;
                    s.conn = None;
                }
                Err(RpcErr::SessionExpired) => {
                    s.conn = None;
                    bail!("the MCP server {server:?} rejected the session again after re-initialising; is it restarting?");
                }
                Err(RpcErr::Transport(e)) => {
                    s.conn = None;
                    return Err(e);
                }
            }
        };
        let text: Vec<String> = r["content"].as_array().into_iter().flatten().map(|b| match b["type"].as_str() {
            Some("text") => b["text"].as_str().unwrap_or_default().to_string(),
            // ponytail: images and resources are not passed to the model; add when a vision model should see them.
            t => format!("[{}]", t.unwrap_or("content")),
        }).collect();
        Ok(json!({"content": text.join("\n"), "is_error": r["isError"] == true}))
    }
}
