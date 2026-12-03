//! NDBStudio as an MCP client: external MCP servers whose tools the lab's
//! agentic mode can call.
//!
//! Servers are defined only in `~/.ndstudio/lab.json`, a file the user edits.
//! The HTTP API can list them and connect or disconnect them, never define
//! one, so no request can make this process spawn a command.
//!
//! ```json
//! {
//!   "mcp_servers": {
//!     "files": { "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"] },
//!     "other-graph": { "url": "http://127.0.0.1:8080/mcp", "bearer_token_env": "OTHER_GRAPH_TOKEN" }
//!   }
//! }
//! ```

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};
use rmcp::ServiceExt;
use rmcp::model::{CallToolRequestParams, JsonObject};
use rmcp::service::{Peer, RoleClient, RunningService};
use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
use rmcp::transport::{StreamableHttpClientTransport, TokioChildProcess};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::Mutex;

use super::providers::{ToolSpec, is_loopback_url};

const TOOL_PREFIX: &str = "mcp__";

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct LabConfigFile {
    #[serde(default)]
    pub mcp_servers: BTreeMap<String, McpServerSpec>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum McpServerSpec {
    Stdio {
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        env: BTreeMap<String, String>,
    },
    Http {
        url: String,
        /// Name of an environment variable holding the bearer token.
        #[serde(default)]
        bearer_token_env: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct McpServerStatus {
    pub name: String,
    pub transport: &'static str,
    pub target: String,
    pub remote: bool,
    pub connected: bool,
    pub tools: Vec<String>,
    pub error: Option<String>,
}

struct Connection {
    service: RunningService<RoleClient, ()>,
    peer: Peer<RoleClient>,
    tools: Vec<rmcp::model::Tool>,
}

struct Entry {
    spec: McpServerSpec,
    connection: Option<Connection>,
    error: Option<String>,
}

pub struct McpHub {
    path: PathBuf,
    entries: Mutex<BTreeMap<String, Entry>>,
}

pub fn default_config_path() -> Result<PathBuf> {
    let home = std::env::var("HOME").context("HOME is not set")?;
    Ok(PathBuf::from(home).join(".ndstudio").join("lab.json"))
}

impl McpHub {
    pub fn new(path: PathBuf) -> Arc<Self> {
        Arc::new(McpHub {
            path,
            entries: Mutex::new(BTreeMap::new()),
        })
    }

    pub fn config_path(&self) -> &PathBuf {
        &self.path
    }

    /// Re-reads the config file. Connections to servers that are still
    /// defined with the same spec are kept; the rest are closed.
    pub async fn reload(&self) -> Result<()> {
        let config: LabConfigFile = match std::fs::read_to_string(&self.path) {
            Ok(raw) => serde_json::from_str(&raw)
                .with_context(|| format!("invalid JSON in {}", self.path.display()))?,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => LabConfigFile::default(),
            Err(err) => {
                return Err(err).with_context(|| format!("cannot read {}", self.path.display()));
            }
        };
        let mut entries = self.entries.lock().await;
        let mut next = BTreeMap::new();
        for (name, spec) in config.mcp_servers {
            let keep = entries.remove(&name).filter(|old| {
                serde_json::to_value(&old.spec).ok() == serde_json::to_value(&spec).ok()
            });
            next.insert(
                name,
                keep.unwrap_or(Entry {
                    spec,
                    connection: None,
                    error: None,
                }),
            );
        }
        for (_, old) in std::mem::take(&mut *entries) {
            if let Some(connection) = old.connection {
                let _ = connection.service.cancel().await;
            }
        }
        *entries = next;
        Ok(())
    }

    pub async fn statuses(&self) -> Vec<McpServerStatus> {
        let entries = self.entries.lock().await;
        entries
            .iter()
            .map(|(name, entry)| {
                let (transport, target, remote) = describe(&entry.spec);
                McpServerStatus {
                    name: name.clone(),
                    transport,
                    target,
                    remote,
                    connected: entry.connection.is_some(),
                    tools: entry
                        .connection
                        .as_ref()
                        .map(|c| c.tools.iter().map(|t| t.name.to_string()).collect())
                        .unwrap_or_default(),
                    error: entry.error.clone(),
                }
            })
            .collect()
    }

    pub async fn connect(&self, name: &str) -> Result<()> {
        let spec = {
            let entries = self.entries.lock().await;
            let entry = entries
                .get(name)
                .ok_or_else(|| anyhow!("no MCP server named `{name}` in lab.json"))?;
            if entry.connection.is_some() {
                return Ok(());
            }
            entry.spec.clone()
        };
        let result = open_connection(&spec).await;
        let mut entries = self.entries.lock().await;
        let entry = entries
            .get_mut(name)
            .ok_or_else(|| anyhow!("MCP server `{name}` was removed"))?;
        match result {
            Ok(connection) => {
                entry.connection = Some(connection);
                entry.error = None;
                Ok(())
            }
            Err(err) => {
                entry.error = Some(format!("{err:#}"));
                Err(err)
            }
        }
    }

    pub async fn disconnect(&self, name: &str) -> Result<()> {
        let connection = {
            let mut entries = self.entries.lock().await;
            let entry = entries
                .get_mut(name)
                .ok_or_else(|| anyhow!("no MCP server named `{name}`"))?;
            entry.connection.take()
        };
        if let Some(connection) = connection {
            let _ = connection.service.cancel().await;
        }
        Ok(())
    }

    /// Whether any of `servers` sends data off the machine.
    pub async fn any_remote(&self, servers: &[String]) -> bool {
        let entries = self.entries.lock().await;
        servers
            .iter()
            .filter_map(|name| entries.get(name))
            .any(|entry| describe(&entry.spec).2)
    }

    /// Tool specs of the connected `servers`, namespaced `mcp__<server>__<tool>`.
    pub async fn tool_specs(&self, servers: &[String]) -> Vec<ToolSpec> {
        let entries = self.entries.lock().await;
        let mut specs = Vec::new();
        for name in servers {
            let Some(connection) = entries.get(name).and_then(|e| e.connection.as_ref()) else {
                continue;
            };
            for tool in &connection.tools {
                specs.push(ToolSpec {
                    name: namespaced(name, &tool.name),
                    description: tool
                        .description
                        .as_ref()
                        .map(|d| format!("[{name}] {d}"))
                        .unwrap_or_else(|| format!("[{name}] {}", tool.name)),
                    input_schema: Value::Object((*tool.input_schema).clone()),
                });
            }
        }
        specs
    }

    pub async fn call(&self, namespaced_name: &str, arguments: &Value) -> Result<Value> {
        let (server, tool) = split_namespaced(namespaced_name)
            .ok_or_else(|| anyhow!("unknown tool `{namespaced_name}`"))?;
        let (peer, real_name) = {
            let entries = self.entries.lock().await;
            let connection = entries
                .iter()
                .find(|(name, _)| sanitize(name) == server)
                .and_then(|(_, e)| e.connection.as_ref())
                .ok_or_else(|| anyhow!("MCP server `{server}` is not connected"))?;
            let real = connection
                .tools
                .iter()
                .find(|t| sanitize(&t.name) == tool)
                .map(|t| t.name.to_string())
                .ok_or_else(|| anyhow!("MCP server `{server}` has no tool `{tool}`"))?;
            (connection.peer.clone(), real)
        };
        let mut params = CallToolRequestParams::new(real_name);
        if let Value::Object(map) = arguments {
            params = params.with_arguments(map.clone().into_iter().collect::<JsonObject>());
        }
        let result = peer
            .call_tool(params)
            .await
            .map_err(|err| anyhow!("MCP call failed: {err}"))?;
        let text = result
            .content
            .iter()
            .filter_map(|content| content.as_text().map(|text| text.text.clone()))
            .collect::<Vec<_>>()
            .join("\n");
        if result.is_error == Some(true) {
            bail!("{text}");
        }
        Ok(serde_json::from_str(&text).unwrap_or(Value::String(text)))
    }
}

async fn open_connection(spec: &McpServerSpec) -> Result<Connection> {
    let service = match spec {
        McpServerSpec::Stdio { command, args, env } => {
            let mut cmd = tokio::process::Command::new(command);
            cmd.args(args);
            for (key, value) in env {
                cmd.env(key, value);
            }
            // The child's stderr would write over the TUI; drop it.
            let (transport, _) = TokioChildProcess::builder(cmd)
                .stderr(std::process::Stdio::null())
                .spawn()
                .with_context(|| format!("cannot start `{command}`"))?;
            ().serve(transport)
                .await
                .map_err(|err| anyhow!("MCP handshake failed: {err}"))?
        }
        McpServerSpec::Http {
            url,
            bearer_token_env,
        } => {
            let mut config = StreamableHttpClientTransportConfig::with_uri(url.clone());
            if let Some(var) = bearer_token_env {
                let token = std::env::var(var)
                    .with_context(|| format!("environment variable {var} is not set"))?;
                config = config.auth_header(token);
            }
            let transport =
                StreamableHttpClientTransport::with_client(reqwest::Client::new(), config);
            ().serve(transport)
                .await
                .map_err(|err| anyhow!("MCP handshake failed: {err}"))?
        }
    };
    let tools = service
        .list_all_tools()
        .await
        .map_err(|err| anyhow!("tools/list failed: {err}"))?;
    let peer = service.peer().clone();
    Ok(Connection {
        service,
        peer,
        tools,
    })
}

fn describe(spec: &McpServerSpec) -> (&'static str, String, bool) {
    match spec {
        McpServerSpec::Stdio { command, args, .. } => {
            ("stdio", format!("{command} {}", args.join(" ")), false)
        }
        McpServerSpec::Http { url, .. } => ("http", url.clone(), !is_loopback_url(url)),
    }
}

fn sanitize(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

pub fn namespaced(server: &str, tool: &str) -> String {
    let full = format!("{TOOL_PREFIX}{}__{}", sanitize(server), sanitize(tool));
    full.chars().take(64).collect()
}

fn split_namespaced(name: &str) -> Option<(String, String)> {
    let rest = name.strip_prefix(TOOL_PREFIX)?;
    let (server, tool) = rest.split_once("__")?;
    Some((server.to_string(), tool.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_file_accepts_stdio_and_http_servers() {
        let config: LabConfigFile = serde_json::from_str(
            r#"{"mcp_servers": {
                "files": {"command": "npx", "args": ["-y", "x"]},
                "graph": {"url": "http://127.0.0.1:8080/mcp", "bearer_token_env": "T"},
                "far": {"url": "https://mcp.example.com/mcp"}
            }}"#,
        )
        .unwrap();
        assert!(matches!(
            config.mcp_servers["files"],
            McpServerSpec::Stdio { .. }
        ));
        assert!(!describe(&config.mcp_servers["graph"]).2);
        assert!(describe(&config.mcp_servers["far"]).2);
    }

    #[test]
    fn tool_names_are_namespaced_and_reversible() {
        let name = namespaced("my files", "read.file");
        assert_eq!(name, "mcp__my_files__read_file");
        assert_eq!(
            split_namespaced(&name),
            Some(("my_files".into(), "read_file".into()))
        );
        assert_eq!(split_namespaced("schema_info"), None);
    }
}
