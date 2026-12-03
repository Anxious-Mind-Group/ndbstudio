//! The open database as an MCP server at `/mcp` of the web workbench.
//!
//! An MCP client (Claude Code, Claude Desktop, Cursor…) on the same machine
//! can query the database NDBStudio has open, without a second process: the
//! engine's exclusive lock would not let `nopaldb-mcp` open it at the same
//! time. Tools are the lab's read-only graph tools. The graph is taken from
//! the workbench on every call, so switching projects in the UI is seen by the
//! next call and no handler keeps the database open.
//!
//! Access needs a bearer token (`NDBSTUDIO_MCP_TOKEN`, or one generated at
//! start-up); rmcp also rejects requests whose `Host` is not loopback.

use std::sync::Arc;

use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, Implementation,
    JsonObject, ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool,
};
use rmcp::service::RequestContext;
use rmcp::{ErrorData as McpError, RoleServer, ServerHandler};
use serde_json::Value;
use tokio::sync::RwLock;

use super::tools::{GraphTools, tool_specs};
use crate::workbench::WorkbenchState;

#[derive(Clone)]
enum GraphSource {
    /// The graph open in the web workbench at the time of each call.
    Workbench(Arc<RwLock<WorkbenchState>>),
    /// One graph for the life of the server (the TUI's database).
    Fixed(Box<nopaldb::Graph>),
}

#[derive(Clone)]
pub struct LabMcpServer {
    source: GraphSource,
}

impl LabMcpServer {
    pub fn new(workbench: Arc<RwLock<WorkbenchState>>) -> Self {
        LabMcpServer {
            source: GraphSource::Workbench(workbench),
        }
    }

    pub fn fixed(graph: nopaldb::Graph) -> Self {
        LabMcpServer {
            source: GraphSource::Fixed(Box::new(graph)),
        }
    }

    async fn graph(&self) -> Option<nopaldb::Graph> {
        match &self.source {
            GraphSource::Workbench(workbench) => workbench.read().await.graph_handle(),
            GraphSource::Fixed(graph) => Some((**graph).clone()),
        }
    }
}

impl ServerHandler for LabMcpServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("ndbstudio", env!("CARGO_PKG_VERSION")))
            .with_instructions(
                "Read-only access to the NopalDB graph currently open in NDBStudio. \
                 Start with `schema_info`; use `search` to find nodes, `neighborhood` to expand them, \
                 and `nql_query` for read-only NQL (NopalDB's query language, not Cypher).",
            )
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        let tools = tool_specs()
            .into_iter()
            .map(|spec| {
                let schema: JsonObject = match spec.input_schema {
                    Value::Object(map) => map.into_iter().collect(),
                    _ => JsonObject::new(),
                };
                Tool::new(spec.name, spec.description, Arc::new(schema))
            })
            .collect();
        Ok(ListToolsResult {
            tools,
            ..Default::default()
        })
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let graph = self.graph().await;
        let Some(graph) = graph else {
            return Ok(CallToolResult::error(vec![ContentBlock::text(
                "No database is open in NDBStudio. Open a project first.",
            )])
            .into());
        };
        let tools = GraphTools {
            graph,
            embedder: None,
        };
        let arguments = request
            .arguments
            .map(|map| Value::Object(map.into_iter().collect()))
            .unwrap_or(Value::Null);
        let result = match tools.call(&request.name, &arguments).await {
            Ok(value) => CallToolResult::success(vec![ContentBlock::text(value.to_string())]),
            Err(err) => CallToolResult::error(vec![ContentBlock::text(format!("{err:#}"))]),
        };
        Ok(result.into())
    }
}

/// Token for `/mcp`: `NDBSTUDIO_MCP_TOKEN`, or 32 random bytes in hex.
pub fn resolve_token() -> String {
    if let Ok(token) = std::env::var("NDBSTUDIO_MCP_TOKEN")
        && token.len() >= 16
    {
        return token;
    }
    random_hex(32)
}

fn random_hex(bytes: usize) -> String {
    use std::io::Read;
    let mut buffer = vec![0u8; bytes];
    let filled = std::fs::File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut buffer))
        .is_ok();
    if !filled {
        // Fallback for systems without /dev/urandom: SipHash with random keys.
        use std::hash::{BuildHasher, Hasher};
        for (i, chunk) in buffer.chunks_mut(8).enumerate() {
            let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
            hasher.write_usize(i);
            hasher.write_u128(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0),
            );
            let bytes = hasher.finish().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }
    buffer.iter().map(|b| format!("{b:02x}")).collect()
}

/// Constant-time comparison of the presented token.
pub fn token_matches(presented: &str, expected: &str) -> bool {
    let (a, b) = (presented.as_bytes(), expected.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Serves `graph` at `/mcp` on `listener`, behind the bearer token, until
/// `shutdown` resolves. Used by the TUI, which has no web server of its own.
pub async fn serve_graph(
    graph: nopaldb::Graph,
    listener: tokio::net::TcpListener,
    token: Arc<String>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    use rmcp::transport::streamable_http_server::{
        session::local::LocalSessionManager,
        tower::{StreamableHttpServerConfig, StreamableHttpService},
    };
    let service = StreamableHttpService::new(
        move || Ok(LabMcpServer::fixed(graph.clone())),
        Arc::new(LocalSessionManager::default()),
        StreamableHttpServerConfig::default(),
    );
    let app = super::web::mcp_routes(service, token);
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_tokens_are_long_and_distinct() {
        let a = random_hex(32);
        let b = random_hex(32);
        assert_eq!(a.len(), 64);
        assert_ne!(a, b);
    }

    #[test]
    fn token_comparison() {
        assert!(token_matches("abc", "abc"));
        assert!(!token_matches("abd", "abc"));
        assert!(!token_matches("ab", "abc"));
    }
}
