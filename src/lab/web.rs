//! HTTP routes of the lab (`/api/lab/*`) and the MCP endpoint (`/mcp`).
//!
//! Guards:
//! - `/api/lab/*` answers only when the request's `Host` is loopback and its
//!   `Origin`, when present, is the workbench itself (DNS rebinding, other
//!   sites in the same browser).
//! - Providers or MCP servers that send data off the machine need
//!   `allow_remote: true` in the request (the UI asks once per session).
//! - `/mcp` needs the bearer token; rmcp also checks `Host`.

use std::sync::Arc;
use std::time::Instant;

use anyhow::anyhow;
use axum::{
    Json, Router,
    extract::{Path, Query, Request, State},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use rmcp::transport::streamable_http_server::{
    session::local::LocalSessionManager,
    tower::{StreamableHttpServerConfig, StreamableHttpService},
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::RwLock;

use super::communities::{self, BuildOptions};
use super::ingest::{self, EmbedRequest};
use super::mcp_client::{self, McpHub};
use super::mcp_server::{self, LabMcpServer};
use super::providers::{ProviderClient, ProviderConfig};
use super::rag::{self, RagMode, RagParams, RagRun, RunInputs, RunSettings};
use super::runs::RunStore;
use super::tools::{GraphTools, LAB_EDGE_TYPES, LAB_LABELS, QueryEmbedder};
use crate::session::ChangeKind;
use crate::workbench::WorkbenchState;

type WebError = (StatusCode, Json<Value>);
/// Labels and edge types a lab action touched, for the impact view.
type Touched = (Vec<String>, Vec<String>);

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

#[derive(Clone)]
struct LabState {
    workbench: Arc<RwLock<WorkbenchState>>,
    providers: Arc<Vec<ProviderConfig>>,
    hub: Arc<McpHub>,
    runs: Arc<RunStore>,
    mcp_token: Arc<String>,
    mcp_url: Arc<String>,
}

/// Builds the lab router: `/api/lab/*` plus `/mcp`.
pub async fn router(
    workbench: Arc<RwLock<WorkbenchState>>,
    bind_addr: &str,
) -> anyhow::Result<Router> {
    let hub = McpHub::new(mcp_client::default_config_path()?);
    if let Err(err) = hub.reload().await {
        eprintln!("lab: {err:#}");
    }
    let token = mcp_server::resolve_token();
    let mcp_url = format!("http://{bind_addr}/mcp");
    let state = LabState {
        workbench: workbench.clone(),
        providers: Arc::new(ProviderConfig::from_env()),
        hub,
        runs: Arc::new(RunStore::new(RunStore::default_dir()?)),
        mcp_token: Arc::new(token.clone()),
        mcp_url: Arc::new(mcp_url.clone()),
    };

    let api = Router::new()
        .route("/api/lab/status", get(status))
        .route("/api/lab/providers/{id}/models", get(models))
        .route("/api/lab/run", post(run))
        .route("/api/lab/compare", post(compare))
        .route("/api/lab/runs", get(list_runs))
        .route("/api/lab/runs/{id}", get(get_run))
        .route("/api/lab/embed", post(embed))
        .route("/api/lab/fulltext", post(fulltext))
        .route("/api/lab/communities", get(communities_status))
        .route("/api/lab/communities/build", post(communities_build))
        .route("/api/lab/communities/reports", post(communities_reports))
        .route("/api/lab/mcp/servers", get(mcp_servers))
        .route("/api/lab/mcp/reload", post(mcp_reload))
        .route("/api/lab/mcp/servers/{name}/connect", post(mcp_connect))
        .route(
            "/api/lab/mcp/servers/{name}/disconnect",
            post(mcp_disconnect),
        )
        .with_state(state.clone());
    let api = guard_lab_api(api);

    let mcp_service = StreamableHttpService::new(
        {
            let workbench = workbench.clone();
            move || Ok(LabMcpServer::new(workbench.clone()))
        },
        Arc::new(LocalSessionManager::default()),
        StreamableHttpServerConfig::default(),
    );
    let mcp = mcp_routes(mcp_service, state.mcp_token.clone());

    println!("NDBStudio MCP endpoint: {mcp_url} (bearer token: {token})");
    Ok(api.merge(mcp))
}

// ── Guards ────────────────────────────────────────────────────────────────

// `route_layer`, not `layer`: a plain layer also wraps the router's fallback,
// and after the merge into the main app every unknown path would answer 401
// or 403 instead of 404.

/// Puts the loopback Host/Origin guard on the lab API routes.
pub(crate) fn guard_lab_api(api: Router) -> Router {
    api.route_layer(middleware::from_fn(loopback_guard))
}

/// Mounts an MCP service at `/mcp` behind the bearer token.
pub(crate) fn mcp_routes(
    service: StreamableHttpService<LabMcpServer, LocalSessionManager>,
    token: Arc<String>,
) -> Router {
    Router::new()
        .nest_service("/mcp", service)
        .route_layer(middleware::from_fn_with_state(token, require_bearer))
}

fn host_name(host: &str) -> &str {
    if let Some(rest) = host.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        host.split(':').next().unwrap_or("")
    }
}

pub fn is_loopback_host(host: &str) -> bool {
    let name = host_name(host);
    name.eq_ignore_ascii_case("localhost")
        || name
            .parse::<std::net::IpAddr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false)
}

pub fn origin_allowed(origin: Option<&str>, host: &str) -> bool {
    match origin {
        None => true,
        Some(origin) => origin == format!("http://{host}"),
    }
}

pub(crate) async fn loopback_guard(request: Request, next: Next) -> Response {
    let headers = request.headers();
    let host = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let origin = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok());
    if !is_loopback_host(host) || !origin_allowed(origin, host) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"error": "the lab only answers to the local workbench (loopback host, same origin)"})),
        )
            .into_response();
    }
    next.run(request).await
}

pub(crate) async fn require_bearer(
    State(token): State<Arc<String>>,
    request: Request,
    next: Next,
) -> Response {
    let presented = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .unwrap_or("");
    if !mcp_server::token_matches(presented, &token) {
        return (StatusCode::UNAUTHORIZED, "missing or invalid bearer token").into_response();
    }
    next.run(request).await
}

// ── Helpers ───────────────────────────────────────────────────────────────

fn bad_request(message: impl Into<String>) -> WebError {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({"error": message.into()})),
    )
}

fn internal(err: anyhow::Error) -> WebError {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(json!({"error": format!("{err:#}")})),
    )
}

fn consent_required(what: &str) -> WebError {
    (
        StatusCode::CONFLICT,
        Json(json!({
            "error": format!("{what} sends data off this machine; confirm it in the Lab first"),
            "code": "remote_consent_required",
        })),
    )
}

impl LabState {
    fn provider(&self, id: &str) -> Result<ProviderClient, WebError> {
        let config = self
            .providers
            .iter()
            .find(|p| p.id == id)
            .cloned()
            .ok_or_else(|| bad_request(format!("unknown or unconfigured provider `{id}`")))?;
        ProviderClient::new(config).map_err(internal)
    }

    async fn graph(&self) -> Result<(nopaldb::Graph, String), WebError> {
        let workbench = self.workbench.read().await;
        let graph = workbench
            .graph_handle()
            .ok_or_else(|| bad_request("no project is open"))?;
        Ok((graph, workbench.current_db_path().to_string()))
    }

    fn embedder(&self, settings: &RunSettings) -> Result<Option<QueryEmbedder>, WebError> {
        match (&settings.embed_provider, &settings.embed_model) {
            (Some(provider), Some(model)) if !provider.is_empty() && !model.is_empty() => {
                Ok(Some(QueryEmbedder {
                    client: self.provider(provider)?,
                    provider_model: model.clone(),
                    db_model: settings
                        .db_embedding_model
                        .clone()
                        .filter(|m| !m.is_empty())
                        .unwrap_or_else(|| model.clone()),
                }))
            }
            _ => Ok(None),
        }
    }

    /// Records a lab action in the session timeline and refreshes the
    /// schema after writes, as `run_query` does.
    async fn record(
        &self,
        label: String,
        summary: String,
        change: ChangeKind,
        touched: Touched,
        rows: usize,
        ms: f64,
    ) {
        let mut workbench = self.workbench.write().await;
        workbench
            .record_lab_event(&label, &summary, change, touched.0, touched.1, rows, ms)
            .await;
    }
}

// ── Handlers ──────────────────────────────────────────────────────────────

async fn status(State(state): State<LabState>) -> Result<Json<Value>, WebError> {
    let (db_open, fulltext, labels) = match state.graph().await {
        Ok((graph, _)) => {
            let tools = GraphTools {
                graph: graph.clone(),
                embedder: None,
            };
            let schema = graph.get_schema().await.map_err(|e| internal(e.into()))?;
            (true, tools.has_fulltext_index().await, schema.node_labels)
        }
        Err(_) => (false, false, Vec::new()),
    };
    Ok(Json(json!({
        "providers": *state.providers,
        "db_open": db_open,
        "fulltext_index": fulltext,
        "labels": labels,
        "mcp": {
            "url": *state.mcp_url,
            "token": *state.mcp_token,
            "config_path": state.hub.config_path().display().to_string(),
        },
    })))
}

async fn models(
    State(state): State<LabState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, WebError> {
    let client = state.provider(&id)?;
    let models = client.list_models().await.map_err(internal)?;
    let config = client.config();
    let annotated: Vec<Value> = models
        .iter()
        .map(|m| json!({"id": m, "remote": config.is_remote_model(m)}))
        .collect();
    Ok(Json(json!({"provider": id, "models": annotated})))
}

#[derive(Debug, Deserialize)]
struct RunRequest {
    question: String,
    mode: RagMode,
    settings: RunSettings,
    #[serde(default)]
    params: RagParams,
    #[serde(default)]
    allow_remote: bool,
}

#[derive(Debug, Deserialize)]
struct CompareRequest {
    question: String,
    modes: Vec<RagMode>,
    settings: RunSettings,
    #[serde(default)]
    params: RagParams,
    #[serde(default)]
    allow_remote: bool,
}

async fn prepare(
    state: &LabState,
    settings: &RunSettings,
    params: &RagParams,
    mode: RagMode,
    allow_remote: bool,
) -> Result<(ProviderClient, Option<QueryEmbedder>, bool), WebError> {
    let chat = state.provider(&settings.chat_provider)?;
    let embedder = state.embedder(settings)?;
    let mut remote = chat.config().is_remote_model(&settings.chat_model);
    if let Some(embedder) = &embedder {
        remote |= embedder
            .client
            .config()
            .is_remote_model(&embedder.provider_model);
    }
    if mode == RagMode::Agentic {
        remote |= state.hub.any_remote(&params.mcp_servers).await;
    }
    if remote && !allow_remote {
        return Err(consent_required("this run"));
    }
    Ok((chat, embedder, remote))
}

async fn execute_run(
    state: &LabState,
    question: &str,
    mode: RagMode,
    settings: &RunSettings,
    params: &RagParams,
    allow_remote: bool,
) -> Result<RagRun, WebError> {
    if question.trim().is_empty() {
        return Err(bad_request("the question is empty"));
    }
    let (chat, embedder, remote) = prepare(state, settings, params, mode, allow_remote).await?;
    let (graph, db_path) = state.graph().await?;
    let run = rag::run(RunInputs {
        graph,
        db_path,
        question: question.to_string(),
        mode,
        settings: settings.clone(),
        params: params.clone(),
        chat,
        embedder,
        remote,
        mcp: Some(&state.hub),
    })
    .await;
    if let Err(err) = state.runs.append(&run) {
        eprintln!("lab: could not store run {}: {err:#}", run.id);
    }
    let summary = match &run.error {
        Some(err) => format!("lab run failed: {err}"),
        None => format!(
            "{} · {} model calls · {} in / {} out tokens",
            run.mode.label(),
            run.llm_calls,
            run.usage.input_tokens,
            run.usage.output_tokens
        ),
    };
    state
        .record(
            rag::timeline_label(&run),
            summary,
            ChangeKind::Read,
            (Vec::new(), Vec::new()),
            run.context_node_ids.len(),
            run.total_ms,
        )
        .await;
    Ok(run)
}

async fn run(
    State(state): State<LabState>,
    Json(request): Json<RunRequest>,
) -> Result<Json<RagRun>, WebError> {
    let run = execute_run(
        &state,
        &request.question,
        request.mode,
        &request.settings,
        &request.params,
        request.allow_remote,
    )
    .await?;
    Ok(Json(run))
}

async fn compare(
    State(state): State<LabState>,
    Json(request): Json<CompareRequest>,
) -> Result<Json<Vec<RagRun>>, WebError> {
    if request.modes.is_empty() || request.modes.len() > 7 {
        return Err(bad_request("pick between 1 and 7 modes"));
    }
    // Check consent for every mode before spending any call.
    for mode in &request.modes {
        prepare(
            &state,
            &request.settings,
            &request.params,
            *mode,
            request.allow_remote,
        )
        .await?;
    }
    let mut runs = Vec::new();
    for mode in &request.modes {
        runs.push(
            execute_run(
                &state,
                &request.question,
                *mode,
                &request.settings,
                &request.params,
                request.allow_remote,
            )
            .await?,
        );
    }
    Ok(Json(runs))
}

#[derive(Debug, Deserialize)]
struct ListQuery {
    limit: Option<usize>,
}

async fn list_runs(
    State(state): State<LabState>,
    Query(query): Query<ListQuery>,
) -> Result<Json<Value>, WebError> {
    let (_, db_path) = state.graph().await?;
    let runs: Vec<Value> = state
        .runs
        .list(&db_path, query.limit.unwrap_or(50).min(200))
        .iter()
        .map(rag::json_summary)
        .collect();
    Ok(Json(json!({"runs": runs})))
}

async fn get_run(
    State(state): State<LabState>,
    Path(id): Path<String>,
) -> Result<Json<RagRun>, WebError> {
    let (_, db_path) = state.graph().await?;
    state.runs.get(&db_path, &id).map(Json).ok_or_else(|| {
        (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "run not found"})),
        )
    })
}

async fn embed(
    State(state): State<LabState>,
    Json(request): Json<EmbedRequest>,
) -> Result<Json<Value>, WebError> {
    let client = state.provider(&request.provider)?;
    if client.config().is_remote_model(&request.model) && !request.allow_remote {
        return Err(consent_required("embedding with this provider"));
    }
    let (graph, _) = state.graph().await?;
    let started = Instant::now();
    let outcome = ingest::embed_label(&graph, &client, &request)
        .await
        .map_err(internal)?;
    state
        .record(
            format!("lab: embed {} with {}", request.label, outcome.db_model),
            format!(
                "{} nodes embedded, {} already had vectors",
                outcome.embedded, outcome.skipped_existing
            ),
            ChangeKind::DataWrite,
            (vec![request.label.clone()], Vec::new()),
            outcome.embedded,
            started.elapsed().as_secs_f64() * 1000.0,
        )
        .await;
    Ok(Json(json!(outcome)))
}

#[derive(Debug, Deserialize)]
struct FulltextRequest {
    label: String,
    property: String,
}

fn valid_identifier(raw: &str) -> bool {
    !raw.is_empty() && raw.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

async fn fulltext(
    State(state): State<LabState>,
    Json(request): Json<FulltextRequest>,
) -> Result<Json<Value>, WebError> {
    if !valid_identifier(&request.label) || !valid_identifier(&request.property) {
        return Err(bad_request("label and property must be plain identifiers"));
    }
    let (graph, _) = state.graph().await?;
    let statement = format!(
        "create index on {}({}) type fulltext",
        request.label, request.property
    );
    let started = Instant::now();
    let result = graph.execute_statement(&statement).await.map_err(|err| {
        let message = err.to_string();
        if message.contains("already exists") {
            bad_request(format!(
                "{message}. The engine names indexes `<Label>_<property>`, so a full-text index cannot sit on a property \
                 that already has a hash or btree index; pick another property or drop the existing index"
            ))
        } else {
            internal(anyhow!(message))
        }
    })?;
    state
        .record(
            statement.clone(),
            format!("{result:?}"),
            ChangeKind::SchemaWrite,
            (vec![request.label.clone()], Vec::new()),
            0,
            started.elapsed().as_secs_f64() * 1000.0,
        )
        .await;
    Ok(Json(json!({"ok": true, "statement": statement})))
}

async fn communities_status(State(state): State<LabState>) -> Result<Json<Value>, WebError> {
    let (graph, _) = state.graph().await?;
    let summary = communities::status(&graph).await.map_err(internal)?;
    let reports = communities::list_reports(&graph, None, 200)
        .await
        .map_err(internal)?;
    Ok(Json(json!({
        "partition": communities::DEFAULT_PARTITION,
        "status": summary,
        "reports": reports,
    })))
}

async fn communities_build(
    State(state): State<LabState>,
    Json(options): Json<BuildOptions>,
) -> Result<Json<Value>, WebError> {
    let (graph, _) = state.graph().await?;
    let outcome = communities::build(&graph, &options)
        .await
        .map_err(internal)?;
    state
        .record(
            "lab: build communities".into(),
            format!(
                "{} communities in {} levels",
                outcome.communities, outcome.levels
            ),
            ChangeKind::DataWrite,
            (strings(&LAB_LABELS), strings(&LAB_EDGE_TYPES)),
            outcome.communities,
            outcome.duration_ms,
        )
        .await;
    Ok(Json(json!(outcome)))
}

#[derive(Debug, Deserialize)]
struct ReportsRequest {
    settings: RunSettings,
    #[serde(default)]
    level: Option<usize>,
    #[serde(default = "default_report_limit")]
    limit: usize,
    #[serde(default)]
    allow_remote: bool,
}

fn default_report_limit() -> usize {
    10
}

async fn communities_reports(
    State(state): State<LabState>,
    Json(request): Json<ReportsRequest>,
) -> Result<Json<Value>, WebError> {
    let (chat, embedder, _) = prepare(
        &state,
        &request.settings,
        &RagParams::default(),
        RagMode::Global,
        request.allow_remote,
    )
    .await?;
    let (graph, _) = state.graph().await?;
    let outcome = communities::write_reports(
        &graph,
        &chat,
        &request.settings.chat_model,
        request.level,
        request.limit.clamp(1, 100),
        embedder.as_ref(),
    )
    .await
    .map_err(internal)?;
    state
        .record(
            "lab: write community reports".into(),
            format!(
                "{} reports written, {} remaining",
                outcome.written, outcome.remaining
            ),
            ChangeKind::DataWrite,
            (strings(&LAB_LABELS), strings(&LAB_EDGE_TYPES)),
            outcome.written,
            outcome.duration_ms,
        )
        .await;
    Ok(Json(json!(outcome)))
}

async fn mcp_servers(State(state): State<LabState>) -> Json<Value> {
    Json(json!({
        "config_path": state.hub.config_path().display().to_string(),
        "servers": state.hub.statuses().await,
    }))
}

async fn mcp_reload(State(state): State<LabState>) -> Result<Json<Value>, WebError> {
    state.hub.reload().await.map_err(internal)?;
    Ok(mcp_servers(State(state)).await)
}

async fn mcp_connect(
    State(state): State<LabState>,
    Path(name): Path<String>,
) -> Result<Json<Value>, WebError> {
    state.hub.connect(&name).await.map_err(internal)?;
    Ok(mcp_servers(State(state)).await)
}

async fn mcp_disconnect(
    State(state): State<LabState>,
    Path(name): Path<String>,
) -> Result<Json<Value>, WebError> {
    state.hub.disconnect(&name).await.map_err(internal)?;
    Ok(mcp_servers(State(state)).await)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_and_origin_rules() {
        assert!(is_loopback_host("127.0.0.1:3737"));
        assert!(is_loopback_host("localhost:3737"));
        assert!(is_loopback_host("[::1]:3737"));
        assert!(!is_loopback_host("evil.example:3737"));
        assert!(!is_loopback_host("192.168.1.5:3737"));
        assert!(origin_allowed(None, "127.0.0.1:3737"));
        assert!(origin_allowed(
            Some("http://127.0.0.1:3737"),
            "127.0.0.1:3737"
        ));
        assert!(!origin_allowed(
            Some("http://evil.example"),
            "127.0.0.1:3737"
        ));
        assert!(!origin_allowed(
            Some("http://localhost:3737"),
            "127.0.0.1:3737"
        ));
    }

    #[test]
    fn identifiers_for_index_creation() {
        assert!(valid_identifier("Family"));
        assert!(valid_identifier("full_name"));
        assert!(!valid_identifier("x) type hash; drop index on Y(z"));
        assert!(!valid_identifier(""));
    }
}
