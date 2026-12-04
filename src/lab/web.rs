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
use std::collections::VecDeque;
use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;

use axum::response::sse::{Event, KeepAlive, Sse};
use futures_util::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::RwLock;

use super::Stop;
use super::communities::{self, BuildOptions};
use super::evals::{EvalCell, EvalSet, ModeSummary, summarize};
use super::ingest::EmbedRequest;
use super::mcp_server::{self, LabMcpServer};
use super::rag::{self, RagMode, RagParams, RagRun, RunEvent, RunSettings};
use super::service::{EvalSetInput, LabError, LabEvent, LabService};
use super::tools::GraphTools;
use crate::workbench::{ProjectGuard, WorkbenchState};

type WebError = (StatusCode, Json<Value>);

#[derive(Clone)]
struct LabState {
    workbench: Arc<RwLock<WorkbenchState>>,
    service: LabService,
    mcp_token: Arc<String>,
    mcp_url: Arc<String>,
}

/// Builds the lab router: `/api/lab/*` plus `/mcp`.
pub async fn router(
    workbench: Arc<RwLock<WorkbenchState>>,
    bind_addr: &str,
) -> anyhow::Result<Router> {
    let (service, warnings) = LabService::load().await?;
    for warning in warnings {
        eprintln!("{warning}");
    }
    let token = mcp_server::resolve_token();
    let mcp_url = format!("http://{bind_addr}/mcp");
    let state = LabState {
        workbench: workbench.clone(),
        service,
        mcp_token: Arc::new(token.clone()),
        mcp_url: Arc::new(mcp_url.clone()),
    };

    let api = Router::new()
        .route("/api/lab/status", get(status))
        .route("/api/lab/providers/{id}/models", get(models))
        .route("/api/lab/run", post(run))
        .route("/api/lab/run/stream", post(run_stream))
        .route("/api/lab/compare", post(compare))
        .route("/api/lab/runs", get(list_runs))
        .route("/api/lab/runs/{id}", get(get_run))
        .route("/api/lab/embed", post(embed))
        .route("/api/lab/fulltext", post(fulltext))
        .route("/api/lab/communities", get(communities_status))
        .route("/api/lab/communities/build", post(communities_build))
        .route("/api/lab/communities/reports", post(communities_reports))
        .route("/api/lab/evals", get(eval_list).post(eval_save))
        .route("/api/lab/evals/from-run", post(eval_from_run))
        .route("/api/lab/evals/{id}", axum::routing::delete(eval_delete))
        .route("/api/lab/evals/{id}/run", post(eval_run))
        .route("/api/lab/evals/{id}/report", post(eval_report))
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

/// The lab API over `workbench` with a given service (no MCP), for tests.
#[cfg(test)]
pub(crate) fn api_for_tests(workbench: Arc<RwLock<WorkbenchState>>, service: LabService) -> Router {
    let state = LabState {
        workbench,
        service,
        mcp_token: Arc::new(String::new()),
        mcp_url: Arc::new(String::new()),
    };
    Router::new()
        .route("/api/lab/run", post(run))
        .route("/api/lab/run/stream", post(run_stream))
        .with_state(state)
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

fn lab_error(err: LabError) -> WebError {
    match err {
        LabError::BadRequest(message) => bad_request(message),
        LabError::ConsentRequired(what) => (
            StatusCode::CONFLICT,
            Json(json!({
                "error": format!("{what} sends data off this machine; confirm it in the Lab first"),
                "code": "remote_consent_required",
            })),
        ),
        LabError::Internal(err) => internal(err),
    }
}

const PROJECT_CLOSED: &str = "the project was closed while this ran; nothing was stored";

fn project_closed(message: impl Into<String>) -> WebError {
    (
        StatusCode::CONFLICT,
        Json(json!({"error": message.into(), "code": "project_closed"})),
    )
}

/// Runs `work` until it ends or the project it started on is closed. Then
/// the work is dropped, and with it its graph handle, so the database can
/// be opened again at once.
async fn until_closed<T>(
    guard: &ProjectGuard,
    work: impl Future<Output = Result<T, WebError>>,
) -> Result<T, WebError> {
    tokio::select! {
        biased;
        _ = guard.closed() => Err(project_closed(PROJECT_CLOSED)),
        outcome = work => outcome,
    }
}

/// The open project as lab work holds it: a graph handle, its path and a
/// guard that tells when it is closed.
struct Project {
    graph: nopaldb::Graph,
    db_path: String,
    guard: ProjectGuard,
}

impl LabState {
    async fn graph(&self) -> Result<(nopaldb::Graph, String), WebError> {
        let workbench = self.workbench.read().await;
        let graph = workbench
            .graph_handle()
            .ok_or_else(|| bad_request("no project is open"))?;
        Ok((graph, workbench.current_db_path().to_string()))
    }

    async fn project(&self) -> Result<Project, WebError> {
        let workbench = self.workbench.read().await;
        let graph = workbench
            .graph_handle()
            .ok_or_else(|| bad_request("no project is open"))?;
        Ok(Project {
            graph,
            db_path: workbench.current_db_path().to_string(),
            guard: workbench.project_guard(),
        })
    }

    /// Records a lab action in the session timeline and refreshes the
    /// schema after writes, as `run_query` does. Nothing is recorded if the
    /// project the action started on is no longer open: the timeline would
    /// be another project's.
    async fn record(&self, event: LabEvent, guard: &ProjectGuard) {
        let mut workbench = self.workbench.write().await;
        if guard.is_closed() {
            return;
        }
        workbench
            .record_lab_event(
                &event.label,
                &event.summary,
                event.change,
                event.labels,
                event.edge_types,
                event.rows,
                event.ms,
            )
            .await;
    }
}

// ── Handlers ──────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
struct StatusQuery {
    /// A custom vector tag to probe besides the local embedding models.
    tag: Option<String>,
}

async fn status(
    State(state): State<LabState>,
    Query(query): Query<StatusQuery>,
) -> Result<Json<Value>, WebError> {
    let extra: Vec<String> = query.tag.into_iter().filter(|t| !t.is_empty()).collect();
    let (db_open, fulltext, labels, vector_tags) = match state.graph().await {
        Ok((graph, _)) => {
            let tools = GraphTools {
                graph: graph.clone(),
                embedder: None,
            };
            let schema = graph.get_schema().await.map_err(|e| internal(e.into()))?;
            let tags = state.service.stored_vector_tags(&graph, &extra).await;
            (
                true,
                tools.has_fulltext_index().await,
                schema.node_labels,
                tags,
            )
        }
        Err(_) => (false, false, Vec::new(), Vec::new()),
    };
    Ok(Json(json!({
        "providers": *state.service.providers,
        "db_open": db_open,
        "fulltext_index": fulltext,
        "labels": labels,
        "vector_tags": vector_tags,
        // Node and edge types the lab writes; the workbench keeps them apart.
        "lab_labels": super::tools::LAB_LABELS,
        "lab_edge_types": super::tools::LAB_EDGE_TYPES,
        "mcp": {
            "url": *state.mcp_url,
            "token": *state.mcp_token,
            "config_path": state.service.hub.config_path().display().to_string(),
        },
    })))
}

async fn models(
    State(state): State<LabState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, WebError> {
    let client = state.service.provider(&id).map_err(lab_error)?;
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

async fn execute_run(
    state: &LabState,
    project: &Project,
    question: &str,
    mode: RagMode,
    settings: &RunSettings,
    params: &RagParams,
    allow_remote: bool,
) -> Result<RagRun, WebError> {
    let (run, event) = until_closed(&project.guard, async {
        state
            .service
            .execute_run(
                project.graph.clone(),
                project.db_path.clone(),
                question,
                mode,
                settings,
                params,
                allow_remote,
                None,
            )
            .await
            .map_err(lab_error)
    })
    .await?;
    state.record(event, &project.guard).await;
    Ok(run)
}

/// `/api/lab/run` as server-sent events: `step` as each step ends, `text`
/// as the answer is written, then `done` with the stored run. The run lives
/// inside the response stream: a client that disconnects (Cancel) drops it,
/// and nothing is stored, as with `/api/lab/run`.
async fn run_stream(
    State(state): State<LabState>,
    Json(request): Json<RunRequest>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, WebError> {
    if request.question.trim().is_empty() {
        return Err(bad_request("the question is empty"));
    }
    // Consent and setup errors are answered as plain HTTP errors, before
    // the stream starts.
    state
        .service
        .check_consent(
            &request.settings,
            &request.params,
            &[request.mode],
            request.allow_remote,
        )
        .await
        .map_err(lab_error)?;
    let Project {
        graph,
        db_path,
        guard,
    } = state.project().await?;
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let run: RunFuture = Box::pin(async move {
        // Closing the project drops the run (and its graph handle).
        let outcome = tokio::select! {
            biased;
            _ = guard.closed() => return Err(PROJECT_CLOSED.to_string()),
            outcome = state.service.execute_run(
                graph,
                db_path,
                &request.question,
                request.mode,
                &request.settings,
                &request.params,
                request.allow_remote,
                Some(tx),
            ) => outcome,
        };
        match outcome {
            Ok((run, event)) => {
                state.record(event, &guard).await;
                Ok(run)
            }
            Err(err) => Err(err.to_string()),
        }
    });
    let stream = futures_util::stream::unfold(
        StreamState {
            run: Some(run),
            rx,
            tail: VecDeque::new(),
        },
        next_run_event,
    );
    Ok(Sse::new(stream).keep_alive(KeepAlive::default()))
}

type RunFuture = Pin<Box<dyn Future<Output = Result<RagRun, String>> + Send>>;

struct StreamState {
    run: Option<RunFuture>,
    rx: tokio::sync::mpsc::UnboundedReceiver<RunEvent>,
    tail: VecDeque<Event>,
}

fn sse_event(name: &str, data: &impl Serialize) -> Event {
    Event::default()
        .event(name)
        .json_data(data)
        .unwrap_or_else(|_| Event::default().event("error").data("{}"))
}

fn run_event(event: RunEvent) -> Event {
    match &event {
        RunEvent::Step(step) => sse_event("step", step),
        RunEvent::Text { text } => sse_event("text", &json!({ "text": text })),
    }
}

async fn next_run_event(mut s: StreamState) -> Option<(Result<Event, Infallible>, StreamState)> {
    enum Next {
        Event(RunEvent),
        Finished(Box<Result<RagRun, String>>),
    }
    loop {
        if let Some(event) = s.tail.pop_front() {
            return Some((Ok(event), s));
        }
        let run = s.run.as_mut()?;
        let next = tokio::select! {
            biased;
            Some(event) = s.rx.recv() => Next::Event(event),
            outcome = run => Next::Finished(Box::new(outcome)),
        };
        match next {
            Next::Event(event) => return Some((Ok(run_event(event)), s)),
            Next::Finished(outcome) => {
                s.run = None;
                while let Ok(event) = s.rx.try_recv() {
                    s.tail.push_back(run_event(event));
                }
                s.tail.push_back(match *outcome {
                    Ok(run) => sse_event("done", &run),
                    Err(message) => {
                        // Same code as the 409 of `/api/lab/run`, so the page
                        // can stop the rest of a comparison.
                        let code = (message == PROJECT_CLOSED).then_some("project_closed");
                        sse_event("error", &json!({ "error": message, "code": code }))
                    }
                });
            }
        }
    }
}

// ── Evaluation sets ─────────────────────────────────────────────────────────

#[derive(Serialize)]
struct EvalSetView {
    #[serde(flatten)]
    set: EvalSet,
    /// Per-mode means of each stored report, newest last.
    summaries: Vec<Vec<ModeSummary>>,
}

fn eval_view(set: EvalSet) -> EvalSetView {
    let summaries = set.reports.iter().map(summarize).collect();
    EvalSetView { set, summaries }
}

async fn eval_list(State(state): State<LabState>) -> Result<Json<Value>, WebError> {
    let (_, db_path) = state.graph().await?;
    let sets = state.service.eval_sets(&db_path).map_err(lab_error)?;
    Ok(Json(
        json!({ "sets": sets.into_iter().map(eval_view).collect::<Vec<_>>() }),
    ))
}

async fn eval_save(
    State(state): State<LabState>,
    Json(input): Json<EvalSetInput>,
) -> Result<Json<EvalSetView>, WebError> {
    let (graph, db_path) = state.graph().await?;
    let set = state
        .service
        .save_eval(&graph, &db_path, input)
        .await
        .map_err(lab_error)?;
    Ok(Json(eval_view(set)))
}

async fn eval_delete(
    State(state): State<LabState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, WebError> {
    let (_, db_path) = state.graph().await?;
    state
        .service
        .delete_eval(&db_path, &id)
        .map_err(lab_error)?;
    Ok(Json(json!({ "deleted": id })))
}

#[derive(Debug, Deserialize)]
struct FromRunRequest {
    set_name: String,
    run_id: String,
}

async fn eval_from_run(
    State(state): State<LabState>,
    Json(request): Json<FromRunRequest>,
) -> Result<Json<EvalSetView>, WebError> {
    let (graph, db_path) = state.graph().await?;
    let run = state
        .service
        .runs
        .get(&db_path, &request.run_id)
        .ok_or_else(|| bad_request("no such run"))?;
    let set = state
        .service
        .add_run_to_eval(&graph, &db_path, &request.set_name, &run)
        .await
        .map_err(lab_error)?;
    Ok(Json(eval_view(set)))
}

#[derive(Debug, Deserialize)]
struct EvalRunRequest {
    question: usize,
    modes: Vec<RagMode>,
    settings: RunSettings,
    #[serde(default)]
    params: RagParams,
    #[serde(default)]
    allow_remote: bool,
}

/// One question in every mode; the page calls it once per question so it
/// can show progress and stop between questions.
async fn eval_run(
    State(state): State<LabState>,
    Path(id): Path<String>,
    Json(request): Json<EvalRunRequest>,
) -> Result<Json<Vec<EvalCell>>, WebError> {
    let project = state.project().await?;
    let cells = until_closed(&project.guard, async {
        state
            .service
            .eval_question(
                project.graph.clone(),
                &project.db_path,
                &id,
                request.question,
                &request.modes,
                &request.settings,
                &request.params,
                request.allow_remote,
            )
            .await
            .map_err(lab_error)
    })
    .await?;
    Ok(Json(cells))
}

#[derive(Debug, Deserialize)]
struct EvalReportRequest {
    modes: Vec<RagMode>,
    settings: RunSettings,
    #[serde(default)]
    params: RagParams,
    cells: Vec<EvalCell>,
}

async fn eval_report(
    State(state): State<LabState>,
    Path(id): Path<String>,
    Json(request): Json<EvalReportRequest>,
) -> Result<Json<EvalSetView>, WebError> {
    let project = state.project().await?;
    let modes = LabService::eval_modes(&request.modes, &request.params).map_err(lab_error)?;
    let (set, event) = state
        .service
        .save_eval_report(
            &project.db_path,
            &id,
            modes,
            &request.settings,
            &request.params,
            request.cells,
        )
        .map_err(lab_error)?;
    state.record(event, &project.guard).await;
    Ok(Json(eval_view(set)))
}

async fn run(
    State(state): State<LabState>,
    Json(request): Json<RunRequest>,
) -> Result<Json<RagRun>, WebError> {
    let project = state.project().await?;
    let run = execute_run(
        &state,
        &project,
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
    state
        .service
        .check_consent(
            &request.settings,
            &request.params,
            &request.modes,
            request.allow_remote,
        )
        .await
        .map_err(lab_error)?;
    // Every mode runs on the project open now, even if another one is
    // opened meanwhile.
    let project = state.project().await?;
    let mut runs = Vec::new();
    for mode in &request.modes {
        runs.push(
            execute_run(
                &state,
                &project,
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
        .service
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
    state
        .service
        .runs
        .get(&db_path, &id)
        .map(Json)
        .ok_or_else(|| {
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
    let project = state.project().await?;
    let (outcome, event) = state
        .service
        .embed(
            &project.graph,
            &request,
            &Stop::on_close(project.guard.clone()),
        )
        .await
        .map_err(lab_error)?;
    if outcome.stopped {
        return Err(project_closed(format!(
            "the project was closed; {} nodes had been embedded and are kept",
            outcome.embedded
        )));
    }
    state.record(event, &project.guard).await;
    Ok(Json(json!(outcome)))
}

#[derive(Debug, Deserialize)]
struct FulltextRequest {
    label: String,
    property: String,
}

async fn fulltext(
    State(state): State<LabState>,
    Json(request): Json<FulltextRequest>,
) -> Result<Json<Value>, WebError> {
    let project = state.project().await?;
    let (statement, event) = state
        .service
        .fulltext(&project.graph, &request.label, &request.property)
        .await
        .map_err(lab_error)?;
    state.record(event, &project.guard).await;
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
    let project = state.project().await?;
    let (outcome, event) = state
        .service
        .build_communities(&project.graph, &options)
        .await
        .map_err(lab_error)?;
    state.record(event, &project.guard).await;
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
    let project = state.project().await?;
    let (outcome, event) = state
        .service
        .write_reports(
            &project.graph,
            &request.settings,
            request.level,
            request.limit,
            request.allow_remote,
            &Stop::on_close(project.guard.clone()),
        )
        .await
        .map_err(lab_error)?;
    if outcome.stopped {
        return Err(project_closed(format!(
            "the project was closed; {} reports had been written and are kept",
            outcome.written
        )));
    }
    state.record(event, &project.guard).await;
    Ok(Json(json!(outcome)))
}

async fn mcp_servers(State(state): State<LabState>) -> Json<Value> {
    Json(json!({
        "config_path": state.service.hub.config_path().display().to_string(),
        "servers": state.service.hub.statuses().await,
    }))
}

async fn mcp_reload(State(state): State<LabState>) -> Result<Json<Value>, WebError> {
    state.service.hub.reload().await.map_err(internal)?;
    Ok(mcp_servers(State(state)).await)
}

async fn mcp_connect(
    State(state): State<LabState>,
    Path(name): Path<String>,
) -> Result<Json<Value>, WebError> {
    state.service.hub.connect(&name).await.map_err(internal)?;
    Ok(mcp_servers(State(state)).await)
}

async fn mcp_disconnect(
    State(state): State<LabState>,
    Path(name): Path<String>,
) -> Result<Json<Value>, WebError> {
    state
        .service
        .hub
        .disconnect(&name)
        .await
        .map_err(internal)?;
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
}
