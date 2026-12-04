//! The lab as a TUI screen (`:lab`).
//!
//! Same engine and service as the web lab ([`LabService`]); the terminal
//! differences are the layout, a key-driven flow and `:lab …` commands.
//! Jobs run on a runtime owned by the screen, so MCP connections and the MCP
//! server outlive a single job; results come back through a channel that
//! [`LabScreen::poll`] drains on every tick.

use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Instant;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use nopaldb::Graph;
use ratatui::{
    Frame,
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{
        Block, Borders, Clear, List, ListItem, ListState, Paragraph, Row, Table, TableState, Wrap,
    },
};
use serde::{Deserialize, Serialize};

use super::Stop;
use super::communities::{self, BuildOptions, ReportStatusSummary};
use super::evals::EvalSet;
use super::ingest::EmbedRequest;
use super::mcp_client::McpServerStatus;
use super::mcp_server;
use super::providers::{looks_like_embedder, looks_like_reasoner};
use super::rag::{RagMode, RagParams, RagRun, RunEvent, RunSettings};
use super::service::{LabError, LabEvent, LabService, VectorTag};
use super::tools::{GraphTools, LAB_LABELS};
use crate::tui_lab::{LabOutcome, LabRecord};
use crate::ui::{ACCENT, BG, BORDER, ERROR, FG, SUCCESS};

const MUTED: Color = Color::Rgb(146, 131, 116);
const ALL_MODES: [RagMode; 7] = [
    RagMode::Vector,
    RagMode::Text,
    RagMode::Hybrid,
    RagMode::HybridBfs,
    RagMode::HybridPpr,
    RagMode::Global,
    RagMode::Agentic,
];
const DEFAULT_MCP_ADDR: &str = "127.0.0.1:3738";
const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

fn parse_mode(raw: &str) -> Option<RagMode> {
    let key = raw.trim().to_ascii_lowercase().replace(['+', '-'], "_");
    ALL_MODES.iter().copied().find(|m| {
        m.label().replace(['+', '-'], "_") == key
            || serde_json::to_value(m)
                .ok()
                .and_then(|v| v.as_str().map(str::to_string))
                == Some(key.clone())
    })
}

// ── Preferences ───────────────────────────────────────────────────────────

/// What the TUI lab remembers between sessions (`~/.ndstudio/lab_tui.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LabPrefs {
    pub chat_provider: String,
    pub chat_model: String,
    pub embed_provider: Option<String>,
    pub embed_model: Option<String>,
    pub db_tag: Option<String>,
    pub modes: Vec<RagMode>,
    pub params: RagParams,
}

impl Default for LabPrefs {
    fn default() -> Self {
        LabPrefs {
            chat_provider: "ollama".into(),
            chat_model: String::new(),
            embed_provider: None,
            embed_model: None,
            db_tag: None,
            modes: vec![RagMode::Vector, RagMode::HybridPpr],
            params: RagParams::default(),
        }
    }
}

impl LabPrefs {
    fn settings(&self) -> RunSettings {
        RunSettings {
            chat_provider: self.chat_provider.clone(),
            chat_model: self.chat_model.clone(),
            embed_provider: self.embed_provider.clone(),
            embed_model: self.embed_model.clone(),
            db_embedding_model: self.db_tag.clone(),
        }
    }
}

fn default_prefs_path() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".ndstudio").join("lab_tui.json"))
}

// ── Jobs ──────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
enum Job {
    Compare {
        question: String,
        modes: Vec<RagMode>,
        settings: RunSettings,
        params: RagParams,
    },
    Embed(EmbedRequest),
    Fulltext {
        label: String,
        property: String,
    },
    Communities(BuildOptions),
    Reports {
        settings: RunSettings,
        limit: usize,
    },
    Models(String),
    /// Data status; the payload adds model tags to probe for vectors.
    Status(Vec<String>),
    McpList,
    McpReload,
    McpConnect(String),
    McpDisconnect(String),
    /// Runs an evaluation set (by name or id) in the given modes.
    Eval {
        set: String,
        modes: Vec<RagMode>,
        settings: RunSettings,
        params: RagParams,
    },
    EvalList,
    EvalShow(String),
    EvalAdd {
        set: String,
        run: Box<RagRun>,
    },
}

impl Job {
    /// Jobs that write or call models; one at a time, with a spinner.
    fn is_blocking(&self) -> bool {
        !matches!(
            self,
            Job::Models(_)
                | Job::Status(_)
                | Job::McpList
                | Job::McpReload
                | Job::EvalList
                | Job::EvalShow(_)
        )
    }

    fn label(&self) -> String {
        match self {
            Job::Compare { modes, .. } => format!("running {} mode(s)", modes.len()),
            Job::Embed(request) => format!("embedding {}", request.label),
            Job::Fulltext { label, property } => format!("indexing {label}({property})"),
            Job::Communities(_) => "detecting communities".into(),
            Job::Reports { .. } => "writing community reports".into(),
            Job::Models(provider) => format!("listing {provider} models"),
            Job::Status(_) => "reading data status".into(),
            Job::McpList => "reading MCP servers".into(),
            Job::McpReload => "reloading MCP servers".into(),
            Job::McpConnect(name) => format!("connecting {name}"),
            Job::McpDisconnect(name) => format!("disconnecting {name}"),
            Job::Eval { set, .. } => format!("evaluating {set}"),
            Job::EvalList => "listing evaluation sets".into(),
            Job::EvalShow(set) => format!("reading {set}"),
            Job::EvalAdd { set, .. } => format!("adding to {set}"),
        }
    }
}

#[derive(Debug, Clone, Default)]
struct DataStatus {
    labels: Vec<String>,
    fulltext: bool,
    reports: usize,
    communities: Option<ReportStatusSummary>,
    vectors: Vec<VectorTag>,
}

enum JobMsg {
    Progress(String),
    /// A run started (`Some`) or ended (`None`); its answer streams in `Text`.
    Live(Option<RagMode>),
    Text(String),
    Run(Box<RagRun>),
    Event(LabEvent),
    Info(String),
    Error(String),
    Consent(Job),
    Models(String, Result<Vec<(String, bool)>, String>),
    Status(DataStatus),
    Mcp(Vec<McpServerStatus>),
    EvalShow(Box<EvalSet>),
    Done {
        blocking: bool,
    },
}

async fn data_status(service: &LabService, graph: &Graph, extra_tags: &[String]) -> DataStatus {
    let labels = graph
        .get_schema()
        .await
        .map(|schema| {
            schema
                .node_labels
                .into_iter()
                .filter(|l| !LAB_LABELS.contains(&l.as_str()))
                .collect()
        })
        .unwrap_or_default();
    let tools = GraphTools {
        graph: graph.clone(),
        embedder: None,
    };
    DataStatus {
        labels,
        fulltext: tools.has_fulltext_index().await,
        reports: communities::list_reports(graph, None, 500)
            .await
            .map(|r| r.len())
            .unwrap_or(0),
        communities: communities::status(graph).await.ok(),
        vectors: service.stored_vector_tags(graph, extra_tags).await,
    }
}

async fn run_job(
    service: LabService,
    graph: Graph,
    db_path: String,
    job: Job,
    allow_remote: bool,
    tx: Sender<JobMsg>,
) {
    let blocking = job.is_blocking();
    let retry = job.clone();
    let extra_tags: Vec<String> = match &job {
        Job::Embed(request) => vec![
            request
                .db_model
                .clone()
                .unwrap_or_else(|| request.model.clone()),
        ],
        _ => Vec::new(),
    };
    let send = |msg: JobMsg| {
        let _ = tx.send(msg);
    };
    let mut wrote = false;
    let result: Result<(), LabError> = async {
        match job {
            Job::Compare {
                question,
                modes,
                settings,
                params,
            } => {
                service
                    .check_consent(&settings, &params, &modes, allow_remote)
                    .await?;
                let total = modes.len();
                for (i, mode) in modes.into_iter().enumerate() {
                    let progress = format!("{} ({}/{total})", mode.label(), i + 1);
                    send(JobMsg::Progress(progress.clone()));
                    send(JobMsg::Live(Some(mode)));
                    // Steps and answer text arrive while the run works.
                    let (events, mut incoming) = tokio::sync::mpsc::unbounded_channel();
                    let forward = {
                        let tx = tx.clone();
                        tokio::spawn(async move {
                            while let Some(event) = incoming.recv().await {
                                let _ = tx.send(match event {
                                    RunEvent::Step(step) => {
                                        JobMsg::Progress(format!("{progress} · {} done", step.name))
                                    }
                                    RunEvent::Text { text } => JobMsg::Text(text),
                                });
                            }
                        })
                    };
                    let outcome = service
                        .execute_run(
                            graph.clone(),
                            db_path.clone(),
                            &question,
                            mode,
                            &settings,
                            &params,
                            allow_remote,
                            Some(events),
                        )
                        .await;
                    let _ = forward.await;
                    send(JobMsg::Live(None));
                    let (run, event) = outcome?;
                    send(JobMsg::Run(Box::new(run)));
                    send(JobMsg::Event(event));
                }
            }
            Job::Embed(mut request) => {
                request.allow_remote = allow_remote;
                let (outcome, event) = service.embed(&graph, &request, &Stop::never()).await?;
                send(JobMsg::Info(format!(
                    "{} embedded ({} dims), {} already had vectors, {} without text",
                    outcome.embedded,
                    outcome
                        .dimension
                        .map(|d| d.to_string())
                        .unwrap_or_else(|| "?".into()),
                    outcome.skipped_existing,
                    outcome.skipped_empty
                )));
                send(JobMsg::Event(event));
                wrote = true;
            }
            Job::Fulltext { label, property } => {
                let (statement, event) = service.fulltext(&graph, &label, &property).await?;
                send(JobMsg::Info(format!("done: {statement}")));
                send(JobMsg::Event(event));
                wrote = true;
            }
            Job::Communities(options) => {
                let (outcome, event) = service.build_communities(&graph, &options).await?;
                send(JobMsg::Info(if outcome.unchanged {
                    format!("{} communities, unchanged", outcome.communities)
                } else {
                    format!(
                        "{} communities in {} levels ({} new, {} updated, {} removed)",
                        outcome.communities,
                        outcome.levels,
                        outcome.created,
                        outcome.updated,
                        outcome.deleted
                    )
                }));
                send(JobMsg::Event(event));
                wrote = true;
            }
            Job::Reports { settings, limit } => {
                let (outcome, event) = service
                    .write_reports(&graph, &settings, None, limit, allow_remote, &Stop::never())
                    .await?;
                send(JobMsg::Info(format!(
                    "{} reports written, {} remaining{}",
                    outcome.written,
                    outcome.remaining,
                    if outcome.failed.is_empty() {
                        String::new()
                    } else {
                        format!(", {} failed", outcome.failed.len())
                    }
                )));
                send(JobMsg::Event(event));
                wrote = true;
            }
            Job::Models(provider) => {
                let listed = match service.provider(&provider) {
                    Ok(client) => client
                        .list_models()
                        .await
                        .map(|models| {
                            models
                                .into_iter()
                                .map(|m| {
                                    let remote = client.config().is_remote_model(&m);
                                    (m, remote)
                                })
                                .collect()
                        })
                        .map_err(|e| format!("{e:#}")),
                    Err(err) => Err(err.to_string()),
                };
                send(JobMsg::Models(provider, listed));
            }
            Job::Status(extra) => send(JobMsg::Status(data_status(&service, &graph, &extra).await)),
            Job::McpList => send(JobMsg::Mcp(service.hub.statuses().await)),
            Job::McpReload => {
                service.hub.reload().await?;
                send(JobMsg::Mcp(service.hub.statuses().await));
            }
            Job::McpConnect(name) => {
                let outcome = service.hub.connect(&name).await;
                send(JobMsg::Mcp(service.hub.statuses().await));
                outcome?;
                send(JobMsg::Info(format!("MCP server {name} connected")));
            }
            Job::McpDisconnect(name) => {
                service.hub.disconnect(&name).await?;
                send(JobMsg::Mcp(service.hub.statuses().await));
            }
            Job::Eval {
                set,
                modes,
                settings,
                params,
            } => {
                let set = find_eval(&service, &db_path, &set)?;
                let modes = LabService::eval_modes(&modes, &params)?;
                let total = set.questions.len();
                let mut cells = Vec::new();
                for index in 0..total {
                    send(JobMsg::Progress(format!(
                        "{} question {}/{total}",
                        set.name,
                        index + 1
                    )));
                    cells.extend(
                        service
                            .eval_question(
                                graph.clone(),
                                &db_path,
                                &set.id,
                                index,
                                &modes,
                                &settings,
                                &params,
                                allow_remote,
                            )
                            .await?,
                    );
                }
                let (saved, event) =
                    service.save_eval_report(&db_path, &set.id, modes, &settings, &params, cells)?;
                send(JobMsg::Event(event));
                send(JobMsg::EvalShow(Box::new(saved)));
            }
            Job::EvalList => {
                let sets = service.eval_sets(&db_path)?;
                send(JobMsg::Info(if sets.is_empty() {
                    "no evaluation sets; `eval add <name>` adds the picked run, or create one in the web lab".into()
                } else {
                    format!(
                        "evaluation sets: {}",
                        sets.iter()
                            .map(|s| format!(
                                "{} ({}, {})",
                                s.name,
                                plural(s.questions.len(), "question"),
                                plural(s.reports.len(), "report")
                            ))
                            .collect::<Vec<_>>()
                            .join(" · ")
                    )
                }));
            }
            Job::EvalShow(set) => {
                let set = find_eval(&service, &db_path, &set)?;
                send(JobMsg::EvalShow(Box::new(set)));
            }
            Job::EvalAdd { set, run } => {
                let saved = service.add_run_to_eval(&graph, &db_path, &set, &run).await?;
                send(JobMsg::Info(format!(
                    "added to {} ({}, anchors: {})",
                    saved.name,
                    plural(saved.questions.len(), "question"),
                    saved
                        .questions
                        .last()
                        .map(|q| q.anchors.iter().map(|a| a.name.as_str()).collect::<Vec<_>>().join(", "))
                        .unwrap_or_default()
                )));
            }
        }
        Ok(())
    }
    .await;
    match result {
        Err(LabError::ConsentRequired(_)) => send(JobMsg::Consent(retry)),
        Err(err) => send(JobMsg::Error(err.to_string())),
        Ok(()) => {}
    }
    if wrote {
        send(JobMsg::Status(
            data_status(&service, &graph, &extra_tags).await,
        ));
    }
    send(JobMsg::Done { blocking });
}

fn plural(n: usize, word: &str) -> String {
    format!("{n} {word}{}", if n == 1 { "" } else { "s" })
}

fn find_eval(service: &LabService, db_path: &str, name: &str) -> Result<EvalSet, LabError> {
    service.evals.find(db_path, name)?.ok_or_else(|| {
        LabError::BadRequest(format!("no evaluation set called {name}; try `eval list`"))
    })
}

// ── Screen state ──────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Focus {
    Question,
    Modes,
    Runs,
    Detail,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DetailTab {
    Answer,
    Trace,
    Context,
    Seeds,
    Tools,
}

const DETAIL_TABS: [DetailTab; 5] = [
    DetailTab::Answer,
    DetailTab::Trace,
    DetailTab::Context,
    DetailTab::Seeds,
    DetailTab::Tools,
];

impl DetailTab {
    fn title(self) -> &'static str {
        match self {
            DetailTab::Answer => "Answer",
            DetailTab::Trace => "Trace",
            DetailTab::Context => "Context",
            DetailTab::Seeds => "Seeds",
            DetailTab::Tools => "Tools",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PickTarget {
    Chat,
    Embed,
}

#[derive(Debug, Clone)]
enum PickItem {
    Model {
        provider: String,
        model: String,
        remote: bool,
    },
    LoadProvider(String),
    NoEmbeddings,
}

struct Picker {
    target: PickTarget,
    items: Vec<PickItem>,
    selected: usize,
}

struct Busy {
    label: String,
    started: Instant,
}

struct Serving {
    url: String,
    token: String,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
}

pub struct LabScreen {
    runtime: Option<tokio::runtime::Runtime>,
    service: Option<LabService>,
    graph: Option<Graph>,
    db_path: String,
    tx: Sender<JobMsg>,
    rx: Receiver<JobMsg>,
    prefs: LabPrefs,
    prefs_path: Option<PathBuf>,

    busy: Option<Busy>,
    progress: Option<String>,
    consent: bool,
    /// The embeddings model was picked by the lab, not by the user.
    embed_auto: bool,
    pending_consent: Option<Job>,
    models: HashMap<String, Vec<(String, bool)>>,
    picker: Option<Picker>,
    show_help: bool,
    /// An evaluation set whose newest report is shown over the screen.
    eval_view: Option<EvalSet>,
    /// The answer of the run in progress, as the model writes it.
    live: Option<(RagMode, String)>,

    focus: Focus,
    question: String,
    command_line: bool,
    input: String,
    mode_idx: usize,
    runs: Vec<RagRun>,
    run_idx: usize,
    showing_history: bool,
    detail: DetailTab,
    item_idx: usize,
    scroll: u16,

    data: DataStatus,
    mcp: Vec<McpServerStatus>,
    serving: Option<Serving>,
    message: String,
    error: bool,
}

impl Default for LabScreen {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for LabScreen {
    fn drop(&mut self) {
        if let Some(serving) = self.serving.as_mut()
            && let Some(shutdown) = serving.shutdown.take()
        {
            let _ = shutdown.send(());
        }
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

impl LabScreen {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        let prefs_path = default_prefs_path();
        let prefs = prefs_path
            .as_ref()
            .and_then(|path| std::fs::read_to_string(path).ok())
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default();
        LabScreen {
            runtime: None,
            service: None,
            graph: None,
            db_path: String::new(),
            tx,
            rx,
            prefs,
            prefs_path,
            busy: None,
            progress: None,
            consent: false,
            embed_auto: false,
            pending_consent: None,
            models: HashMap::new(),
            picker: None,
            show_help: false,
            eval_view: None,
            live: None,
            focus: Focus::Question,
            question: String::new(),
            command_line: false,
            input: String::new(),
            mode_idx: 0,
            runs: Vec::new(),
            run_idx: 0,
            showing_history: false,
            detail: DetailTab::Answer,
            item_idx: 0,
            scroll: 0,
            data: DataStatus::default(),
            mcp: Vec::new(),
            serving: None,
            message: "Type a question and press Enter · ? for keys".into(),
            error: false,
        }
    }

    /// A screen with an injected service and no preference file (tests).
    #[cfg(test)]
    pub(crate) fn with_service(service: LabService) -> Self {
        let mut screen = Self::new();
        screen.prefs = LabPrefs::default();
        screen.prefs_path = None;
        screen.service = Some(service);
        screen
    }

    #[cfg(test)]
    pub(crate) fn test_state(&self) -> (String, &[RagRun], bool, bool, bool) {
        (
            self.prefs.chat_model.clone(),
            &self.runs,
            self.pending_consent.is_some(),
            self.busy.is_some(),
            self.showing_history,
        )
    }

    #[cfg(test)]
    pub(crate) fn eval_view_name(&self) -> Option<&str> {
        self.eval_view.as_ref().map(|s| s.name.as_str())
    }

    pub fn is_open(&self) -> bool {
        self.graph.is_some()
    }

    /// Loads the service on first use and binds the screen to `graph`.
    pub fn open(&mut self, graph: Graph, db_path: &str) -> Result<(), String> {
        if self.runtime.is_none() {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .thread_name("ndbstudio-lab")
                .enable_all()
                .build()
                .map_err(|e| format!("could not start the lab runtime: {e}"))?;
            self.runtime = Some(runtime);
        }
        if self.service.is_none() {
            let runtime = self.runtime.as_ref().expect("runtime just created");
            let (service, warnings) = runtime
                .block_on(LabService::load())
                .map_err(|e| format!("could not load the lab: {e:#}"))?;
            self.service = Some(service);
            if !warnings.is_empty() {
                self.fail(warnings.join(" · "));
            }
        }
        let first = self.graph.is_none() || self.db_path != db_path;
        self.graph = Some(graph);
        self.db_path = db_path.to_string();
        if first {
            self.dispatch(Job::Status(self.extra_tags()));
            self.dispatch(Job::McpList);
            let service = self.service.as_ref().expect("service loaded");
            // Only local providers are listed up front: listing a hosted
            // provider's models is a call with the user's key.
            let local: Vec<String> = service
                .providers
                .iter()
                .filter(|p| !p.remote)
                .map(|p| p.id.clone())
                .collect();
            for provider in local {
                self.dispatch(Job::Models(provider));
            }
        }
        Ok(())
    }

    fn save_prefs(&self) {
        let Some(path) = &self.prefs_path else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(raw) = serde_json::to_string_pretty(&self.prefs) {
            let _ = std::fs::write(path, raw);
        }
    }

    fn say(&mut self, message: impl Into<String>) {
        self.message = message.into();
        self.error = false;
    }

    fn fail(&mut self, message: impl Into<String>) {
        self.message = message.into();
        self.error = true;
    }

    fn dispatch(&mut self, job: Job) {
        let (Some(runtime), Some(service), Some(graph)) =
            (&self.runtime, &self.service, &self.graph)
        else {
            self.fail("the lab is not open");
            return;
        };
        if job.is_blocking() {
            if let Some(busy) = &self.busy {
                let label = busy.label.clone();
                self.fail(format!("busy: {label}"));
                return;
            }
            self.busy = Some(Busy {
                label: job.label(),
                started: Instant::now(),
            });
            self.progress = None;
        }
        if let Job::Compare { .. } = job {
            self.runs.clear();
            self.run_idx = 0;
            self.showing_history = false;
            self.item_idx = 0;
            self.scroll = 0;
        }
        let task = run_job(
            service.clone(),
            graph.clone(),
            self.db_path.clone(),
            job,
            self.consent,
            self.tx.clone(),
        );
        runtime.spawn(task);
    }

    /// Drains finished work; returns lab actions to record in the timeline.
    pub fn poll(&mut self) -> Vec<LabRecord> {
        let mut records = Vec::new();
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                JobMsg::Progress(text) => self.progress = Some(text),
                JobMsg::Live(mode) => self.live = mode.map(|m| (m, String::new())),
                JobMsg::Text(text) => {
                    if let Some((_, answer)) = self.live.as_mut() {
                        answer.push_str(&text);
                    }
                }
                JobMsg::Run(run) => {
                    if let Some(err) = &run.error {
                        self.fail(format!("{}: {err}", run.mode.label()));
                    }
                    self.runs.push(*run);
                }
                JobMsg::Event(event) => records.push(LabRecord {
                    label: event.label,
                    summary: event.summary,
                    change: event.change,
                    labels: event.labels,
                    edge_types: event.edge_types,
                    rows: event.rows,
                    ms: event.ms,
                }),
                JobMsg::Info(text) => self.say(text),
                JobMsg::Error(text) => self.fail(text),
                JobMsg::Consent(job) => {
                    self.pending_consent = Some(job);
                }
                JobMsg::Models(provider, Ok(models)) => {
                    self.models.insert(provider.clone(), models);
                    self.apply_model_defaults(&provider);
                    if let Some(picker) = &self.picker {
                        let target = picker.target;
                        self.open_picker(target);
                    }
                }
                JobMsg::Models(provider, Err(err)) => {
                    self.fail(format!("{provider}: could not list models: {err}"));
                }
                JobMsg::Status(status) => {
                    self.data = status;
                    self.apply_vector_defaults();
                }
                JobMsg::Mcp(statuses) => self.mcp = statuses,
                JobMsg::EvalShow(set) => {
                    if set.reports.is_empty() {
                        self.say(format!(
                            "{}: {}, no report yet; `eval run {}`",
                            set.name,
                            plural(set.questions.len(), "question"),
                            set.name
                        ));
                    } else {
                        self.eval_view = Some(*set);
                    }
                }
                JobMsg::Done { blocking } => {
                    if blocking && let Some(busy) = self.busy.take() {
                        self.progress = None;
                        let compared = busy.label.starts_with("running") && !self.showing_history;
                        if compared && !self.runs.is_empty() {
                            let failed = self.runs.iter().filter(|r| r.error.is_some()).count();
                            let summary = format!(
                                "{} run(s) in {:.1}s{}",
                                self.runs.len(),
                                busy.started.elapsed().as_secs_f64(),
                                if failed > 0 {
                                    format!(", {failed} failed: see the Answer tab")
                                } else {
                                    String::new()
                                }
                            );
                            if failed > 0 {
                                self.fail(summary);
                            } else {
                                self.say(summary);
                            }
                        }
                    }
                }
            }
        }
        records
    }

    fn apply_model_defaults(&mut self, provider: &str) {
        let Some(models) = self.models.get(provider) else {
            return;
        };
        let mut changed = false;
        if self.prefs.chat_provider == provider
            && (self.prefs.chat_model.is_empty()
                || !models.iter().any(|(m, _)| *m == self.prefs.chat_model))
            && let Some((model, _)) = models
                .iter()
                .find(|(m, remote)| !looks_like_embedder(m) && !looks_like_reasoner(m) && !remote)
                .or_else(|| {
                    models
                        .iter()
                        .find(|(m, remote)| !looks_like_embedder(m) && !remote)
                })
                .or_else(|| models.iter().find(|(m, _)| !looks_like_embedder(m)))
        {
            self.prefs.chat_model = model.clone();
            changed = true;
        }
        let supports = self
            .service
            .as_ref()
            .and_then(|s| s.providers.iter().find(|p| p.id == provider))
            .is_some_and(|p| p.supports_embeddings);
        if self.prefs.embed_provider.is_none()
            && supports
            && let Some((model, _)) = models
                .iter()
                .find(|(m, remote)| looks_like_embedder(m) && !remote)
        {
            self.prefs.embed_provider = Some(provider.to_string());
            self.prefs.embed_model = Some(model.clone());
            self.embed_auto = true;
            changed = true;
        }
        if changed {
            self.save_prefs();
        }
        self.apply_vector_defaults();
    }

    fn extra_tags(&self) -> Vec<String> {
        self.prefs.db_tag.iter().cloned().collect()
    }

    /// The tag the run would look vectors up with.
    fn query_tag(&self) -> Option<String> {
        self.prefs
            .db_tag
            .clone()
            .or_else(|| self.prefs.embed_model.clone())
    }

    /// When the database already has vectors, a model the lab picked on its
    /// own follows them; a model the user picked is only flagged.
    fn apply_vector_defaults(&mut self) {
        let Some(top) = self.data.vectors.first().cloned() else {
            return;
        };
        let matches = self
            .query_tag()
            .is_some_and(|tag| self.data.vectors.iter().any(|v| v.tag == tag));
        let user_choice = self.prefs.embed_model.is_some() && !self.embed_auto;
        if matches || user_choice {
            return;
        }
        if let Some(provider) = top.provider.clone() {
            self.prefs.embed_provider = Some(provider);
            self.prefs.embed_model = Some(top.tag.clone());
            self.prefs.db_tag = None;
            self.embed_auto = true;
            self.save_prefs();
        }
    }

    fn open_picker(&mut self, target: PickTarget) {
        let Some(service) = &self.service else {
            return;
        };
        let mut items = Vec::new();
        if target == PickTarget::Embed {
            items.push(PickItem::NoEmbeddings);
        }
        for provider in service.providers.iter() {
            if target == PickTarget::Embed && !provider.supports_embeddings {
                continue;
            }
            match self.models.get(&provider.id) {
                Some(models) => {
                    let mut sorted: Vec<&(String, bool)> = models.iter().collect();
                    // Likely matches first: embedders for embeddings, the rest for chat.
                    sorted.sort_by_key(|(m, _)| {
                        (
                            looks_like_embedder(m) != (target == PickTarget::Embed),
                            m.clone(),
                        )
                    });
                    for (model, remote) in sorted {
                        items.push(PickItem::Model {
                            provider: provider.id.clone(),
                            model: model.clone(),
                            remote: *remote,
                        });
                    }
                }
                None => items.push(PickItem::LoadProvider(provider.id.clone())),
            }
        }
        let current = match target {
            PickTarget::Chat => Some((
                self.prefs.chat_provider.clone(),
                self.prefs.chat_model.clone(),
            )),
            PickTarget::Embed => self
                .prefs
                .embed_provider
                .clone()
                .zip(self.prefs.embed_model.clone()),
        };
        let selected = self
            .picker
            .as_ref()
            .filter(|p| p.target == target)
            .map(|p| p.selected)
            .or_else(|| {
                items.iter().position(|item| match (item, &current) {
                    (
                        PickItem::Model {
                            provider, model, ..
                        },
                        Some((p, m)),
                    ) => provider == p && model == m,
                    _ => false,
                })
            })
            .unwrap_or(0)
            .min(items.len().saturating_sub(1));
        self.picker = Some(Picker {
            target,
            items,
            selected,
        });
    }

    fn pick(&mut self) {
        let Some(picker) = self.picker.as_ref() else {
            return;
        };
        let target = picker.target;
        let Some(item) = picker.items.get(picker.selected).cloned() else {
            return;
        };
        match item {
            PickItem::LoadProvider(provider) => {
                self.say(format!("listing {provider} models…"));
                self.dispatch(Job::Models(provider));
                return;
            }
            PickItem::NoEmbeddings => {
                self.prefs.embed_provider = None;
                self.prefs.embed_model = None;
                self.say("no embeddings model: vector seeds are off");
            }
            PickItem::Model {
                provider,
                model,
                remote,
            } => {
                match target {
                    PickTarget::Chat => {
                        self.prefs.chat_provider = provider.clone();
                        self.prefs.chat_model = model.clone();
                    }
                    PickTarget::Embed => {
                        self.prefs.embed_provider = Some(provider.clone());
                        self.prefs.embed_model = Some(model.clone());
                        self.embed_auto = false;
                    }
                }
                self.say(format!(
                    "{} model: {provider}/{model}{}",
                    if target == PickTarget::Chat {
                        "chat"
                    } else {
                        "embeddings"
                    },
                    if remote {
                        " (remote: asks before sending data)"
                    } else {
                        ""
                    }
                ));
            }
        }
        self.picker = None;
        self.save_prefs();
    }

    fn ask(&mut self) {
        let question = self.question.trim().to_string();
        if question.is_empty() {
            self.fail("type a question first");
            self.focus = Focus::Question;
            return;
        }
        if self.prefs.chat_model.is_empty() {
            self.fail("pick a chat model first (m)");
            return;
        }
        if self.prefs.modes.is_empty() {
            self.fail("tick at least one mode (space in the Modes list)");
            return;
        }
        let modes: Vec<RagMode> = ALL_MODES
            .iter()
            .copied()
            .filter(|m| self.prefs.modes.contains(m))
            .collect();
        let mut params = self.prefs.params.clone();
        params.mcp_servers = self.prefs.params.mcp_servers.clone();
        self.dispatch(Job::Compare {
            question,
            modes,
            settings: self.prefs.settings(),
            params,
        });
        self.focus = Focus::Runs;
    }

    fn selected_run(&self) -> Option<&RagRun> {
        self.runs.get(self.run_idx)
    }

    /// Node ids the Detail tab lists, in display order (for `g`).
    fn detail_nodes(&self) -> Vec<(String, String)> {
        let Some(run) = self.selected_run() else {
            return Vec::new();
        };
        let by_id: HashMap<&String, &String> = run.handles.iter().map(|(h, id)| (id, h)).collect();
        match self.detail {
            DetailTab::Answer => run
                .cited_ids
                .iter()
                .map(|id| {
                    (
                        by_id.get(id).map(|h| h.to_string()).unwrap_or_default(),
                        id.clone(),
                    )
                })
                .collect(),
            DetailTab::Context => {
                let mut handles: Vec<(&String, &String)> = run.handles.iter().collect();
                handles.sort_by_key(|(h, _)| {
                    h.trim_start_matches('n')
                        .parse::<usize>()
                        .unwrap_or(usize::MAX)
                });
                handles
                    .into_iter()
                    .map(|(h, id)| (h.clone(), id.clone()))
                    .collect()
            }
            DetailTab::Seeds => run
                .seeds
                .iter()
                .map(|s| {
                    (
                        by_id.get(&s.id).map(|h| h.to_string()).unwrap_or_default(),
                        s.id.clone(),
                    )
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    fn load_history(&mut self) {
        let Some(service) = &self.service else {
            return;
        };
        let runs = service.runs.list(&self.db_path, 100);
        if runs.is_empty() {
            self.say("no stored runs for this database yet");
            return;
        }
        self.say(format!(
            "{} stored runs (web and TUI) · H to go back",
            runs.len()
        ));
        self.runs = runs;
        self.run_idx = 0;
        self.item_idx = 0;
        self.scroll = 0;
        self.showing_history = true;
        self.focus = Focus::Runs;
    }

    // ── Keys ──────────────────────────────────────────────────────────────

    pub fn handle_key(&mut self, key: KeyEvent) -> LabOutcome {
        if self.eval_view.is_some() {
            if matches!(key.code, KeyCode::Esc | KeyCode::Char('q') | KeyCode::Enter) {
                self.eval_view = None;
            }
            return LabOutcome::Stay;
        }
        if self.show_help {
            if matches!(
                key.code,
                KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('?')
            ) {
                self.show_help = false;
            }
            return LabOutcome::Stay;
        }
        if self.pending_consent.is_some() {
            match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') => {
                    self.consent = true;
                    let job = self.pending_consent.take().expect("checked");
                    self.say("remote models allowed for this session");
                    self.dispatch(job);
                }
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                    self.pending_consent = None;
                    self.say("cancelled: nothing was sent");
                }
                _ => {}
            }
            return LabOutcome::Stay;
        }
        if let Some(picker) = self.picker.as_mut() {
            match key.code {
                KeyCode::Esc | KeyCode::Char('q') => self.picker = None,
                KeyCode::Down | KeyCode::Char('j') => {
                    picker.selected =
                        (picker.selected + 1).min(picker.items.len().saturating_sub(1));
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    picker.selected = picker.selected.saturating_sub(1)
                }
                KeyCode::Enter => self.pick(),
                _ => {}
            }
            return LabOutcome::Stay;
        }
        if self.focus == Focus::Question {
            return self.handle_input_key(key);
        }

        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') => return LabOutcome::Close,
            KeyCode::Tab => self.cycle_focus(true),
            KeyCode::BackTab => self.cycle_focus(false),
            KeyCode::Char('i') | KeyCode::Char('/') => {
                self.command_line = false;
                self.focus = Focus::Question;
            }
            KeyCode::Char(':') => {
                self.command_line = true;
                self.input.clear();
                self.focus = Focus::Question;
            }
            KeyCode::Char('?') => self.show_help = true,
            KeyCode::Char('r') => self.ask(),
            KeyCode::Char('m') => self.open_picker(PickTarget::Chat),
            KeyCode::Char('e') => self.open_picker(PickTarget::Embed),
            KeyCode::Char('H') => {
                if self.showing_history {
                    self.runs.clear();
                    self.showing_history = false;
                    self.say("history closed");
                } else {
                    self.load_history();
                }
            }
            KeyCode::Char('g') => {
                let nodes = self.detail_nodes();
                let pick = if self.detail == DetailTab::Answer {
                    nodes.get(self.item_idx.min(nodes.len().saturating_sub(1)))
                } else {
                    nodes.get(self.item_idx)
                };
                match pick {
                    Some((_, id)) => return LabOutcome::FocusNode(id.clone()),
                    None => self.fail("no node here: open Answer, Context or Seeds and pick one"),
                }
            }
            KeyCode::Char(c @ '1'..='5') => {
                self.detail = DETAIL_TABS[(c as u8 - b'1') as usize];
                self.item_idx = 0;
                self.scroll = 0;
            }
            KeyCode::Char('h') | KeyCode::Left if self.focus != Focus::Modes => {
                self.shift_tab(false)
            }
            KeyCode::Char('l') | KeyCode::Right if self.focus != Focus::Modes => {
                self.shift_tab(true)
            }
            KeyCode::Char('d') if ctrl => self.scroll = self.scroll.saturating_add(10),
            KeyCode::Char('u') if ctrl => self.scroll = self.scroll.saturating_sub(10),
            KeyCode::PageDown => self.scroll = self.scroll.saturating_add(10),
            KeyCode::PageUp => self.scroll = self.scroll.saturating_sub(10),
            KeyCode::Down | KeyCode::Char('j') => self.move_selection(1),
            KeyCode::Up | KeyCode::Char('k') => self.move_selection(-1),
            KeyCode::Char(' ') if self.focus == Focus::Modes => self.toggle_mode(),
            KeyCode::Enter => match self.focus {
                Focus::Modes => self.toggle_mode(),
                Focus::Runs => self.focus = Focus::Detail,
                _ => self.ask(),
            },
            _ => {}
        }
        LabOutcome::Stay
    }

    fn handle_input_key(&mut self, key: KeyEvent) -> LabOutcome {
        let buffer = if self.command_line {
            &mut self.input
        } else {
            &mut self.question
        };
        match key.code {
            KeyCode::Esc => {
                self.command_line = false;
                self.focus = if self.runs.is_empty() {
                    Focus::Modes
                } else {
                    Focus::Runs
                };
            }
            KeyCode::Tab => {
                self.command_line = false;
                self.cycle_focus(true);
            }
            KeyCode::Backspace => {
                buffer.pop();
            }
            KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => buffer.clear(),
            KeyCode::Char(c) => buffer.push(c),
            KeyCode::Enter => {
                if self.command_line {
                    let line = std::mem::take(&mut self.input);
                    self.command_line = false;
                    self.focus = Focus::Runs;
                    let reply = self.command(&line);
                    if !reply.is_empty() {
                        self.message = reply;
                    }
                } else {
                    self.ask();
                }
            }
            _ => {}
        }
        LabOutcome::Stay
    }

    fn cycle_focus(&mut self, forward: bool) {
        let order = [Focus::Question, Focus::Modes, Focus::Runs, Focus::Detail];
        let i = order.iter().position(|f| *f == self.focus).unwrap_or(0);
        let next = if forward {
            (i + 1) % order.len()
        } else {
            (i + order.len() - 1) % order.len()
        };
        self.focus = order[next];
    }

    fn shift_tab(&mut self, forward: bool) {
        let i = DETAIL_TABS
            .iter()
            .position(|t| *t == self.detail)
            .unwrap_or(0);
        let n = DETAIL_TABS.len();
        self.detail = DETAIL_TABS[if forward {
            (i + 1) % n
        } else {
            (i + n - 1) % n
        }];
        self.item_idx = 0;
        self.scroll = 0;
    }

    fn move_selection(&mut self, delta: i32) {
        let step = |value: usize, len: usize| -> usize {
            if len == 0 {
                0
            } else if delta > 0 {
                (value + 1).min(len - 1)
            } else {
                value.saturating_sub(1)
            }
        };
        match self.focus {
            Focus::Modes => self.mode_idx = step(self.mode_idx, ALL_MODES.len()),
            Focus::Runs => {
                self.run_idx = step(self.run_idx, self.runs.len());
                self.item_idx = 0;
                self.scroll = 0;
            }
            Focus::Detail => {
                let len = self.detail_nodes().len();
                if len > 0 {
                    self.item_idx = step(self.item_idx, len);
                } else if delta > 0 {
                    self.scroll = self.scroll.saturating_add(1);
                } else {
                    self.scroll = self.scroll.saturating_sub(1);
                }
            }
            Focus::Question => {}
        }
    }

    fn toggle_mode(&mut self) {
        let mode = ALL_MODES[self.mode_idx];
        if let Some(i) = self.prefs.modes.iter().position(|m| *m == mode) {
            self.prefs.modes.remove(i);
        } else {
            self.prefs.modes.push(mode);
        }
        self.save_prefs();
    }

    // ── Commands ──────────────────────────────────────────────────────────

    /// Runs a lab command (`:lab <command>` or `:` inside the lab) and
    /// returns the message to show.
    pub fn command(&mut self, line: &str) -> String {
        // After `:lab <command>` the next keys are lab keys, not question text.
        if self.focus == Focus::Question && !self.command_line {
            self.focus = Focus::Runs;
        }
        let line = line.trim();
        let (head, rest) = line
            .split_once(' ')
            .map(|(h, r)| (h, r.trim()))
            .unwrap_or((line, ""));
        let words: Vec<&str> = rest.split_whitespace().collect();
        let reply = match head {
            "" => return String::new(),
            "help" => {
                self.show_help = true;
                String::new()
            }
            "ask" => {
                if !rest.is_empty() {
                    self.question = rest.to_string();
                }
                self.ask();
                self.message.clone()
            }
            "history" => {
                self.load_history();
                self.message.clone()
            }
            "status" => {
                self.dispatch(Job::Status(self.extra_tags()));
                "refreshing data status".into()
            }
            "model" => self.command_model(&words),
            "modes" => {
                let mut modes = Vec::new();
                for raw in rest.split([',', ' ']).filter(|s| !s.is_empty()) {
                    match parse_mode(raw) {
                        Some(mode) if !modes.contains(&mode) => modes.push(mode),
                        Some(_) => {}
                        None => {
                            return self.reply_error(format!(
                                "unknown mode `{raw}`; use {}",
                                ALL_MODES
                                    .iter()
                                    .map(|m| m.label())
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ));
                        }
                    }
                }
                if modes.is_empty() {
                    return self.reply_error("usage: modes vector,hybrid+ppr,…");
                }
                self.prefs.modes = modes;
                self.save_prefs();
                format!(
                    "modes: {}",
                    self.prefs
                        .modes
                        .iter()
                        .map(|m| m.label())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }
            "set" => self.command_set(&words),
            "eval" => self.command_eval(rest),
            "prep" => self.command_prep(&words),
            "mcp" => self.command_mcp(&words),
            "consent" => match words.first().copied() {
                Some("off") => {
                    self.consent = false;
                    "remote models will ask again".into()
                }
                _ => format!(
                    "remote consent for this session: {} (it is granted from the prompt; `consent off` revokes it)",
                    if self.consent { "on" } else { "off" }
                ),
            },
            other => {
                return self.reply_error(format!(
                    "unknown lab command `{other}`; try: ask, model, modes, set, prep, eval, mcp, history, status, consent, help"
                ));
            }
        };
        if !reply.is_empty() && !self.error {
            self.say(reply.clone());
        }
        reply
    }

    fn reply_error(&mut self, message: impl Into<String>) -> String {
        let message = message.into();
        self.fail(message.clone());
        message
    }

    /// `eval [list]`, `eval run <set> [full]`, `eval show <set>`,
    /// `eval add <set>` (the picked run, cited nodes as anchors).
    fn command_eval(&mut self, rest: &str) -> String {
        let (sub, name) = rest
            .split_once(' ')
            .map(|(s, n)| (s, n.trim()))
            .unwrap_or((rest, ""));
        match sub {
            "" | "list" => {
                self.dispatch(Job::EvalList);
                String::new()
            }
            "run" => {
                let (name, full) = match name.strip_suffix(" full") {
                    Some(n) => (n.trim(), true),
                    None => (name, false),
                };
                if name.is_empty() {
                    return self.reply_error("usage: eval run <set> [full]");
                }
                let mut params = self.prefs.params.clone();
                params.retrieval_only = !full;
                self.dispatch(Job::Eval {
                    set: name.to_string(),
                    modes: self.prefs.modes.clone(),
                    settings: self.prefs.settings(),
                    params,
                });
                if self.error {
                    return self.message.clone();
                }
                format!(
                    "evaluating {name} ({})",
                    if full {
                        "with the chat model"
                    } else {
                        "retrieval only, no model calls; add `full` to score answers"
                    }
                )
            }
            "show" if !name.is_empty() => {
                self.dispatch(Job::EvalShow(name.to_string()));
                String::new()
            }
            "add" if !name.is_empty() => {
                let Some(run) = self.selected_run().cloned() else {
                    return self.reply_error("pick a run first (Runs pane)");
                };
                self.dispatch(Job::EvalAdd {
                    set: name.to_string(),
                    run: Box::new(run),
                });
                String::new()
            }
            _ => self.reply_error(
                "usage: eval [list] | eval run <set> [full] | eval show <set> | eval add <set>",
            ),
        }
    }

    fn command_model(&mut self, words: &[&str]) -> String {
        let usage = "usage: model chat <provider>/<model> | model embed <provider>/<model> [db-tag] | model embed none";
        match words {
            ["chat"] => {
                self.open_picker(PickTarget::Chat);
                String::new()
            }
            ["embed"] => {
                self.open_picker(PickTarget::Embed);
                String::new()
            }
            ["embed", "none"] => {
                self.prefs.embed_provider = None;
                self.prefs.embed_model = None;
                self.save_prefs();
                "no embeddings model".into()
            }
            [target @ ("chat" | "embed"), spec, rest @ ..] => {
                let Some((provider, model)) = spec.split_once('/') else {
                    return self.reply_error(usage);
                };
                let known = self
                    .service
                    .as_ref()
                    .is_some_and(|s| s.providers.iter().any(|p| p.id == provider));
                if !known {
                    return self.reply_error(format!("provider `{provider}` is not configured"));
                }
                if *target == "chat" {
                    self.prefs.chat_provider = provider.into();
                    self.prefs.chat_model = model.into();
                } else {
                    self.prefs.embed_provider = Some(provider.into());
                    self.prefs.embed_model = Some(model.into());
                    self.prefs.db_tag = rest.first().map(|t| t.to_string());
                    self.embed_auto = false;
                }
                self.save_prefs();
                format!("{target} model: {provider}/{model}")
            }
            _ => self.reply_error(usage),
        }
    }

    fn command_set(&mut self, words: &[&str]) -> String {
        let usage = "usage: set k|depth|nodes|tokens|temp|rounds|ctx|reports <n> · set label <Label>|- · set tag <db-tag>|-";
        let [key, value] = words else {
            return self.reply_error(usage);
        };
        let p = &mut self.prefs.params;
        let number = value.parse::<usize>();
        let applied = match (*key, number) {
            ("k", Ok(n)) if (1..=100).contains(&n) => {
                p.k = n;
                true
            }
            ("depth", Ok(n)) if n <= 4 => {
                p.depth = n;
                true
            }
            ("nodes", Ok(n)) if (1..=500).contains(&n) => {
                p.max_nodes = n;
                true
            }
            ("tokens", Ok(n)) if (16..=32_000).contains(&n) => {
                p.max_tokens = n as u32;
                true
            }
            ("rounds", Ok(n)) if (1..=30).contains(&n) => {
                p.max_tool_rounds = n;
                true
            }
            ("ctx", Ok(n)) if (500..=200_000).contains(&n) => {
                p.max_context_chars = n;
                true
            }
            ("reports", Ok(n)) if (1..=500).contains(&n) => {
                p.max_reports = n;
                true
            }
            ("temp", _) => match value.parse::<f32>() {
                Ok(t) if (0.0..=2.0).contains(&t) => {
                    p.temperature = t;
                    true
                }
                _ => false,
            },
            ("label", _) => {
                p.label = (*value != "-").then(|| value.to_string());
                true
            }
            ("tag", _) => {
                self.prefs.db_tag = (*value != "-").then(|| value.to_string());
                true
            }
            _ => false,
        };
        if !applied {
            return self.reply_error(format!("`{key} {value}` is not valid; {usage}"));
        }
        self.save_prefs();
        format!("set {key} = {value}")
    }

    fn command_prep(&mut self, words: &[&str]) -> String {
        let usage = "usage: prep embed <Label> [prop,prop] | prep fulltext <Label> <prop> | prep communities [max-size] | prep reports [limit]";
        match words {
            ["embed", label, rest @ ..] => {
                let (Some(provider), Some(model)) = (
                    self.prefs.embed_provider.clone(),
                    self.prefs.embed_model.clone(),
                ) else {
                    return self.reply_error("pick an embeddings model first (e)");
                };
                let properties = rest
                    .iter()
                    .flat_map(|r| r.split(','))
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect();
                self.dispatch(Job::Embed(EmbedRequest {
                    label: label.to_string(),
                    properties,
                    provider,
                    model,
                    db_model: self.prefs.db_tag.clone(),
                    batch_size: 32,
                    limit: 5_000,
                    only_missing: true,
                    allow_remote: false,
                }));
                format!("embedding {label}…")
            }
            ["fulltext", label, property] => {
                self.dispatch(Job::Fulltext {
                    label: label.to_string(),
                    property: property.to_string(),
                });
                format!("creating a full-text index on {label}({property})…")
            }
            ["communities", rest @ ..] => {
                let mut options = BuildOptions::default();
                if let Some(raw) = rest.first() {
                    match raw.parse::<usize>() {
                        Ok(n) if (2..=1000).contains(&n) => options.max_cluster_size = n,
                        _ => return self.reply_error("max-size must be between 2 and 1000"),
                    }
                }
                self.dispatch(Job::Communities(options));
                "detecting communities…".into()
            }
            ["reports", rest @ ..] => {
                if self.prefs.chat_model.is_empty() {
                    return self.reply_error("pick a chat model first (m)");
                }
                let limit = match rest.first().map(|r| r.parse::<usize>()) {
                    None => 10,
                    Some(Ok(n)) if (1..=100).contains(&n) => n,
                    Some(_) => return self.reply_error("limit must be between 1 and 100"),
                };
                self.dispatch(Job::Reports {
                    settings: self.prefs.settings(),
                    limit,
                });
                format!("writing up to {limit} community reports…")
            }
            _ => self.reply_error(usage),
        }
    }

    fn command_mcp(&mut self, words: &[&str]) -> String {
        match words {
            [] | ["list"] => {
                if self.mcp.is_empty() {
                    let path = self
                        .service
                        .as_ref()
                        .map(|s| s.hub.config_path().display().to_string())
                        .unwrap_or_default();
                    format!("no MCP servers declared; add them by hand to {path}")
                } else {
                    self.mcp
                        .iter()
                        .map(|s| {
                            format!(
                                "{}{} ({})",
                                s.name,
                                if s.connected { "●" } else { "○" },
                                if self.prefs.params.mcp_servers.contains(&s.name) { "used" } else { "unused" }
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(" · ")
                }
            }
            ["reload"] => {
                self.dispatch(Job::McpReload);
                "reloading MCP servers…".into()
            }
            ["connect", name] => {
                self.dispatch(Job::McpConnect(name.to_string()));
                format!("connecting {name}…")
            }
            ["disconnect", name] => {
                self.dispatch(Job::McpDisconnect(name.to_string()));
                format!("disconnecting {name}…")
            }
            ["use", name] => {
                let servers = &mut self.prefs.params.mcp_servers;
                let used = if let Some(i) = servers.iter().position(|s| s == name) {
                    servers.remove(i);
                    false
                } else {
                    servers.push(name.to_string());
                    true
                };
                self.save_prefs();
                format!(
                    "{name}: {} in the agentic mode",
                    if used { "offered" } else { "not offered" }
                )
            }
            ["serve", rest @ ..] => {
                let addr = rest.first().copied().unwrap_or(DEFAULT_MCP_ADDR);
                match self.start_serving(addr) {
                    Ok(message) => message,
                    Err(err) => self.reply_error(err),
                }
            }
            ["stop"] => match self.serving.take() {
                Some(mut serving) => {
                    if let Some(shutdown) = serving.shutdown.take() {
                        let _ = shutdown.send(());
                    }
                    "MCP server stopped".into()
                }
                None => "the MCP server is not running".into(),
            },
            _ => self.reply_error("usage: mcp [list] | reload | connect <name> | disconnect <name> | use <name> | serve [addr] | stop"),
        }
    }

    /// Serves this database over MCP (read-only tools, bearer token) on a
    /// loopback address until `mcp stop` or the TUI exits.
    fn start_serving(&mut self, addr: &str) -> Result<String, String> {
        if let Some(serving) = &self.serving {
            return Ok(serving_message(&serving.url, &serving.token));
        }
        if !super::web::is_loopback_host(addr) {
            return Err(
                "the MCP server only binds to loopback addresses (127.0.0.1, ::1, localhost)"
                    .into(),
            );
        }
        let (Some(runtime), Some(graph)) = (&self.runtime, &self.graph) else {
            return Err("the lab is not open".into());
        };
        let listener =
            std::net::TcpListener::bind(addr).map_err(|e| format!("cannot bind {addr}: {e}"))?;
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
        let local = listener.local_addr().map_err(|e| e.to_string())?;
        let token = mcp_server::resolve_token();
        let url = format!("http://{local}/mcp");
        let (shutdown, signal) = tokio::sync::oneshot::channel::<()>();
        let graph = graph.clone();
        let shared = Arc::new(token.clone());
        let tx = self.tx.clone();
        runtime.spawn(async move {
            let result = match tokio::net::TcpListener::from_std(listener) {
                Ok(listener) => mcp_server::serve_graph(graph, listener, shared, async {
                    let _ = signal.await;
                })
                .await
                .map_err(|e| e.to_string()),
                Err(e) => Err(e.to_string()),
            };
            if let Err(err) = result {
                let _ = tx.send(JobMsg::Error(format!("MCP server stopped: {err}")));
            }
        });
        let message = serving_message(&url, &token);
        self.serving = Some(Serving {
            url,
            token,
            shutdown: Some(shutdown),
        });
        Ok(message)
    }

    // ── Drawing ───────────────────────────────────────────────────────────

    pub fn draw(&self, f: &mut Frame, area: Rect) {
        f.render_widget(Block::default().style(Style::default().bg(BG).fg(FG)), area);
        // Long messages (the MCP command with its token, engine errors) wrap
        // instead of being cut at the edge of the terminal.
        let status_chars = self.status_text_len();
        let status_height = (status_chars / area.width.max(1) as usize + 1).clamp(1, 4) as u16;
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Length(3),
                Constraint::Min(8),
                Constraint::Length(status_height),
            ])
            .split(area);
        self.draw_header(f, rows[0]);
        self.draw_input(f, rows[1]);
        let body = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Length(30), Constraint::Min(40)])
            .split(rows[2]);
        let left = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(ALL_MODES.len() as u16 + 2),
                Constraint::Min(4),
            ])
            .split(body[0]);
        self.draw_modes(f, left[0]);
        self.draw_setup(f, left[1]);
        let runs_height = (self.runs.len() as u16 + 3).clamp(4, 12);
        let right = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(runs_height), Constraint::Min(5)])
            .split(body[1]);
        self.draw_runs(f, right[0]);
        self.draw_detail(f, right[1]);
        self.draw_status(f, rows[3]);

        if let Some(picker) = &self.picker {
            self.draw_picker(f, area, picker);
        }
        if self.pending_consent.is_some() {
            draw_consent(f, area);
        }
        if let Some(set) = &self.eval_view {
            draw_eval(f, area, set);
        }
        if self.show_help {
            draw_help(f, area);
        }
    }

    fn pane(&self, title: String, focus: Focus) -> Block<'static> {
        let focused = self.focus == focus;
        Block::default()
            .title(title)
            .borders(Borders::ALL)
            .border_style(if focused {
                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(BORDER)
            })
    }

    fn draw_header(&self, f: &mut Frame, area: Rect) {
        let remote_chat = self
            .models
            .get(&self.prefs.chat_provider)
            .and_then(|models| models.iter().find(|(m, _)| *m == self.prefs.chat_model))
            .is_some_and(|(_, remote)| *remote)
            || self
                .service
                .as_ref()
                .and_then(|s| {
                    s.providers
                        .iter()
                        .find(|p| p.id == self.prefs.chat_provider)
                })
                .is_some_and(|p| p.remote);
        let chat = if self.prefs.chat_model.is_empty() {
            "chat: none (m)".to_string()
        } else {
            format!(
                "chat {}/{}",
                self.prefs.chat_provider, self.prefs.chat_model
            )
        };
        let embed = match (&self.prefs.embed_provider, &self.prefs.embed_model) {
            (Some(p), Some(m)) => format!(
                "embed {p}/{m}{}",
                self.prefs
                    .db_tag
                    .as_ref()
                    .map(|t| format!(" as {t}"))
                    .unwrap_or_default()
            ),
            _ => "embed: none (e)".into(),
        };
        let p = &self.prefs.params;
        let mut spans = vec![
            Span::styled(
                " LAB ",
                Style::default()
                    .fg(BG)
                    .bg(ACCENT)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(" "),
            Span::styled(chat, Style::default().fg(FG).add_modifier(Modifier::BOLD)),
        ];
        if remote_chat {
            spans.push(Span::styled(" remote", Style::default().fg(ERROR)));
        }
        spans.push(Span::styled(
            format!(
                " · {embed} · k={} depth={} tokens={}{}",
                p.k,
                p.depth,
                p.max_tokens,
                p.label
                    .as_ref()
                    .map(|l| format!(" label={l}"))
                    .unwrap_or_default()
            ),
            Style::default().fg(MUTED),
        ));
        if self.consent {
            spans.push(Span::styled(
                " · remote allowed",
                Style::default().fg(ERROR),
            ));
        }
        f.render_widget(Paragraph::new(Line::from(spans)), area);
    }

    fn draw_input(&self, f: &mut Frame, area: Rect) {
        let (title, text, hint) = if self.command_line {
            (
                " Lab command ",
                format!(":{}", self.input),
                "Enter runs · Esc cancels",
            )
        } else {
            (
                " Question ",
                self.question.clone(),
                "Enter asks · Tab moves · Esc leaves the box",
            )
        };
        let editing = self.focus == Focus::Question;
        let mut spans = vec![Span::styled(text, Style::default().fg(FG))];
        if editing {
            spans.push(Span::styled("▏", Style::default().fg(ACCENT)));
        } else if self.question.is_empty() {
            spans = vec![Span::styled(
                "press i to type a question, : for a lab command",
                Style::default().fg(MUTED),
            )];
        }
        let block = self.pane(
            if editing {
                format!("{title}· {hint} ")
            } else {
                title.to_string()
            },
            Focus::Question,
        );
        f.render_widget(Paragraph::new(Line::from(spans)).block(block), area);
    }

    /// Why a mode will fail with the data and models at hand, if it will.
    fn mode_problem(&self, mode: RagMode) -> Option<&'static str> {
        let vectors = self
            .query_tag()
            .is_some_and(|tag| self.data.vectors.iter().any(|v| v.tag == tag));
        let fulltext = self.data.fulltext;
        match mode {
            RagMode::Vector if !vectors => Some("no vectors"),
            RagMode::Text if !fulltext => Some("no ft index"),
            RagMode::Hybrid | RagMode::HybridBfs | RagMode::HybridPpr if !vectors && !fulltext => {
                Some("no vectors/index")
            }
            RagMode::Global if self.data.reports == 0 => Some("no reports"),
            _ => None,
        }
    }

    fn draw_modes(&self, f: &mut Frame, area: Rect) {
        let items: Vec<ListItem> = ALL_MODES
            .iter()
            .enumerate()
            .map(|(i, mode)| {
                let on = self.prefs.modes.contains(mode);
                let style = if self.focus == Focus::Modes && i == self.mode_idx {
                    Style::default().fg(BG).bg(ACCENT)
                } else if on {
                    Style::default().fg(FG)
                } else {
                    Style::default().fg(MUTED)
                };
                let mut spans = vec![Span::styled(
                    format!("{} {}", if on { "[x]" } else { "[ ]" }, mode.label()),
                    style,
                )];
                // A ticked mode that cannot work with the current data says so.
                if let Some(problem) = on.then(|| self.mode_problem(*mode)).flatten() {
                    spans.push(Span::styled(
                        format!(" ! {problem}"),
                        Style::default().fg(ERROR),
                    ));
                }
                ListItem::new(Line::from(spans))
            })
            .collect();
        f.render_widget(
            List::new(items).block(self.pane(" Modes · space ".into(), Focus::Modes)),
            area,
        );
    }

    fn draw_setup(&self, f: &mut Frame, area: Rect) {
        let ok = |flag: bool| {
            if flag {
                Span::styled("● ", Style::default().fg(SUCCESS))
            } else {
                Span::styled("○ ", Style::default().fg(MUTED))
            }
        };
        let mut lines = Vec::new();
        let tag = self.query_tag();
        let stored = tag
            .as_ref()
            .and_then(|t| self.data.vectors.iter().find(|v| &v.tag == t));
        match (&tag, stored) {
            (Some(_), Some(v)) => lines.push(Line::from(vec![
                ok(true),
                Span::raw(format!(
                    "vectors {} ({}d, {}/{})",
                    v.tag, v.dimension, v.found, v.sampled
                )),
            ])),
            (Some(t), None) if !self.data.vectors.is_empty() => {
                lines.push(Line::from(vec![
                    Span::styled("! ", Style::default().fg(ERROR)),
                    Span::styled(
                        format!(
                            "no vectors for {t}; stored: {}",
                            self.data
                                .vectors
                                .iter()
                                .map(|v| v.tag.as_str())
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                        Style::default().fg(ERROR),
                    ),
                ]));
            }
            (Some(t), None) => lines.push(Line::from(vec![
                ok(false),
                Span::raw(format!("no stored vectors ({t}): :prep embed <Label>")),
            ])),
            (None, _) => lines.push(Line::from(vec![
                ok(false),
                Span::raw("no embeddings model (e)"),
            ])),
        }
        lines.push(Line::from(vec![
            ok(self.data.fulltext),
            Span::raw(if self.data.fulltext {
                "full-text index"
            } else {
                "no full-text index"
            }),
        ]));
        let missing = self
            .data
            .communities
            .as_ref()
            .map(|c| c.missing + c.stale)
            .unwrap_or(0);
        lines.push(Line::from(vec![
            ok(self.data.reports > 0 && missing == 0),
            Span::raw(format!(
                "{} reports{}",
                self.data.reports,
                if missing > 0 {
                    format!(", {missing} to write")
                } else {
                    String::new()
                }
            )),
        ]));
        if !self.data.labels.is_empty() {
            lines.push(Line::from(Span::styled(
                format!("labels: {}", self.data.labels.join(", ")),
                Style::default().fg(MUTED),
            )));
        }
        lines.push(Line::from(""));
        if self.mcp.is_empty() {
            lines.push(Line::from(Span::styled(
                "MCP: none declared",
                Style::default().fg(MUTED),
            )));
        } else {
            for server in &self.mcp {
                let used = self.prefs.params.mcp_servers.contains(&server.name);
                lines.push(Line::from(vec![
                    ok(server.connected),
                    Span::raw(format!(
                        "{}{}",
                        server.name,
                        if used { " (used)" } else { "" }
                    )),
                ]));
            }
        }
        if let Some(serving) = &self.serving {
            lines.push(Line::from(Span::styled(
                format!("serving {}", serving.url),
                Style::default().fg(SUCCESS),
            )));
        }
        lines.push(Line::from(Span::styled(
            "prep with :prep … · ? for help",
            Style::default().fg(MUTED),
        )));
        f.render_widget(
            Paragraph::new(lines).wrap(Wrap { trim: true }).block(
                Block::default()
                    .title(" Data ")
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(BORDER)),
            ),
            area,
        );
    }

    fn draw_runs(&self, f: &mut Frame, area: Rect) {
        let title = if self.showing_history {
            format!(" History · {} runs · H closes ", self.runs.len())
        } else {
            " Runs ".to_string()
        };
        let header = if self.showing_history {
            Row::new(["when", "mode", "ms", "ctx", "cited", "question"])
        } else {
            Row::new([
                "mode",
                "status",
                "ms",
                "calls",
                "tokens in/out",
                "ctx",
                "cited",
            ])
        }
        .style(Style::default().fg(ACCENT).add_modifier(Modifier::BOLD));
        let rows: Vec<Row> = self
            .runs
            .iter()
            .map(|run| {
                let status = match &run.error {
                    Some(_) => Span::styled("error", Style::default().fg(ERROR)),
                    None => Span::styled("ok", Style::default().fg(SUCCESS)),
                };
                if self.showing_history {
                    Row::new(vec![
                        Line::from(
                            run.created_at
                                .get(5..16)
                                .unwrap_or(&run.created_at)
                                .replace('T', " "),
                        ),
                        Line::from(run.mode.label()),
                        Line::from(format!("{:.0}", run.total_ms)),
                        Line::from(run.context_node_ids.len().to_string()),
                        Line::from(run.cited_ids.len().to_string()),
                        Line::from(run.question.clone()),
                    ])
                } else {
                    Row::new(vec![
                        Line::from(run.mode.label()),
                        Line::from(status),
                        Line::from(format!("{:.0}", run.total_ms)),
                        Line::from(run.llm_calls.to_string()),
                        Line::from(format!(
                            "{}/{}",
                            run.usage.input_tokens, run.usage.output_tokens
                        )),
                        Line::from(run.context_node_ids.len().to_string()),
                        Line::from(run.cited_ids.len().to_string()),
                    ])
                }
            })
            .collect();
        let widths: Vec<Constraint> = if self.showing_history {
            vec![
                Constraint::Length(12),
                Constraint::Length(11),
                Constraint::Length(7),
                Constraint::Length(5),
                Constraint::Length(6),
                Constraint::Min(10),
            ]
        } else {
            vec![
                Constraint::Length(11),
                Constraint::Length(7),
                Constraint::Length(8),
                Constraint::Length(6),
                Constraint::Length(14),
                Constraint::Length(5),
                Constraint::Length(6),
            ]
        };
        let mut state = TableState::default();
        if !self.runs.is_empty() {
            state.select(Some(self.run_idx));
        }
        let table = Table::new(rows, widths)
            .header(header)
            .row_highlight_style(Style::default().fg(BG).bg(if self.focus == Focus::Runs {
                ACCENT
            } else {
                BORDER
            }))
            .block(self.pane(title.clone(), Focus::Runs));
        if self.runs.is_empty() {
            let empty = if self.busy.is_some() {
                "running… results appear here as each mode finishes"
            } else {
                "no runs yet: type a question, tick modes, press Enter"
            };
            f.render_widget(
                Paragraph::new(Span::styled(empty, Style::default().fg(MUTED)))
                    .block(self.pane(title, Focus::Runs)),
                area,
            );
        } else {
            f.render_stateful_widget(table, area, &mut state);
        }
    }

    fn draw_detail(&self, f: &mut Frame, area: Rect) {
        let mut tabs = vec![Span::raw(" ")];
        for (i, tab) in DETAIL_TABS.iter().enumerate() {
            let style = if *tab == self.detail {
                Style::default()
                    .fg(BG)
                    .bg(ACCENT)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(MUTED)
            };
            tabs.push(Span::styled(format!(" {} {} ", i + 1, tab.title()), style));
            tabs.push(Span::raw(" "));
        }
        let block = self
            .pane(String::new(), Focus::Detail)
            .title(Line::from(tabs));
        let inner = block.inner(area);
        f.render_widget(block, area);
        // The answer being written, unless the user is reading finished
        // runs (focus on Runs or Detail).
        if let Some((mode, answer)) = &self.live
            && self.detail == DetailTab::Answer
            && !matches!(self.focus, Focus::Runs | Focus::Detail)
        {
            let mut lines = vec![
                Line::from(Span::styled(
                    format!("{} · writing…", mode.label()),
                    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                )),
                Line::from(""),
            ];
            if answer.is_empty() {
                lines.push(Line::from(Span::styled(
                    "retrieving context; the answer appears here as it is written",
                    Style::default().fg(MUTED),
                )));
            } else {
                lines.extend(answer.lines().map(|l| Line::from(l.to_string())));
            }
            // Keep the newest text in view.
            let height = inner.height.max(1) as usize;
            let width = inner.width.max(1) as usize;
            let rows: usize = lines.iter().map(|l| l.width().max(1).div_ceil(width)).sum();
            let scroll = rows.saturating_sub(height) as u16;
            f.render_widget(
                Paragraph::new(lines)
                    .wrap(Wrap { trim: false })
                    .scroll((scroll, 0)),
                inner,
            );
            return;
        }
        let Some(run) = self.selected_run() else {
            f.render_widget(
                Paragraph::new(Span::styled(
                    "pick a run to see its answer, trace and context",
                    Style::default().fg(MUTED),
                )),
                inner,
            );
            return;
        };
        let lines = match self.detail {
            DetailTab::Answer => self.answer_lines(run),
            DetailTab::Trace => trace_lines(run, inner.width),
            DetailTab::Context | DetailTab::Seeds => self.node_lines(run),
            DetailTab::Tools => tool_lines(run),
        };
        f.render_widget(
            Paragraph::new(lines)
                .wrap(Wrap { trim: false })
                .scroll((self.scroll, 0)),
            inner,
        );
    }

    fn answer_lines(&self, run: &RagRun) -> Vec<Line<'static>> {
        let mut lines = vec![Line::from(Span::styled(
            format!("Q: {}", run.question),
            Style::default().fg(MUTED),
        ))];
        if let Some(err) = &run.error {
            lines.push(Line::from(Span::styled(
                format!("error: {err}"),
                Style::default().fg(ERROR),
            )));
        }
        let cited: BTreeSet<&String> = run.cited_ids.iter().collect();
        for raw in run.answer.lines() {
            lines.push(highlight_citations(raw, run, &cited));
        }
        let nodes = self.detail_nodes();
        if !nodes.is_empty() {
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "cited nodes · j/k pick · g opens in Graph",
                Style::default().fg(MUTED),
            )));
            for (i, (handle, id)) in nodes.iter().enumerate() {
                lines.push(self.node_line(i, handle, id, context_line(run, handle)));
            }
        }
        lines
    }

    fn node_lines(&self, run: &RagRun) -> Vec<Line<'static>> {
        let nodes = self.detail_nodes();
        if nodes.is_empty() {
            return vec![Line::from(Span::styled(
                if self.detail == DetailTab::Seeds {
                    "no seeds (global and agentic modes do not use them)"
                } else {
                    "no context nodes"
                },
                Style::default().fg(MUTED),
            ))];
        }
        let mut lines = vec![Line::from(Span::styled(
            "j/k pick · g opens the node in the Graph panel",
            Style::default().fg(MUTED),
        ))];
        for (i, (handle, id)) in nodes.iter().enumerate() {
            let extra = if self.detail == DetailTab::Seeds {
                run.seeds
                    .iter()
                    .find(|s| &s.id == id)
                    .map(|s| {
                        format!(
                            "score {:.3}{}{}",
                            s.score,
                            s.text_rank
                                .map(|r| format!(" · text #{r}"))
                                .unwrap_or_default(),
                            s.vector_rank
                                .map(|r| format!(" · vector #{r}"))
                                .unwrap_or_default()
                        )
                    })
                    .unwrap_or_default()
            } else {
                context_line(run, handle)
            };
            lines.push(self.node_line(i, handle, id, extra));
        }
        if self.detail == DetailTab::Context && !run.context_edges.is_empty() {
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                format!("{} relations in the context", run.context_edges.len()),
                Style::default().fg(MUTED),
            )));
        }
        if run.context_truncated {
            lines.push(Line::from(Span::styled(
                "context truncated at the character limit (set ctx <n>)",
                Style::default().fg(ERROR),
            )));
        }
        lines
    }

    fn node_line(&self, i: usize, handle: &str, id: &str, extra: String) -> Line<'static> {
        let selected = self.focus == Focus::Detail && i == self.item_idx;
        let marker = if selected { "▶ " } else { "  " };
        // UUIDv7 ids share their time prefix; the tail tells them apart.
        let short: String = id
            .chars()
            .rev()
            .take(8)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        Line::from(vec![
            Span::styled(marker.to_string(), Style::default().fg(ACCENT)),
            Span::styled(
                format!("[{}] ", if handle.is_empty() { "—" } else { handle }),
                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!("{short} "), Style::default().fg(MUTED)),
            Span::styled(
                extra,
                if selected {
                    Style::default().fg(FG).add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(FG)
                },
            ),
        ])
    }

    fn status_hint(&self) -> &'static str {
        match self.focus {
            Focus::Question => "",
            Focus::Modes => "  ·  space toggle · Enter ask · m/e models · ? help · q back",
            Focus::Runs => "  ·  j/k run · Enter detail · 1-5 tabs · H history · ? help · q back",
            Focus::Detail => "  ·  j/k pick · g graph · 1-5 tabs · PgUp/PgDn · ? help · q back",
        }
    }

    fn status_text_len(&self) -> usize {
        let busy = self.busy.as_ref().map_or(0, |b| {
            b.label.chars().count()
                + self.progress.as_ref().map_or(0, |p| p.chars().count() + 2)
                + 12
        });
        busy + self.message.chars().count() + self.status_hint().chars().count()
    }

    fn draw_status(&self, f: &mut Frame, area: Rect) {
        let mut spans = Vec::new();
        if let Some(busy) = &self.busy {
            let elapsed = busy.started.elapsed();
            let frame = SPINNER[(elapsed.as_millis() / 100) as usize % SPINNER.len()];
            spans.push(Span::styled(
                format!(
                    " {frame} {}{} {:.1}s ",
                    busy.label,
                    self.progress
                        .as_ref()
                        .map(|p| format!(": {p}"))
                        .unwrap_or_default(),
                    elapsed.as_secs_f64()
                ),
                Style::default().fg(BG).bg(ACCENT),
            ));
            spans.push(Span::raw(" "));
        }
        spans.push(Span::styled(
            self.message.clone(),
            Style::default().fg(if self.error { ERROR } else { FG }),
        ));
        spans.push(Span::styled(self.status_hint(), Style::default().fg(MUTED)));
        f.render_widget(
            Paragraph::new(Line::from(spans)).wrap(Wrap { trim: false }),
            area,
        );
    }

    fn draw_picker(&self, f: &mut Frame, area: Rect, picker: &Picker) {
        let rect = centered(60, 60, area);
        f.render_widget(Clear, rect);
        let items: Vec<ListItem> = picker
            .items
            .iter()
            .map(|item| match item {
                PickItem::Model {
                    provider,
                    model,
                    remote,
                } => ListItem::new(Line::from(vec![
                    Span::styled(format!("{provider}/"), Style::default().fg(MUTED)),
                    Span::styled(model.clone(), Style::default().fg(FG)),
                    if *remote {
                        Span::styled("  remote", Style::default().fg(ERROR))
                    } else {
                        Span::raw("")
                    },
                ])),
                PickItem::LoadProvider(provider) => ListItem::new(Span::styled(
                    format!("{provider}: list models (calls the provider with its key)"),
                    Style::default().fg(MUTED),
                )),
                PickItem::NoEmbeddings => ListItem::new(Span::styled(
                    "none (no vector seeds)",
                    Style::default().fg(MUTED),
                )),
            })
            .collect();
        let mut state = ListState::default();
        state.select(Some(picker.selected));
        let title = match picker.target {
            PickTarget::Chat => " Chat model · Enter picks · Esc closes ",
            PickTarget::Embed => " Embeddings model · Enter picks · Esc closes ",
        };
        let list = List::new(items)
            .highlight_style(Style::default().fg(BG).bg(ACCENT))
            .block(
                Block::default()
                    .title(title)
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(ACCENT))
                    .style(Style::default().bg(BG)),
            );
        f.render_stateful_widget(list, rect, &mut state);
    }
}

fn serving_message(url: &str, token: &str) -> String {
    format!(
        "serving MCP at {url} · claude mcp add --transport http ndbstudio {url} --header \"Authorization: Bearer {token}\""
    )
}

fn context_line(run: &RagRun, handle: &str) -> String {
    if handle.is_empty() {
        return String::new();
    }
    let tag = format!("[{handle}]");
    run.context_text
        .lines()
        .find(|line| line.trim_start().starts_with(&tag))
        .map(|line| {
            line.trim_start()
                .trim_start_matches(&tag)
                .trim()
                .to_string()
        })
        .unwrap_or_default()
}

/// Colours `[n3]`-style citations; unknown handles stay plain.
fn highlight_citations(raw: &str, run: &RagRun, cited: &BTreeSet<&String>) -> Line<'static> {
    let mut spans = Vec::new();
    let mut rest = raw;
    while let Some(start) = rest.find('[') {
        let Some(len) = rest[start..].find(']') else {
            break;
        };
        let inner = &rest[start + 1..start + len];
        let known = run.handles.contains_key(inner)
            || cited
                .iter()
                .any(|id| id.starts_with(inner) && inner.len() >= 6);
        if start > 0 {
            spans.push(Span::styled(
                rest[..start].to_string(),
                Style::default().fg(FG),
            ));
        }
        let token = rest[start..=start + len].to_string();
        spans.push(if known {
            Span::styled(
                token,
                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
            )
        } else {
            Span::styled(token, Style::default().fg(FG))
        });
        rest = &rest[start + len + 1..];
    }
    if !rest.is_empty() {
        spans.push(Span::styled(rest.to_string(), Style::default().fg(FG)));
    }
    Line::from(spans)
}

/// Steps as a waterfall: one bar per step, proportional to its duration.
fn trace_lines(run: &RagRun, width: u16) -> Vec<Line<'static>> {
    let mut lines = vec![Line::from(Span::styled(
        format!(
            "{} · {:.0} ms total · {} model calls · {} in / {} out tokens{}",
            run.mode.label(),
            run.total_ms,
            run.llm_calls,
            run.usage.input_tokens,
            run.usage.output_tokens,
            if run.remote { " · remote" } else { "" }
        ),
        Style::default().fg(MUTED),
    ))];
    let total = run.steps.iter().map(|s| s.ms).sum::<f64>().max(1.0);
    let name_width = run
        .steps
        .iter()
        .map(|s| s.name.len())
        .max()
        .unwrap_or(4)
        .min(18);
    let bar_width = (width as usize)
        .saturating_sub(name_width + 14)
        .clamp(8, 60);
    let mut offset = 0.0;
    for step in &run.steps {
        let start = ((offset / total) * bar_width as f64).round() as usize;
        let len = (((step.ms / total) * bar_width as f64).round() as usize).max(1);
        offset += step.ms;
        let pad = " ".repeat(start.min(bar_width));
        let bar = "█".repeat(len.min(bar_width.saturating_sub(start).max(1)));
        lines.push(Line::from(vec![
            Span::styled(
                format!("{:<name_width$} ", truncate(&step.name, name_width)),
                Style::default().fg(FG),
            ),
            Span::raw(pad),
            Span::styled(bar, Style::default().fg(ACCENT)),
            Span::styled(format!(" {:.0}ms", step.ms), Style::default().fg(MUTED)),
        ]));
        if !step.detail.is_empty() {
            lines.push(Line::from(Span::styled(
                format!("{:name_width$}   {}", "", step.detail),
                Style::default().fg(MUTED),
            )));
        }
    }
    lines
}

fn tool_lines(run: &RagRun) -> Vec<Line<'static>> {
    if run.tool_calls.is_empty() {
        return vec![Line::from(Span::styled(
            "no tool calls (only the agentic mode calls tools)",
            Style::default().fg(MUTED),
        ))];
    }
    let mut lines = Vec::new();
    for (i, call) in run.tool_calls.iter().enumerate() {
        lines.push(Line::from(vec![
            Span::styled(format!("{}. ", i + 1), Style::default().fg(MUTED)),
            Span::styled(
                call.name.clone(),
                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(" {} {:.0}ms", if call.ok { "ok" } else { "error" }, call.ms),
                Style::default().fg(if call.ok { SUCCESS } else { ERROR }),
            ),
        ]));
        lines.push(Line::from(Span::styled(
            format!("   args {}", call.arguments),
            Style::default().fg(FG),
        )));
        lines.push(Line::from(Span::styled(
            format!("   → {}", call.result_preview.replace('\n', " ")),
            Style::default().fg(MUTED),
        )));
    }
    lines
}

fn truncate(text: &str, width: usize) -> String {
    if text.chars().count() <= width {
        text.to_string()
    } else {
        let mut out: String = text.chars().take(width.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn centered(percent_x: u16, percent_y: u16, area: Rect) -> Rect {
    let vertical = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(area);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(vertical[1])[1]
}

fn draw_consent(f: &mut Frame, area: Rect) {
    let rect = centered(56, 30, area);
    f.render_widget(Clear, rect);
    let lines = vec![
        Line::from(Span::styled(
            "Send data off this machine?",
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        )),
        Line::from(""),
        Line::from("This action uses a remote model or MCP server. The question and the graph"),
        Line::from("context (node properties and relations) go to that provider, under its terms."),
        Line::from(""),
        Line::from(Span::styled(
            "Asked once per TUI session. Local models never ask.",
            Style::default().fg(MUTED),
        )),
        Line::from(""),
        Line::from(vec![
            Span::styled(" y ", Style::default().fg(BG).bg(ACCENT)),
            Span::raw(" allow for this session    "),
            Span::styled(" n ", Style::default().fg(BG).bg(BORDER)),
            Span::raw(" cancel"),
        ]),
    ];
    f.render_widget(
        Paragraph::new(lines).wrap(Wrap { trim: true }).block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(ERROR))
                .style(Style::default().bg(BG)),
        ),
        rect,
    );
}

pub const HELP_LINES: &[&str] = &[
    "## Lab keys",
    "  i or /        type a question (Enter asks, Esc leaves the box)",
    "  :             lab command (see below)",
    "  Tab           move between Question, Modes, Runs and Detail",
    "  space         tick or untick a mode (Modes)",
    "  r / Enter     ask with the ticked modes; each mode is one run",
    "  m / e         pick the chat / embeddings model",
    "  j / k         move; 1-5 or h / l switch Answer, Trace, Context, Seeds, Tools",
    "  g             open the picked node in the Graph panel",
    "  H             stored runs of this database (shared with the web lab)",
    "  q / Esc       back to the editor (the lab keeps its state)",
    "## Lab commands (inside the lab after `:`, or as `:lab <command>`)",
    "  ask <question>                    ask with the ticked modes",
    "  model chat|embed <provider>/<model> [db-tag]   model embed none",
    "  modes vector,hybrid+ppr,global    set the ticked modes",
    "  set k|depth|nodes|tokens|temp|rounds|ctx|reports <n>   set label <L>|-   set tag <t>|-",
    "  prep embed <Label> [prop,prop]    embed the nodes of a label",
    "  prep fulltext <Label> <prop>      create a full-text index",
    "  prep communities [max-size]       detect communities (Leiden)",
    "  prep reports [limit]              write community reports with the chat model",
    "  mcp | mcp reload | mcp connect|disconnect|use <name>",
    "  mcp serve [127.0.0.1:3738] | mcp stop   serve this database over MCP (read-only, token);",
    "                                    `mcp serve` again shows the URL and the Claude Code command",
    "  eval [list] · eval run <set> [full] · eval show <set>   evaluation sets: anchor recall per mode",
    "  eval add <set>                    add the picked run (cited nodes become anchors)",
    "  history · status · consent [off] · help",
];

fn percent(value: Option<f64>) -> String {
    value
        .map(|v| format!("{:>3.0}%", v * 100.0))
        .unwrap_or_else(|| "  — ".into())
}

fn score_color(value: Option<f64>) -> Color {
    match value {
        Some(v) if v >= 0.8 => SUCCESS,
        Some(v) if v >= 0.5 => Color::Yellow,
        Some(_) => ERROR,
        None => MUTED,
    }
}

/// The newest report of a set: questions × modes, anchor recall in the
/// context (seeds after the slash), means at the bottom.
fn draw_eval(f: &mut Frame, area: Rect, set: &EvalSet) {
    let Some(report) = set.reports.last() else {
        return;
    };
    let rect = centered(90, 80, area);
    f.render_widget(Clear, rect);
    let qwidth = (rect.width as usize)
        .saturating_sub(4 + report.modes.len() * 13)
        .clamp(12, 48);
    let mut lines = vec![
        Line::from(Span::styled(
            format!(
                "{} · {} · {}{}",
                set.name,
                report.created_at.get(..16).unwrap_or(&report.created_at),
                report.chat_model,
                if report.retrieval_only {
                    " · retrieval only"
                } else {
                    ""
                }
            ),
            Style::default().fg(MUTED),
        )),
        Line::from(Span::styled(
            "context recall / seed recall of the anchors",
            Style::default().fg(MUTED),
        )),
        Line::from(""),
    ];
    let mut header = vec![Span::styled(
        format!("{:<qwidth$}", "question"),
        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
    )];
    for mode in &report.modes {
        header.push(Span::styled(
            format!(" {:>12}", mode.label()),
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        ));
    }
    lines.push(Line::from(header));
    for (index, question) in set.questions.iter().enumerate() {
        let text: String = question
            .question
            .chars()
            .take(qwidth.saturating_sub(1))
            .collect();
        let mut spans = vec![Span::raw(format!("{text:<qwidth$}"))];
        for mode in &report.modes {
            let cell = report
                .cells
                .iter()
                .find(|c| c.question == index && c.mode == *mode);
            spans.push(match cell {
                Some(c) if c.error.is_some() => {
                    Span::styled(format!(" {:>12}", "error"), Style::default().fg(ERROR))
                }
                Some(c) => Span::styled(
                    format!(
                        " {:>7}/{}",
                        percent(c.context_recall),
                        percent(c.seed_recall)
                    ),
                    Style::default().fg(score_color(c.context_recall)),
                ),
                None => Span::styled(format!(" {:>12}", "—"), Style::default().fg(MUTED)),
            });
        }
        lines.push(Line::from(spans));
    }
    let mut footer = vec![Span::styled(
        format!("{:<qwidth$}", "mean"),
        Style::default().add_modifier(Modifier::BOLD),
    )];
    for summary in super::evals::summarize(report) {
        footer.push(Span::styled(
            format!(
                " {:>7}/{}",
                percent(summary.context_recall),
                percent(summary.seed_recall)
            ),
            Style::default()
                .fg(score_color(summary.context_recall))
                .add_modifier(Modifier::BOLD),
        ));
    }
    lines.push(Line::from(footer));
    if !report.retrieval_only {
        lines.push(Line::from(""));
        for summary in super::evals::summarize(report) {
            lines.push(Line::from(Span::styled(
                format!(
                    "{:<12} cited {} · expected words {} · {:.1}s per run · {} tokens",
                    summary.mode.label(),
                    percent(summary.cited_recall),
                    percent(summary.keyword_recall),
                    summary.mean_ms / 1000.0,
                    summary.tokens
                ),
                Style::default().fg(FG),
            )));
        }
    }
    f.render_widget(
        Paragraph::new(lines).block(
            Block::default()
                .title(" Evaluation · Esc closes ")
                .borders(Borders::ALL)
                .border_style(Style::default().fg(ACCENT)),
        ),
        rect,
    );
}

fn draw_help(f: &mut Frame, area: Rect) {
    let rect = centered(80, 80, area);
    f.render_widget(Clear, rect);
    let lines: Vec<Line> = HELP_LINES
        .iter()
        .map(|line| {
            if let Some(title) = line.strip_prefix("## ") {
                Line::from(Span::styled(
                    title.to_string(),
                    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                ))
            } else {
                Line::from(Span::styled(line.to_string(), Style::default().fg(FG)))
            }
        })
        .collect();
    f.render_widget(
        Paragraph::new(lines).block(
            Block::default()
                .title(" Lab help · Esc closes ")
                .borders(Borders::ALL)
                .border_style(Style::default().fg(ACCENT))
                .style(Style::default().bg(BG)),
        ),
        rect,
    );
}
