//! Lab operations shared by the web routes and the TUI.
//!
//! Each front end supplies the graph and records the returned [`LabEvent`] in
//! its own session timeline; everything else (providers, remote checks, run
//! storage, the engine calls) lives here so both behave the same.

use std::sync::Arc;
use std::time::Instant;

use anyhow::anyhow;
use nopaldb::Graph;

use super::communities::{self, BuildOptions, BuildOutcome, ReportsOutcome};
use super::ingest::{self, EmbedOutcome, EmbedRequest};
use super::mcp_client::{self, McpHub};
use super::providers::{ProviderClient, ProviderConfig, looks_like_embedder};
use super::rag::{self, RagMode, RagParams, RagRun, RunInputs, RunSettings};
use super::runs::RunStore;
use super::tools::{LAB_EDGE_TYPES, LAB_LABELS, QueryEmbedder};
use crate::session::ChangeKind;

#[derive(Debug)]
pub enum LabError {
    /// The request itself is wrong (unknown provider, empty question…).
    BadRequest(String),
    /// The action would send data off this machine and the user has not
    /// agreed to it yet. The payload names the action.
    ConsentRequired(String),
    Internal(anyhow::Error),
}

impl std::fmt::Display for LabError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LabError::BadRequest(message) => write!(f, "{message}"),
            LabError::ConsentRequired(what) => {
                write!(f, "{what} sends data off this machine; confirm it first")
            }
            LabError::Internal(err) => write!(f, "{err:#}"),
        }
    }
}

impl From<anyhow::Error> for LabError {
    fn from(err: anyhow::Error) -> Self {
        LabError::Internal(err)
    }
}

pub type LabResult<T> = Result<T, LabError>;

/// Vectors found in the database under a model tag.
#[derive(Debug, Clone, serde::Serialize, PartialEq)]
pub struct VectorTag {
    pub tag: String,
    /// The local provider that serves a model of that name, if any.
    pub provider: Option<String>,
    pub dimension: usize,
    /// Nodes with a vector for this tag, out of `sampled`.
    pub found: usize,
    pub sampled: usize,
}

const VECTOR_SAMPLE: usize = 24;
const MODEL_LIST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(3);

/// A lab action to record in the session timeline.
#[derive(Debug, Clone)]
pub struct LabEvent {
    pub label: String,
    pub summary: String,
    pub change: ChangeKind,
    pub labels: Vec<String>,
    pub edge_types: Vec<String>,
    pub rows: usize,
    pub ms: f64,
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

pub fn valid_identifier(raw: &str) -> bool {
    !raw.is_empty() && raw.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[derive(Clone)]
pub struct LabService {
    pub providers: Arc<Vec<ProviderConfig>>,
    pub hub: Arc<McpHub>,
    pub runs: Arc<RunStore>,
}

impl LabService {
    /// Providers from the environment, MCP servers from `~/.ndstudio/lab.json`
    /// and the run store under `~/.ndstudio/lab_runs/`. Problems that do not
    /// stop the lab (a malformed `lab.json`) come back as warnings for the
    /// front end to show; printing them would draw over the TUI.
    pub async fn load() -> anyhow::Result<(Self, Vec<String>)> {
        let hub = McpHub::new(mcp_client::default_config_path()?);
        let mut warnings = Vec::new();
        if let Err(err) = hub.reload().await {
            warnings.push(format!("lab: {err:#}"));
        }
        let service = LabService {
            providers: Arc::new(ProviderConfig::from_env()),
            hub,
            runs: Arc::new(RunStore::new(RunStore::default_dir()?)),
        };
        Ok((service, warnings))
    }

    /// Which model tags have vectors stored, probed on a sample of the
    /// user's nodes. The engine has no list of tags, so the candidates are the
    /// embedding models of the local providers plus `extra` (a custom tag).
    /// Hosted providers are not listed: that would be a call with their key.
    pub async fn stored_vector_tags(&self, graph: &Graph, extra: &[String]) -> Vec<VectorTag> {
        let mut candidates: Vec<(String, Option<String>)> = Vec::new();
        for config in self
            .providers
            .iter()
            .filter(|p| !p.remote && p.supports_embeddings)
        {
            let Ok(client) = ProviderClient::new(config.clone()) else {
                continue;
            };
            // The status endpoint waits on this; an unreachable host must not
            // hold it for the full request timeout.
            let listed = tokio::time::timeout(MODEL_LIST_TIMEOUT, client.list_models()).await;
            if let Ok(Ok(models)) = listed {
                for model in models
                    .into_iter()
                    .filter(|m| looks_like_embedder(m) && !config.is_remote_model(m))
                {
                    if !candidates.iter().any(|(t, _)| *t == model) {
                        candidates.push((model, Some(config.id.clone())));
                    }
                }
            }
        }
        for tag in extra.iter().filter(|t| !t.is_empty()) {
            if !candidates.iter().any(|(t, _)| t == tag) {
                candidates.push((tag.clone(), None));
            }
        }
        if candidates.is_empty() {
            return Vec::new();
        }
        let Ok(schema) = graph.get_schema().await else {
            return Vec::new();
        };
        let mut sample = Vec::new();
        for label in schema
            .node_labels
            .iter()
            .filter(|l| !LAB_LABELS.contains(&l.as_str()))
        {
            if let Ok(nodes) = graph.get_nodes_by_label(label).await {
                sample.extend(nodes.into_iter().take(VECTOR_SAMPLE / 2).map(|n| n.id));
            }
            if sample.len() >= VECTOR_SAMPLE {
                break;
            }
        }
        sample.truncate(VECTOR_SAMPLE);
        let mut tags = Vec::new();
        for (tag, provider) in candidates {
            let mut found = 0;
            let mut dimension = 0;
            for id in &sample {
                if let Ok(embedding) = graph.get_node_embedding(*id, &tag).await {
                    found += 1;
                    dimension = embedding.vector.len();
                }
            }
            if found > 0 {
                tags.push(VectorTag {
                    tag,
                    provider,
                    dimension,
                    found,
                    sampled: sample.len(),
                });
            }
        }
        tags.sort_by(|a, b| b.found.cmp(&a.found).then_with(|| a.tag.cmp(&b.tag)));
        tags
    }

    pub fn provider(&self, id: &str) -> LabResult<ProviderClient> {
        let config = self
            .providers
            .iter()
            .find(|p| p.id == id)
            .cloned()
            .ok_or_else(|| {
                LabError::BadRequest(format!("unknown or unconfigured provider `{id}`"))
            })?;
        Ok(ProviderClient::new(config)?)
    }

    pub fn embedder(&self, settings: &RunSettings) -> LabResult<Option<QueryEmbedder>> {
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

    /// Fails with `ConsentRequired` if any of the modes would send data off
    /// this machine without consent; checked before a comparison spends calls.
    pub async fn check_consent(
        &self,
        settings: &RunSettings,
        params: &RagParams,
        modes: &[RagMode],
        allow_remote: bool,
    ) -> LabResult<()> {
        for mode in modes {
            self.prepare(settings, params, *mode, allow_remote).await?;
        }
        Ok(())
    }

    pub async fn prepare(
        &self,
        settings: &RunSettings,
        params: &RagParams,
        mode: RagMode,
        allow_remote: bool,
    ) -> LabResult<(ProviderClient, Option<QueryEmbedder>, bool)> {
        let chat = self.provider(&settings.chat_provider)?;
        let embedder = self.embedder(settings)?;
        let mut remote = chat.config().is_remote_model(&settings.chat_model);
        if let Some(embedder) = &embedder {
            remote |= embedder
                .client
                .config()
                .is_remote_model(&embedder.provider_model);
        }
        if mode == RagMode::Agentic {
            remote |= self.hub.any_remote(&params.mcp_servers).await;
        }
        if remote && !allow_remote {
            return Err(LabError::ConsentRequired("this run".into()));
        }
        Ok((chat, embedder, remote))
    }

    /// Runs one retrieval mode, stores the run and returns it with the
    /// timeline event to record.
    #[allow(clippy::too_many_arguments)]
    pub async fn execute_run(
        &self,
        graph: Graph,
        db_path: String,
        question: &str,
        mode: RagMode,
        settings: &RunSettings,
        params: &RagParams,
        allow_remote: bool,
    ) -> LabResult<(RagRun, LabEvent)> {
        if question.trim().is_empty() {
            return Err(LabError::BadRequest("the question is empty".into()));
        }
        let (chat, embedder, remote) = self.prepare(settings, params, mode, allow_remote).await?;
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
            mcp: Some(&self.hub),
        })
        .await;
        let stored = self.runs.append(&run);
        let mut summary = match &run.error {
            Some(err) => format!("lab run failed: {err}"),
            None => format!(
                "{} · {} model calls · {} in / {} out tokens",
                run.mode.label(),
                run.llm_calls,
                run.usage.input_tokens,
                run.usage.output_tokens
            ),
        };
        if let Err(err) = stored {
            summary.push_str(&format!(" · not saved to history: {err:#}"));
        }
        let event = LabEvent {
            label: rag::timeline_label(&run),
            summary,
            change: ChangeKind::Read,
            labels: Vec::new(),
            edge_types: Vec::new(),
            rows: run.context_node_ids.len(),
            ms: run.total_ms,
        };
        Ok((run, event))
    }

    pub async fn embed(
        &self,
        graph: &Graph,
        request: &EmbedRequest,
    ) -> LabResult<(EmbedOutcome, LabEvent)> {
        let client = self.provider(&request.provider)?;
        if client.config().is_remote_model(&request.model) && !request.allow_remote {
            return Err(LabError::ConsentRequired(
                "embedding with this provider".into(),
            ));
        }
        let started = Instant::now();
        let outcome = ingest::embed_label(graph, &client, request).await?;
        let event = LabEvent {
            label: format!("lab: embed {} with {}", request.label, outcome.db_model),
            summary: format!(
                "{} nodes embedded, {} already had vectors",
                outcome.embedded, outcome.skipped_existing
            ),
            change: ChangeKind::DataWrite,
            labels: vec![request.label.clone()],
            edge_types: Vec::new(),
            rows: outcome.embedded,
            ms: started.elapsed().as_secs_f64() * 1000.0,
        };
        Ok((outcome, event))
    }

    pub async fn fulltext(
        &self,
        graph: &Graph,
        label: &str,
        property: &str,
    ) -> LabResult<(String, LabEvent)> {
        if !valid_identifier(label) || !valid_identifier(property) {
            return Err(LabError::BadRequest(
                "label and property must be plain identifiers".into(),
            ));
        }
        let statement = format!("create index on {label}({property}) type fulltext");
        let started = Instant::now();
        let result = graph.execute_statement(&statement).await.map_err(|err| {
            let message = err.to_string();
            if message.contains("already exists") {
                LabError::BadRequest(format!(
                    "{message}. The engine names indexes `<Label>_<property>`, so a full-text index cannot sit on a property \
                     that already has a hash or btree index; pick another property or drop the existing index"
                ))
            } else {
                LabError::Internal(anyhow!(message))
            }
        })?;
        let event = LabEvent {
            label: statement.clone(),
            summary: format!("{result:?}"),
            change: ChangeKind::SchemaWrite,
            labels: vec![label.to_string()],
            edge_types: Vec::new(),
            rows: 0,
            ms: started.elapsed().as_secs_f64() * 1000.0,
        };
        Ok((statement, event))
    }

    pub async fn build_communities(
        &self,
        graph: &Graph,
        options: &BuildOptions,
    ) -> LabResult<(BuildOutcome, LabEvent)> {
        let outcome = communities::build(graph, options).await?;
        let event = LabEvent {
            label: "lab: build communities".into(),
            summary: format!(
                "{} communities in {} levels",
                outcome.communities, outcome.levels
            ),
            change: ChangeKind::DataWrite,
            labels: strings(&LAB_LABELS),
            edge_types: strings(&LAB_EDGE_TYPES),
            rows: outcome.communities,
            ms: outcome.duration_ms,
        };
        Ok((outcome, event))
    }

    pub async fn write_reports(
        &self,
        graph: &Graph,
        settings: &RunSettings,
        level: Option<usize>,
        limit: usize,
        allow_remote: bool,
    ) -> LabResult<(ReportsOutcome, LabEvent)> {
        let (chat, embedder, _) = self
            .prepare(
                settings,
                &RagParams::default(),
                RagMode::Global,
                allow_remote,
            )
            .await?;
        let outcome = communities::write_reports(
            graph,
            &chat,
            &settings.chat_model,
            level,
            limit.clamp(1, 100),
            embedder.as_ref(),
        )
        .await?;
        let event = LabEvent {
            label: "lab: write community reports".into(),
            summary: format!(
                "{} reports written, {} remaining",
                outcome.written, outcome.remaining
            ),
            change: ChangeKind::DataWrite,
            labels: strings(&LAB_LABELS),
            edge_types: strings(&LAB_EDGE_TYPES),
            rows: outcome.written,
            ms: outcome.duration_ms,
        };
        Ok((outcome, event))
    }
}

#[cfg(test)]
mod tests {
    use super::valid_identifier;

    #[test]
    fn identifiers_for_index_creation() {
        assert!(valid_identifier("Family"));
        assert!(valid_identifier("full_name"));
        assert!(!valid_identifier("x) type hash; drop index on Y(z"));
        assert!(!valid_identifier(""));
    }
}
