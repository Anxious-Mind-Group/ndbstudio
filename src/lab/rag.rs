//! GraphRAG pipelines over the open database.
//!
//! Local modes follow the engine's recipe (`docs/GRAPHRAG.md` in nopaldb):
//! search for seeds, expand their neighbourhood, assemble a context and ask
//! the model. Personalized PageRank ranking of the neighbourhood is the
//! engine's `Rank::Ppr` (cf. HippoRAG, arXiv:2405.14831). The global mode is
//! in [`super::communities`]. The agentic mode lets the model drive the graph
//! tools (and external MCP tools) itself.

use std::collections::{BTreeSet, HashMap};
use std::time::Instant;

use anyhow::{Result, anyhow, bail};
use nopaldb::{Direction, Edge, Graph, Node, NodeId};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::communities;
use super::mcp_client::McpHub;
use super::providers::{Block, ChatRequest, ChatResponse, Message, ProviderClient, Role, Usage};
use super::tools::{GraphTools, NeighborhoodArgs, QueryEmbedder, is_graph_tool, tool_specs};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RagMode {
    /// Seeds only, from vector search.
    Vector,
    /// Seeds only, from full-text search.
    Text,
    /// Seeds only, fused full-text + vector (RRF).
    Hybrid,
    /// Hybrid seeds + BFS neighbourhood.
    HybridBfs,
    /// Hybrid seeds + neighbourhood ranked by Personalized PageRank.
    HybridPpr,
    /// Map-reduce over community reports.
    Global,
    /// The model calls the graph tools (and MCP tools) itself.
    Agentic,
}

impl RagMode {
    /// Modes that retrieve before calling the model (all but global and
    /// agentic, which need the model to retrieve at all).
    pub fn is_local(self) -> bool {
        !matches!(self, RagMode::Global | RagMode::Agentic)
    }

    pub fn label(self) -> &'static str {
        match self {
            RagMode::Vector => "vector",
            RagMode::Text => "text",
            RagMode::Hybrid => "hybrid",
            RagMode::HybridBfs => "hybrid+bfs",
            RagMode::HybridPpr => "hybrid+ppr",
            RagMode::Global => "global",
            RagMode::Agentic => "agentic",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RagParams {
    pub k: usize,
    pub depth: usize,
    pub max_nodes: usize,
    pub label: Option<String>,
    pub max_context_chars: usize,
    pub max_tokens: u32,
    pub temperature: f32,
    pub max_tool_rounds: usize,
    pub report_level: Option<usize>,
    pub max_reports: usize,
    /// External MCP tools offered to the agentic mode (`server/tool` names).
    pub mcp_servers: Vec<String>,
    /// Stop after building the context: no model call. Only the local modes
    /// (vector, text, hybrid…) can do this; evaluations use it to measure
    /// retrieval without spending tokens.
    pub retrieval_only: bool,
}

impl Default for RagParams {
    fn default() -> Self {
        RagParams {
            k: 8,
            depth: 1,
            max_nodes: 40,
            label: None,
            max_context_chars: 12_000,
            max_tokens: 1024,
            temperature: 0.0,
            max_tool_rounds: 8,
            report_level: None,
            max_reports: 40,
            mcp_servers: Vec::new(),
            retrieval_only: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSettings {
    pub chat_provider: String,
    pub chat_model: String,
    pub embed_provider: Option<String>,
    pub embed_model: Option<String>,
    /// Model tag of the vectors stored in the database (defaults to `embed_model`).
    pub db_embedding_model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step {
    pub name: String,
    pub ms: f64,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Seed {
    pub id: String,
    pub score: f32,
    pub text_rank: Option<usize>,
    pub vector_rank: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextEdge {
    pub source: String,
    pub target: String,
    pub edge_type: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallRecord {
    pub name: String,
    pub arguments: Value,
    pub ok: bool,
    pub ms: f64,
    pub result_preview: String,
}

/// Everything a run did, stored whole so it can be compared and reproduced.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagRun {
    pub id: String,
    pub created_at: String,
    pub db_path: String,
    pub question: String,
    pub mode: RagMode,
    pub settings: RunSettings,
    pub params: RagParams,
    pub steps: Vec<Step>,
    pub seeds: Vec<Seed>,
    pub context_node_ids: Vec<String>,
    pub context_edges: Vec<ContextEdge>,
    /// Handle (`n3`) → node id, for the citations in the answer.
    pub handles: HashMap<String, String>,
    pub context_text: String,
    pub context_truncated: bool,
    pub answer: String,
    pub cited_ids: Vec<String>,
    pub tool_calls: Vec<ToolCallRecord>,
    pub usage: Usage,
    pub llm_calls: usize,
    pub remote: bool,
    pub error: Option<String>,
    pub total_ms: f64,
}

pub struct RunInputs<'a> {
    pub graph: Graph,
    pub db_path: String,
    pub question: String,
    pub mode: RagMode,
    pub settings: RunSettings,
    pub params: RagParams,
    pub chat: ProviderClient,
    pub embedder: Option<QueryEmbedder>,
    pub remote: bool,
    pub mcp: Option<&'a McpHub>,
}

const LOCAL_SYSTEM_PROMPT: &str = "You answer questions about a knowledge graph using only the context you are given. \
The context lists nodes with handles like [n3] and the relations between them. \
Cite the handles of the nodes that support each statement, e.g. \"The Medici married into the Albizzi [n1][n4]\". \
If the context does not contain the answer, say so plainly instead of guessing.";

const AGENT_SYSTEM_PROMPT: &str = "You answer questions about a graph database (NopalDB) by calling tools. \
Start with `schema_info` when you do not know the labels and edge types, use `search` to find relevant nodes, \
`neighborhood` to see how they connect and `nql_query` for counts, rankings and patterns. \
NQL is not Cypher: `find n.name from (n:Label)-[:TYPE]->(m) where … order by … limit …`. \
When you answer, cite node ids in square brackets, e.g. [0196f…], and say what you could not find.";

/// What a run reports while it works: each step as it ends, and the answer
/// text as the model writes it (local modes and the agent's last round).
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RunEvent {
    Step(Step),
    Text { text: String },
}

pub type RunEvents = tokio::sync::mpsc::UnboundedSender<RunEvent>;

fn push_step(run: &mut RagRun, events: Option<&RunEvents>, step: Step) {
    if let Some(tx) = events {
        let _ = tx.send(RunEvent::Step(step.clone()));
    }
    run.steps.push(step);
}

/// Sends the request, streaming the answer when someone is listening.
/// Rounds that offer tools are not streamed; when such a round is the
/// answer (no tool calls), its text is sent in one piece, so the text
/// events always add up to the answer.
async fn ask_model(
    chat: &ProviderClient,
    request: &ChatRequest,
    events: Option<&RunEvents>,
) -> Result<ChatResponse> {
    let Some(tx) = events else {
        return chat.chat(request).await;
    };
    if !request.tools.is_empty() {
        let response = chat.chat(request).await?;
        let text = response.text();
        if response.tool_uses().is_empty() && !text.is_empty() {
            let _ = tx.send(RunEvent::Text { text });
        }
        return Ok(response);
    }
    let tx = tx.clone();
    chat.chat_stream(request, &mut |text: &str| {
        let _ = tx.send(RunEvent::Text {
            text: text.to_string(),
        });
    })
    .await
}

pub async fn run(inputs: RunInputs<'_>) -> RagRun {
    run_with_events(inputs, None).await
}

pub async fn run_with_events(inputs: RunInputs<'_>, events: Option<RunEvents>) -> RagRun {
    let events = events.as_ref();
    let started = Instant::now();
    let mut run = RagRun {
        id: new_run_id(),
        created_at: chrono::Utc::now().to_rfc3339(),
        db_path: inputs.db_path.clone(),
        question: inputs.question.clone(),
        mode: inputs.mode,
        settings: inputs.settings.clone(),
        params: inputs.params.clone(),
        steps: Vec::new(),
        seeds: Vec::new(),
        context_node_ids: Vec::new(),
        context_edges: Vec::new(),
        handles: HashMap::new(),
        context_text: String::new(),
        context_truncated: false,
        answer: String::new(),
        cited_ids: Vec::new(),
        tool_calls: Vec::new(),
        usage: Usage::default(),
        llm_calls: 0,
        remote: inputs.remote,
        error: None,
        total_ms: 0.0,
    };
    let result = match inputs.mode {
        RagMode::Global => run_global(&inputs, &mut run, events).await,
        RagMode::Agentic => run_agentic(&inputs, &mut run, events).await,
        _ => run_local(&inputs, &mut run, events).await,
    };
    if let Err(err) = result {
        run.error = Some(format!("{err:#}"));
    }
    run.total_ms = started.elapsed().as_secs_f64() * 1000.0;
    run
}

async fn run_local(
    inputs: &RunInputs<'_>,
    run: &mut RagRun,
    events: Option<&RunEvents>,
) -> Result<()> {
    let tools = GraphTools {
        graph: inputs.graph.clone(),
        embedder: inputs.embedder.clone(),
    };
    let params = &inputs.params;
    let (use_text, use_vector, expand) = match inputs.mode {
        RagMode::Vector => (false, true, None),
        RagMode::Text => (true, false, None),
        RagMode::Hybrid => (true, true, None),
        RagMode::HybridBfs => (true, true, Some(false)),
        RagMode::HybridPpr => (true, true, Some(true)),
        _ => unreachable!("not a local mode"),
    };
    if use_vector && !use_text && inputs.embedder.is_none() {
        bail!("vector mode needs an embeddings provider and model");
    }

    let t = Instant::now();
    let hits = tools
        .search_hits(
            &inputs.question,
            params.label.clone(),
            params.k.clamp(1, 50),
            use_text,
            use_vector,
        )
        .await?;
    push_step(
        run,
        events,
        Step {
            name: "search".into(),
            ms: ms(t),
            detail: format!(
                "{} seeds ({}{})",
                hits.len(),
                if use_text && tools.has_fulltext_index().await {
                    "full-text"
                } else {
                    "no full-text"
                },
                if use_vector && inputs.embedder.is_some() {
                    " + vector"
                } else {
                    ""
                }
            ),
        },
    );
    run.seeds = hits
        .iter()
        .map(|hit| Seed {
            id: hit.node_id.to_string(),
            score: hit.score,
            text_rank: hit.text_rank,
            vector_rank: hit.vector_rank,
        })
        .collect();
    let seed_ids: Vec<NodeId> = hits.iter().map(|hit| hit.node_id).collect();
    if seed_ids.is_empty() {
        run.answer = "No node matched the question, so there is no context to answer from.".into();
        return Ok(());
    }

    let t = Instant::now();
    let (nodes, edges) = match expand {
        Some(ppr) => {
            let (nodes, edges, truncated) = tools
                .neighborhood(
                    &seed_ids,
                    &NeighborhoodArgs {
                        depth: params.depth.min(super::tools::MAX_DEPTH),
                        max_nodes: params
                            .max_nodes
                            .clamp(1, super::tools::MAX_NEIGHBORHOOD_NODES),
                        ppr,
                        direction: Direction::Both,
                        edge_types: None,
                    },
                )
                .await?;
            push_step(
                run,
                events,
                Step {
                    name: "expand".into(),
                    ms: ms(t),
                    detail: format!(
                        "{} nodes, {} edges ({}, depth {}{})",
                        nodes.len(),
                        edges.len(),
                        if ppr { "ppr" } else { "bfs" },
                        params.depth,
                        if truncated { ", truncated" } else { "" }
                    ),
                },
            );
            (order_seeds_first(nodes, &seed_ids), edges)
        }
        None => {
            let mut nodes = Vec::new();
            for id in &seed_ids {
                if let Ok(node) = inputs.graph.get_node(*id).await {
                    nodes.push(node);
                }
            }
            (nodes, Vec::new())
        }
    };

    let t = Instant::now();
    build_context(run, &nodes, &edges, params.max_context_chars);
    push_step(
        run,
        events,
        Step {
            name: "context".into(),
            ms: ms(t),
            detail: format!(
                "{} chars, {} nodes{}",
                run.context_text.chars().count(),
                run.context_node_ids.len(),
                if run.context_truncated {
                    " (truncated)"
                } else {
                    ""
                }
            ),
        },
    );

    if params.retrieval_only {
        return Ok(());
    }

    let t = Instant::now();
    let request = ChatRequest {
        model: inputs.settings.chat_model.clone(),
        system: Some(LOCAL_SYSTEM_PROMPT.into()),
        messages: vec![Message::user(format!(
            "Context:\n{}\n\nQuestion: {}",
            run.context_text, inputs.question
        ))],
        tools: Vec::new(),
        max_tokens: params.max_tokens,
        temperature: Some(params.temperature),
    };
    let response = ask_model(&inputs.chat, &request, events).await?;
    run.llm_calls += 1;
    run.usage.add(&response.usage);
    run.answer = response.text();
    flag_empty_answer(run, &response);
    run.cited_ids = cited_ids_from_handles(&run.answer, &run.handles);
    push_step(
        run,
        events,
        Step {
            name: "generate".into(),
            ms: ms(t),
            detail: format!(
                "{} in / {} out tokens, {} citations",
                response.usage.input_tokens,
                response.usage.output_tokens,
                run.cited_ids.len()
            ),
        },
    );
    Ok(())
}

async fn run_global(
    inputs: &RunInputs<'_>,
    run: &mut RagRun,
    events: Option<&RunEvents>,
) -> Result<()> {
    let t = Instant::now();
    let answer = communities::global_answer(
        &inputs.graph,
        &inputs.chat,
        &inputs.settings.chat_model,
        &inputs.question,
        inputs.params.report_level,
        inputs.params.max_reports.clamp(1, 200),
        inputs.params.max_tokens,
    )
    .await?;
    push_step(
        run,
        events,
        Step {
            name: "map-reduce".into(),
            ms: ms(t),
            detail: format!(
                "{} reports, {} points kept, {} model calls",
                answer.reports_used,
                answer.partial_answers.len(),
                answer.llm_calls
            ),
        },
    );
    run.llm_calls += answer.llm_calls;
    run.usage.add(&answer.usage);
    run.context_text = serde_json::to_string_pretty(&answer.partial_answers).unwrap_or_default();
    run.answer = answer.answer;
    // Highlight the members of the communities the evidence came from.
    let mut ids = BTreeSet::new();
    for key in &answer.community_keys {
        if let Ok(members) = inputs.graph.community_members(key).await {
            ids.extend(members.into_iter().take(60).map(|id| id.to_string()));
        }
    }
    run.context_node_ids = ids
        .into_iter()
        .take(inputs.params.max_nodes.max(40) * 3)
        .collect();
    Ok(())
}

async fn run_agentic(
    inputs: &RunInputs<'_>,
    run: &mut RagRun,
    events: Option<&RunEvents>,
) -> Result<()> {
    let tools = GraphTools {
        graph: inputs.graph.clone(),
        embedder: inputs.embedder.clone(),
    };
    let mut specs = tool_specs();
    if let Some(hub) = inputs.mcp {
        specs.extend(hub.tool_specs(&inputs.params.mcp_servers).await);
    }
    let mut messages = vec![Message::user(inputs.question.clone())];
    let mut touched: BTreeSet<String> = BTreeSet::new();
    let rounds = inputs.params.max_tool_rounds.clamp(1, 20);
    for round in 0..=rounds {
        let t = Instant::now();
        let request = ChatRequest {
            model: inputs.settings.chat_model.clone(),
            system: Some(AGENT_SYSTEM_PROMPT.into()),
            messages: messages.clone(),
            // Last round: no tools, so the model has to answer.
            tools: if round == rounds {
                Vec::new()
            } else {
                specs.clone()
            },
            max_tokens: inputs.params.max_tokens,
            temperature: Some(inputs.params.temperature),
        };
        // Rounds with tools are not streamed (`chat_stream` falls back).
        let response = ask_model(&inputs.chat, &request, events).await?;
        run.llm_calls += 1;
        run.usage.add(&response.usage);
        let calls = response.tool_uses();
        push_step(
            run,
            events,
            Step {
                name: format!("model round {}", round + 1),
                ms: ms(t),
                detail: if calls.is_empty() {
                    "answer".into()
                } else {
                    calls
                        .iter()
                        .map(|(_, name, _)| name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                },
            },
        );
        if calls.is_empty() {
            run.answer = response.text();
            flag_empty_answer(run, &response);
            break;
        }
        messages.push(Message {
            role: Role::Assistant,
            blocks: response.blocks.clone(),
        });
        let mut results = Vec::new();
        for (id, name, arguments) in calls {
            let t = Instant::now();
            let outcome = if is_graph_tool(&name) {
                tools.call(&name, &arguments).await
            } else if let Some(hub) = inputs.mcp {
                hub.call(&name, &arguments).await
            } else {
                Err(anyhow!("unknown tool `{name}`"))
            };
            let (content, ok) = match outcome {
                Ok(value) => {
                    collect_ids(&value, &mut touched);
                    (truncate_chars(&value.to_string(), 20_000), true)
                }
                Err(err) => (format!("{err:#}"), false),
            };
            run.tool_calls.push(ToolCallRecord {
                name: name.clone(),
                arguments: arguments.clone(),
                ok,
                ms: ms(t),
                result_preview: truncate_chars(&content, 600),
            });
            results.push(Block::ToolResult {
                tool_use_id: id,
                content,
                is_error: !ok,
            });
        }
        messages.push(Message {
            role: Role::User,
            blocks: results,
        });
    }
    run.context_node_ids = touched.iter().take(300).cloned().collect();
    run.cited_ids = touched
        .iter()
        .filter(|id| run.answer.contains(id.as_str()))
        .cloned()
        .collect();
    run.context_text = serde_json::to_string_pretty(&run.tool_calls).unwrap_or_default();
    Ok(())
}

fn order_seeds_first(nodes: Vec<Node>, seeds: &[NodeId]) -> Vec<Node> {
    let rank: HashMap<NodeId, usize> = seeds.iter().enumerate().map(|(i, id)| (*id, i)).collect();
    let mut nodes = nodes;
    nodes.sort_by_key(|node| rank.get(&node.id).copied().unwrap_or(usize::MAX));
    nodes
}

pub fn build_context(run: &mut RagRun, nodes: &[Node], edges: &[Edge], max_chars: usize) {
    let mut text = String::from("Nodes:\n");
    let mut handle_of: HashMap<NodeId, String> = HashMap::new();
    for node in nodes {
        let handle = format!("n{}", handle_of.len() + 1);
        let line = format!(
            "[{handle}] ({}) {}\n",
            node.label,
            communities::describe_properties(&node.properties)
        );
        if text.chars().count() + line.chars().count() > max_chars {
            run.context_truncated = true;
            break;
        }
        text.push_str(&line);
        handle_of.insert(node.id, handle.clone());
        run.handles.insert(handle, node.id.to_string());
        run.context_node_ids.push(node.id.to_string());
    }
    let mut relations = String::new();
    for edge in edges {
        if let (Some(a), Some(b)) = (handle_of.get(&edge.source), handle_of.get(&edge.target)) {
            let line = format!("[{a}] -{}-> [{b}]\n", edge.edge_type);
            if text.chars().count() + relations.chars().count() + line.chars().count() > max_chars {
                run.context_truncated = true;
                break;
            }
            relations.push_str(&line);
            run.context_edges.push(ContextEdge {
                source: edge.source.to_string(),
                target: edge.target.to_string(),
                edge_type: edge.edge_type.clone(),
            });
        }
    }
    if !relations.is_empty() {
        text.push_str("\nRelations:\n");
        text.push_str(&relations);
    }
    run.context_text = text;
}

/// Node ids behind the `[n3]` handles cited in an answer, in first-cited order.
pub fn cited_ids_from_handles(answer: &str, handles: &HashMap<String, String>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    let bytes = answer.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'[' && i + 1 < bytes.len() && bytes[i + 1] == b'n' {
            let digits: String = answer[i + 2..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if !digits.is_empty() && answer[i + 2 + digits.len()..].starts_with(']') {
                let handle = format!("n{digits}");
                if let Some(id) = handles.get(&handle)
                    && seen.insert(id.clone())
                {
                    out.push(id.clone());
                }
            }
        }
        i += 1;
    }
    out
}

fn collect_ids(value: &Value, out: &mut BTreeSet<String>) {
    match value {
        Value::Object(map) => {
            for (key, inner) in map {
                if (key == "id" || key == "source" || key == "target")
                    && let Some(raw) = inner.as_str()
                    && raw.parse::<NodeId>().is_ok()
                {
                    out.insert(raw.to_string());
                }
                collect_ids(inner, out);
            }
        }
        Value::Array(items) => items.iter().for_each(|item| collect_ids(item, out)),
        _ => {}
    }
}

fn truncate_chars(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        text.to_string()
    } else {
        format!(
            "{}… [truncated]",
            text.chars().take(limit).collect::<String>()
        )
    }
}

fn ms(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

pub fn new_run_id() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("lab-{nanos:x}")
}

/// Summary line for the session timeline.
pub fn timeline_label(run: &RagRun) -> String {
    format!("lab: {} · {}", run.mode.label(), run.question)
}

/// Reasoning models (qwen3, deepseek-r1…) can spend the whole token budget
/// thinking and return no answer; say so instead of showing an empty reply.
fn flag_empty_answer(run: &mut RagRun, response: &ChatResponse) {
    if !run.answer.trim().is_empty() || run.error.is_some() {
        return;
    }
    run.error = Some(if response.stop_reason == "max_tokens" {
        format!(
            "the model stopped at the token limit ({}) before answering; reasoning models spend tokens thinking, raise max tokens",
            run.params.max_tokens
        )
    } else {
        "the model returned an empty answer".to_string()
    });
}

pub fn json_summary(run: &RagRun) -> Value {
    json!({
        "id": run.id,
        "mode": run.mode,
        "question": run.question,
        "created_at": run.created_at,
        "chat_model": run.settings.chat_model,
        "llm_calls": run.llm_calls,
        "usage": run.usage,
        "total_ms": run.total_ms,
        "error": run.error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn citations_map_handles_to_ids_once_in_order() {
        let handles = HashMap::from([
            ("n1".to_string(), "id-1".to_string()),
            ("n2".to_string(), "id-2".to_string()),
            ("n12".to_string(), "id-12".to_string()),
        ]);
        let cited = cited_ids_from_handles(
            "A [n2] and [n1], again [n2]; [n12] and [n99] and [nX]",
            &handles,
        );
        assert_eq!(cited, vec!["id-2", "id-1", "id-12"]);
    }

    #[test]
    fn collects_node_ids_from_tool_results() {
        let id = "0196f2a0-0000-7000-8000-000000000001";
        let mut out = BTreeSet::new();
        collect_ids(
            &json!({"nodes": [{"id": id, "label": "X"}], "edges": [{"source": id, "target": "not-an-id"}]}),
            &mut out,
        );
        assert_eq!(out.into_iter().collect::<Vec<_>>(), vec![id.to_string()]);
    }
}
