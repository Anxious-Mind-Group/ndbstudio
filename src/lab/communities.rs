//! Global GraphRAG: hierarchical communities, model-written reports and
//! map-reduce answers over them.
//!
//! The pattern follows Edge et al., *From Local to Global: A Graph RAG
//! Approach to Query-Focused Summarization* (arXiv:2404.16130). The storage
//! convention (`:Community`, `:Report`, `source_version`, stale detection) is
//! NopalDB's own (`graph/communities.rs`, #190/#191); the engine never calls a
//! model, so report writing and the map-reduce live here. Prompts are written
//! for this project.

use std::collections::{BTreeSet, HashMap};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use nopaldb::algorithms::{LeidenCommunity, LeidenConfig, LeidenHierarchyOptions};
use nopaldb::graph::communities::{
    COMMUNITY_LABEL, CommunityMaterializeOptions, CommunityReport, IN_COMMUNITY, PARENT_OF,
    REPORT_LABEL, ReportStatus, SUMMARIZES,
};
use nopaldb::{Direction, ExpandOptions, Graph, NqlResult, Rank};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::Stop;
use super::providers::{ChatRequest, Message, ProviderClient, Usage};
use super::tools::{QueryEmbedder, pv_to_json};

pub const DEFAULT_PARTITION: &str = "ndbstudio_lab";
const MEMBERS_IN_PROMPT: usize = 40;
const REPORTS_PER_MAP_CALL: usize = 8;

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct BuildOptions {
    pub max_cluster_size: usize,
    pub max_levels: usize,
    pub gamma: f64,
}

impl Default for BuildOptions {
    fn default() -> Self {
        BuildOptions {
            max_cluster_size: 10,
            max_levels: 4,
            gamma: 0.1,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BuildOutcome {
    pub levels: usize,
    pub communities: usize,
    pub created: usize,
    pub updated: usize,
    pub deleted: usize,
    pub unchanged: bool,
    pub duration_ms: f64,
}

/// Detects a Leiden hierarchy over the user's data (lab nodes excluded) and
/// persists it with stable keys.
pub async fn build(graph: &Graph, options: &BuildOptions) -> Result<BuildOutcome> {
    let started = Instant::now();
    let schema = graph.get_schema().await?;
    let labels: Vec<String> = schema
        .node_labels
        .iter()
        .filter(|label| label.as_str() != COMMUNITY_LABEL && label.as_str() != REPORT_LABEL)
        .cloned()
        .collect();
    let edge_types: Vec<String> = schema
        .edge_types
        .iter()
        .filter(|t| ![IN_COMMUNITY, PARENT_OF, SUMMARIZES].contains(&t.as_str()))
        .cloned()
        .collect();
    if labels.is_empty() || edge_types.is_empty() {
        bail!("communities need nodes connected by edges; this database has none to cluster");
    }
    let detector = LeidenCommunity::new(LeidenConfig {
        gamma: options.gamma,
        labels: Some(labels),
        edge_types: Some(edge_types),
        ..LeidenConfig::default()
    });
    let hierarchy = detector
        .detect_hierarchy(
            graph,
            &LeidenHierarchyOptions {
                max_cluster_size: options.max_cluster_size.max(2),
                max_levels: options.max_levels.clamp(1, 8),
                ..LeidenHierarchyOptions::default()
            },
        )
        .await?;
    let report = graph
        .materialize_communities(
            &hierarchy.levels,
            &CommunityMaterializeOptions {
                partition: DEFAULT_PARTITION.to_string(),
                ..Default::default()
            },
        )
        .await?;
    Ok(BuildOutcome {
        levels: hierarchy.levels.len(),
        communities: report.communities,
        created: report.created,
        updated: report.updated,
        deleted: report.deleted,
        unchanged: report.is_unchanged(),
        duration_ms: started.elapsed().as_secs_f64() * 1000.0,
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct ReportStatusSummary {
    pub missing: usize,
    pub stale: usize,
    pub orphan: usize,
    pub levels: Vec<usize>,
}

pub async fn status(graph: &Graph) -> Result<ReportStatusSummary> {
    let entries = graph.stale_reports(DEFAULT_PARTITION, None).await?;
    let mut summary = ReportStatusSummary {
        missing: 0,
        stale: 0,
        orphan: 0,
        levels: Vec::new(),
    };
    let mut levels = BTreeSet::new();
    for entry in &entries {
        levels.insert(entry.level);
        match entry.status {
            ReportStatus::Missing => summary.missing += 1,
            ReportStatus::Stale => summary.stale += 1,
            ReportStatus::Orphan => summary.orphan += 1,
        }
    }
    summary.levels = levels.into_iter().collect();
    Ok(summary)
}

#[derive(Debug, Clone, Serialize)]
pub struct ReportsOutcome {
    pub written: usize,
    pub failed: Vec<String>,
    pub remaining: usize,
    pub usage: Usage,
    pub llm_calls: usize,
    pub duration_ms: f64,
    /// Stopped before the end (the project was closed); written reports
    /// are kept.
    pub stopped: bool,
}

/// Writes reports for communities that have none or whose content changed,
/// up to `limit` per call (each one is a model call).
pub async fn write_reports(
    graph: &Graph,
    chat: &ProviderClient,
    model: &str,
    level: Option<usize>,
    limit: usize,
    embedder: Option<&QueryEmbedder>,
    stop: &Stop,
) -> Result<ReportsOutcome> {
    let started = Instant::now();
    let pending: Vec<_> = graph
        .stale_reports(DEFAULT_PARTITION, level)
        .await?
        .into_iter()
        .filter(|entry| matches!(entry.status, ReportStatus::Missing | ReportStatus::Stale))
        .collect();
    let mut outcome = ReportsOutcome {
        written: 0,
        failed: Vec::new(),
        remaining: pending.len().saturating_sub(limit),
        usage: Usage::default(),
        llm_calls: 0,
        duration_ms: 0.0,
        stopped: false,
    };
    for entry in pending.into_iter().take(limit) {
        if stop.requested() {
            outcome.stopped = true;
            break;
        }
        match write_one_report(
            graph,
            chat,
            model,
            &entry.community_key,
            entry.level,
            embedder,
        )
        .await
        {
            Ok(usage) => {
                outcome.written += 1;
                outcome.usage.add(&usage);
                outcome.llm_calls += 1;
            }
            Err(err) => outcome
                .failed
                .push(format!("{}: {err:#}", entry.community_key)),
        }
    }
    outcome.duration_ms = started.elapsed().as_secs_f64() * 1000.0;
    Ok(outcome)
}

async fn write_one_report(
    graph: &Graph,
    chat: &ProviderClient,
    model: &str,
    key: &str,
    level: usize,
    embedder: Option<&QueryEmbedder>,
) -> Result<Usage> {
    let members = graph.community_members(key).await?;
    let sample: Vec<_> = members.iter().copied().take(MEMBERS_IN_PROMPT).collect();
    let neighborhood = graph
        .neighborhood(
            &sample,
            1,
            &ExpandOptions {
                direction: Direction::Both,
                max_nodes: sample.len().max(1) * 4,
                rank: Rank::Bfs,
                ..Default::default()
            },
        )
        .await?;
    let member_set: BTreeSet<_> = sample.iter().copied().collect();
    let mut handles = HashMap::new();
    let mut lines = Vec::new();
    for node in neighborhood
        .nodes
        .iter()
        .filter(|n| member_set.contains(&n.id))
    {
        let handle = format!("m{}", handles.len() + 1);
        handles.insert(node.id, handle.clone());
        lines.push(format!(
            "[{handle}] ({}) {}",
            node.label,
            describe_properties(&node.properties)
        ));
    }
    let mut relations = Vec::new();
    for edge in &neighborhood.edges {
        if let (Some(a), Some(b)) = (handles.get(&edge.source), handles.get(&edge.target)) {
            relations.push(format!("[{a}] -{}-> [{b}]", edge.edge_type));
        }
    }
    let prompt = format!(
        "Community `{key}` (level {level}) has {} members; {} are listed.\n\nMembers:\n{}\n\nRelations inside the community:\n{}\n\n\
         Write a report on this community as JSON with exactly these keys:\n\
         {{\"title\": short name for the community, \"summary\": 3-6 sentences on who or what is in it, how they relate and why it matters, \"rating\": importance from 0 to 10}}\n\
         Use only the facts above. Reply with the JSON object only.",
        members.len(),
        lines.len(),
        lines.join("\n"),
        if relations.is_empty() {
            "(none listed)".to_string()
        } else {
            relations.join("\n")
        },
    );
    let response = chat
        .chat(&ChatRequest {
            model: model.to_string(),
            system: Some("You summarize communities of a knowledge graph for later retrieval. You answer with one JSON object.".into()),
            messages: vec![Message::user(prompt)],
            tools: Vec::new(),
            max_tokens: 700,
            temperature: Some(0.0),
        })
        .await?;
    let parsed = extract_json_object(&response.text())
        .ok_or_else(|| anyhow!("the model did not return a JSON object"))?;
    let title = parsed
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or(key)
        .trim()
        .to_string();
    let summary = parsed
        .get("summary")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("report without `summary`"))?
        .trim()
        .to_string();
    let rating = parsed
        .get("rating")
        .and_then(|r| {
            r.as_f64()
                .or_else(|| r.as_str().and_then(|s| s.parse().ok()))
        })
        .map(|r| r.clamp(0.0, 10.0));
    let embedding = match embedder {
        Some(embedder) => Some((
            embedder.embed_one(&format!("{title}. {summary}")).await?,
            embedder.db_model.clone(),
        )),
        None => None,
    };
    graph
        .upsert_community_report(
            key,
            CommunityReport {
                title,
                summary,
                rating,
                embedding,
            },
        )
        .await
        .context("failed to store the report")?;
    Ok(response.usage)
}

/// Reports stored in the graph, best rated first.
pub async fn list_reports(graph: &Graph, level: Option<usize>, limit: usize) -> Result<Vec<Value>> {
    let filter = level
        .map(|l| format!(" where r.level = {l}"))
        .unwrap_or_default();
    let query = format!(
        "find r.community_key, r.level, r.title, r.summary, r.rating from (r:{REPORT_LABEL}){filter} order by r.rating desc limit {limit}"
    );
    match graph.execute_statement(&query).await {
        Ok(NqlResult::Query(result)) => Ok(result
            .rows
            .iter()
            .map(|row| {
                json!({
                    "community_key": row.values.get("r.community_key").map(pv_to_json),
                    "level": row.values.get("r.level").map(pv_to_json),
                    "title": row.values.get("r.title").map(pv_to_json),
                    "summary": row.values.get("r.summary").map(pv_to_json),
                    "rating": row.values.get("r.rating").map(pv_to_json),
                })
            })
            .collect()),
        Ok(_) => Ok(Vec::new()),
        // No `Report` label yet: nothing has been indexed.
        Err(_) => Ok(Vec::new()),
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct GlobalAnswer {
    pub answer: String,
    pub reports_used: usize,
    pub partial_answers: Vec<Value>,
    pub community_keys: Vec<String>,
    pub usage: Usage,
    pub llm_calls: usize,
}

/// Map-reduce over community reports: each batch of reports yields scored key
/// points; the best points are combined into the final answer.
pub async fn global_answer(
    graph: &Graph,
    chat: &ProviderClient,
    model: &str,
    question: &str,
    level: Option<usize>,
    max_reports: usize,
    max_tokens: u32,
) -> Result<GlobalAnswer> {
    let reports = list_reports(graph, level, max_reports).await?;
    if reports.is_empty() {
        bail!(
            "no community reports yet: build communities and write their reports from the Lab tab first"
        );
    }
    let mut usage = Usage::default();
    let mut llm_calls = 0;
    let mut points: Vec<Value> = Vec::new();
    for batch in reports.chunks(REPORTS_PER_MAP_CALL) {
        let listing = batch
            .iter()
            .map(|r| {
                format!(
                    "[{}] {} — {}",
                    r["community_key"].as_str().unwrap_or("?"),
                    r["title"].as_str().unwrap_or(""),
                    r["summary"].as_str().unwrap_or("")
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        let response = chat
            .chat(&ChatRequest {
                model: model.to_string(),
                system: Some("You extract evidence from community reports of a knowledge graph. You answer with one JSON object.".into()),
                messages: vec![Message::user(format!(
                    "Question: {question}\n\nCommunity reports:\n{listing}\n\n\
                     List the points from these reports that help answer the question, as JSON:\n\
                     {{\"points\": [{{\"description\": one point, \"score\": usefulness 0-100, \"communities\": [report keys]}}]}}\n\
                     Return {{\"points\": []}} if nothing helps. JSON only."
                ))],
                tools: Vec::new(),
                max_tokens: 900,
                temperature: Some(0.0),
            })
            .await?;
        usage.add(&response.usage);
        llm_calls += 1;
        if let Some(parsed) = extract_json_object(&response.text())
            && let Some(items) = parsed.get("points").and_then(Value::as_array)
        {
            points.extend(items.iter().cloned());
        }
    }
    points.retain(|p| p.get("score").and_then(Value::as_f64).unwrap_or(0.0) > 0.0);
    points.sort_by(|a, b| {
        let score = |v: &Value| v.get("score").and_then(Value::as_f64).unwrap_or(0.0);
        score(b)
            .partial_cmp(&score(a))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    points.truncate(30);
    let community_keys: Vec<String> = points
        .iter()
        .filter_map(|p| p.get("communities").and_then(Value::as_array))
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let evidence = if points.is_empty() {
        "(no report was relevant)".to_string()
    } else {
        points
            .iter()
            .map(|p| {
                format!(
                    "- ({}) {}",
                    p.get("score").and_then(Value::as_f64).unwrap_or(0.0),
                    p.get("description").and_then(Value::as_str).unwrap_or("")
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let response = chat
        .chat(&ChatRequest {
            model: model.to_string(),
            system: Some("You answer questions about a knowledge graph from evidence extracted from its community reports. If the evidence is not enough, say what is missing.".into()),
            messages: vec![Message::user(format!(
                "Question: {question}\n\nEvidence (usefulness score in parentheses):\n{evidence}\n\nAnswer the question."
            ))],
            tools: Vec::new(),
            max_tokens,
            temperature: Some(0.0),
        })
        .await?;
    usage.add(&response.usage);
    llm_calls += 1;
    Ok(GlobalAnswer {
        answer: response.text(),
        reports_used: reports.len(),
        partial_answers: points,
        community_keys,
        usage,
        llm_calls,
    })
}

pub fn describe_properties(properties: &HashMap<String, nopaldb::PropertyValue>) -> String {
    let mut pairs: Vec<_> = properties.iter().collect();
    pairs.sort_by(|a, b| a.0.cmp(b.0));
    pairs
        .into_iter()
        .map(|(key, value)| {
            let rendered = match value {
                nopaldb::PropertyValue::String(s) => s.clone(),
                other => pv_to_json(other).to_string(),
            };
            let rendered: String = if rendered.chars().count() > 300 {
                format!("{}…", rendered.chars().take(300).collect::<String>())
            } else {
                rendered
            };
            format!("{key}: {rendered}")
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// First JSON object in a model reply (models often wrap it in prose or a
/// code fence).
pub fn extract_json_object(text: &str) -> Option<Value> {
    let bytes = text.as_bytes();
    let mut start = None;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_string {
            match b {
                _ if escaped => escaped = false,
                b'\\' => escaped = true,
                b'"' => in_string = false,
                _ => {}
            }
            continue;
        }
        match b {
            b'"' if start.is_some() => in_string = true,
            b'{' => {
                if start.is_none() {
                    start = Some(i);
                }
                depth += 1;
            }
            b'}' if start.is_some() => {
                depth -= 1;
                if depth == 0 {
                    let candidate = &text[start.unwrap()..=i];
                    if let Ok(value) = serde_json::from_str::<Value>(candidate) {
                        return Some(value);
                    }
                    start = None;
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_json_from_fenced_or_chatty_replies() {
        assert_eq!(
            extract_json_object("Sure!\n```json\n{\"title\": \"A {b}\", \"rating\": 7}\n```"),
            Some(json!({"title": "A {b}", "rating": 7}))
        );
        assert_eq!(extract_json_object("no json here"), None);
        assert_eq!(
            extract_json_object("{broken} then {\"ok\": true}"),
            Some(json!({"ok": true}))
        );
    }
}
