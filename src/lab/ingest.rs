//! Embedding ingest: turn any database into a lab dataset by embedding the
//! text of a label's nodes with the configured embeddings provider.

use std::time::Instant;

use anyhow::{Result, bail};
use nopaldb::{Graph, PropertyValue};
use serde::{Deserialize, Serialize};

use super::Stop;
use super::providers::ProviderClient;

#[derive(Debug, Clone, Deserialize)]
pub struct EmbedRequest {
    pub label: String,
    /// Properties whose text is embedded; all string properties when empty.
    #[serde(default)]
    pub properties: Vec<String>,
    pub provider: String,
    pub model: String,
    /// Tag stored with the vectors; defaults to `model`.
    #[serde(default)]
    pub db_model: Option<String>,
    #[serde(default = "default_batch")]
    pub batch_size: usize,
    #[serde(default = "default_limit")]
    pub limit: usize,
    /// Skip nodes that already have a vector for this model.
    #[serde(default = "default_true")]
    pub only_missing: bool,
    #[serde(default)]
    pub allow_remote: bool,
}

fn default_batch() -> usize {
    32
}
fn default_limit() -> usize {
    5_000
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize)]
pub struct EmbedOutcome {
    pub label: String,
    pub db_model: String,
    pub candidates: usize,
    pub embedded: usize,
    pub skipped_existing: usize,
    pub skipped_empty: usize,
    pub dimension: Option<usize>,
    pub input_tokens: u64,
    pub duration_ms: f64,
    /// Stopped before the end (the project was closed); what was embedded
    /// is kept.
    pub stopped: bool,
}

pub async fn embed_label(
    graph: &Graph,
    client: &ProviderClient,
    request: &EmbedRequest,
    stop: &Stop,
) -> Result<EmbedOutcome> {
    let started = Instant::now();
    let db_model = request
        .db_model
        .clone()
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| request.model.clone());
    let nodes = graph.get_nodes_by_label(&request.label).await?;
    if nodes.is_empty() {
        bail!("no nodes with label `{}`", request.label);
    }
    let mut outcome = EmbedOutcome {
        label: request.label.clone(),
        db_model: db_model.clone(),
        candidates: nodes.len(),
        embedded: 0,
        skipped_existing: 0,
        skipped_empty: 0,
        dimension: None,
        input_tokens: 0,
        duration_ms: 0.0,
        stopped: false,
    };
    let mut pending = Vec::new();
    for node in nodes.into_iter().take(request.limit.max(1)) {
        if stop.requested() {
            outcome.stopped = true;
            break;
        }
        if request.only_missing && graph.get_node_embedding(node.id, &db_model).await.is_ok() {
            outcome.skipped_existing += 1;
            continue;
        }
        let text = node_text(&node.label, &node.properties, &request.properties);
        if text.trim().is_empty() {
            outcome.skipped_empty += 1;
            continue;
        }
        pending.push((node.id, text));
    }
    for batch in pending.chunks(request.batch_size.clamp(1, 256)) {
        if outcome.stopped || stop.requested() {
            outcome.stopped = true;
            break;
        }
        let inputs: Vec<String> = batch.iter().map(|(_, text)| text.clone()).collect();
        let vectors = client.embed(&request.model, &inputs).await?;
        outcome.input_tokens += vectors.input_tokens;
        if outcome.dimension.is_none() {
            outcome.dimension = vectors.vectors.first().map(Vec::len);
        }
        let items = batch
            .iter()
            .map(|(id, _)| *id)
            .zip(vectors.vectors)
            .collect();
        outcome.embedded += graph.add_node_embeddings(&db_model, items).await?;
    }
    outcome.duration_ms = started.elapsed().as_secs_f64() * 1000.0;
    Ok(outcome)
}

/// Text embedded for a node: `Label. prop: value. …` with the chosen (or all
/// string) properties, sorted for stability.
pub fn node_text(
    label: &str,
    properties: &std::collections::HashMap<String, PropertyValue>,
    chosen: &[String],
) -> String {
    let mut keys: Vec<&String> = if chosen.is_empty() {
        properties
            .iter()
            .filter(|(_, v)| matches!(v, PropertyValue::String(_)))
            .map(|(k, _)| k)
            .collect()
    } else {
        chosen
            .iter()
            .filter(|k| properties.contains_key(*k))
            .collect()
    };
    keys.sort();
    let parts: Vec<String> = keys
        .into_iter()
        .filter_map(|key| {
            let value = match properties.get(key)? {
                PropertyValue::String(s) if !s.trim().is_empty() => s.clone(),
                PropertyValue::Null => return None,
                other => super::tools::pv_to_json(other).to_string(),
            };
            Some(format!("{key}: {value}"))
        })
        .collect();
    if parts.is_empty() {
        String::new()
    } else {
        format!("{label}. {}", parts.join(". "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn node_text_uses_string_properties_by_default() {
        let props = HashMap::from([
            ("name".to_string(), PropertyValue::String("Medici".into())),
            ("wealth".to_string(), PropertyValue::Int(103)),
            (
                "faction".to_string(),
                PropertyValue::String("Medici".into()),
            ),
        ]);
        assert_eq!(
            node_text("Family", &props, &[]),
            "Family. faction: Medici. name: Medici"
        );
        assert_eq!(
            node_text("Family", &props, &["wealth".into(), "name".into()]),
            "Family. name: Medici. wealth: 103"
        );
        assert_eq!(node_text("Family", &HashMap::new(), &[]), "");
    }
}
