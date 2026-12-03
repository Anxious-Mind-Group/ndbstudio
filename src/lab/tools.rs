//! Read-only graph tools shared by the lab's agentic mode and the in-process
//! MCP server (`/mcp`).
//!
//! The tool set follows the shape of `nopaldb-mcp` (Jose Antonio Mancilla and
//! Sergio Haro, MPL-2.0): schema, NQL, search, neighbourhood and node lookup.
//! The read-only rule for NQL mirrors that server's `--readonly` mode: only
//! `find` (plus `explain`/`profile` of a read, and `explain upsert`) passes,
//! and exports that write files are rejected. Unlike that server, a statement
//! that does not parse is rejected here instead of being passed through.

use std::collections::HashSet;

use anyhow::{Context, Result, anyhow, bail};
use nopaldb::query::nql::parser::ast::ExportFormat;
use nopaldb::{
    Direction, Edge, ExpandOptions, Graph, HybridFilter, HybridQuery, NQLStatement, Node, NodeId,
    NqlResult, PropertyValue, Rank,
};
use serde_json::{Map, Value, json};

use super::providers::ToolSpec;
use nopaldb::graph::communities::{
    COMMUNITY_LABEL, IN_COMMUNITY, PARENT_OF, REPORT_LABEL, SUMMARIZES,
};

/// Nodes and edges the lab itself writes (communities and their reports).
/// Retrieval skips them so they don't crowd out the user's data; the global
/// mode and the `community_reports` tool read them explicitly.
pub const LAB_LABELS: [&str; 2] = [COMMUNITY_LABEL, REPORT_LABEL];
pub const LAB_EDGE_TYPES: [&str; 3] = [IN_COMMUNITY, PARENT_OF, SUMMARIZES];

/// Hard caps so that one tool call cannot flood a model's context.
pub const MAX_ROWS: usize = 200;
pub const MAX_NEIGHBORHOOD_NODES: usize = 300;
pub const MAX_DEPTH: usize = 3;

/// Returns `Ok(())` when `nql` only reads.
pub fn ensure_read_only(nql: &str) -> Result<()> {
    let statement = nopaldb::parse(nql).map_err(|err| anyhow!("NQL does not parse: {err}"))?;
    if is_pure_read(&statement) {
        Ok(())
    } else {
        bail!(
            "only read statements are allowed here (find, explain, profile); writes, indexes and file exports are rejected"
        )
    }
}

fn is_pure_read(statement: &NQLStatement) -> bool {
    match statement {
        NQLStatement::Query(query) => query.export.as_ref().is_none_or(|export| {
            !matches!(export.format, ExportFormat::Parquet(_))
                && !export
                    .options
                    .keys()
                    .any(|key| key.eq_ignore_ascii_case("path"))
        }),
        NQLStatement::Explain(inner) if matches!(**inner, NQLStatement::Upsert(_)) => true,
        NQLStatement::Explain(inner) | NQLStatement::Profile(inner) => is_pure_read(inner),
        _ => false,
    }
}

pub fn pv_to_json(value: &PropertyValue) -> Value {
    match value {
        PropertyValue::Null => Value::Null,
        PropertyValue::Bool(b) => json!(b),
        PropertyValue::Int(i) => json!(i),
        PropertyValue::Float(f) => json!(f),
        PropertyValue::String(s) => json!(s),
        PropertyValue::Bytes(bytes) => json!(bytes),
        PropertyValue::List(items) => Value::Array(items.iter().map(pv_to_json).collect()),
        PropertyValue::Object(fields) => Value::Object(
            fields
                .iter()
                .map(|(k, v)| (k.clone(), pv_to_json(v)))
                .collect(),
        ),
    }
}

pub fn node_to_json(node: &Node) -> Value {
    let mut properties: Vec<_> = node.properties.iter().collect();
    properties.sort_by(|a, b| a.0.cmp(b.0));
    json!({
        "id": node.id.to_string(),
        "label": node.label,
        "properties": Value::Object(properties.into_iter().map(|(k, v)| (k.clone(), pv_to_json(v))).collect()),
    })
}

pub fn edge_to_json(edge: &Edge) -> Value {
    let mut properties: Vec<_> = edge.properties.iter().collect();
    properties.sort_by(|a, b| a.0.cmp(b.0));
    json!({
        "source": edge.source.to_string(),
        "target": edge.target.to_string(),
        "type": edge.edge_type,
        "properties": Value::Object(properties.into_iter().map(|(k, v)| (k.clone(), pv_to_json(v))).collect()),
    })
}

/// Optional query embedder for the `search` tool: the vector path is used
/// only when the lab run configured an embeddings provider.
#[derive(Clone)]
pub struct QueryEmbedder {
    pub client: super::providers::ProviderClient,
    /// Model name sent to the provider.
    pub provider_model: String,
    /// Model tag the vectors carry in the database.
    pub db_model: String,
}

impl QueryEmbedder {
    pub async fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        let batch = self
            .client
            .embed(&self.provider_model, &[text.to_string()])
            .await?;
        batch
            .vectors
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("embeddings provider returned no vector"))
    }
}

pub struct GraphTools {
    pub graph: Graph,
    pub embedder: Option<QueryEmbedder>,
}

pub fn tool_specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "schema_info".into(),
            description: "Graph schema: node labels with counts, edge types with counts, properties per label and the indexes (hash, btree, fulltext). Call this first.".into(),
            input_schema: json!({"type": "object", "properties": {}}),
        },
        ToolSpec {
            name: "nql_query".into(),
            description: "Run a read-only NQL query (NopalDB Query Language, not Cypher): `find <projections> from <pattern> [where …] [order by …] [limit n]`, e.g. `find n.name, pagerank(n) as pr from (n:Person) order by pr desc limit 10` or `find a.name, b.name from (a:Person)-[:KNOWS]->(b:Person)`. Writes are rejected. Returns at most 200 rows.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {"query": {"type": "string", "description": "NQL read statement"}},
                "required": ["query"]
            }),
        },
        ToolSpec {
            name: "search".into(),
            description: "Find the nodes most relevant to a text: full-text search, fused with vector similarity when embeddings are configured. Returns node ids with scores and properties.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "label": {"type": "string", "description": "optional node label filter"},
                    "k": {"type": "integer", "minimum": 1, "maximum": 50, "default": 8}
                },
                "required": ["text"]
            }),
        },
        ToolSpec {
            name: "neighborhood".into(),
            description: "Expand seed nodes to their neighbourhood (nodes and edges with properties). `rank`: `ppr` keeps the nodes most connected to the seeds (Personalized PageRank), `bfs` keeps the closest.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "node_ids": {"type": "array", "items": {"type": "string"}},
                    "depth": {"type": "integer", "minimum": 0, "maximum": 3, "default": 1},
                    "max_nodes": {"type": "integer", "minimum": 1, "maximum": 300, "default": 40},
                    "rank": {"type": "string", "enum": ["bfs", "ppr"], "default": "ppr"},
                    "direction": {"type": "string", "enum": ["out", "in", "both"], "default": "both"},
                    "edge_types": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["node_ids"]
            }),
        },
        ToolSpec {
            name: "get_node".into(),
            description: "Return one node (label and properties) by id.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"]
            }),
        },
        ToolSpec {
            name: "community_reports".into(),
            description: "List community reports (title, summary, rating) written by the lab's global indexing, best rated first. Useful for broad questions about the whole dataset.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "level": {"type": "integer", "minimum": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20}
                }
            }),
        },
    ]
}

pub fn is_graph_tool(name: &str) -> bool {
    tool_specs().iter().any(|spec| spec.name == name)
}

impl GraphTools {
    /// Runs a tool and returns its JSON result. Errors are returned as `Err`
    /// so callers can report them to the model as tool errors.
    pub async fn call(&self, name: &str, args: &Value) -> Result<Value> {
        match name {
            "schema_info" => self.schema_info().await,
            "nql_query" => {
                let query = str_arg(args, "query")?;
                self.nql_query(&query).await
            }
            "search" => {
                let text = str_arg(args, "text")?;
                let label = args
                    .get("label")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let k = usize_arg(args, "k", 8).clamp(1, 50);
                let hits = self.search(&text, label, k).await?;
                Ok(json!({ "hits": hits }))
            }
            "neighborhood" => {
                let ids = args
                    .get("node_ids")
                    .and_then(Value::as_array)
                    .ok_or_else(|| anyhow!("`node_ids` must be an array of ids"))?
                    .iter()
                    .filter_map(Value::as_str)
                    .map(parse_node_id)
                    .collect::<Result<Vec<_>>>()?;
                let options = NeighborhoodArgs {
                    depth: usize_arg(args, "depth", 1).min(MAX_DEPTH),
                    max_nodes: usize_arg(args, "max_nodes", 40).clamp(1, MAX_NEIGHBORHOOD_NODES),
                    ppr: args.get("rank").and_then(Value::as_str) != Some("bfs"),
                    direction: match args.get("direction").and_then(Value::as_str) {
                        Some("out") => Direction::Outgoing,
                        Some("in") => Direction::Incoming,
                        _ => Direction::Both,
                    },
                    edge_types: args
                        .get("edge_types")
                        .and_then(Value::as_array)
                        .map(|types| {
                            types
                                .iter()
                                .filter_map(Value::as_str)
                                .map(str::to_string)
                                .collect()
                        }),
                };
                let (nodes, edges, truncated) = self.neighborhood(&ids, &options).await?;
                Ok(json!({
                    "nodes": nodes.iter().map(node_to_json).collect::<Vec<_>>(),
                    "edges": edges.iter().map(edge_to_json).collect::<Vec<_>>(),
                    "truncated": truncated,
                }))
            }
            "get_node" => {
                let id = parse_node_id(&str_arg(args, "id")?)?;
                let node = self
                    .graph
                    .get_node(id)
                    .await
                    .with_context(|| format!("node {id} not found"))?;
                Ok(node_to_json(&node))
            }
            "community_reports" => {
                let level = args
                    .get("level")
                    .and_then(Value::as_u64)
                    .map(|l| l as usize);
                let limit = usize_arg(args, "limit", 20).clamp(1, 100);
                let reports = super::communities::list_reports(&self.graph, level, limit).await?;
                Ok(json!({ "reports": reports }))
            }
            other => bail!("unknown tool `{other}`"),
        }
    }

    pub async fn schema_info(&self) -> Result<Value> {
        let schema = self.graph.get_schema().await?;
        let mut labels: Vec<_> = schema
            .node_labels
            .iter()
            .map(|label| {
                let mut props: Vec<_> = schema
                    .node_properties
                    .get(label)
                    .map(|set| set.iter().cloned().collect())
                    .unwrap_or_default();
                props.sort();
                json!({
                    "label": label,
                    "count": schema.node_counts.get(label).copied().unwrap_or(0),
                    "properties": props,
                })
            })
            .collect();
        labels.sort_by(|a, b| a["label"].as_str().cmp(&b["label"].as_str()));
        let mut edge_types: Vec<_> = schema
            .edge_types
            .iter()
            .map(|edge_type| json!({ "type": edge_type, "count": schema.edge_counts.get(edge_type).copied().unwrap_or(0) }))
            .collect();
        edge_types.sort_by(|a, b| a["type"].as_str().cmp(&b["type"].as_str()));
        let indexes: Vec<_> = self
            .graph
            .list_indexes()
            .await
            .iter()
            .map(|index| {
                json!({
                    "name": index.name,
                    "label": index.label,
                    "property": index.property,
                    "type": format!("{:?}", index.index_type).to_lowercase(),
                })
            })
            .collect();
        Ok(json!({
            "total_nodes": schema.total_nodes,
            "total_edges": schema.total_edges,
            "labels": labels,
            "edge_types": edge_types,
            "indexes": indexes,
        }))
    }

    pub async fn nql_query(&self, query: &str) -> Result<Value> {
        ensure_read_only(query)?;
        match self.graph.execute_statement(query).await? {
            NqlResult::Query(result) => {
                let total = result.rows.len();
                let rows: Vec<Value> = result
                    .rows
                    .iter()
                    .take(MAX_ROWS)
                    .map(|row| {
                        Value::Object(
                            result
                                .columns
                                .iter()
                                .map(|column| {
                                    (
                                        column.clone(),
                                        row.values
                                            .get(column)
                                            .map(pv_to_json)
                                            .unwrap_or(Value::Null),
                                    )
                                })
                                .collect::<Map<_, _>>(),
                        )
                    })
                    .collect();
                Ok(json!({
                    "columns": result.columns,
                    "rows": rows,
                    "row_count": total,
                    "truncated": total > MAX_ROWS,
                }))
            }
            NqlResult::Explain(plan) => Ok(json!({ "plan": plan })),
            NqlResult::Profile(profile) => Ok(json!({
                "plan": profile.plan,
                "execution_ms": profile.execution_ms,
                "rows_returned": profile.rows_returned,
            })),
            NqlResult::Export {
                format,
                data,
                rows_exported,
            } => Ok(json!({
                "format": format,
                "rows_exported": rows_exported,
                "data": data,
            })),
            _ => bail!("statement did not return rows"),
        }
    }

    /// Full-text search, fused with vector search when an embedder is set.
    pub async fn search(&self, text: &str, label: Option<String>, k: usize) -> Result<Vec<Value>> {
        let hits = self.search_hits(text, label, k, true, true).await?;
        let mut out = Vec::new();
        for hit in hits {
            let node = self.graph.get_node(hit.node_id).await.ok();
            out.push(json!({
                "id": hit.node_id.to_string(),
                "score": hit.score,
                "text_rank": hit.text_rank,
                "vector_rank": hit.vector_rank,
                "node": node.as_ref().map(node_to_json),
            }));
        }
        Ok(out)
    }

    pub async fn search_hits(
        &self,
        text: &str,
        label: Option<String>,
        k: usize,
        use_text: bool,
        use_vector: bool,
    ) -> Result<Vec<nopaldb::HybridHit>> {
        let mut query = HybridQuery::new();
        query.k = k;
        if use_text && self.has_fulltext_index().await {
            query.text = Some(text.to_string());
        }
        if use_vector && let Some(embedder) = &self.embedder {
            let vector = embedder.embed_one(text).await?;
            query.vector = Some((vector, embedder.db_model.clone()));
        }
        if query.text.is_none() && query.vector.is_none() {
            bail!(
                "nothing to search with: the database has no full-text index and no embeddings model is configured. \
                 Create one with `create index on <Label>(<property>) type fulltext`, or embed nodes from the Lab tab"
            );
        }
        let label = label.filter(|l| !l.is_empty());
        if let Some(label) = label.clone() {
            query.filter = Some(HybridFilter {
                label: Some(label),
                props: Vec::new(),
            });
        } else {
            // Report summaries carry vectors with the same model tag; ask for
            // more and drop lab nodes afterwards.
            query.k = k.saturating_mul(2).saturating_add(8);
        }
        let hits = self.graph.search_hybrid(query).await?;
        if label.is_some() {
            return Ok(hits);
        }
        let mut kept = Vec::with_capacity(k);
        for hit in hits {
            if kept.len() == k {
                break;
            }
            let is_lab = match self.graph.get_node(hit.node_id).await {
                Ok(node) => LAB_LABELS.contains(&node.label.as_str()),
                Err(_) => true,
            };
            if !is_lab {
                kept.push(hit);
            }
        }
        Ok(kept)
    }

    pub async fn has_fulltext_index(&self) -> bool {
        self.graph
            .list_indexes()
            .await
            .iter()
            .any(|index| format!("{:?}", index.index_type).eq_ignore_ascii_case("fulltext"))
    }

    pub async fn neighborhood(
        &self,
        seeds: &[NodeId],
        args: &NeighborhoodArgs,
    ) -> Result<(Vec<Node>, Vec<Edge>, bool)> {
        let schema = self.graph.get_schema().await?;
        let labels: Vec<String> = schema
            .node_labels
            .iter()
            .filter(|l| !LAB_LABELS.contains(&l.as_str()))
            .cloned()
            .collect();
        let edge_types = args.edge_types.clone().unwrap_or_else(|| {
            schema
                .edge_types
                .iter()
                .filter(|t| !LAB_EDGE_TYPES.contains(&t.as_str()))
                .cloned()
                .collect()
        });
        let options = ExpandOptions {
            direction: args.direction,
            edge_types: Some(edge_types),
            labels: Some(labels),
            max_nodes: args.max_nodes,
            rank: if args.ppr { Rank::ppr() } else { Rank::Bfs },
            ..Default::default()
        };
        let neighborhood = self.graph.neighborhood(seeds, args.depth, &options).await?;
        let visible: HashSet<NodeId> = neighborhood.nodes.iter().map(|n| n.id).collect();
        let edges = neighborhood
            .edges
            .into_iter()
            .filter(|edge| visible.contains(&edge.source) && visible.contains(&edge.target))
            .collect();
        Ok((neighborhood.nodes, edges, neighborhood.truncated))
    }
}

#[derive(Debug, Clone)]
pub struct NeighborhoodArgs {
    pub depth: usize,
    pub max_nodes: usize,
    pub ppr: bool,
    pub direction: Direction,
    pub edge_types: Option<Vec<String>>,
}

pub fn parse_node_id(raw: &str) -> Result<NodeId> {
    raw.trim()
        .parse::<NodeId>()
        .map_err(|_| anyhow!("`{raw}` is not a node id"))
}

fn str_arg(args: &Value, name: &str) -> Result<String> {
    args.get(name)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| anyhow!("missing string argument `{name}`"))
}

fn usize_arg(args: &Value, name: &str, default: usize) -> usize {
    args.get(name)
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_only_accepts_reads() {
        for nql in [
            "find n from (n)",
            "find n.name from (n:Person) where n.age > 3 limit 5",
            "explain find n from (n)",
            "profile find n from (n)",
            "explain upsert (p:Person {email: \"a@b.c\"})",
        ] {
            assert!(ensure_read_only(nql).is_ok(), "{nql}");
        }
    }

    #[test]
    fn read_only_rejects_writes_indexes_and_garbage() {
        for nql in [
            "add (n:Person {name: \"x\"})",
            "update (n:Person) set n.name = \"y\"",
            "delete (n:Person)",
            "upsert (p:Person {email: \"a@b.c\"})",
            "create index on Person(name)",
            "create unique index on Person(email)",
            "drop index on Person(name)",
            "explain add (n:Person {name: \"x\"})",
            "this is not nql",
        ] {
            assert!(ensure_read_only(nql).is_err(), "{nql}");
        }
    }

    #[test]
    fn property_values_become_plain_json() {
        let value = PropertyValue::Object(vec![
            (
                "a".into(),
                PropertyValue::List(vec![PropertyValue::Int(1), PropertyValue::Null]),
            ),
            ("b".into(), PropertyValue::Float(1.5)),
        ]);
        assert_eq!(pv_to_json(&value), json!({"a": [1, null], "b": 1.5}));
    }

    #[test]
    fn every_tool_has_an_object_schema() {
        for spec in tool_specs() {
            assert_eq!(spec.input_schema["type"], "object", "{}", spec.name);
        }
    }
}
