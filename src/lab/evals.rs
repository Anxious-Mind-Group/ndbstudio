//! Evaluation sets: saved questions with the nodes a good retrieval should
//! reach (anchors) and, optionally, words a good answer should contain. A
//! report runs every question in several modes and scores each run, so
//! retrieval strategies can be compared on more than one question.
//!
//! Sets live per database in `~/.ndstudio/lab_evals/<key>.json`; each keeps
//! its newest `MAX_REPORTS` reports.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use nopaldb::Graph;
use serde::{Deserialize, Serialize};

use super::rag::{RagMode, RagParams, RagRun};

const MAX_REPORTS: usize = 10;
const MAX_QUESTIONS: usize = 200;
const ANSWER_PREVIEW_CHARS: usize = 280;

/// A node the retrieval should reach, by name. A name can match several
/// nodes (duplicates in the data); reaching any of them counts.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Anchor {
    pub name: String,
    pub ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EvalQuestion {
    pub question: String,
    #[serde(default)]
    pub anchors: Vec<Anchor>,
    /// Words or short phrases a good answer contains (case-insensitive).
    #[serde(default)]
    pub expected: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalSet {
    pub id: String,
    pub name: String,
    pub db_path: String,
    pub created_at: String,
    pub updated_at: String,
    pub questions: Vec<EvalQuestion>,
    #[serde(default)]
    pub reports: Vec<EvalReport>,
}

/// How one run did on one question.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalCell {
    pub question: usize,
    pub mode: RagMode,
    /// Share of anchors among the seeds; `None` when the question has no
    /// anchors or the mode has no seeds (global, agentic).
    pub seed_recall: Option<f64>,
    /// Share of anchors among the nodes sent to the model.
    pub context_recall: Option<f64>,
    /// Share of anchors the answer cites; `None` without an answer.
    pub cited_recall: Option<f64>,
    /// Share of expected words found in the answer; `None` without
    /// expected words or without an answer.
    pub keyword_recall: Option<f64>,
    pub missed_anchors: Vec<String>,
    pub missed_keywords: Vec<String>,
    pub ms: f64,
    pub llm_calls: usize,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub answer_preview: String,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
    pub id: String,
    pub created_at: String,
    pub modes: Vec<RagMode>,
    pub chat_model: String,
    pub embed_model: Option<String>,
    pub retrieval_only: bool,
    pub params: RagParams,
    pub cells: Vec<EvalCell>,
}

/// Means per mode over the questions where each metric applies.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModeSummary {
    pub mode: RagMode,
    pub runs: usize,
    pub errors: usize,
    pub seed_recall: Option<f64>,
    pub context_recall: Option<f64>,
    pub cited_recall: Option<f64>,
    pub keyword_recall: Option<f64>,
    pub mean_ms: f64,
    pub tokens: u64,
}

fn ratio(hit: usize, total: usize) -> Option<f64> {
    (total > 0).then(|| hit as f64 / total as f64)
}

fn mean(values: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    let values: Vec<f64> = values.flatten().collect();
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

/// Scores one run against its question.
pub fn score(index: usize, question: &EvalQuestion, run: &RagRun) -> EvalCell {
    let seeds: HashSet<&str> = run.seeds.iter().map(|s| s.id.as_str()).collect();
    let context: HashSet<&str> = run.context_node_ids.iter().map(String::as_str).collect();
    let cited: HashSet<&str> = run.cited_ids.iter().map(String::as_str).collect();
    let reaches = |set: &HashSet<&str>, anchor: &Anchor| {
        anchor.ids.iter().any(|id| set.contains(id.as_str()))
    };
    let anchors = question.anchors.len();
    let count = |set: &HashSet<&str>| question.anchors.iter().filter(|a| reaches(set, a)).count();

    let has_answer = run.error.is_none() && run.llm_calls > 0 && !run.answer.trim().is_empty();
    let answer = run.answer.to_lowercase();
    let missed_keywords: Vec<String> = question
        .expected
        .iter()
        .filter(|word| !answer.contains(&word.to_lowercase()))
        .cloned()
        .collect();
    EvalCell {
        question: index,
        mode: run.mode,
        seed_recall: if run.mode.is_local() {
            ratio(count(&seeds), anchors)
        } else {
            None
        },
        context_recall: ratio(count(&context), anchors),
        cited_recall: if has_answer {
            ratio(count(&cited), anchors)
        } else {
            None
        },
        keyword_recall: if has_answer {
            ratio(
                question.expected.len() - missed_keywords.len(),
                question.expected.len(),
            )
        } else {
            None
        },
        missed_anchors: question
            .anchors
            .iter()
            .filter(|a| !reaches(&context, a))
            .map(|a| a.name.clone())
            .collect(),
        missed_keywords: if has_answer {
            missed_keywords
        } else {
            Vec::new()
        },
        ms: run.total_ms,
        llm_calls: run.llm_calls,
        input_tokens: run.usage.input_tokens,
        output_tokens: run.usage.output_tokens,
        answer_preview: run.answer.chars().take(ANSWER_PREVIEW_CHARS).collect(),
        error: run.error.clone(),
    }
}

pub fn summarize(report: &EvalReport) -> Vec<ModeSummary> {
    report
        .modes
        .iter()
        .map(|&mode| {
            let cells: Vec<&EvalCell> = report.cells.iter().filter(|c| c.mode == mode).collect();
            ModeSummary {
                mode,
                runs: cells.len(),
                errors: cells.iter().filter(|c| c.error.is_some()).count(),
                seed_recall: mean(cells.iter().map(|c| c.seed_recall)),
                context_recall: mean(cells.iter().map(|c| c.context_recall)),
                cited_recall: mean(cells.iter().map(|c| c.cited_recall)),
                keyword_recall: mean(cells.iter().map(|c| c.keyword_recall)),
                mean_ms: if cells.is_empty() {
                    0.0
                } else {
                    cells.iter().map(|c| c.ms).sum::<f64>() / cells.len() as f64
                },
                tokens: cells.iter().map(|c| c.input_tokens + c.output_tokens).sum(),
            }
        })
        .collect()
}

/// Turns names (or node ids) into anchors. Names match the node's display
/// name (`name`, `title`…) without regard to case. Returns the names that
/// matched nothing separately.
pub async fn resolve_anchors(
    graph: &Graph,
    names: &[String],
) -> Result<(Vec<Anchor>, Vec<String>)> {
    let nodes = graph.get_all_nodes().await?;
    let mut by_name: HashMap<String, Vec<String>> = HashMap::new();
    let mut ids: HashSet<String> = HashSet::new();
    for node in &nodes {
        let id = node.id.to_string();
        by_name
            .entry(crate::workbench::preferred_node_display_label(node).to_lowercase())
            .or_default()
            .push(id.clone());
        ids.insert(id);
    }
    let mut anchors = Vec::new();
    let mut unresolved = Vec::new();
    for name in names.iter().map(|n| n.trim()).filter(|n| !n.is_empty()) {
        if ids.contains(name) {
            let label = nodes
                .iter()
                .find(|n| n.id.to_string() == name)
                .map(crate::workbench::preferred_node_display_label)
                .unwrap_or_else(|| name.to_string());
            anchors.push(Anchor {
                name: label,
                ids: vec![name.to_string()],
            });
        } else if let Some(found) = by_name.get(&name.to_lowercase()) {
            anchors.push(Anchor {
                name: name.to_string(),
                ids: found.clone(),
            });
        } else {
            unresolved.push(name.to_string());
        }
    }
    Ok((anchors, unresolved))
}

pub struct EvalStore {
    dir: PathBuf,
}

impl EvalStore {
    pub fn new(dir: PathBuf) -> Self {
        EvalStore { dir }
    }

    pub fn default_dir() -> Result<PathBuf> {
        let home = std::env::var("HOME").context("HOME is not set")?;
        Ok(PathBuf::from(home).join(".ndstudio").join("lab_evals"))
    }

    fn file(&self, db_path: &str) -> PathBuf {
        self.dir.join(format!(
            "{}.json",
            crate::workbench::session_file_key(db_path)
        ))
    }

    pub fn list(&self, db_path: &str) -> Result<Vec<EvalSet>> {
        let path = self.file(db_path);
        if !path.exists() {
            return Ok(Vec::new());
        }
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("cannot read {}", path.display()))?;
        serde_json::from_str(&raw)
            .with_context(|| format!("{} is not a valid evaluation file", path.display()))
    }

    fn write(&self, db_path: &str, sets: &[EvalSet]) -> Result<()> {
        std::fs::create_dir_all(&self.dir)
            .with_context(|| format!("cannot create {}", self.dir.display()))?;
        let path = self.file(db_path);
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(sets)?)?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    }

    pub fn get(&self, db_path: &str, id: &str) -> Result<Option<EvalSet>> {
        Ok(self.list(db_path)?.into_iter().find(|s| s.id == id))
    }

    /// Finds a set by id or, failing that, by name (case-insensitive).
    pub fn find(&self, db_path: &str, id_or_name: &str) -> Result<Option<EvalSet>> {
        let sets = self.list(db_path)?;
        Ok(sets
            .iter()
            .find(|s| s.id == id_or_name)
            .or_else(|| {
                sets.iter()
                    .find(|s| s.name.eq_ignore_ascii_case(id_or_name))
            })
            .cloned())
    }

    /// Creates or replaces a set (reports are kept when the questions change).
    pub fn save(&self, mut set: EvalSet) -> Result<EvalSet> {
        set.name = set.name.trim().to_string();
        if set.name.is_empty() {
            bail!("the evaluation set needs a name");
        }
        set.questions.retain(|q| !q.question.trim().is_empty());
        if set.questions.len() > MAX_QUESTIONS {
            bail!("an evaluation set holds at most {MAX_QUESTIONS} questions");
        }
        let mut sets = self.list(&set.db_path)?;
        if sets
            .iter()
            .any(|s| s.id != set.id && s.name.eq_ignore_ascii_case(&set.name))
        {
            bail!("there is already an evaluation set called \"{}\"", set.name);
        }
        let now = chrono::Utc::now().to_rfc3339();
        if set.id.is_empty() {
            set.id = super::rag::new_run_id();
            set.created_at = now.clone();
        }
        set.updated_at = now;
        match sets.iter_mut().find(|s| s.id == set.id) {
            Some(existing) => {
                // Report cells point at questions by position: they stay
                // valid only while the old questions are kept, in order, as
                // they were (new ones appended at the end are fine).
                let kept = set.questions.len() >= existing.questions.len()
                    && set.questions[..existing.questions.len()] == existing.questions[..];
                set.reports = if kept {
                    std::mem::take(&mut existing.reports)
                } else {
                    Vec::new()
                };
                if set.created_at.is_empty() {
                    set.created_at = existing.created_at.clone();
                }
                *existing = set.clone();
            }
            None => {
                set.reports.clear();
                sets.push(set.clone());
            }
        }
        self.write(&set.db_path, &sets)?;
        Ok(set)
    }

    pub fn delete(&self, db_path: &str, id: &str) -> Result<bool> {
        let mut sets = self.list(db_path)?;
        let before = sets.len();
        sets.retain(|s| s.id != id);
        if sets.len() == before {
            return Ok(false);
        }
        self.write(db_path, &sets)?;
        Ok(true)
    }

    /// Adds a report to a set, keeping the newest `MAX_REPORTS`.
    pub fn add_report(&self, db_path: &str, id: &str, report: EvalReport) -> Result<EvalSet> {
        let mut sets = self.list(db_path)?;
        let Some(set) = sets.iter_mut().find(|s| s.id == id) else {
            bail!("no evaluation set {id}");
        };
        set.reports.push(report);
        if set.reports.len() > MAX_REPORTS {
            let extra = set.reports.len() - MAX_REPORTS;
            set.reports.drain(..extra);
        }
        let updated = set.clone();
        self.write(db_path, &sets)?;
        Ok(updated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lab::rag::{RagRun, Seed};

    fn run(
        mode: RagMode,
        seeds: &[&str],
        context: &[&str],
        cited: &[&str],
        answer: &str,
    ) -> RagRun {
        let mut run: RagRun = serde_json::from_value(serde_json::json!({
            "id": "r", "created_at": "", "db_path": "db", "question": "q", "mode": mode,
            "settings": {"chat_provider": "p", "chat_model": "m", "embed_provider": null,
                         "embed_model": null, "db_embedding_model": null},
            "params": {}, "steps": [], "seeds": [], "context_node_ids": [], "context_edges": [],
            "handles": {}, "context_text": "", "context_truncated": false, "answer": answer,
            "cited_ids": [], "tool_calls": [], "usage": {"input_tokens": 10, "output_tokens": 5},
            "llm_calls": if answer.is_empty() { 0 } else { 1 }, "remote": false, "error": null, "total_ms": 12.0
        }))
        .unwrap();
        run.seeds = seeds
            .iter()
            .map(|id| Seed {
                id: id.to_string(),
                score: 1.0,
                text_rank: None,
                vector_rank: None,
            })
            .collect();
        run.context_node_ids = context.iter().map(|s| s.to_string()).collect();
        run.cited_ids = cited.iter().map(|s| s.to_string()).collect();
        run
    }

    fn question() -> EvalQuestion {
        EvalQuestion {
            question: "Who married the Medici?".into(),
            anchors: vec![
                Anchor {
                    name: "Albizzi".into(),
                    ids: vec!["a1".into(), "a2".into()],
                },
                Anchor {
                    name: "Ridolfi".into(),
                    ids: vec!["r1".into()],
                },
            ],
            expected: vec!["Albizzi".into(), "Strozzi".into()],
        }
    }

    #[test]
    fn scores_anchor_recall_at_each_stage() {
        let cell = score(
            0,
            &question(),
            &run(
                RagMode::HybridPpr,
                &["a2"],
                &["a2", "r1", "x"],
                &["r1"],
                "The albizzi family.",
            ),
        );
        assert_eq!(cell.seed_recall, Some(0.5));
        assert_eq!(cell.context_recall, Some(1.0));
        assert_eq!(cell.cited_recall, Some(0.5));
        assert_eq!(cell.keyword_recall, Some(0.5));
        assert_eq!(cell.missed_keywords, vec!["Strozzi".to_string()]);
        assert!(cell.missed_anchors.is_empty());
    }

    #[test]
    fn retrieval_only_and_global_runs_skip_what_they_lack() {
        let retrieval = score(
            0,
            &question(),
            &run(RagMode::Vector, &["r1"], &["r1"], &[], ""),
        );
        assert_eq!(retrieval.seed_recall, Some(0.5));
        assert_eq!(retrieval.cited_recall, None, "no answer, no citation score");
        assert_eq!(retrieval.keyword_recall, None);
        assert_eq!(retrieval.missed_anchors, vec!["Albizzi".to_string()]);

        let global = score(
            0,
            &question(),
            &run(RagMode::Global, &[], &["a1"], &[], "Albizzi"),
        );
        assert_eq!(global.seed_recall, None, "global mode has no seeds");
        assert_eq!(global.context_recall, Some(0.5));
    }

    #[test]
    fn summary_averages_only_applicable_cells() {
        let q = question();
        let report = EvalReport {
            id: "e".into(),
            created_at: String::new(),
            modes: vec![RagMode::Vector],
            chat_model: "m".into(),
            embed_model: None,
            retrieval_only: true,
            params: RagParams::default(),
            cells: vec![
                score(
                    0,
                    &q,
                    &run(RagMode::Vector, &["a1", "r1"], &["a1", "r1"], &[], ""),
                ),
                score(
                    1,
                    &EvalQuestion {
                        anchors: vec![],
                        ..q.clone()
                    },
                    &run(RagMode::Vector, &[], &[], &[], ""),
                ),
            ],
        };
        let summary = summarize(&report);
        assert_eq!(summary.len(), 1);
        assert_eq!(summary[0].runs, 2);
        assert_eq!(
            summary[0].seed_recall,
            Some(1.0),
            "the question without anchors is left out"
        );
        assert_eq!(summary[0].tokens, 30);
    }

    #[test]
    fn store_saves_renames_reports_and_deletes() {
        let dir = tempfile::tempdir().unwrap();
        let store = EvalStore::new(dir.path().to_path_buf());
        let saved = store
            .save(EvalSet {
                id: String::new(),
                name: "Marriages".into(),
                db_path: "/db".into(),
                created_at: String::new(),
                updated_at: String::new(),
                questions: vec![
                    question(),
                    EvalQuestion {
                        question: "  ".into(),
                        anchors: vec![],
                        expected: vec![],
                    },
                ],
                reports: Vec::new(),
            })
            .unwrap();
        assert!(!saved.id.is_empty());
        assert_eq!(saved.questions.len(), 1, "blank questions are dropped");
        assert!(
            store
                .save(EvalSet {
                    id: String::new(),
                    ..saved.clone()
                })
                .is_err(),
            "names are unique per database"
        );
        for i in 0..12 {
            store
                .add_report(
                    "/db",
                    &saved.id,
                    EvalReport {
                        id: format!("r{i}"),
                        created_at: String::new(),
                        modes: vec![],
                        chat_model: "m".into(),
                        embed_model: None,
                        retrieval_only: true,
                        params: RagParams::default(),
                        cells: vec![],
                    },
                )
                .unwrap();
        }
        let renamed = store
            .save(EvalSet {
                name: "Alliances".into(),
                ..saved.clone()
            })
            .unwrap();
        assert_eq!(
            renamed.reports.len(),
            MAX_REPORTS,
            "reports survive edits, newest kept"
        );
        assert_eq!(renamed.reports.last().unwrap().id, "r11");
        assert_eq!(
            store.find("/db", "alliances").unwrap().unwrap().id,
            saved.id
        );
        let mut appended = renamed.clone();
        appended.questions.push(EvalQuestion {
            question: "Who allied with the Strozzi?".into(),
            anchors: vec![],
            expected: vec![],
        });
        let appended = store.save(appended).unwrap();
        assert_eq!(
            appended.reports.len(),
            MAX_REPORTS,
            "appending keeps reports"
        );
        let mut reworded = appended.clone();
        reworded.questions[0].question = "Who married whom?".into();
        assert!(
            store.save(reworded).unwrap().reports.is_empty(),
            "changing a scored question drops the reports"
        );
        assert!(store.delete("/db", &saved.id).unwrap());
        assert!(store.list("/db").unwrap().is_empty());
    }
}
