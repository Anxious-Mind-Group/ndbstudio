//! Lab run history: one JSON line per run, per database, under
//! `~/.ndstudio/lab_runs/`. Runs are stored whole (context included) so they
//! can be compared and reproduced; the file keeps the newest `MAX_RUNS`.

use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result};

use super::rag::RagRun;

const MAX_RUNS: usize = 200;

pub struct RunStore {
    dir: PathBuf,
}

impl RunStore {
    pub fn new(dir: PathBuf) -> Self {
        RunStore { dir }
    }

    pub fn default_dir() -> Result<PathBuf> {
        let home = std::env::var("HOME").context("HOME is not set")?;
        Ok(PathBuf::from(home).join(".ndstudio").join("lab_runs"))
    }

    fn file(&self, db_path: &str) -> PathBuf {
        self.dir.join(format!(
            "{}.jsonl",
            crate::workbench::session_file_key(db_path)
        ))
    }

    pub fn append(&self, run: &RagRun) -> Result<()> {
        std::fs::create_dir_all(&self.dir)
            .with_context(|| format!("cannot create {}", self.dir.display()))?;
        let path = self.file(&run.db_path);
        let line = serde_json::to_string(run)?;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("cannot open {}", path.display()))?;
        writeln!(file, "{line}")?;
        drop(file);
        self.compact(&path)
    }

    fn compact(&self, path: &PathBuf) -> Result<()> {
        let raw = std::fs::read_to_string(path)?;
        let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
        if lines.len() <= MAX_RUNS + MAX_RUNS / 4 {
            return Ok(());
        }
        let keep = &lines[lines.len() - MAX_RUNS..];
        let tmp = path.with_extension("jsonl.tmp");
        std::fs::write(&tmp, format!("{}\n", keep.join("\n")))?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Newest first.
    pub fn list(&self, db_path: &str, limit: usize) -> Vec<RagRun> {
        let Ok(raw) = std::fs::read_to_string(self.file(db_path)) else {
            return Vec::new();
        };
        let mut runs: Vec<RagRun> = raw
            .lines()
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect();
        runs.reverse();
        runs.truncate(limit);
        runs
    }

    pub fn get(&self, db_path: &str, id: &str) -> Option<RagRun> {
        self.list(db_path, usize::MAX)
            .into_iter()
            .find(|run| run.id == id)
    }
}
