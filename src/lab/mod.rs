//! GraphRAG lab (feature `lab`): model providers, retrieval pipelines,
//! community reports, embedding ingest and MCP in both directions, exposed
//! through the web workbench and the TUI (`:lab`).

pub mod communities;
pub mod evals;
pub mod ingest;
pub mod mcp_client;
pub mod mcp_server;
pub mod providers;
pub mod rag;
pub mod runs;
pub mod service;
pub mod tools;
pub mod tui;
pub mod web;

#[cfg(test)]
mod tests;

use crate::workbench::ProjectGuard;

/// Asks a long lab write (embeddings, reports) to stop between items. The
/// web sets it when the project the write started on is closed; the TUI
/// never does.
#[derive(Clone, Default)]
pub struct Stop(Option<ProjectGuard>);

impl Stop {
    pub fn never() -> Self {
        Self(None)
    }

    pub fn on_close(guard: ProjectGuard) -> Self {
        Self(Some(guard))
    }

    pub fn requested(&self) -> bool {
        self.0.as_ref().is_some_and(ProjectGuard::is_closed)
    }
}
