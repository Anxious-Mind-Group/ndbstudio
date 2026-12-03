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
