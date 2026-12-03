//! GraphRAG lab (feature `lab`): model providers, retrieval pipelines,
//! community reports, embedding ingest and MCP in both directions, exposed
//! through the web workbench.

pub mod communities;
pub mod ingest;
pub mod mcp_client;
pub mod mcp_server;
pub mod providers;
pub mod rag;
pub mod runs;
pub mod tools;
pub mod web;

#[cfg(test)]
mod tests;
