//! Model providers for the GraphRAG lab.
//!
//! Two thin HTTP clients behind one message model:
//! - the Anthropic Messages API, and
//! - the OpenAI-compatible Chat Completions / Embeddings API, which also covers
//!   Ollama (`/v1`), LM Studio, vLLM and llama.cpp servers.
//!
//! Providers are configured only from environment variables (see
//! [`ProviderConfig::from_env`]); a request names a provider by id and never
//! carries a URL or a key, so a key cannot be sent to an arbitrary host.

use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const ANTHROPIC_VERSION: &str = "2023-06-01";
const HTTP_TIMEOUT: Duration = Duration::from_secs(600);
const ERROR_BODY_LIMIT: usize = 600;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    Anthropic,
    OpenAiCompatible,
}

/// A configured provider. `api_key` never leaves the server.
#[derive(Clone, Serialize)]
pub struct ProviderConfig {
    pub id: String,
    pub label: String,
    pub kind: ProviderKind,
    pub base_url: String,
    #[serde(skip)]
    pub api_key: Option<String>,
    /// Sending data to this provider leaves the machine.
    pub remote: bool,
    pub supports_embeddings: bool,
}

impl std::fmt::Debug for ProviderConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderConfig")
            .field("id", &self.id)
            .field("kind", &self.kind)
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("remote", &self.remote)
            .finish()
    }
}

impl ProviderConfig {
    /// Providers available in this process, from environment variables:
    ///
    /// | id | enabled by | base URL |
    /// |---|---|---|
    /// | `ollama` | always | `OLLAMA_HOST` or `http://127.0.0.1:11434`, plus `/v1` |
    /// | `anthropic` | `ANTHROPIC_API_KEY` | `ANTHROPIC_BASE_URL` or `https://api.anthropic.com` |
    /// | `openai` | `OPENAI_API_KEY` | `OPENAI_BASE_URL` or `https://api.openai.com/v1` |
    /// | `custom` | `NDBSTUDIO_LLM_BASE_URL` | that URL; key in `NDBSTUDIO_LLM_API_KEY` (optional) |
    pub fn from_env() -> Vec<ProviderConfig> {
        Self::from_lookup(|name| std::env::var(name).ok().filter(|v| !v.trim().is_empty()))
    }

    pub fn from_lookup(env: impl Fn(&str) -> Option<String>) -> Vec<ProviderConfig> {
        let mut providers = Vec::new();

        let ollama_host =
            env("OLLAMA_HOST").unwrap_or_else(|| "http://127.0.0.1:11434".to_string());
        let ollama_base = format!("{}/v1", normalize_base(&ollama_host));
        providers.push(ProviderConfig {
            id: "ollama".into(),
            label: "Ollama".into(),
            kind: ProviderKind::OpenAiCompatible,
            remote: !is_loopback_url(&ollama_base),
            base_url: ollama_base,
            api_key: None,
            supports_embeddings: true,
        });

        if let Some(key) = env("ANTHROPIC_API_KEY") {
            let base =
                env("ANTHROPIC_BASE_URL").unwrap_or_else(|| "https://api.anthropic.com".into());
            let base = normalize_base(&base);
            providers.push(ProviderConfig {
                id: "anthropic".into(),
                label: "Anthropic".into(),
                kind: ProviderKind::Anthropic,
                remote: !is_loopback_url(&base),
                base_url: base,
                api_key: Some(key),
                supports_embeddings: false,
            });
        }

        if let Some(key) = env("OPENAI_API_KEY") {
            let base = env("OPENAI_BASE_URL").unwrap_or_else(|| "https://api.openai.com/v1".into());
            let base = normalize_base(&base);
            providers.push(ProviderConfig {
                id: "openai".into(),
                label: "OpenAI".into(),
                kind: ProviderKind::OpenAiCompatible,
                remote: !is_loopback_url(&base),
                base_url: base,
                api_key: Some(key),
                supports_embeddings: true,
            });
        }

        if let Some(base) = env("NDBSTUDIO_LLM_BASE_URL") {
            let base = normalize_base(&base);
            providers.push(ProviderConfig {
                id: "custom".into(),
                label: "OpenAI-compatible".into(),
                kind: ProviderKind::OpenAiCompatible,
                remote: !is_loopback_url(&base),
                base_url: base,
                api_key: env("NDBSTUDIO_LLM_API_KEY"),
                supports_embeddings: true,
            });
        }

        providers
    }

    /// Whether a call with `model` sends data off the machine. Ollama models
    /// tagged `cloud` run on Ollama's servers even when Ollama is local.
    pub fn is_remote_model(&self, model: &str) -> bool {
        self.remote || (self.id == "ollama" && is_ollama_cloud_model(model))
    }
}

/// Model names that are embedding models in the usual catalogues.
pub fn looks_like_embedder(model: &str) -> bool {
    let m = model.to_ascii_lowercase();
    ["embed", "bge", "e5-", "minilm", "nomic", "gte-"]
        .iter()
        .any(|needle| m.contains(needle))
}

/// Models that think before answering and can spend the whole token budget
/// on it; a poor default for a first run.
pub fn looks_like_reasoner(model: &str) -> bool {
    let m = model.to_ascii_lowercase();
    [
        "deepseek-r1",
        "qwq",
        "reasoning",
        "magistral",
        "gpt-oss",
        "-r1",
        "o1-",
        "o3-",
        "o4-",
    ]
    .iter()
    .any(|needle| m.contains(needle))
        || (m.starts_with("qwen3") && !m.starts_with("qwen3-vl") && !m.contains("instruct"))
}

pub fn is_ollama_cloud_model(model: &str) -> bool {
    let tag = model.rsplit(':').next().unwrap_or("");
    tag == "cloud" || tag.ends_with("-cloud")
}

fn normalize_base(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    }
}

pub fn is_loopback_url(url: &str) -> bool {
    let rest = url.split("://").nth(1).unwrap_or(url);
    let authority = rest.split('/').next().unwrap_or("");
    let host = if let Some(stripped) = authority.strip_prefix('[') {
        stripped.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false)
}

// ── Message model ──────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Block {
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        content: String,
        is_error: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub blocks: Vec<Block>,
}

impl Message {
    pub fn user(text: impl Into<String>) -> Self {
        Message {
            role: Role::User,
            blocks: vec![Block::Text { text: text.into() }],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub model: String,
    pub system: Option<String>,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    pub max_tokens: u32,
    pub temperature: Option<f32>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

impl Usage {
    pub fn add(&mut self, other: &Usage) {
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatResponse {
    pub blocks: Vec<Block>,
    pub stop_reason: String,
    pub usage: Usage,
}

impl ChatResponse {
    pub fn text(&self) -> String {
        self.blocks
            .iter()
            .filter_map(|block| match block {
                Block::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("")
    }

    pub fn tool_uses(&self) -> Vec<(String, String, Value)> {
        self.blocks
            .iter()
            .filter_map(|block| match block {
                Block::ToolUse { id, name, input } => {
                    Some((id.clone(), name.clone(), input.clone()))
                }
                _ => None,
            })
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EmbeddingBatch {
    pub vectors: Vec<Vec<f32>>,
    pub input_tokens: u64,
}

// ── Client ─────────────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct ProviderClient {
    config: ProviderConfig,
    http: reqwest::Client,
}

impl ProviderClient {
    pub fn new(config: ProviderConfig) -> Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(HTTP_TIMEOUT)
            .build()
            .context("failed to build HTTP client")?;
        Ok(Self { config, http })
    }

    pub fn config(&self) -> &ProviderConfig {
        &self.config
    }

    pub async fn list_models(&self) -> Result<Vec<String>> {
        let url = match self.config.kind {
            ProviderKind::Anthropic => format!("{}/v1/models?limit=100", self.config.base_url),
            ProviderKind::OpenAiCompatible => format!("{}/models", self.config.base_url),
        };
        let body = self.send(self.authorize(self.http.get(url))).await?;
        let mut models: Vec<String> = body
            .get("data")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.get("id").and_then(Value::as_str).map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        models.sort();
        Ok(models)
    }

    pub async fn chat(&self, request: &ChatRequest) -> Result<ChatResponse> {
        match self.config.kind {
            ProviderKind::Anthropic => {
                let url = format!("{}/v1/messages", self.config.base_url);
                let body = self
                    .send(
                        self.authorize(self.http.post(url))
                            .json(&anthropic_request(request)),
                    )
                    .await?;
                parse_anthropic_response(&body)
            }
            ProviderKind::OpenAiCompatible => {
                let url = format!("{}/chat/completions", self.config.base_url);
                let payload = openai_request(request, self.config.id == "openai");
                let body = self
                    .send(self.authorize(self.http.post(url)).json(&payload))
                    .await?;
                parse_openai_response(&body)
            }
        }
    }

    pub async fn embed(&self, model: &str, inputs: &[String]) -> Result<EmbeddingBatch> {
        if !self.config.supports_embeddings {
            bail!(
                "provider '{}' has no embeddings endpoint; pick an embeddings provider such as Ollama or OpenAI",
                self.config.id
            );
        }
        let url = format!("{}/embeddings", self.config.base_url);
        let body = self
            .send(
                self.authorize(self.http.post(url))
                    .json(&json!({ "model": model, "input": inputs })),
            )
            .await?;
        parse_embeddings_response(&body, inputs.len())
    }

    fn authorize(&self, builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match (self.config.kind, &self.config.api_key) {
            (ProviderKind::Anthropic, Some(key)) => builder
                .header("x-api-key", key)
                .header("anthropic-version", ANTHROPIC_VERSION),
            (ProviderKind::Anthropic, None) => {
                builder.header("anthropic-version", ANTHROPIC_VERSION)
            }
            (ProviderKind::OpenAiCompatible, Some(key)) => builder.bearer_auth(key),
            (ProviderKind::OpenAiCompatible, None) => builder,
        }
    }

    /// Like `chat`, but reads the answer as it is generated and hands each
    /// piece of text to `on_text`. Tool calls are not streamed: a request
    /// with tools falls back to `chat`.
    pub async fn chat_stream(
        &self,
        request: &ChatRequest,
        on_text: &mut (dyn FnMut(&str) + Send),
    ) -> Result<ChatResponse> {
        if !request.tools.is_empty() {
            return self.chat(request).await;
        }
        let anthropic = self.config.kind == ProviderKind::Anthropic;
        let (url, mut payload) = if anthropic {
            (
                format!("{}/v1/messages", self.config.base_url),
                anthropic_request(request),
            )
        } else {
            let mut payload = openai_request(request, self.config.id == "openai");
            payload["stream_options"] = json!({ "include_usage": true });
            (
                format!("{}/chat/completions", self.config.base_url),
                payload,
            )
        };
        payload["stream"] = json!(true);
        let mut response = self
            .authorize(self.http.post(url))
            .json(&payload)
            .send()
            .await
            .map_err(|err| {
                anyhow!(
                    "{} request failed: {}",
                    self.config.label,
                    err.without_url()
                )
            })?;
        let status = response.status();
        // Some OpenAI-compatible servers refuse `stream_options` or
        // streaming itself: ask once more without streaming.
        if !anthropic
            && matches!(
                status,
                reqwest::StatusCode::BAD_REQUEST | reqwest::StatusCode::UNPROCESSABLE_ENTITY
            )
        {
            return self.chat_whole(request, on_text).await;
        }
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            bail!(
                "{} returned HTTP {}: {}",
                self.config.label,
                status.as_u16(),
                truncate(&text, ERROR_BODY_LIMIT)
            );
        }
        let is_sse = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.starts_with("text/event-stream"));
        if !is_sse {
            // The server ignored `stream` and answered in one piece.
            let text = response.text().await.map_err(|err| {
                anyhow!(
                    "{} response could not be read: {}",
                    self.config.label,
                    err.without_url()
                )
            })?;
            let body: Value = serde_json::from_str(&text).with_context(|| {
                format!(
                    "{} returned invalid JSON: {}",
                    self.config.label,
                    truncate(&text, ERROR_BODY_LIMIT)
                )
            })?;
            let reply = if anthropic {
                parse_anthropic_response(&body)?
            } else {
                parse_openai_response(&body)?
            };
            let answer = reply.text();
            if !answer.is_empty() {
                on_text(&answer);
            }
            return Ok(reply);
        }
        let mut sse = SseParser::default();
        let mut state = StreamState::default();
        let mut handle = |events: Vec<SseEvent>, state: &mut StreamState| -> Result<()> {
            for event in events {
                let text = if anthropic {
                    state.apply_anthropic(event.event.as_deref(), &event.data)?
                } else {
                    state.apply_openai(&event.data)?
                };
                if let Some(text) = text.filter(|t| !t.is_empty()) {
                    state.text.push_str(&text);
                    on_text(&text);
                }
            }
            Ok(())
        };
        while let Some(chunk) = response.chunk().await.map_err(|err| {
            anyhow!(
                "{} stream broke off: {}",
                self.config.label,
                err.without_url()
            )
        })? {
            handle(sse.push(&chunk), &mut state)?;
        }
        handle(sse.finish(), &mut state)?;
        Ok(state.into_response())
    }

    /// `chat`, handing the whole answer to `on_text` at once.
    async fn chat_whole(
        &self,
        request: &ChatRequest,
        on_text: &mut (dyn FnMut(&str) + Send),
    ) -> Result<ChatResponse> {
        let reply = self.chat(request).await?;
        let answer = reply.text();
        if !answer.is_empty() {
            on_text(&answer);
        }
        Ok(reply)
    }

    async fn send(&self, builder: reqwest::RequestBuilder) -> Result<Value> {
        let response = builder.send().await.map_err(|err| {
            anyhow!(
                "{} request failed: {}",
                self.config.label,
                err.without_url()
            )
        })?;
        let status = response.status();
        let text = response.text().await.map_err(|err| {
            anyhow!(
                "{} response could not be read: {}",
                self.config.label,
                err.without_url()
            )
        })?;
        if !status.is_success() {
            bail!(
                "{} returned HTTP {}: {}",
                self.config.label,
                status.as_u16(),
                truncate(&text, ERROR_BODY_LIMIT)
            );
        }
        serde_json::from_str(&text).with_context(|| {
            format!(
                "{} returned invalid JSON: {}",
                self.config.label,
                truncate(&text, ERROR_BODY_LIMIT)
            )
        })
    }
}

fn truncate(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        text.to_string()
    } else {
        format!("{}…", text.chars().take(limit).collect::<String>())
    }
}

// ── Server-sent events ─────────────────────────────────────────────────────
// The streaming formats of both APIs are server-sent events: lines of
// `field: value`, one event per blank-line-separated block.

#[derive(Debug, Clone, PartialEq)]
struct SseEvent {
    event: Option<String>,
    data: String,
}

#[derive(Debug, Default)]
struct SseParser {
    /// Bytes not yet ending in a newline (a chunk may split a line, or a
    /// UTF-8 character).
    pending: Vec<u8>,
    event: Option<String>,
    data: Vec<String>,
}

impl SseParser {
    fn push(&mut self, chunk: &[u8]) -> Vec<SseEvent> {
        self.pending.extend_from_slice(chunk);
        let mut events = Vec::new();
        while let Some(end) = self.pending.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = self.pending.drain(..=end).collect();
            let line = String::from_utf8_lossy(&line);
            self.line(line.trim_end_matches(['\n', '\r']), &mut events);
        }
        events
    }

    fn finish(&mut self) -> Vec<SseEvent> {
        let mut events = Vec::new();
        if !self.pending.is_empty() {
            let rest = std::mem::take(&mut self.pending);
            let rest = String::from_utf8_lossy(&rest).into_owned();
            self.line(rest.trim_end_matches('\r'), &mut events);
        }
        self.line("", &mut events);
        events
    }

    fn line(&mut self, line: &str, events: &mut Vec<SseEvent>) {
        if line.is_empty() {
            if !self.data.is_empty() {
                events.push(SseEvent {
                    event: self.event.take(),
                    data: std::mem::take(&mut self.data).join("\n"),
                });
            }
            self.event = None;
            return;
        }
        if line.starts_with(':') {
            return;
        }
        let (field, value) = line.split_once(':').unwrap_or((line, ""));
        let value = value.strip_prefix(' ').unwrap_or(value);
        match field {
            "event" => self.event = Some(value.to_string()),
            "data" => self.data.push(value.to_string()),
            _ => {}
        }
    }
}

/// What a streamed answer adds up to.
#[derive(Debug, Default)]
struct StreamState {
    text: String,
    usage: Usage,
    stop_reason: Option<String>,
}

impl StreamState {
    /// One `data:` payload of a Chat Completions stream; returns new text.
    fn apply_openai(&mut self, data: &str) -> Result<Option<String>> {
        if data.trim() == "[DONE]" {
            return Ok(None);
        }
        let value: Value = serde_json::from_str(data)
            .with_context(|| format!("invalid stream event: {}", truncate(data, 200)))?;
        if let Some(error) = value.get("error") {
            bail!("the model failed mid-answer: {}", stream_error(error));
        }
        if let Some(usage) = value.get("usage").filter(|u| !u.is_null()) {
            self.usage.input_tokens = usage
                .get("prompt_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(self.usage.input_tokens);
            self.usage.output_tokens = usage
                .get("completion_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(self.usage.output_tokens);
        }
        let Some(choice) = value
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
        else {
            return Ok(None);
        };
        if let Some(finish) = choice.get("finish_reason").and_then(Value::as_str) {
            self.stop_reason = Some(
                match finish {
                    "tool_calls" => "tool_use",
                    "length" => "max_tokens",
                    _ => "end_turn",
                }
                .to_string(),
            );
        }
        Ok(choice
            .get("delta")
            .and_then(|d| d.get("content"))
            .and_then(Value::as_str)
            .map(str::to_string))
    }

    /// One event of a Messages stream; returns new text.
    fn apply_anthropic(&mut self, event: Option<&str>, data: &str) -> Result<Option<String>> {
        let value: Value = serde_json::from_str(data)
            .with_context(|| format!("invalid stream event: {}", truncate(data, 200)))?;
        let kind = event
            .or_else(|| value.get("type").and_then(Value::as_str))
            .unwrap_or_default();
        match kind {
            "message_start" => {
                let usage = value.pointer("/message/usage");
                self.usage.input_tokens = usage
                    .and_then(|u| u.get("input_tokens"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                self.usage.output_tokens = usage
                    .and_then(|u| u.get("output_tokens"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                Ok(None)
            }
            "content_block_delta" => Ok(value
                .get("delta")
                .filter(|d| d.get("type").and_then(Value::as_str) == Some("text_delta"))
                .and_then(|d| d.get("text"))
                .and_then(Value::as_str)
                .map(str::to_string)),
            "message_delta" => {
                if let Some(stop) = value.pointer("/delta/stop_reason").and_then(Value::as_str) {
                    self.stop_reason = Some(stop.to_string());
                }
                if let Some(out) = value
                    .pointer("/usage/output_tokens")
                    .and_then(Value::as_u64)
                {
                    self.usage.output_tokens = out;
                }
                Ok(None)
            }
            "error" => bail!(
                "the model failed mid-answer: {}",
                stream_error(value.get("error").unwrap_or(&value))
            ),
            _ => Ok(None),
        }
    }

    fn into_response(self) -> ChatResponse {
        let blocks = if self.text.is_empty() {
            Vec::new()
        } else {
            vec![Block::Text { text: self.text }]
        };
        ChatResponse {
            blocks,
            stop_reason: self.stop_reason.unwrap_or_else(|| "end_turn".into()),
            usage: self.usage,
        }
    }
}

fn stream_error(error: &Value) -> String {
    error
        .get("message")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| truncate(&error.to_string(), ERROR_BODY_LIMIT))
}

// ── Anthropic wire format ──────────────────────────────────────────────────

fn anthropic_request(request: &ChatRequest) -> Value {
    let messages: Vec<Value> = request
        .messages
        .iter()
        .map(|message| {
            let content: Vec<Value> = message
                .blocks
                .iter()
                .map(|block| match block {
                    Block::Text { text } => json!({ "type": "text", "text": text }),
                    Block::ToolUse { id, name, input } => {
                        json!({ "type": "tool_use", "id": id, "name": name, "input": input })
                    }
                    Block::ToolResult {
                        tool_use_id,
                        content,
                        is_error,
                    } => json!({
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": content,
                        "is_error": is_error,
                    }),
                })
                .collect();
            json!({ "role": role_name(message.role), "content": content })
        })
        .collect();

    let mut body = json!({
        "model": request.model,
        "max_tokens": request.max_tokens,
        "messages": messages,
    });
    if let Some(system) = &request.system {
        body["system"] = json!(system);
    }
    // No `temperature`: current Claude models reject sampling parameters
    // (or any value but the default), so it is only sent to
    // OpenAI-compatible providers.
    if !request.tools.is_empty() {
        body["tools"] = Value::Array(
            request
                .tools
                .iter()
                .map(|tool| {
                    json!({
                        "name": tool.name,
                        "description": tool.description,
                        "input_schema": tool.input_schema,
                    })
                })
                .collect(),
        );
    }
    body
}

fn parse_anthropic_response(body: &Value) -> Result<ChatResponse> {
    let content = body
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("Anthropic response has no `content`"))?;
    let blocks = content
        .iter()
        .filter_map(|block| match block.get("type").and_then(Value::as_str) {
            Some("text") => Some(Block::Text {
                text: block
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
            }),
            Some("tool_use") => Some(Block::ToolUse {
                id: block
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                name: block
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                input: block.get("input").cloned().unwrap_or_else(|| json!({})),
            }),
            _ => None,
        })
        .collect();
    let usage = body.get("usage");
    Ok(ChatResponse {
        blocks,
        stop_reason: body
            .get("stop_reason")
            .and_then(Value::as_str)
            .unwrap_or("end_turn")
            .to_string(),
        usage: Usage {
            input_tokens: usage
                .and_then(|u| u.get("input_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0),
            output_tokens: usage
                .and_then(|u| u.get("output_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0),
        },
    })
}

// ── OpenAI-compatible wire format ──────────────────────────────────────────

fn openai_request(request: &ChatRequest, openai_native: bool) -> Value {
    let mut messages = Vec::new();
    if let Some(system) = &request.system {
        messages.push(json!({ "role": "system", "content": system }));
    }
    for message in &request.messages {
        let text: String = message
            .blocks
            .iter()
            .filter_map(|block| match block {
                Block::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("");
        match message.role {
            Role::User => {
                for block in &message.blocks {
                    if let Block::ToolResult {
                        tool_use_id,
                        content,
                        is_error,
                    } = block
                    {
                        let content = if *is_error {
                            format!("ERROR: {content}")
                        } else {
                            content.clone()
                        };
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": tool_use_id,
                            "content": content,
                        }));
                    }
                }
                if !text.is_empty() {
                    messages.push(json!({ "role": "user", "content": text }));
                }
            }
            Role::Assistant => {
                let tool_calls: Vec<Value> = message
                    .blocks
                    .iter()
                    .filter_map(|block| match block {
                        Block::ToolUse { id, name, input } => Some(json!({
                            "id": id,
                            "type": "function",
                            "function": { "name": name, "arguments": input.to_string() },
                        })),
                        _ => None,
                    })
                    .collect();
                let mut entry = json!({
                    "role": "assistant",
                    "content": if text.is_empty() { Value::Null } else { json!(text) },
                });
                if !tool_calls.is_empty() {
                    entry["tool_calls"] = Value::Array(tool_calls);
                }
                messages.push(entry);
            }
        }
    }

    let mut body = json!({ "model": request.model, "messages": messages });
    // OpenAI's own API deprecated `max_tokens` for `max_completion_tokens`;
    // compatible servers (Ollama, vLLM, LM Studio) still read `max_tokens`.
    if openai_native {
        body["max_completion_tokens"] = json!(request.max_tokens);
    } else {
        body["max_tokens"] = json!(request.max_tokens);
    }
    if let Some(temperature) = request.temperature {
        body["temperature"] = json!(temperature);
    }
    if !request.tools.is_empty() {
        body["tools"] = Value::Array(
            request
                .tools
                .iter()
                .map(|tool| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.input_schema,
                        },
                    })
                })
                .collect(),
        );
    }
    body
}

fn parse_openai_response(body: &Value) -> Result<ChatResponse> {
    let choice = body
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .ok_or_else(|| anyhow!("response has no `choices`"))?;
    let message = choice
        .get("message")
        .ok_or_else(|| anyhow!("choice has no `message`"))?;
    let mut blocks = Vec::new();
    if let Some(text) = message.get("content").and_then(Value::as_str)
        && !text.is_empty()
    {
        blocks.push(Block::Text {
            text: text.to_string(),
        });
    }
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for (index, call) in calls.iter().enumerate() {
            let function = call.get("function");
            let arguments = function
                .and_then(|f| f.get("arguments"))
                .map(|args| match args {
                    Value::String(raw) => {
                        serde_json::from_str(raw).unwrap_or_else(|_| json!({ "_raw": raw }))
                    }
                    other => other.clone(),
                })
                .unwrap_or_else(|| json!({}));
            blocks.push(Block::ToolUse {
                id: call
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("call_{index}")),
                name: function
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                input: arguments,
            });
        }
    }
    let usage = body.get("usage");
    let finish = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .unwrap_or("stop");
    Ok(ChatResponse {
        stop_reason: match finish {
            "tool_calls" => "tool_use".to_string(),
            "length" => "max_tokens".to_string(),
            _ => "end_turn".to_string(),
        },
        blocks,
        usage: Usage {
            input_tokens: usage
                .and_then(|u| u.get("prompt_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0),
            output_tokens: usage
                .and_then(|u| u.get("completion_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0),
        },
    })
}

fn parse_embeddings_response(body: &Value, expected: usize) -> Result<EmbeddingBatch> {
    let data = body
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("embeddings response has no `data`"))?;
    let mut indexed: Vec<(usize, Vec<f32>)> = data
        .iter()
        .enumerate()
        .map(|(position, item)| {
            let index = item
                .get("index")
                .and_then(Value::as_u64)
                .map(|i| i as usize)
                .unwrap_or(position);
            let vector = item
                .get("embedding")
                .and_then(Value::as_array)
                .map(|values| {
                    values
                        .iter()
                        .filter_map(Value::as_f64)
                        .map(|v| v as f32)
                        .collect()
                })
                .unwrap_or_default();
            (index, vector)
        })
        .collect();
    indexed.sort_by_key(|(index, _)| *index);
    let vectors: Vec<Vec<f32>> = indexed.into_iter().map(|(_, vector)| vector).collect();
    if vectors.len() != expected || vectors.iter().any(Vec::is_empty) {
        bail!(
            "embeddings response has {} vectors for {} inputs",
            vectors.len(),
            expected
        );
    }
    Ok(EmbeddingBatch {
        vectors,
        input_tokens: body
            .get("usage")
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0),
    })
}

fn role_name(role: Role) -> &'static str {
    match role {
        Role::User => "user",
        Role::Assistant => "assistant",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |name| map.get(name).cloned()
    }

    #[test]
    fn model_name_heuristics() {
        for m in [
            "bge-m3:latest",
            "nomic-embed-text",
            "text-embedding-3-small",
            "all-MiniLM-L6",
        ] {
            assert!(looks_like_embedder(m), "{m}");
        }
        for m in [
            "deepseek-r1:8b",
            "qwq:32b",
            "qwen3:30b-a3b",
            "gpt-oss:20b",
            "o3-mini",
        ] {
            assert!(looks_like_reasoner(m), "{m}");
        }
        for m in [
            "mistral:instruct",
            "gemma3:12b-it-qat",
            "qwen3-vl:8b",
            "qwen3-30b-a3b-instruct",
            "llama3.1:8b",
        ] {
            assert!(!looks_like_reasoner(m), "{m}");
            assert!(!looks_like_embedder(m), "{m}");
        }
    }

    #[test]
    fn ollama_is_always_present_and_local_by_default() {
        let providers = ProviderConfig::from_lookup(env(&[]));
        assert_eq!(providers.len(), 1);
        assert_eq!(providers[0].id, "ollama");
        assert_eq!(providers[0].base_url, "http://127.0.0.1:11434/v1");
        assert!(!providers[0].remote);
    }

    #[test]
    fn remote_providers_need_their_key() {
        let providers = ProviderConfig::from_lookup(env(&[
            ("ANTHROPIC_API_KEY", "k1"),
            ("OPENAI_API_KEY", "k2"),
            ("OLLAMA_HOST", "gpu-box:11434"),
        ]));
        let ids: Vec<_> = providers.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids, ["ollama", "anthropic", "openai"]);
        assert!(providers.iter().all(|p| p.remote), "{providers:?}");
        assert_eq!(providers[0].base_url, "http://gpu-box:11434/v1");
    }

    #[test]
    fn keys_are_never_serialized_or_debug_printed() {
        let providers = ProviderConfig::from_lookup(env(&[("ANTHROPIC_API_KEY", "sk-secret")]));
        let json = serde_json::to_string(&providers).unwrap();
        assert!(!json.contains("sk-secret"));
        assert!(!format!("{providers:?}").contains("sk-secret"));
    }

    #[test]
    fn ollama_cloud_models_count_as_remote() {
        let ollama = &ProviderConfig::from_lookup(env(&[]))[0];
        assert!(ollama.is_remote_model("qwen3-vl:235b-cloud"));
        assert!(ollama.is_remote_model("gpt-oss:cloud"));
        assert!(!ollama.is_remote_model("bge-m3:latest"));
        assert!(!ollama.is_remote_model("mistral"));
    }

    #[test]
    fn loopback_detection() {
        assert!(is_loopback_url("http://127.0.0.1:11434/v1"));
        assert!(is_loopback_url("http://localhost/v1"));
        assert!(is_loopback_url("http://[::1]:8080"));
        assert!(!is_loopback_url("https://api.openai.com/v1"));
        assert!(!is_loopback_url("http://10.0.0.2:11434"));
    }

    fn tool_round_trip() -> ChatRequest {
        ChatRequest {
            model: "m".into(),
            system: Some("sys".into()),
            messages: vec![
                Message::user("question"),
                Message {
                    role: Role::Assistant,
                    blocks: vec![
                        Block::Text {
                            text: "looking".into(),
                        },
                        Block::ToolUse {
                            id: "t1".into(),
                            name: "get_node".into(),
                            input: json!({"id": "x"}),
                        },
                    ],
                },
                Message {
                    role: Role::User,
                    blocks: vec![Block::ToolResult {
                        tool_use_id: "t1".into(),
                        content: "{}".into(),
                        is_error: false,
                    }],
                },
            ],
            tools: vec![ToolSpec {
                name: "get_node".into(),
                description: "d".into(),
                input_schema: json!({"type": "object"}),
            }],
            max_tokens: 100,
            temperature: Some(0.0),
        }
    }

    #[test]
    fn sse_parser_joins_split_lines_and_characters() {
        let mut parser = SseParser::default();
        let body = "event: a\ndata: {\"x\":\"caf\u{e9}\"}\n\n: comment\ndata: one\ndata: two\n\ndata: tail";
        let bytes = body.as_bytes();
        let mut events = Vec::new();
        // Feed one byte at a time: lines and the two-byte "é" are split.
        for b in bytes {
            events.extend(parser.push(std::slice::from_ref(b)));
        }
        events.extend(parser.finish());
        assert_eq!(
            events,
            vec![
                SseEvent {
                    event: Some("a".into()),
                    data: "{\"x\":\"caf\u{e9}\"}".into()
                },
                SseEvent {
                    event: None,
                    data: "one\ntwo".into()
                },
                SseEvent {
                    event: None,
                    data: "tail".into()
                },
            ]
        );
    }

    #[test]
    fn openai_stream_events_add_up_to_a_response() {
        let mut state = StreamState::default();
        let mut text = String::new();
        for data in [
            r#"{"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}"#,
            r#"{"choices":[{"index":0,"delta":{"content":"The Medici "}}]}"#,
            r#"{"choices":[{"index":0,"delta":{"content":"[n1]"},"finish_reason":"length"}]}"#,
            r#"{"choices":[],"usage":{"prompt_tokens":40,"completion_tokens":7}}"#,
            "[DONE]",
        ] {
            if let Some(t) = state.apply_openai(data).unwrap() {
                text.push_str(&t);
            }
        }
        state.text = text;
        let response = state.into_response();
        assert_eq!(response.text(), "The Medici [n1]");
        assert_eq!(response.stop_reason, "max_tokens");
        assert_eq!(
            response.usage,
            Usage {
                input_tokens: 40,
                output_tokens: 7
            }
        );
        assert!(
            StreamState::default()
                .apply_openai(r#"{"error":{"message":"model not found"}}"#)
                .unwrap_err()
                .to_string()
                .contains("model not found")
        );
    }

    #[test]
    fn anthropic_stream_events_add_up_to_a_response() {
        let mut state = StreamState::default();
        let mut text = String::new();
        for (event, data) in [
            (
                "message_start",
                r#"{"type":"message_start","message":{"usage":{"input_tokens":25,"output_tokens":1}}}"#,
            ),
            (
                "content_block_start",
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            ),
            ("ping", r#"{"type":"ping"}"#),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" there"}}"#,
            ),
            (
                "content_block_stop",
                r#"{"type":"content_block_stop","index":0}"#,
            ),
            (
                "message_delta",
                r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":15}}"#,
            ),
            ("message_stop", r#"{"type":"message_stop"}"#),
        ] {
            if let Some(t) = state.apply_anthropic(Some(event), data).unwrap() {
                text.push_str(&t);
            }
        }
        state.text = text;
        let response = state.into_response();
        assert_eq!(response.text(), "Hello there");
        assert_eq!(
            response.usage,
            Usage {
                input_tokens: 25,
                output_tokens: 15
            }
        );
        assert!(
            StreamState::default()
                .apply_anthropic(
                    Some("error"),
                    r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#
                )
                .is_err()
        );
    }

    #[test]
    fn anthropic_request_shape() {
        let body = anthropic_request(&tool_round_trip());
        assert_eq!(body["system"], "sys");
        assert_eq!(body["max_tokens"], 100);
        assert_eq!(body["messages"][1]["content"][1]["type"], "tool_use");
        assert_eq!(body["messages"][2]["content"][0]["type"], "tool_result");
        assert_eq!(body["messages"][2]["content"][0]["tool_use_id"], "t1");
        assert_eq!(body["tools"][0]["input_schema"]["type"], "object");
        // Current Claude models reject sampling parameters.
        assert!(body.get("temperature").is_none());
    }

    #[test]
    fn openai_request_shape() {
        let body = openai_request(&tool_round_trip(), false);
        assert_eq!(body["temperature"], 0.0);
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(messages[2]["role"], "assistant");
        assert_eq!(
            messages[2]["tool_calls"][0]["function"]["arguments"],
            "{\"id\":\"x\"}"
        );
        assert_eq!(messages[3]["role"], "tool");
        assert_eq!(messages[3]["tool_call_id"], "t1");
        assert_eq!(body["max_tokens"], 100);
        assert_eq!(body["tools"][0]["function"]["name"], "get_node");
        let native = openai_request(&tool_round_trip(), true);
        assert_eq!(native["max_completion_tokens"], 100);
        assert!(native.get("max_tokens").is_none());
    }

    #[test]
    fn parses_anthropic_tool_use() {
        let response = parse_anthropic_response(&json!({
            "content": [
                {"type": "text", "text": "a"},
                {"type": "tool_use", "id": "t", "name": "n", "input": {"q": 1}}
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 3, "output_tokens": 4}
        }))
        .unwrap();
        assert_eq!(response.text(), "a");
        assert_eq!(
            response.tool_uses(),
            vec![("t".into(), "n".into(), json!({"q": 1}))]
        );
        assert_eq!(response.stop_reason, "tool_use");
        assert_eq!(
            response.usage,
            Usage {
                input_tokens: 3,
                output_tokens: 4
            }
        );
    }

    #[test]
    fn parses_openai_tool_calls_with_string_arguments() {
        let response = parse_openai_response(&json!({
            "choices": [{
                "message": {
                    "content": null,
                    "tool_calls": [{"id": "c1", "type": "function",
                                    "function": {"name": "n", "arguments": "{\"q\":2}"}}]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 6}
        }))
        .unwrap();
        assert_eq!(
            response.tool_uses(),
            vec![("c1".into(), "n".into(), json!({"q": 2}))]
        );
        assert_eq!(response.stop_reason, "tool_use");
        assert_eq!(response.usage.output_tokens, 6);
    }

    #[test]
    fn embeddings_are_reordered_by_index_and_checked() {
        let batch = parse_embeddings_response(
            &json!({"data": [
                {"index": 1, "embedding": [0.0, 1.0]},
                {"index": 0, "embedding": [1.0, 0.0]}
            ]}),
            2,
        )
        .unwrap();
        assert_eq!(batch.vectors, vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
        assert!(parse_embeddings_response(&json!({"data": []}), 1).is_err());
    }
}
