//! End-to-end tests of the lab against the real engine, with a deterministic
//! mock model server (OpenAI-compatible) instead of a real provider.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::{
    Json, Router,
    routing::{get, post},
};
use nopaldb::Graph;
use serde_json::{Value, json};
use tempfile::TempDir;

use super::Stop;
use super::communities::{self, BuildOptions};
use super::ingest::{self, EmbedRequest};
use super::providers::{ChatRequest, Message, ProviderClient, ProviderConfig, ProviderKind};
use super::rag::{self, RagMode, RagParams, RunInputs, RunSettings};
use super::tools::{GraphTools, QueryEmbedder};

const DIM: usize = 16;

/// Bag-of-letters embedding: texts that share words end up close.
fn fake_embedding(text: &str) -> Vec<f32> {
    let mut v = [0.0f32; DIM];
    for (i, word) in text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .enumerate()
    {
        let h = word
            .bytes()
            .fold(7u32, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u32));
        v[(h as usize) % DIM] += 1.0 + (i % 3) as f32 * 0.01;
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    v.iter().map(|x| x / norm).collect()
}

async fn mock_embeddings(Json(body): Json<Value>) -> Json<Value> {
    let inputs: Vec<String> = body["input"]
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let data: Vec<Value> = inputs
        .iter()
        .enumerate()
        .map(|(i, text)| json!({"index": i, "embedding": fake_embedding(text)}))
        .collect();
    Json(json!({"data": data, "usage": {"prompt_tokens": inputs.len() * 3}}))
}

/// Chat mock:
/// - with tools and no tool result yet: call `schema_info`;
/// - report prompts: a JSON report; map prompts: one point;
/// - otherwise: an answer citing `[n1]`.
/// With `"stream": true` the same answer comes back as server-sent events,
/// a few characters per event, with usage in a last chunk.
async fn mock_chat(Json(body): Json<Value>) -> axum::response::Response {
    use axum::response::IntoResponse;
    let stream = body["stream"] == json!(true);
    // Servers that do not stream: one ignores `stream`, one refuses it.
    if stream && body["model"] == "mock-refuses-stream" {
        return (
            axum::http::StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "unknown field stream_options"}})),
        )
            .into_response();
    }
    let stream = stream && body["model"] != "mock-ignores-stream";
    // A model that takes long enough to close the project meanwhile.
    if body["model"] == "mock-slow" {
        tokio::time::sleep(std::time::Duration::from_secs(30)).await;
    }
    let reply = mock_reply(body);
    if !stream {
        return Json(reply).into_response();
    }
    let content = reply["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    let mut sse = String::new();
    let chars: Vec<char> = content.chars().collect();
    for piece in chars.chunks(4) {
        let text: String = piece.iter().collect();
        sse.push_str(&format!(
            "data: {}\n\n",
            json!({"choices": [{"index": 0, "delta": {"content": text}}]})
        ));
    }
    sse.push_str(&format!(
        "data: {}\n\n",
        json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    ));
    sse.push_str(&format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({"choices": [], "usage": reply["usage"]})
    ));
    (
        [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
        sse,
    )
        .into_response()
}

fn mock_reply(body: Value) -> Value {
    let messages = body["messages"].as_array().cloned().unwrap_or_default();
    let has_tools = body
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|t| !t.is_empty());
    let has_tool_result = messages.iter().any(|m| m["role"] == "tool");
    let last_user = messages
        .iter()
        .rev()
        .find(|m| m["role"] == "user")
        .and_then(|m| m["content"].as_str())
        .unwrap_or("")
        .to_string();
    // An external MCP query tool, when offered, is preferred over schema_info.
    let mcp_query_tool = body
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|t| t["function"]["name"].as_str())
        .find(|name| name.starts_with("mcp__") && name.ends_with("__nql_query"))
        .map(str::to_string);
    let message = if has_tools && !has_tool_result {
        let (name, arguments) = match &mcp_query_tool {
            Some(name) => (
                name.clone(),
                json!({"query": "find count(*) from (n:Family)"}).to_string(),
            ),
            None => ("schema_info".to_string(), "{}".to_string()),
        };
        json!({"role": "assistant", "content": null, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": name, "arguments": arguments}}
        ]})
    } else if last_user.contains("Write a report on this community") {
        json!({"role": "assistant", "content": "```json\n{\"title\": \"Marriage bloc\", \"summary\": \"Families tied by marriage.\", \"rating\": 7}\n```"})
    } else if last_user.contains("List the points from these reports") {
        json!({"role": "assistant", "content": "{\"points\": [{\"description\": \"Marriage alliances\", \"score\": 80, \"communities\": []}]}"})
    } else if has_tool_result {
        json!({"role": "assistant", "content": "The schema has Family nodes."})
    } else {
        json!({"role": "assistant", "content": "The Medici are central [n1]."})
    };
    json!({
        "choices": [{"message": message, "finish_reason": if message.get("tool_calls").is_some() { "tool_calls" } else { "stop" }}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5}
    })
}

async fn mock_server() -> (String, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    let app = Router::new()
        .route(
            "/v1/models",
            get(|| async { Json(json!({"data": [{"id": "mock-chat"}, {"id": "mock-embed"}]})) }),
        )
        .route("/v1/embeddings", post(mock_embeddings))
        .route(
            "/v1/chat/completions",
            post(move |body| {
                counter.fetch_add(1, Ordering::SeqCst);
                mock_chat(body)
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (format!("http://{addr}/v1"), calls)
}

fn client(base_url: &str) -> ProviderClient {
    ProviderClient::new(ProviderConfig {
        id: "ollama".into(),
        label: "Mock".into(),
        kind: ProviderKind::OpenAiCompatible,
        base_url: base_url.into(),
        api_key: None,
        remote: false,
        supports_embeddings: true,
    })
    .unwrap()
}

async fn florentine() -> (TempDir, Graph) {
    let dir = tempfile::tempdir().unwrap();
    let graph = Graph::open(dir.path()).await.unwrap();
    for (a, b) in [
        ("Medici", "Albizzi"),
        ("Medici", "Barbadori"),
        ("Medici", "Ridolfi"),
        ("Medici", "Tornabuoni"),
        ("Strozzi", "Ridolfi"),
        ("Strozzi", "Peruzzi"),
        ("Peruzzi", "Bischeri"),
        ("Guadagni", "Tornabuoni"),
        ("Guadagni", "Albizzi"),
    ] {
        let statement = format!(
            r#"add (a:Family {{name: "{a}", bio: "The {a} family of Florence, bankers and merchants"}})-[:MARRIAGE]->(b:Family {{name: "{b}", bio: "The {b} family of Florence"}})"#
        );
        graph.execute_statement(&statement).await.unwrap();
    }
    // `add` creates a node per occurrence; merge duplicates is not needed for
    // these tests, the graph only has to be connected.
    graph
        .execute_statement("create index on Family(bio) type fulltext")
        .await
        .unwrap();
    (dir, graph)
}

fn settings(with_embeddings: bool) -> RunSettings {
    RunSettings {
        chat_provider: "ollama".into(),
        chat_model: "mock-chat".into(),
        embed_provider: with_embeddings.then(|| "ollama".into()),
        embed_model: with_embeddings.then(|| "mock-embed".into()),
        db_embedding_model: None,
    }
}

#[tokio::test]
async fn local_modes_ingest_search_expand_and_cite() {
    let (base, _) = mock_server().await;
    let (_dir, graph) = florentine().await;
    let chat = client(&base);

    let outcome = ingest::embed_label(
        &graph,
        &chat,
        &EmbedRequest {
            label: "Family".into(),
            properties: vec!["name".into(), "bio".into()],
            provider: "ollama".into(),
            model: "mock-embed".into(),
            db_model: None,
            batch_size: 4,
            limit: 1000,
            only_missing: true,
            allow_remote: false,
        },
        &Stop::never(),
    )
    .await
    .unwrap();
    assert_eq!(outcome.embedded, outcome.candidates);
    assert_eq!(outcome.dimension, Some(DIM));

    let embedder = QueryEmbedder {
        client: chat.clone(),
        provider_model: "mock-embed".into(),
        db_model: "mock-embed".into(),
    };
    for mode in [
        RagMode::Text,
        RagMode::Vector,
        RagMode::Hybrid,
        RagMode::HybridBfs,
        RagMode::HybridPpr,
    ] {
        let run = rag::run(RunInputs {
            graph: graph.clone(),
            db_path: "/tmp/test.db".into(),
            question: "Medici family bankers".into(),
            mode,
            settings: settings(true),
            params: RagParams {
                k: 3,
                depth: 1,
                max_nodes: 10,
                ..RagParams::default()
            },
            chat: chat.clone(),
            embedder: Some(embedder.clone()),
            remote: false,
            mcp: None,
        })
        .await;
        assert!(run.error.is_none(), "{mode:?}: {:?}", run.error);
        assert!(!run.seeds.is_empty(), "{mode:?}");
        assert!(run.context_text.contains("[n1]"), "{mode:?}");
        assert_eq!(run.cited_ids.first(), run.handles.get("n1"), "{mode:?}");
        assert_eq!(run.llm_calls, 1);
        if matches!(mode, RagMode::HybridBfs | RagMode::HybridPpr) {
            assert!(
                run.context_node_ids.len() > run.seeds.len(),
                "{mode:?} should expand"
            );
            assert!(!run.context_edges.is_empty(), "{mode:?}");
        }
        if mode == RagMode::Text {
            assert!(run.seeds.iter().all(|s| s.vector_rank.is_none()));
        }
    }

    // Model tag mismatch is reported, not hidden.
    let wrong = QueryEmbedder {
        db_model: "other-model".into(),
        ..embedder
    };
    let run = rag::run(RunInputs {
        graph: graph.clone(),
        db_path: "/tmp/test.db".into(),
        question: "Medici".into(),
        mode: RagMode::Vector,
        settings: settings(true),
        params: RagParams::default(),
        chat,
        embedder: Some(wrong),
        remote: false,
        mcp: None,
    })
    .await;
    assert!(
        run.error.as_deref().unwrap_or("").contains("other-model"),
        "{:?}",
        run.error
    );
}

#[tokio::test]
async fn agentic_mode_calls_graph_tools() {
    let (base, _) = mock_server().await;
    let (_dir, graph) = florentine().await;
    let run = rag::run(RunInputs {
        graph,
        db_path: "/tmp/test.db".into(),
        question: "What is in this graph?".into(),
        mode: RagMode::Agentic,
        settings: settings(false),
        params: RagParams::default(),
        chat: client(&base),
        embedder: None,
        remote: false,
        mcp: None,
    })
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    assert_eq!(run.tool_calls.len(), 1);
    assert_eq!(run.tool_calls[0].name, "schema_info");
    assert!(run.tool_calls[0].ok);
    assert!(run.tool_calls[0].result_preview.contains("Family"));
    assert_eq!(run.answer, "The schema has Family nodes.");
    assert_eq!(run.llm_calls, 2);
}

#[tokio::test]
async fn communities_reports_and_global_answer() {
    let (base, calls) = mock_server().await;
    let (_dir, graph) = florentine().await;
    let chat = client(&base);

    let built = communities::build(
        &graph,
        &BuildOptions {
            max_cluster_size: 4,
            ..BuildOptions::default()
        },
    )
    .await
    .unwrap();
    assert!(built.communities > 0);
    let status = communities::status(&graph).await.unwrap();
    assert_eq!(status.missing, built.communities);

    let written =
        communities::write_reports(&graph, &chat, "mock-chat", None, 100, None, &Stop::never())
            .await
            .unwrap();
    assert!(written.failed.is_empty(), "{:?}", written.failed);
    assert_eq!(written.written, built.communities);
    assert_eq!(communities::status(&graph).await.unwrap().missing, 0);

    // Rebuilding the same partition keeps keys, so reports stay fresh.
    let again = communities::build(
        &graph,
        &BuildOptions {
            max_cluster_size: 4,
            ..BuildOptions::default()
        },
    )
    .await
    .unwrap();
    assert!(again.unchanged, "{again:?}");
    let status = communities::status(&graph).await.unwrap();
    assert_eq!(status.missing + status.stale, 0);

    let reports = communities::list_reports(&graph, None, 50).await.unwrap();
    assert_eq!(reports.len(), built.communities);
    assert_eq!(reports[0]["title"], "Marriage bloc");

    let before = calls.load(Ordering::SeqCst);
    let answer = communities::global_answer(
        &graph,
        &chat,
        "mock-chat",
        "What holds Florence together?",
        None,
        50,
        200,
    )
    .await
    .unwrap();
    assert!(!answer.answer.is_empty());
    assert_eq!(answer.partial_answers.len(), reports.len().div_ceil(8));
    assert_eq!(calls.load(Ordering::SeqCst) - before, answer.llm_calls);

    // Lab nodes are not clustered on the next build.
    let tools = GraphTools {
        graph: graph.clone(),
        embedder: None,
    };
    let schema = tools.schema_info().await.unwrap();
    let labels: Vec<_> = schema["labels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l["label"].as_str().unwrap().to_string())
        .collect();
    assert!(labels.contains(&"Community".to_string()) && labels.contains(&"Report".to_string()));
}

#[tokio::test]
async fn read_only_tool_rejects_writes_against_the_engine() {
    let (_dir, graph) = florentine().await;
    let tools = GraphTools {
        graph: graph.clone(),
        embedder: None,
    };
    let before = graph.get_schema().await.unwrap().total_nodes;
    let err = tools
        .call("nql_query", &json!({"query": "add (x:Evil {name: \"x\"})"}))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("only read statements"));
    assert_eq!(graph.get_schema().await.unwrap().total_nodes, before);
    let ok = tools
        .call(
            "nql_query",
            &json!({"query": "find count(*) from (n:Family)"}),
        )
        .await
        .unwrap();
    assert_eq!(ok["row_count"], 1);
}

#[tokio::test]
async fn mcp_server_needs_token_and_serves_graph_tools() {
    use rmcp::ServiceExt;
    use rmcp::model::CallToolRequestParams;
    use rmcp::transport::StreamableHttpClientTransport;
    use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
    use rmcp::transport::streamable_http_server::{
        session::local::LocalSessionManager,
        tower::{StreamableHttpServerConfig, StreamableHttpService},
    };

    let (_dir, graph) = florentine().await;
    let token = Arc::new("t".repeat(32));
    let service = StreamableHttpService::new(
        move || Ok(super::mcp_server::LabMcpServer::fixed(graph.clone())),
        Arc::new(LocalSessionManager::default()),
        StreamableHttpServerConfig::default(),
    );
    // Same composition as the real server: lab API and MCP merged into an app.
    let lab_api =
        super::web::guard_lab_api(Router::new().route("/api/lab/ping", get(|| async { "pong" })));
    let app = Router::new()
        .route("/", get(|| async { "index" }))
        .merge(lab_api)
        .merge(super::web::mcp_routes(service, token.clone()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let url = format!("http://{addr}/mcp");

    // The guards cover their own routes only: unknown paths stay 404 and the
    // rest of the app needs no token.
    let http = reqwest::Client::new();
    let status = |path: &'static str| {
        let http = http.clone();
        async move {
            http.get(format!("http://{addr}{path}"))
                .send()
                .await
                .unwrap()
                .status()
        }
    };
    assert_eq!(status("/").await, 200);
    assert_eq!(status("/no-such-page").await, 404);
    assert_eq!(status("/api/lab/ping").await, 200);
    assert_eq!(status("/mcp").await, 401);

    let anonymous = StreamableHttpClientTransport::with_client(
        reqwest::Client::new(),
        StreamableHttpClientTransportConfig::with_uri(url.clone()),
    );
    assert!(
        ().serve(anonymous).await.is_err(),
        "no token must be refused"
    );

    let transport = StreamableHttpClientTransport::with_client(
        reqwest::Client::new(),
        StreamableHttpClientTransportConfig::with_uri(url).auth_header(token.as_str()),
    );
    let client = ().serve(transport).await.unwrap();
    let tools = client.list_all_tools().await.unwrap();
    let names: Vec<_> = tools.iter().map(|t| t.name.to_string()).collect();
    assert!(
        names.contains(&"nql_query".to_string()) && names.contains(&"neighborhood".to_string())
    );

    let mut args = rmcp::model::JsonObject::new();
    args.insert("query".into(), json!("find count(*) from (n:Family)"));
    let result = client
        .call_tool(CallToolRequestParams::new("nql_query").with_arguments(args))
        .await
        .unwrap();
    assert_eq!(result.is_error, Some(false));
    let text = result.content[0].as_text().unwrap().text.clone();
    assert!(text.contains("count(*)"), "{text}");

    let mut args = rmcp::model::JsonObject::new();
    args.insert("query".into(), json!("delete (n:Family)"));
    let result = client
        .call_tool(CallToolRequestParams::new("nql_query").with_arguments(args))
        .await
        .unwrap();
    assert_eq!(result.is_error, Some(true));
    client.cancel().await.unwrap();
}

#[tokio::test]
async fn lab_api_guard_rejects_foreign_hosts_and_origins() {
    let app = Router::new().route("/api/lab/ping", get(|| async { "pong" }));
    let app = super::web::guard_lab_api(app);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let http = reqwest::Client::new();
    let url = format!("http://{addr}/api/lab/ping");

    let ok = http.get(&url).send().await.unwrap();
    assert_eq!(ok.status(), 200);
    let same_origin = http
        .get(&url)
        .header("origin", format!("http://{addr}"))
        .send()
        .await
        .unwrap();
    assert_eq!(same_origin.status(), 200);
    let rebinding = http
        .get(&url)
        .header("host", "attacker.example")
        .send()
        .await
        .unwrap();
    assert_eq!(rebinding.status(), 403);
    let cross_site = http
        .get(&url)
        .header("origin", "http://attacker.example")
        .send()
        .await
        .unwrap();
    assert_eq!(cross_site.status(), 403);
}

#[tokio::test]
async fn provider_lists_models_from_mock() {
    let (base, _) = mock_server().await;
    let models = client(&base).list_models().await.unwrap();
    assert_eq!(models, vec!["mock-chat", "mock-embed"]);
}

/// Serves `graph` as the lab MCP server behind a bearer token; returns the URL.
async fn serve_mcp(graph: Graph, token: &str) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let token = Arc::new(token.to_string());
    tokio::spawn(async move {
        super::mcp_server::serve_graph(graph, listener, token, std::future::pending())
            .await
            .unwrap()
    });
    format!("http://{addr}/mcp")
}

#[tokio::test]
async fn external_mcp_server_through_the_hub_and_the_agentic_loop() {
    use super::mcp_client::{McpHub, namespaced};

    // The "external" server is the lab's own MCP server over another graph.
    let (_remote_dir, remote_graph) = florentine().await;
    let token = "x".repeat(24);
    let url = serve_mcp(remote_graph, &token).await;
    let token_var = "NDBSTUDIO_TEST_MCP_TOKEN_HUB";
    // SAFETY: the variable name is unique to this test.
    unsafe { std::env::set_var(token_var, &token) };

    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("lab.json");
    // A dot in the name exercises the sanitized lookup.
    let server = "graph.remote";
    std::fs::write(
        &config,
        json!({"mcp_servers": {server: {"url": url, "bearer_token_env": token_var}}}).to_string(),
    )
    .unwrap();
    let hub = McpHub::new(config);
    hub.reload().await.unwrap();
    hub.connect(server).await.unwrap();
    let statuses = hub.statuses().await;
    assert!(statuses[0].connected, "{:?}", statuses[0].error);
    assert!(!statuses[0].remote, "a loopback URL is local");

    let servers = vec![server.to_string()];
    let specs = hub.tool_specs(&servers).await;
    let tool = namespaced(server, "nql_query");
    assert!(
        specs.iter().any(|s| s.name == tool),
        "{:?}",
        specs.iter().map(|s| &s.name).collect::<Vec<_>>()
    );
    let direct = hub
        .call(&tool, &json!({"query": "find count(*) from (n:Family)"}))
        .await
        .unwrap();
    assert!(direct.to_string().contains("count(*)"), "{direct}");

    // The agentic mode offers the MCP tools and routes the call through the hub.
    let (base, _) = mock_server().await;
    let (_dir, graph) = florentine().await;
    let run = rag::run(RunInputs {
        graph,
        db_path: "/tmp/test.db".into(),
        question: "How many families?".into(),
        mode: RagMode::Agentic,
        settings: settings(false),
        params: RagParams {
            mcp_servers: servers,
            ..RagParams::default()
        },
        chat: client(&base),
        embedder: None,
        remote: false,
        mcp: Some(&hub),
    })
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    assert_eq!(run.tool_calls.len(), 1);
    assert_eq!(run.tool_calls[0].name, tool);
    assert!(run.tool_calls[0].ok, "{}", run.tool_calls[0].result_preview);
    assert!(run.tool_calls[0].result_preview.contains("count(*)"));

    hub.disconnect(server).await.unwrap();
    assert!(!hub.statuses().await[0].connected);
}

#[tokio::test]
async fn retrieval_skips_community_and_report_nodes() {
    let (base, _) = mock_server().await;
    let (_dir, graph) = florentine().await;
    let chat = client(&base);
    ingest::embed_label(
        &graph,
        &chat,
        &EmbedRequest {
            label: "Family".into(),
            properties: Vec::new(),
            provider: "ollama".into(),
            model: "mock-embed".into(),
            db_model: None,
            batch_size: 16,
            limit: 1000,
            only_missing: true,
            allow_remote: false,
        },
        &Stop::never(),
    )
    .await
    .unwrap();
    let embedder = QueryEmbedder {
        client: chat.clone(),
        provider_model: "mock-embed".into(),
        db_model: "mock-embed".into(),
    };
    communities::build(
        &graph,
        &BuildOptions {
            max_cluster_size: 4,
            ..BuildOptions::default()
        },
    )
    .await
    .unwrap();
    // Reports get vectors under the same model tag as the families.
    let written = communities::write_reports(
        &graph,
        &chat,
        "mock-chat",
        None,
        100,
        Some(&embedder),
        &Stop::never(),
    )
    .await
    .unwrap();
    assert!(written.written > 0);

    for mode in [RagMode::Vector, RagMode::HybridBfs, RagMode::HybridPpr] {
        let run = rag::run(RunInputs {
            graph: graph.clone(),
            db_path: "/tmp/test.db".into(),
            // Words from the report summaries, so reports would rank high.
            question: "Families tied by marriage bloc".into(),
            mode,
            settings: settings(true),
            params: RagParams {
                k: 20,
                depth: 2,
                max_nodes: 100,
                ..RagParams::default()
            },
            chat: chat.clone(),
            embedder: Some(embedder.clone()),
            remote: false,
            mcp: None,
        })
        .await;
        assert!(run.error.is_none(), "{mode:?}: {:?}", run.error);
        assert!(!run.seeds.is_empty(), "{mode:?}");
        assert!(
            !run.context_text.contains("(Community)") && !run.context_text.contains("(Report)"),
            "{mode:?} leaked lab nodes:\n{}",
            run.context_text
        );
        assert!(
            run.context_edges
                .iter()
                .all(|e| !super::tools::LAB_EDGE_TYPES.contains(&e.edge_type.as_str())),
            "{mode:?} walked lab edges"
        );
    }
}

// ── TUI lab ───────────────────────────────────────────────────────────────

fn tui_service(
    base: &str,
    runs_dir: &std::path::Path,
    with_remote: bool,
) -> super::service::LabService {
    let mut providers = vec![ProviderConfig {
        id: "ollama".into(),
        label: "Mock".into(),
        kind: ProviderKind::OpenAiCompatible,
        base_url: base.into(),
        api_key: None,
        remote: false,
        supports_embeddings: true,
    }];
    if with_remote {
        providers.push(ProviderConfig {
            id: "hosted".into(),
            label: "Hosted mock".into(),
            kind: ProviderKind::OpenAiCompatible,
            base_url: base.into(),
            api_key: None,
            remote: true,
            supports_embeddings: false,
        });
    }
    super::service::LabService {
        providers: Arc::new(providers),
        hub: super::mcp_client::McpHub::new(runs_dir.join("lab.json")),
        runs: Arc::new(super::runs::RunStore::new(runs_dir.join("runs"))),
        evals: Arc::new(super::evals::EvalStore::new(runs_dir.join("evals"))),
    }
}

#[tokio::test]
async fn stored_vector_tags_follow_what_was_embedded() {
    let (base, _) = mock_server().await;
    let (_dir, graph) = florentine().await;
    let runs = tempfile::tempdir().unwrap();
    let service = tui_service(&base, runs.path(), false);

    // `mock-embed` looks like an embedding model, so it is probed; nothing yet.
    assert!(service.stored_vector_tags(&graph, &[]).await.is_empty());

    ingest::embed_label(
        &graph,
        &client(&base),
        &EmbedRequest {
            label: "Family".into(),
            properties: vec!["bio".into()],
            provider: "ollama".into(),
            model: "mock-embed".into(),
            db_model: None,
            batch_size: 8,
            limit: 1000,
            only_missing: true,
            allow_remote: false,
        },
        &Stop::never(),
    )
    .await
    .unwrap();

    let tags = service
        .stored_vector_tags(&graph, &["custom-tag".to_string()])
        .await;
    assert_eq!(tags.len(), 1, "{tags:?}");
    let tag = &tags[0];
    assert_eq!(tag.tag, "mock-embed");
    assert_eq!(tag.provider.as_deref(), Some("ollama"));
    assert_eq!(tag.dimension, DIM);
    assert!(tag.found > 0 && tag.found == tag.sampled, "{tag:?}");
}

#[tokio::test]
async fn evaluation_sets_resolve_anchors_score_runs_and_keep_reports() {
    use super::rag::RagMode;
    use super::service::{EvalQuestionInput, EvalSetInput, LabError};

    let (base, chat_calls) = mock_server().await;
    let (_dir, graph) = florentine().await;
    let runs = tempfile::tempdir().unwrap();
    let service = tui_service(&base, runs.path(), false);

    let input = |anchors: &[&str]| EvalSetInput {
        id: None,
        name: "Marriages".into(),
        questions: vec![EvalQuestionInput {
            question: "Medici bankers".into(),
            anchors: anchors.iter().map(|a| a.to_string()).collect(),
            expected: vec!["medici".into()],
        }],
    };
    match service
        .save_eval(&graph, "/db", input(&["Medici", "Nobody"]))
        .await
    {
        Err(LabError::BadRequest(message)) => assert!(message.contains("Nobody"), "{message}"),
        other => panic!("an unknown anchor must be refused, got {other:?}"),
    }
    let set = service
        .save_eval(&graph, "/db", input(&["medici", "Ridolfi"]))
        .await
        .unwrap();
    let anchors = &set.questions[0].anchors;
    assert_eq!(anchors.len(), 2);
    assert!(
        anchors[0].ids.len() > 1,
        "the fixture has several Medici nodes; all count"
    );

    // Retrieval only: no chat call, global is dropped, seeds and context scored.
    let params = super::rag::RagParams {
        retrieval_only: true,
        k: 5,
        ..Default::default()
    };
    let modes = [RagMode::Text, RagMode::HybridBfs, RagMode::Global];
    let cells = service
        .eval_question(
            graph.clone(),
            "/db",
            &set.id,
            0,
            &modes,
            &settings(false),
            &params,
            false,
        )
        .await
        .unwrap();
    assert_eq!(
        chat_calls.load(Ordering::SeqCst),
        0,
        "retrieval only spends no model call"
    );
    assert_eq!(
        cells.iter().map(|c| c.mode).collect::<Vec<_>>(),
        vec![RagMode::Text, RagMode::HybridBfs]
    );
    for cell in &cells {
        assert!(cell.error.is_none(), "{:?}", cell.error);
        assert!(cell.context_recall.unwrap() > 0.0, "{cell:?}");
        assert_eq!(cell.keyword_recall, None, "no answer to check");
    }
    assert!(
        service.runs.list("/db", 10).is_empty(),
        "evaluation runs stay out of the history"
    );

    let (saved, event) = service
        .save_eval_report(
            "/db",
            &set.id,
            super::service::LabService::eval_modes(&modes, &params).unwrap(),
            &settings(false),
            &params,
            cells,
        )
        .unwrap();
    assert_eq!(saved.reports.len(), 1);
    assert!(event.label.contains("Marriages"), "{}", event.label);
    let summary = super::evals::summarize(&saved.reports[0]);
    assert_eq!(summary.len(), 2);
    assert!(summary.iter().all(|m| m.context_recall.is_some()));

    // With the model: the answer is scored too.
    let cells = service
        .eval_question(
            graph.clone(),
            "/db",
            &set.id,
            0,
            &[RagMode::Text],
            &settings(false),
            &super::rag::RagParams::default(),
            false,
        )
        .await
        .unwrap();
    assert_eq!(chat_calls.load(Ordering::SeqCst), 1);
    assert!(cells[0].keyword_recall.is_some());
}

#[tokio::test]
async fn retrieval_only_skips_chat_consent_but_not_embedder_consent() {
    use super::rag::{RagMode, RagParams};
    use super::service::LabError;

    let (base, chat_calls) = mock_server().await;
    let runs = tempfile::tempdir().unwrap();
    let mut service = tui_service(&base, runs.path(), true);
    let mut providers = (*service.providers).clone();
    providers.push(ProviderConfig {
        id: "hosted-embed".into(),
        label: "Hosted embeddings".into(),
        kind: ProviderKind::OpenAiCompatible,
        base_url: base.clone(),
        api_key: None,
        remote: true,
        supports_embeddings: true,
    });
    service.providers = Arc::new(providers);
    let retrieval = RagParams {
        retrieval_only: true,
        ..Default::default()
    };
    let remote_chat = RunSettings {
        chat_provider: "hosted".into(),
        ..settings(false)
    };
    // A remote chat model is not used when only retrieving locally.
    let (_, _, remote) = service
        .prepare(&remote_chat, &retrieval, RagMode::Text, false)
        .await
        .unwrap();
    assert!(!remote);
    // Global needs the model to retrieve, so it still asks.
    assert!(matches!(
        service
            .prepare(&remote_chat, &retrieval, RagMode::Global, false)
            .await,
        Err(LabError::ConsentRequired(_))
    ));
    // The question is still embedded remotely: that asks too.
    let remote_embed = RunSettings {
        embed_provider: Some("hosted-embed".into()),
        embed_model: Some("mock-embed".into()),
        ..settings(false)
    };
    assert!(matches!(
        service
            .prepare(&remote_embed, &retrieval, RagMode::Vector, false)
            .await,
        Err(LabError::ConsentRequired(_))
    ));
    assert_eq!(chat_calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn streamed_runs_report_steps_and_text_and_match_plain_runs() {
    use super::rag::{RunEvent, run_with_events};

    let (base, _) = mock_server().await;
    let (_dir, graph) = florentine().await;
    let chat = client(&base);
    let inputs = |mode| RunInputs {
        graph: graph.clone(),
        db_path: "/tmp/test.db".into(),
        question: "Medici family".into(),
        mode,
        settings: settings(false),
        params: RagParams::default(),
        chat: chat.clone(),
        embedder: None,
        remote: false,
        mcp: None,
    };
    for mode in [RagMode::Text, RagMode::Agentic] {
        let plain = rag::run(inputs(mode)).await;
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let streamed = run_with_events(inputs(mode), Some(tx)).await;
        assert!(streamed.error.is_none(), "{:?}", streamed.error);
        assert_eq!(streamed.answer, plain.answer, "{mode:?}");
        assert_eq!(streamed.usage, plain.usage, "{mode:?}");
        let mut steps = Vec::new();
        let mut text = String::new();
        while let Ok(event) = rx.try_recv() {
            match event {
                RunEvent::Step(step) => steps.push(step.name),
                RunEvent::Text { text: t } => text.push_str(&t),
            }
        }
        assert_eq!(
            steps,
            streamed
                .steps
                .iter()
                .map(|s| s.name.clone())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            text, streamed.answer,
            "the text events add up to the answer"
        );
    }
}

#[tokio::test]
async fn execute_run_with_events_streams_and_still_stores_the_run() {
    let (base, _) = mock_server().await;
    let (_dir, graph) = florentine().await;
    let runs = tempfile::tempdir().unwrap();
    let service = tui_service(&base, runs.path(), false);
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let (run, _) = service
        .execute_run(
            graph,
            "/db".into(),
            "Medici family",
            RagMode::Text,
            &settings(false),
            &RagParams::default(),
            false,
            Some(tx),
        )
        .await
        .unwrap();
    let mut events = 0;
    while rx.try_recv().is_ok() {
        events += 1;
    }
    assert!(events > run.steps.len(), "steps and text events");
    assert_eq!(
        service.runs.list("/db", 10).len(),
        1,
        "a streamed run is stored"
    );
}

#[tokio::test]
async fn streaming_falls_back_when_the_server_does_not_stream() {
    let (base, calls) = mock_server().await;
    let chat = client(&base);
    for model in ["mock-chat", "mock-ignores-stream", "mock-refuses-stream"] {
        let mut pieces = Vec::new();
        let reply = chat
            .chat_stream(
                &ChatRequest {
                    model: model.into(),
                    system: None,
                    messages: vec![Message::user("hello")],
                    tools: Vec::new(),
                    max_tokens: 50,
                    temperature: None,
                },
                &mut |t: &str| pieces.push(t.to_string()),
            )
            .await
            .unwrap();
        assert_eq!(reply.text(), "The Medici are central [n1].", "{model}");
        assert_eq!(pieces.concat(), reply.text(), "{model}");
        assert_eq!(reply.usage.output_tokens, 5, "{model}");
        if model == "mock-chat" {
            assert!(pieces.len() > 1, "a streaming server sends pieces");
        }
    }
    // The refusing server is asked twice: streamed, then plain.
    assert_eq!(calls.load(Ordering::SeqCst), 4);
}

/// Polls the screen until `done` holds, collecting timeline records.
async fn pump(
    screen: &mut super::tui::LabScreen,
    records: &mut Vec<crate::tui_lab::LabRecord>,
    done: impl Fn(&super::tui::LabScreen) -> bool,
) {
    for _ in 0..400 {
        records.extend(screen.poll());
        if done(screen) {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
    panic!("the lab did not finish in time");
}

fn key(code: crossterm::event::KeyCode) -> crossterm::event::KeyEvent {
    crossterm::event::KeyEvent::new(code, crossterm::event::KeyModifiers::NONE)
}

#[tokio::test]
async fn tui_lab_prepares_compares_records_and_links_nodes() {
    use crate::tui_lab::LabOutcome;
    use crossterm::event::KeyCode;

    let (base, _) = mock_server().await;
    let (_dir, graph) = florentine().await;
    let store = tempfile::tempdir().unwrap();
    let mut screen = super::tui::LabScreen::with_service(tui_service(&base, store.path(), false));
    let mut records = Vec::new();
    screen.open(graph.clone(), "/tmp/florentine.db").unwrap();
    // Local models are listed on open and become the defaults.
    pump(&mut screen, &mut records, |s| {
        s.test_state().0 == "mock-chat"
    })
    .await;

    screen.command("prep embed Family name,bio");
    pump(&mut screen, &mut records, |s| !s.test_state().3).await;
    assert!(
        records
            .iter()
            .any(|r| r.label.starts_with("lab: embed Family")
                && matches!(r.change, crate::session::ChangeKind::DataWrite)),
        "{records:?}"
    );

    assert!(
        screen
            .command("modes vector,hybrid+ppr")
            .contains("hybrid+ppr")
    );
    assert!(screen.command("modes nonsense").contains("unknown mode"));
    assert!(screen.command("set k 5").contains("k = 5"));
    assert!(screen.command("set k zero").contains("not valid"));
    screen.command("ask Who married the Medici?");
    pump(&mut screen, &mut records, |s| !s.test_state().3).await;
    let (_, runs, _, _, _) = screen.test_state();
    assert_eq!(runs.len(), 2);
    assert!(runs.iter().all(|r| r.error.is_none()), "{runs:?}");
    assert_eq!(runs[1].mode, RagMode::HybridPpr);
    let context = runs[0].context_node_ids.clone();
    assert!(!context.is_empty());
    let runs_recorded = records
        .iter()
        .filter(|r| r.label.starts_with("lab: "))
        .count();
    assert!(runs_recorded >= 3, "embed + two runs: {records:?}");

    // Context tab, then `g` on the first node hands it to the Graph panel.
    screen.handle_key(key(KeyCode::Char('3')));
    screen.handle_key(key(KeyCode::Tab));
    match screen.handle_key(key(KeyCode::Char('g'))) {
        LabOutcome::FocusNode(id) => assert!(context.contains(&id), "{id}"),
        other => panic!("expected a node, got {other:?}"),
    }

    // The picked run becomes an evaluation question; a retrieval-only
    // evaluation then scores it in the ticked modes and shows the matrix.
    screen.command("eval add Marriages");
    pump(&mut screen, &mut records, |s| !s.test_state().3).await;
    screen.command("eval run Marriages");
    pump(&mut screen, &mut records, |s| s.eval_view_name().is_some()).await;
    assert!(
        records.iter().any(|r| r.label == "lab: eval Marriages"),
        "{records:?}"
    );
    let backend = ratatui::backend::TestBackend::new(140, 40);
    let mut terminal = ratatui::Terminal::new(backend).unwrap();
    terminal.draw(|f| screen.draw(f, f.area())).unwrap();
    let text: String = terminal
        .backend()
        .buffer()
        .content()
        .iter()
        .map(|c| c.symbol())
        .collect();
    assert!(
        text.contains("Evaluation") && text.contains("mean"),
        "{text}"
    );
    screen.handle_key(key(KeyCode::Esc));
    assert!(screen.eval_view_name().is_none());
    assert!(screen.command("eval run").contains("usage"));

    // The screen renders runs, the trace and the header.
    let backend = ratatui::backend::TestBackend::new(140, 40);
    let mut terminal = ratatui::Terminal::new(backend).unwrap();
    screen.handle_key(key(KeyCode::Char('2')));
    terminal.draw(|f| screen.draw(f, f.area())).unwrap();
    let text: String = terminal
        .backend()
        .buffer()
        .content()
        .iter()
        .map(|c| c.symbol())
        .collect();
    assert!(
        text.contains("LAB") && text.contains("hybrid+ppr") && text.contains("█"),
        "{text}"
    );

    // History reads the stored runs back.
    screen.handle_key(key(KeyCode::Char('H')));
    let (_, runs, _, _, history) = screen.test_state();
    assert!(history && runs.len() == 2);
    assert_eq!(
        screen.handle_key(key(KeyCode::Char('q'))),
        LabOutcome::Close
    );
}

#[tokio::test]
async fn tui_lab_asks_before_sending_to_a_remote_model() {
    use crossterm::event::KeyCode;

    let (base, calls) = mock_server().await;
    let (_dir, graph) = florentine().await;
    let store = tempfile::tempdir().unwrap();
    let mut screen = super::tui::LabScreen::with_service(tui_service(&base, store.path(), true));
    let mut records = Vec::new();
    screen.open(graph, "/tmp/florentine.db").unwrap();
    pump(&mut screen, &mut records, |s| !s.test_state().0.is_empty()).await;
    assert!(
        screen
            .command("model chat hosted/mock-chat")
            .contains("hosted/mock-chat")
    );
    screen.command("model embed none");
    screen.command("modes text");

    screen.command("ask Who are the Medici?");
    pump(&mut screen, &mut records, |s| s.test_state().2).await;
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "nothing sent before consent"
    );
    screen.handle_key(key(KeyCode::Char('n')));
    let (_, runs, pending, _, _) = screen.test_state();
    assert!(!pending && runs.is_empty());
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    screen.command("ask Who are the Medici?");
    pump(&mut screen, &mut records, |s| s.test_state().2).await;
    screen.handle_key(key(KeyCode::Char('y')));
    pump(&mut screen, &mut records, |s| {
        s.test_state().1.len() == 1 && !s.test_state().3
    })
    .await;
    let (_, runs, _, _, _) = screen.test_state();
    assert!(runs[0].remote && runs[0].error.is_none(), "{runs:?}");
    assert!(calls.load(Ordering::SeqCst) >= 1);
}

#[tokio::test]
async fn tui_lab_serves_the_database_over_mcp() {
    use rmcp::ServiceExt;
    use rmcp::transport::StreamableHttpClientTransport;
    use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;

    let (base, _) = mock_server().await;
    let (_dir, graph) = florentine().await;
    let store = tempfile::tempdir().unwrap();
    let mut screen = super::tui::LabScreen::with_service(tui_service(&base, store.path(), false));
    screen.open(graph, "/tmp/florentine.db").unwrap();

    assert!(screen.command("mcp serve 0.0.0.0:0").contains("loopback"));
    let reply = screen.command("mcp serve 127.0.0.1:0");
    let url = reply
        .split_whitespace()
        .find(|w| w.starts_with("http://127.0.0.1:"))
        .expect("url in the reply")
        .to_string();
    let token = reply
        .split("Bearer ")
        .nth(1)
        .unwrap()
        .trim_end_matches('"')
        .to_string();

    let anonymous = StreamableHttpClientTransport::with_client(
        reqwest::Client::new(),
        StreamableHttpClientTransportConfig::with_uri(url.clone()),
    );
    assert!(
        ().serve(anonymous).await.is_err(),
        "no token must be refused"
    );
    let transport = StreamableHttpClientTransport::with_client(
        reqwest::Client::new(),
        StreamableHttpClientTransportConfig::with_uri(url).auth_header(token),
    );
    let client = ().serve(transport).await.unwrap();
    let tools = client.list_all_tools().await.unwrap();
    assert!(tools.iter().any(|t| t.name == "nql_query"));
    client.cancel().await.unwrap();
    assert_eq!(screen.command("mcp stop"), "MCP server stopped");
}

/// Waits until the mock model got more than `before` requests, then closes
/// the project in the workbench.
async fn close_once_the_model_is_called(
    workbench: &Arc<tokio::sync::RwLock<crate::workbench::WorkbenchState>>,
    calls: &AtomicUsize,
    before: usize,
) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while calls.load(Ordering::SeqCst) <= before {
        assert!(
            std::time::Instant::now() < deadline,
            "the model was never called"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    workbench.write().await.close_project().unwrap();
}

#[tokio::test]
async fn closing_the_project_drops_lab_runs_and_frees_the_database() {
    use crate::workbench::WorkbenchState;

    let (base, calls) = mock_server().await;
    let (dir, graph) = florentine().await;
    let runs_dir = tempfile::tempdir().unwrap();
    let service = tui_service(&base, runs_dir.path(), false);
    let runs = service.runs.clone();
    let db_path = dir.path().to_string_lossy().to_string();
    let workbench = Arc::new(tokio::sync::RwLock::new(
        WorkbenchState::with_graph_for_tests(&db_path, graph),
    ));
    let app = super::web::api_for_tests(workbench.clone(), service);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let http = reqwest::Client::new();
    let body = json!({
        "question": "Who are the Medici?",
        "mode": "agentic",
        "settings": {"chat_provider": "ollama", "chat_model": "mock-slow"},
    });

    // A plain run: the reply comes when the project is closed, not when the
    // model answers 30 s later.
    let started = std::time::Instant::now();
    let before = calls.load(Ordering::SeqCst);
    let request = http
        .post(format!("http://{addr}/api/lab/run"))
        .json(&body)
        .send();
    let (response, ()) = tokio::join!(
        request,
        close_once_the_model_is_called(&workbench, &calls, before)
    );
    let response = response.unwrap();
    assert_eq!(response.status(), 409);
    let error: Value = response.json().await.unwrap();
    assert_eq!(error["code"], "project_closed");
    assert!(started.elapsed() < std::time::Duration::from_secs(10));
    // The run dropped its graph handle: the database opens again at once.
    let graph = Graph::open(dir.path()).await.unwrap();
    *workbench.write().await = WorkbenchState::with_graph_for_tests(&db_path, graph);

    // A streamed run ends with an `error` event and no `done`.
    let before = calls.load(Ordering::SeqCst);
    let request = async {
        http.post(format!("http://{addr}/api/lab/run/stream"))
            .json(&body)
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap()
    };
    let (events, ()) = tokio::join!(
        request,
        close_once_the_model_is_called(&workbench, &calls, before)
    );
    assert!(events.contains("event: error"), "{events}");
    assert!(events.contains("the project was closed"), "{events}");
    assert!(events.contains(r#""code":"project_closed""#), "{events}");
    assert!(!events.contains("event: done"), "{events}");
    assert!(started.elapsed() < std::time::Duration::from_secs(20));
    Graph::open(dir.path()).await.unwrap();

    assert!(runs.list(&db_path, 10).is_empty());
}

#[tokio::test]
async fn embedding_stops_between_batches_once_the_project_is_closed() {
    let (base, _) = mock_server().await;
    let (dir, graph) = florentine().await;
    let mut workbench = crate::workbench::WorkbenchState::with_graph_for_tests(
        &dir.path().to_string_lossy(),
        graph.clone(),
    );
    let guard = workbench.project_guard();
    assert!(!Stop::on_close(guard.clone()).requested());
    workbench.close_project().unwrap();
    assert!(Stop::on_close(guard.clone()).requested());
    // A guard taken after the close is for the next project, not closed.
    assert!(!workbench.project_guard().is_closed());

    let outcome = ingest::embed_label(
        &graph,
        &client(&base),
        &EmbedRequest {
            label: "Family".into(),
            properties: Vec::new(),
            provider: "ollama".into(),
            model: "mock-embed".into(),
            db_model: None,
            batch_size: 4,
            limit: 1000,
            only_missing: true,
            allow_remote: false,
        },
        &Stop::on_close(guard),
    )
    .await
    .unwrap();
    assert!(outcome.stopped);
    assert_eq!(outcome.embedded, 0);
}
