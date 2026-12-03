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

use super::communities::{self, BuildOptions};
use super::ingest::{self, EmbedRequest};
use super::providers::{ProviderClient, ProviderConfig, ProviderKind};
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
async fn mock_chat(Json(body): Json<Value>) -> Json<Value> {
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
    Json(json!({
        "choices": [{"message": message, "finish_reason": if message.get("tool_calls").is_some() { "tool_calls" } else { "stop" }}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5}
    }))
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

    let written = communities::write_reports(&graph, &chat, "mock-chat", None, 100, None)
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
    use rmcp::transport::streamable_http_server::{
        session::local::LocalSessionManager,
        tower::{StreamableHttpServerConfig, StreamableHttpService},
    };
    let service = StreamableHttpService::new(
        move || Ok(super::mcp_server::LabMcpServer::fixed(graph.clone())),
        Arc::new(LocalSessionManager::default()),
        StreamableHttpServerConfig::default(),
    );
    let app =
        Router::new()
            .nest_service("/mcp", service)
            .layer(axum::middleware::from_fn_with_state(
                Arc::new(token.to_string()),
                super::web::require_bearer,
            ));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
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
    let written =
        communities::write_reports(&graph, &chat, "mock-chat", None, 100, Some(&embedder))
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
