use mongodb_voyageai::{Client, Config, Error, model};

fn mock_config(server_url: String) -> Config {
    Config {
        api_key: Some("test_api_key".into()),
        host: server_url,
        version: "v1".into(),
        timeout: None,
    }
}

#[tokio::test]
async fn rerank_success() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/rerank")
        .match_header("authorization", "Bearer test_api_key")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(
            r#"{
            "object": "list",
            "data": [{"index": 0, "relevance_score": 0.5}],
            "model": "rerank-2",
            "usage": {"total_tokens": 8}
        }"#,
        )
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let rerank = client
        .rerank("Welcome!", "Greetings!")
        .send()
        .await
        .unwrap();

    assert_eq!(rerank.model, "rerank-2");
    assert_eq!(rerank.usage.total_tokens, 8);
    assert_eq!(rerank.results.len(), 1);
    assert_eq!(rerank.results[0].index, 0);
    assert_eq!(rerank.results[0].relevance_score, 0.5);
    mock.assert_async().await;
}

#[tokio::test]
async fn rerank_with_all_params() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/rerank")
        .match_body(mockito::Matcher::Json(serde_json::json!({
            "query": "query",
            "documents": ["doc a", "doc b", "doc c"],
            "model": "rerank-2-lite",
            "top_k": 2,
            "truncation": true
        })))
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(
            r#"{
            "object": "list",
            "data": [
                {"index": 1, "relevance_score": 0.9},
                {"index": 0, "relevance_score": 0.4}
            ],
            "model": "rerank-2-lite",
            "usage": {"total_tokens": 12}
        }"#,
        )
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let rerank = client
        .rerank("query", vec!["doc a", "doc b", "doc c"])
        .model(model::RERANK_2_LITE)
        .top_k(2)
        .truncation(true)
        .send()
        .await
        .unwrap();

    assert_eq!(rerank.model, "rerank-2-lite");
    assert_eq!(rerank.results.len(), 2);
    assert_eq!(rerank.results[0].index, 1);
    assert_eq!(rerank.results[0].relevance_score, 0.9);
    mock.assert_async().await;
}

#[tokio::test]
async fn rerank_multiple_documents() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/rerank")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(
            r#"{
            "object": "list",
            "data": [
                {"index": 2, "relevance_score": 0.95},
                {"index": 0, "relevance_score": 0.80},
                {"index": 3, "relevance_score": 0.60},
                {"index": 1, "relevance_score": 0.20}
            ],
            "model": "rerank-2",
            "usage": {"total_tokens": 50}
        }"#,
        )
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let rerank = client
        .rerank(
            "What is Rust?",
            vec![
                "Python is a language.",
                "Java is verbose.",
                "Rust is a systems language.",
                "Go is simple.",
            ],
        )
        .send()
        .await
        .unwrap();

    assert_eq!(rerank.results.len(), 4);
    assert_eq!(rerank.results[0].index, 2);
    assert!(rerank.results[0].relevance_score > rerank.results[1].relevance_score);
    mock.assert_async().await;
}

#[tokio::test]
async fn rerank_failure_500() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/rerank")
        .with_status(500)
        .with_header("content-type", "application/json")
        .with_body(r#"{"error": "An unknown error occurred."}"#)
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    match client.rerank("query", "doc").send().await.unwrap_err() {
        Error::RequestError { status, body } => {
            assert_eq!(status, 500);
            assert!(body.contains("unknown error"));
        }
        other => panic!("expected RequestError, got: {other:?}"),
    }
    mock.assert_async().await;
}

#[tokio::test]
async fn rerank_default_request_uses_rerank_3() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/rerank")
        .match_body(mockito::Matcher::Json(serde_json::json!({
            "query": "Who fixes pipes?",
            "documents": ["Paul is a plumber.", "John is a musician."],
            "model": "rerank-3"
        })))
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(
            r#"{
            "object": "list",
            "data": [
                {"index": 0, "relevance_score": 0.62},
                {"index": 1, "relevance_score": 0.28}
            ],
            "model": "rerank-3",
            "usage": {"total_tokens": 20}
        }"#,
        )
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let docs = vec!["Paul is a plumber.", "John is a musician."];
    let rerank = client
        .rerank("Who fixes pipes?", &docs)
        .send()
        .await
        .unwrap();

    assert_eq!(rerank.model, model::RERANK);
    assert_eq!(docs[rerank.results[0].index], "Paul is a plumber.");
    mock.assert_async().await;
}

#[tokio::test]
async fn rerank_parses_returned_documents() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("POST", "/v1/rerank")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(
            r#"{
            "object": "list",
            "data": [{"index": 1, "document": "Paul is a plumber.", "relevance_score": 0.9}],
            "model": "rerank-3-lite",
            "usage": {"total_tokens": 9}
        }"#,
        )
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let rerank = client
        .rerank("plumber", vec!["John is a musician.", "Paul is a plumber."])
        .model(model::RERANK_3_LITE)
        .top_k(1)
        .send()
        .await
        .unwrap();

    assert_eq!(rerank.results.len(), 1);
    assert_eq!(
        rerank.results[0].document.as_deref(),
        Some("Paul is a plumber.")
    );
}

#[tokio::test]
async fn rerank_failure_401_and_429() {
    for (status, detail) in [(401, "Invalid API key."), (429, "Rate limit exceeded.")] {
        let mut server = mockito::Server::new_async().await;
        let mock = server
            .mock("POST", "/v1/rerank")
            .with_status(status)
            .with_header("content-type", "application/json")
            .with_body(format!(r#"{{"detail": "{detail}"}}"#))
            .create_async()
            .await;

        let client = Client::new(&mock_config(server.url())).unwrap();
        match client.rerank("query", "doc").send().await.unwrap_err() {
            Error::RequestError { status: got, body } => {
                assert_eq!(got as usize, status);
                assert!(body.contains(detail));
            }
            other => panic!("expected RequestError, got: {other:?}"),
        }
        mock.assert_async().await;
    }
}

#[tokio::test]
async fn rerank_malformed_success_body_returns_json_error() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("POST", "/v1/rerank")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(r#"{"object": "list"}"#)
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    assert!(matches!(
        client.rerank("query", "doc").send().await.unwrap_err(),
        Error::Json(_)
    ));
}
