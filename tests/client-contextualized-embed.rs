use mongodb_voyageai::{Client, Config, EncodingFormat, Error, OutputDtype, model};

fn mock_config(server_url: String) -> Config {
    Config {
        api_key: Some("test_api_key".into()),
        host: server_url,
        version: "v1".into(),
        timeout: None,
    }
}

/// A success body with one result per entry of `chunks`; each entry is the
/// list of JSON embedding values for that input.
fn context_body(model: &str, chunks: &[&[&str]]) -> String {
    let data: Vec<String> = chunks
        .iter()
        .enumerate()
        .map(|(i, embeddings)| {
            let inner: Vec<String> = embeddings
                .iter()
                .enumerate()
                .map(|(j, e)| format!(r#"{{"object":"embedding","embedding":{e},"index":{j}}}"#))
                .collect();
            format!(
                r#"{{"object":"list","data":[{}],"index":{i}}}"#,
                inner.join(",")
            )
        })
        .collect();
    format!(
        r#"{{"object":"list","data":[{}],"model":"{model}","usage":{{"total_tokens":7}}}}"#,
        data.join(",")
    )
}

#[tokio::test]
async fn contextualized_embed_success() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/contextualizedembeddings")
        .match_header("authorization", "Bearer test_api_key")
        .match_header("content-type", "application/json")
        .match_body(mockito::Matcher::Json(serde_json::json!({
            "inputs": [["doc 1 chunk 1", "doc 1 chunk 2"], ["doc 2 chunk 1"]],
            "model": "voyage-context-4"
        })))
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(context_body(
            "voyage-context-4",
            &[&["[0.1, 0.2]", "[0.3, 0.4]"], &["[0.5, 0.6]"]],
        ))
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let chunks = vec![
        vec!["doc 1 chunk 1", "doc 1 chunk 2"],
        vec!["doc 2 chunk 1"],
    ];
    let embed = client.contextualized_embed(&chunks).send().await.unwrap();

    assert_eq!(embed.model, "voyage-context-4");
    assert_eq!(embed.usage.total_tokens, 7);
    assert_eq!(embed.results.len(), 2);
    assert_eq!(
        embed.results[0].embeddings(),
        vec![vec![0.1, 0.2], vec![0.3, 0.4]]
    );
    assert_eq!(embed.results[1].embeddings(), vec![vec![0.5, 0.6]]);
    assert_eq!(embed.result(1).unwrap().index, 1);
    // `chunks` was only borrowed
    assert_eq!(chunks[0][0], "doc 1 chunk 1");
    mock.assert_async().await;
}

#[tokio::test]
async fn contextualized_embed_with_all_params() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/contextualizedembeddings")
        .match_body(mockito::Matcher::Json(serde_json::json!({
            "inputs": [["A full document."]],
            "model": "voyage-context-3",
            "input_type": "document",
            "output_dimension": 512,
            "output_dtype": "int8",
            "encoding_format": "base64",
            "enable_auto_chunking": true,
            "chunk_size": 256,
            "chunk_overlap": 32
        })))
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(
            r#"{
            "object": "list",
            "data": [
                {
                    "object": "list",
                    "data": [
                        {"object": "embedding", "embedding": "gP8Afw==", "index": 0},
                        {"object": "embedding", "embedding": "zQBk", "index": 1}
                    ],
                    "chunk_texts": ["A full", "document."],
                    "index": 0
                }
            ],
            "model": "voyage-context-3",
            "usage": {"total_tokens": 4}
        }"#,
        )
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let embed = client
        .contextualized_embed(vec![vec!["A full document."]])
        .model(model::VOYAGE_CONTEXT_3)
        .input_type("document")
        .output_dimension(512)
        .output_dtype(OutputDtype::Int8)
        .encoding_format(EncodingFormat::Base64)
        .enable_auto_chunking(true)
        .chunk_size(256)
        .chunk_overlap(32)
        .send()
        .await
        .unwrap();

    assert_eq!(
        embed.results[0].embeddings(),
        vec![vec![-128.0, -1.0, 0.0, 127.0], vec![-51.0, 0.0, 100.0]]
    );
    assert_eq!(
        embed.results[0].chunk_texts,
        Some(vec!["A full".to_string(), "document.".to_string()])
    );
    mock.assert_async().await;
}

#[tokio::test]
async fn contextualized_embed_base64_float_by_default() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("POST", "/v1/contextualizedembeddings")
        .match_body(mockito::Matcher::PartialJson(serde_json::json!({
            "encoding_format": "base64"
        })))
        .with_status(200)
        .with_header("content-type", "application/json")
        // numpy.array([0.5, -1.25, 3.0], dtype=numpy.float32).tobytes()
        .with_body(context_body(
            "voyage-context-4",
            &[&[r#""AAAAPwAAoL8AAEBA""#]],
        ))
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let embed = client
        .contextualized_embed(vec![vec!["chunk"]])
        .encoding_format(EncodingFormat::Base64)
        .send()
        .await
        .unwrap();
    assert_eq!(embed.results[0].embeddings(), vec![vec![0.5, -1.25, 3.0]]);
}

#[tokio::test]
async fn contextualized_embed_orders_results_and_chunks() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("POST", "/v1/contextualizedembeddings")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(
            r#"{
            "object": "list",
            "data": [
                {
                    "object": "list",
                    "data": [
                        {"object": "embedding", "embedding": [1.1], "index": 1},
                        {"object": "embedding", "embedding": [1.0], "index": 0}
                    ],
                    "index": 1
                },
                {
                    "object": "list",
                    "data": [{"object": "embedding", "embedding": [0.0], "index": 0}],
                    "index": 0
                }
            ],
            "model": "voyage-context-4",
            "usage": {"total_tokens": 3}
        }"#,
        )
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let embed = client
        .contextualized_embed(vec![vec!["q"], vec!["a", "b"]])
        .send()
        .await
        .unwrap();
    assert_eq!(embed.results[0].index, 0);
    assert_eq!(embed.results[0].embeddings(), vec![vec![0.0]]);
    assert_eq!(embed.results[1].embeddings(), vec![vec![1.0], vec![1.1]]);
}

#[tokio::test]
async fn contextualized_embed_binary_vectors_are_bit_packed() {
    // 256 dimensions arrive as 32 packed values per chunk.
    let packed = serde_json::to_string(&vec![-51; 32]).unwrap();
    let mut server = mockito::Server::new_async().await;
    server
        .mock("POST", "/v1/contextualizedembeddings")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(context_body("voyage-context-4", &[&[packed.as_str()]]))
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let embed = client
        .contextualized_embed(vec![vec!["chunk"]])
        .output_dimension(256)
        .output_dtype(OutputDtype::Binary)
        .send()
        .await
        .unwrap();
    assert_eq!(embed.results[0].embeddings()[0].len(), 256 / 8);
}

#[tokio::test]
async fn contextualized_embed_failure_400() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/contextualizedembeddings")
        .with_status(400)
        .with_header("content-type", "application/json")
        .with_body(r#"{"detail": "chunk_overlap must be smaller than chunk_size."}"#)
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    match client
        .contextualized_embed(vec![vec!["doc"]])
        .input_type("document")
        .enable_auto_chunking(true)
        .chunk_size(64)
        .chunk_overlap(64)
        .send()
        .await
        .unwrap_err()
    {
        Error::RequestError { status, body } => {
            assert_eq!(status, 400);
            assert!(body.contains("chunk_overlap"));
        }
        other => panic!("expected RequestError, got: {other:?}"),
    }
    mock.assert_async().await;
}

#[tokio::test]
async fn contextualized_embed_invalid_base64_returns_json_error() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("POST", "/v1/contextualizedembeddings")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(context_body("voyage-context-4", &[&[r#""%%%""#]]))
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    assert!(matches!(
        client
            .contextualized_embed(vec![vec!["chunk"]])
            .encoding_format(EncodingFormat::Base64)
            .send()
            .await
            .unwrap_err(),
        Error::Json(_)
    ));
}

#[tokio::test]
async fn contextualized_embed_uses_custom_version_in_url() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v2/contextualizedembeddings")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(context_body("voyage-context-4", &[&["[1.0]"]]))
        .create_async()
        .await;

    let config = Config {
        version: "v2".into(),
        ..mock_config(server.url())
    };
    let client = Client::new(&config).unwrap();
    assert!(
        client
            .contextualized_embed(vec![vec!["chunk"]])
            .send()
            .await
            .is_ok()
    );
    mock.assert_async().await;
}
