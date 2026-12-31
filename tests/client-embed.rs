use mongodb_voyageai::{Client, Config, EncodingFormat, Error, OutputDtype, model};

fn mock_config(server_url: String) -> Config {
    Config {
        api_key: Some("test_api_key".into()),
        host: server_url,
        version: "v1".into(),
        timeout: None,
    }
}

#[tokio::test]
async fn embed_success() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/embeddings")
        .match_header("authorization", "Bearer test_api_key")
        .match_header("content-type", "application/json")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(
            r#"{
            "object": "list",
            "data": [{"object": "embedding", "embedding": [0.0, 1.0, 2.0, 3.0]}],
            "model": "voyage-4",
            "usage": {"total_tokens": 4}
        }"#,
        )
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let embed = client.embed("Greetings!").send().await.unwrap();

    assert_eq!(embed.model, "voyage-4");
    assert_eq!(embed.usage.total_tokens, 4);
    assert_eq!(embed.embeddings, vec![vec![0.0, 1.0, 2.0, 3.0]]);
    mock.assert_async().await;
}

#[tokio::test]
async fn embed_with_all_params() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/embeddings")
        .match_body(mockito::Matcher::Json(serde_json::json!({
            "input": ["Test input"],
            "model": "voyage-4",
            "input_type": "document",
            "truncation": false,
            "output_dimension": 512
        })))
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(
            r#"{
            "object": "list",
            "data": [{"object": "embedding", "embedding": [0.1, 0.2]}],
            "model": "voyage-4",
            "usage": {"total_tokens": 5}
        }"#,
        )
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let embed = client
        .embed("Test input")
        .model(model::VOYAGE)
        .input_type("document")
        .truncation(false)
        .output_dimension(512)
        .send()
        .await
        .unwrap();

    assert_eq!(embed.model, "voyage-4");
    assert_eq!(embed.embeddings[0], vec![0.1, 0.2]);
    mock.assert_async().await;
}

#[tokio::test]
async fn embed_multiple_inputs() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/embeddings")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(
            r#"{
            "object": "list",
            "data": [
                {"object": "embedding", "embedding": [0.1], "index": 0},
                {"object": "embedding", "embedding": [0.2], "index": 1},
                {"object": "embedding", "embedding": [0.3], "index": 2}
            ],
            "model": "voyage-4",
            "usage": {"total_tokens": 15}
        }"#,
        )
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let embed = client
        .embed(vec!["one", "two", "three"])
        .send()
        .await
        .unwrap();

    assert_eq!(embed.embeddings.len(), 3);
    assert_eq!(embed.usage.total_tokens, 15);
    assert_eq!(embed.embedding(0), Some(&vec![0.1]));
    assert_eq!(embed.embedding(1), Some(&vec![0.2]));
    assert_eq!(embed.embedding(2), Some(&vec![0.3]));
    mock.assert_async().await;
}

#[tokio::test]
async fn embed_custom_model() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/embeddings")
        .match_body(mockito::Matcher::PartialJson(serde_json::json!({
            "model": "voyage-code-3"
        })))
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(
            r#"{
            "object": "list",
            "data": [{"object": "embedding", "embedding": [1.0]}],
            "model": "voyage-code-3",
            "usage": {"total_tokens": 1}
        }"#,
        )
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let embed = client
        .embed("fn main() {}")
        .model(model::VOYAGE_CODE_3)
        .send()
        .await
        .unwrap();

    assert_eq!(embed.model, "voyage-code-3");
    mock.assert_async().await;
}

#[tokio::test]
async fn embed_failure_500() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/embeddings")
        .with_status(500)
        .with_header("content-type", "application/json")
        .with_body(r#"{"error": "An unknown error occurred."}"#)
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    match client.embed("test").send().await.unwrap_err() {
        Error::RequestError { status, body } => {
            assert_eq!(status, 500);
            assert!(body.contains("unknown error"));
        }
        other => panic!("expected RequestError, got: {other:?}"),
    }
    mock.assert_async().await;
}

#[tokio::test]
async fn embed_failure_401() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/embeddings")
        .with_status(401)
        .with_header("content-type", "application/json")
        .with_body(r#"{"error": "Invalid API key."}"#)
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    match client.embed("test").send().await.unwrap_err() {
        Error::RequestError { status, body } => {
            assert_eq!(status, 401);
            assert!(body.contains("Invalid API key"));
        }
        other => panic!("expected RequestError, got: {other:?}"),
    }
    mock.assert_async().await;
}

#[tokio::test]
async fn embed_failure_429() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/embeddings")
        .with_status(429)
        .with_header("content-type", "application/json")
        .with_body(r#"{"error": "Rate limit exceeded."}"#)
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    match client.embed("test").send().await.unwrap_err() {
        Error::RequestError { status, .. } => assert_eq!(status, 429),
        other => panic!("expected RequestError, got: {other:?}"),
    }
    mock.assert_async().await;
}

#[tokio::test]
async fn embed_uses_custom_version_in_url() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v2/embeddings")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(
            r#"{
            "object": "list",
            "data": [{"object": "embedding", "embedding": [1.0]}],
            "model": "voyage-4",
            "usage": {"total_tokens": 1}
        }"#,
        )
        .create_async()
        .await;

    let config = Config {
        api_key: Some("key".into()),
        host: server.url(),
        version: "v2".into(),
        timeout: None,
    };
    let client = Client::new(&config).unwrap();
    assert!(client.embed("test").send().await.is_ok());
    mock.assert_async().await;
}

// ── Request payload ──────────────────────────────────────────────────────────

#[tokio::test]
async fn embed_default_request_omits_optional_fields() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/embeddings")
        .match_body(mockito::Matcher::Json(serde_json::json!({
            "input": ["hi"],
            "model": "voyage-4"
        })))
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(embed_body(r#"[0.5]"#))
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    client.embed("hi").send().await.unwrap();
    mock.assert_async().await;
}

#[tokio::test]
async fn embed_sends_output_dtype_and_encoding_format() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/embeddings")
        .match_body(mockito::Matcher::Json(serde_json::json!({
            "input": ["doc"],
            "model": "voyage-4-large",
            "input_type": "query",
            "output_dimension": 256,
            "output_dtype": "ubinary",
            "encoding_format": "base64"
        })))
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(embed_body(r#""TQDI""#))
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    client
        .embed("doc")
        .model(model::VOYAGE_4_LARGE)
        .input_type("query")
        .output_dimension(256)
        .output_dtype(OutputDtype::Ubinary)
        .encoding_format(EncodingFormat::Base64)
        .send()
        .await
        .unwrap();
    mock.assert_async().await;
}

#[tokio::test]
async fn embed_accepts_owned_strings_and_slices() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/embeddings")
        .match_body(mockito::Matcher::PartialJson(serde_json::json!({
            "input": ["first", "second"]
        })))
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(embed_body_n(2))
        .expect(3)
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let owned = vec!["first".to_string(), "second".to_string()];
    client.embed(owned.as_slice()).send().await.unwrap();
    client.embed(&owned).send().await.unwrap();
    client.embed(owned).send().await.unwrap();
    mock.assert_async().await;
}

// ── Base64 encoding ──────────────────────────────────────────────────────────

/// Sends one request with `output_dtype` and Base64 encoding, answering with
/// `encoded`, and returns the decoded embedding.
async fn embed_base64(dtype: Option<OutputDtype>, encoded: &str) -> Vec<f32> {
    let mut server = mockito::Server::new_async().await;
    let mut expected = serde_json::json!({
        "input": ["text"],
        "model": "voyage-4",
        "encoding_format": "base64"
    });
    if let Some(dtype) = dtype {
        expected["output_dtype"] = serde_json::to_value(dtype).unwrap();
    }
    let mock = server
        .mock("POST", "/v1/embeddings")
        .match_body(mockito::Matcher::Json(expected))
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(embed_body(&format!(r#""{encoded}""#)))
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let mut builder = client.embed("text").encoding_format(EncodingFormat::Base64);
    if let Some(dtype) = dtype {
        builder = builder.output_dtype(dtype);
    }
    let embed = builder.send().await.unwrap();
    mock.assert_async().await;
    embed.embeddings.into_iter().next().unwrap()
}

#[tokio::test]
async fn embed_base64_float_is_decoded_as_little_endian_f32() {
    // numpy.array([0.5, -1.25, 3.0], dtype=numpy.float32).tobytes()
    assert_eq!(
        embed_base64(None, "AAAAPwAAoL8AAEBA").await,
        vec![0.5, -1.25, 3.0]
    );
    assert_eq!(
        embed_base64(Some(OutputDtype::Float), "AADAPwAAAMA=").await,
        vec![1.5, -2.0]
    );
}

#[tokio::test]
async fn embed_base64_int8_is_decoded_as_signed_bytes() {
    assert_eq!(
        embed_base64(Some(OutputDtype::Int8), "gP8Afw==").await,
        vec![-128.0, -1.0, 0.0, 127.0]
    );
}

#[tokio::test]
async fn embed_base64_uint8_is_decoded_as_unsigned_bytes() {
    assert_eq!(
        embed_base64(Some(OutputDtype::Uint8), "gP8Afw==").await,
        vec![128.0, 255.0, 0.0, 127.0]
    );
}

#[tokio::test]
async fn embed_base64_binary_keeps_offset_binary_values() {
    // int8 bytes [-51, 0, 100]; -51 is the offset-binary form of 0b01001101.
    assert_eq!(
        embed_base64(Some(OutputDtype::Binary), "zQBk").await,
        vec![-51.0, 0.0, 100.0]
    );
}

#[tokio::test]
async fn embed_base64_ubinary_keeps_raw_bytes() {
    // uint8 bytes [77, 0, 200]; 77 is 0b01001101.
    assert_eq!(
        embed_base64(Some(OutputDtype::Ubinary), "TQDI").await,
        vec![77.0, 0.0, 200.0]
    );
}

#[tokio::test]
async fn embed_base64_matches_json_array_values() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("POST", "/v1/embeddings")
        .match_body(mockito::Matcher::Json(serde_json::json!({
            "input": ["text"],
            "model": "voyage-4"
        })))
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(embed_body("[0.25, -0.5, 1.0, 0.0]"))
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let from_array = client.embed("text").send().await.unwrap();
    // The same vector as Base64 float32 bytes.
    let from_base64 = embed_base64(None, "AACAPgAAAL8AAIA/AAAAAA==").await;
    assert_eq!(from_array.embeddings[0], from_base64);
}

#[tokio::test]
async fn embed_invalid_base64_returns_json_error() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("POST", "/v1/embeddings")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(embed_body(r#""%%%""#))
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let err = client
        .embed("text")
        .encoding_format(EncodingFormat::Base64)
        .send()
        .await
        .unwrap_err();
    match err {
        Error::Json(e) => assert!(e.to_string().contains("invalid base64 embedding")),
        other => panic!("expected Json error, got: {other:?}"),
    }
}

#[tokio::test]
async fn embed_base64_float_with_partial_value_returns_json_error() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("POST", "/v1/embeddings")
        .with_status(200)
        .with_header("content-type", "application/json")
        // 5 bytes: one float32 plus one stray byte
        .with_body(embed_body(r#""AAAAPwA=""#))
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let err = client
        .embed("text")
        .encoding_format(EncodingFormat::Base64)
        .send()
        .await
        .unwrap_err();
    match err {
        Error::Json(e) => assert!(e.to_string().contains("not a multiple of 4")),
        other => panic!("expected Json error, got: {other:?}"),
    }
}

// ── Response handling ────────────────────────────────────────────────────────

#[tokio::test]
async fn embed_orders_embeddings_by_index() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("POST", "/v1/embeddings")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(
            r#"{
            "object": "list",
            "data": [
                {"object": "embedding", "embedding": [2.0], "index": 2},
                {"object": "embedding", "embedding": [0.0], "index": 0},
                {"object": "embedding", "embedding": [1.0], "index": 1}
            ],
            "model": "voyage-4",
            "usage": {"total_tokens": 3}
        }"#,
        )
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let embed = client.embed(vec!["a", "b", "c"]).send().await.unwrap();
    assert_eq!(embed.embeddings, vec![vec![0.0], vec![1.0], vec![2.0]]);
}

#[tokio::test]
async fn embed_quantized_integer_arrays_are_exact() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("POST", "/v1/embeddings")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(embed_body("[-128, -1, 0, 1, 127]"))
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let embed = client
        .embed("text")
        .output_dtype(OutputDtype::Int8)
        .send()
        .await
        .unwrap();
    assert_eq!(embed.embeddings[0], vec![-128.0, -1.0, 0.0, 1.0, 127.0]);
}

#[tokio::test]
async fn embed_binary_vectors_are_bit_packed() {
    // 512 dimensions arrive as 64 packed values.
    let packed: Vec<i32> = (0..64).map(|i| i - 32).collect();
    let mut server = mockito::Server::new_async().await;
    server
        .mock("POST", "/v1/embeddings")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(embed_body(&serde_json::to_string(&packed).unwrap()))
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let embed = client
        .embed("text")
        .model(model::VOYAGE_4_LARGE)
        .output_dimension(512)
        .output_dtype(OutputDtype::Binary)
        .send()
        .await
        .unwrap();
    assert_eq!(embed.embeddings[0].len(), 512 / 8);
}

#[tokio::test]
async fn embed_failure_400_batch_limit() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/embeddings")
        .with_status(400)
        .with_header("content-type", "application/json")
        .with_body(
            r#"{"detail": "Request to model 'voyage-4-lite' failed. The batch size limit is 1000. Your batch size is 1001. Please resubmit with a smaller batch size."}"#,
        )
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let inputs = vec!["a"; 1001];
    match client
        .embed(&inputs)
        .model(model::VOYAGE_4_LITE)
        .send()
        .await
        .unwrap_err()
    {
        Error::RequestError { status, body } => {
            assert_eq!(status, 400);
            assert!(body.contains("batch size limit is 1000"));
        }
        other => panic!("expected RequestError, got: {other:?}"),
    }
    mock.assert_async().await;
}

#[tokio::test]
async fn embed_malformed_success_body_returns_json_error() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("POST", "/v1/embeddings")
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body("not json")
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    assert!(matches!(
        client.embed("text").send().await.unwrap_err(),
        Error::Json(_)
    ));
}

#[tokio::test]
async fn embed_with_legacy_voyage_02_model() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/v1/embeddings")
        .match_body(mockito::Matcher::PartialJson(serde_json::json!({
            "model": "voyage-02"
        })))
        .with_status(200)
        .with_header("content-type", "application/json")
        .with_body(
            r#"{
            "object": "list",
            "data": [{"object": "embedding", "embedding": [0.1], "index": 0}],
            "model": "voyage-02",
            "usage": {"total_tokens": 1}
        }"#,
        )
        .create_async()
        .await;

    let client = Client::new(&mock_config(server.url())).unwrap();
    let embed = client
        .embed("legacy")
        .model(model::VOYAGE_02)
        .send()
        .await
        .unwrap();
    assert_eq!(embed.model, "voyage-02");
    mock.assert_async().await;
}

// ── Helpers ──────────────────────────────────────────────────────────────────

/// A success body with a single embedding whose JSON value is `embedding`.
fn embed_body(embedding: &str) -> String {
    format!(
        r#"{{"object":"list","data":[{{"object":"embedding","embedding":{embedding},"index":0}}],"model":"voyage-4","usage":{{"total_tokens":1}}}}"#
    )
}

/// A success body with `n` one-dimensional embeddings.
fn embed_body_n(n: usize) -> String {
    let data: Vec<serde_json::Value> = (0..n)
        .map(|i| serde_json::json!({"object": "embedding", "embedding": [i as f32], "index": i}))
        .collect();
    serde_json::json!({
        "object": "list",
        "data": data,
        "model": "voyage-4",
        "usage": {"total_tokens": n}
    })
    .to_string()
}
