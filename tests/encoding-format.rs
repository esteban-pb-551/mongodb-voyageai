//! Parsing of Base64-encoded embeddings through the public API.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use mongodb_voyageai::client::EmbedInput;
use mongodb_voyageai::{ContextualizedEmbed, Embed, EncodingFormat, OutputDtype};

/// An `/embeddings` response with one embedding per entry of `embeddings`
/// (each entry is the raw JSON value of the `embedding` field).
fn embed_json(embeddings: &[String]) -> String {
    let data: Vec<String> = embeddings
        .iter()
        .enumerate()
        .map(|(i, e)| format!(r#"{{"object":"embedding","embedding":{e},"index":{i}}}"#))
        .collect();
    format!(
        r#"{{"object":"list","data":[{}],"model":"voyage-4","usage":{{"total_tokens":1}}}}"#,
        data.join(",")
    )
}

fn quoted(encoded: String) -> String {
    format!("\"{encoded}\"")
}

#[test]
fn encoding_format_serializes_as_lowercase() {
    assert_eq!(
        serde_json::to_value(EncodingFormat::Base64).unwrap(),
        "base64"
    );
}

#[test]
fn embed_input_omits_encoding_format_when_none() {
    let input = EmbedInput {
        input: vec!["text".into()],
        model: "voyage-4".into(),
        input_type: None,
        truncation: None,
        output_dimension: None,
        output_dtype: None,
        encoding_format: None,
    };
    let json = serde_json::to_value(&input).unwrap();
    assert_eq!(
        json,
        serde_json::json!({"input": ["text"], "model": "voyage-4"})
    );
}

#[test]
fn float32_round_trip_matches_json_array() {
    let values = [0.0f32, -0.016_709_786, 0.027, 1.0e-7, -3.5, f32::MAX];
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    let from_base64 = Embed::parse(&embed_json(&[quoted(STANDARD.encode(&bytes))])).unwrap();
    let from_array = Embed::parse(&embed_json(&[serde_json::to_string(&values).unwrap()])).unwrap();

    assert_eq!(from_base64.embeddings[0], values.to_vec());
    assert_eq!(from_base64.embeddings, from_array.embeddings);
}

#[test]
fn every_byte_value_decodes_for_each_dtype() {
    let bytes: Vec<u8> = (0..=255).collect();
    let json = embed_json(&[quoted(STANDARD.encode(&bytes))]);

    let signed: Vec<f32> = bytes.iter().map(|&b| f32::from(b as i8)).collect();
    let unsigned: Vec<f32> = bytes.iter().map(|&b| f32::from(b)).collect();

    for (dtype, expected) in [
        (OutputDtype::Int8, &signed),
        (OutputDtype::Binary, &signed),
        (OutputDtype::Uint8, &unsigned),
        (OutputDtype::Ubinary, &unsigned),
    ] {
        let embed = Embed::parse_with_dtype(&json, dtype).unwrap();
        assert_eq!(&embed.embeddings[0], expected, "dtype {dtype:?}");
    }
}

#[test]
fn binary_offset_example_from_the_docs() {
    // Bits 0b01001101 = 77: `ubinary` sends 77, `binary` sends 77 - 128 = -51.
    let ubinary = Embed::parse_with_dtype(
        &embed_json(&[quoted(STANDARD.encode([77u8]))]),
        OutputDtype::Ubinary,
    )
    .unwrap();
    let binary = Embed::parse_with_dtype(
        &embed_json(&[quoted(STANDARD.encode([(-51i8) as u8]))]),
        OutputDtype::Binary,
    )
    .unwrap();

    assert_eq!(ubinary.embeddings[0], vec![77.0]);
    assert_eq!(binary.embeddings[0], vec![-51.0]);
    assert_eq!(binary.embeddings[0][0] + 128.0, ubinary.embeddings[0][0]);
}

#[test]
fn base64_without_padding_is_accepted() {
    // "gP8Afw==" without its padding
    let embed = Embed::parse_with_dtype(&embed_json(&[quoted("gP8Afw".into())]), OutputDtype::Int8)
        .unwrap();
    assert_eq!(embed.embeddings[0], vec![-128.0, -1.0, 0.0, 127.0]);
}

#[test]
fn json_arrays_ignore_the_dtype_hint() {
    let json = embed_json(&["[-128, 0, 127]".into()]);
    for dtype in [
        OutputDtype::Float,
        OutputDtype::Int8,
        OutputDtype::Uint8,
        OutputDtype::Binary,
        OutputDtype::Ubinary,
    ] {
        assert_eq!(
            Embed::parse_with_dtype(&json, dtype).unwrap().embeddings[0],
            vec![-128.0, 0.0, 127.0]
        );
    }
}

#[test]
fn mixed_batch_of_strings_and_arrays() {
    let json = embed_json(&[quoted("AAAAPwAAoL8AAEBA".into()), "[1.5, -2.0]".into()]);
    let embed = Embed::parse(&json).unwrap();
    assert_eq!(
        embed.embeddings,
        vec![vec![0.5, -1.25, 3.0], vec![1.5, -2.0]]
    );
}

#[test]
fn decode_errors_are_reported() {
    let invalid = embed_json(&[quoted("@@@@".into())]);
    assert!(
        Embed::parse(&invalid)
            .unwrap_err()
            .to_string()
            .contains("invalid base64 embedding")
    );

    let partial = embed_json(&[quoted(STANDARD.encode([0u8, 0, 0, 0x3f, 0]))]);
    assert!(
        Embed::parse(&partial)
            .unwrap_err()
            .to_string()
            .contains("not a multiple of 4")
    );
    // The same 5 bytes are valid int8 values.
    assert_eq!(
        Embed::parse_with_dtype(&partial, OutputDtype::Int8)
            .unwrap()
            .embeddings[0]
            .len(),
        5
    );
}

#[test]
fn wrong_embedding_type_is_rejected() {
    assert!(Embed::parse(&embed_json(&["{}".into()])).is_err());
    assert!(Embed::parse(&embed_json(&["true".into()])).is_err());
    assert!(Embed::parse(&embed_json(&[r#"["a"]"#.into()])).is_err());
}

#[test]
fn contextualized_base64_decodes_each_chunk() {
    let first: Vec<u8> = [0.5f32, -1.25]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let second: Vec<u8> = [3.0f32].iter().flat_map(|v| v.to_le_bytes()).collect();
    let json = format!(
        r#"{{
            "object": "list",
            "data": [{{
                "object": "list",
                "data": [
                    {{"object": "embedding", "embedding": "{}", "index": 0}},
                    {{"object": "embedding", "embedding": "{}", "index": 1}}
                ],
                "index": 0
            }}],
            "model": "voyage-context-4",
            "usage": {{"total_tokens": 2}}
        }}"#,
        STANDARD.encode(&first),
        STANDARD.encode(&second)
    );

    let embed = ContextualizedEmbed::parse(&json).unwrap();
    assert_eq!(
        embed.results[0].embeddings(),
        vec![vec![0.5, -1.25], vec![3.0]]
    );

    // As uint8 the same bytes are 8 + 4 values.
    let as_bytes = ContextualizedEmbed::parse_with_dtype(&json, OutputDtype::Uint8).unwrap();
    let lengths: Vec<usize> = as_bytes.results[0]
        .embeddings()
        .iter()
        .map(Vec::len)
        .collect();
    assert_eq!(lengths, vec![8, 4]);
}
