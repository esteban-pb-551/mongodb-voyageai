//! Tests against the real Voyage AI API.
//!
//! They are ignored by default because they need network access and a
//! `VOYAGE_API_KEY`, and they use a few hundred tokens. Run them with:
//!
//! ```sh
//! VOYAGE_API_KEY=pa-... cargo test --test live-api -- --ignored
//! ```

use mongodb_voyageai::{Client, EncodingFormat, Error, OutputDtype, model};

const TEXTS: [&str; 2] = [
    "Rust guarantees memory safety without a garbage collector.",
    "The Mediterranean diet emphasizes fish, olive oil, and vegetables.",
];
const DIMENSIONS: u32 = 256;

fn client() -> Client {
    Client::try_from_env().expect("set VOYAGE_API_KEY to run the live API tests")
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (norm(a) * norm(b))
}

/// Maps quantized values to one signed value per dimension: `uint8` is
/// centred on 0 and the bit-packed types are unpacked into ±1 per bit.
fn signed(values: &[f32], dtype: OutputDtype) -> Vec<f32> {
    let unpack = |bytes: Vec<u8>| -> Vec<f32> {
        bytes
            .into_iter()
            .flat_map(|byte| {
                (0..8)
                    .rev()
                    .map(move |bit| if (byte >> bit) & 1 == 1 { 1.0 } else { -1.0 })
            })
            .collect()
    };
    match dtype {
        OutputDtype::Float | OutputDtype::Int8 => values.to_vec(),
        OutputDtype::Uint8 => values.iter().map(|v| v - 128.0).collect(),
        OutputDtype::Binary => unpack(values.iter().map(|&v| (v as i16 + 128) as u8).collect()),
        OutputDtype::Ubinary => unpack(values.iter().map(|&v| v as u8).collect()),
    }
}

async fn embed(dtype: OutputDtype, encoding: Option<EncodingFormat>) -> Vec<Vec<f32>> {
    let client = client();
    let mut builder = client
        .embed(TEXTS.as_slice())
        .model(model::VOYAGE_4_LITE)
        .output_dimension(DIMENSIONS)
        .output_dtype(dtype);
    if let Some(encoding) = encoding {
        builder = builder.encoding_format(encoding);
    }
    builder.send().await.unwrap().embeddings
}

#[tokio::test]
#[ignore = "calls the Voyage AI API; needs VOYAGE_API_KEY"]
async fn float_base64_decodes_to_the_json_vectors() {
    let from_array = embed(OutputDtype::Float, None).await;
    let from_base64 = embed(OutputDtype::Float, Some(EncodingFormat::Base64)).await;

    assert_eq!(from_base64.len(), TEXTS.len());
    for (array, base64) in from_array.iter().zip(&from_base64) {
        assert_eq!(base64.len(), DIMENSIONS as usize);
        // Voyage embeddings are unit vectors; a wrong byte order would not be.
        let norm = base64.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "norm {norm}");
        // Two requests can return slightly different vectors (the API is
        // not bit-for-bit deterministic), so compare directions.
        let similarity = cosine(array, base64);
        assert!(similarity > 0.99, "cosine {similarity}");
    }
}

#[tokio::test]
#[ignore = "calls the Voyage AI API; needs VOYAGE_API_KEY"]
async fn quantized_base64_decodes_to_the_json_values() {
    for (dtype, len, range) in [
        (OutputDtype::Int8, DIMENSIONS, -128.0..=127.0),
        (OutputDtype::Uint8, DIMENSIONS, 0.0..=255.0),
        (OutputDtype::Binary, DIMENSIONS / 8, -128.0..=127.0),
        (OutputDtype::Ubinary, DIMENSIONS / 8, 0.0..=255.0),
    ] {
        let from_array = embed(dtype, None).await;
        let from_base64 = embed(dtype, Some(EncodingFormat::Base64)).await;

        for (array, base64) in from_array.iter().zip(&from_base64) {
            assert_eq!(base64.len(), len as usize, "{dtype:?}");
            assert_eq!(array.len(), base64.len(), "{dtype:?}");
            assert!(
                base64.iter().all(|v| v.fract() == 0.0 && range.contains(v)),
                "{dtype:?} values out of range"
            );
            // Two requests can differ in a few values because the API is not
            // bit-for-bit deterministic. A decoding error (wrong sign, offset
            // or bit order) would make the vectors unrelated instead.
            let similarity = cosine(&signed(array, dtype), &signed(base64, dtype));
            assert!(similarity > 0.95, "{dtype:?}: cosine {similarity}");
        }
    }
}

#[tokio::test]
#[ignore = "calls the Voyage AI API; needs VOYAGE_API_KEY"]
async fn contextualized_base64_decodes_to_the_json_vectors() {
    let chunks = vec![vec![TEXTS[0], TEXTS[1]]];
    let request = |encoding: Option<EncodingFormat>| {
        let chunks = chunks.clone();
        async move {
            let client = client();
            let mut builder = client
                .contextualized_embed(chunks)
                .input_type("document")
                .output_dimension(DIMENSIONS);
            if let Some(encoding) = encoding {
                builder = builder.encoding_format(encoding);
            }
            builder.send().await.unwrap()
        }
    };

    let from_array = request(None).await;
    let from_base64 = request(Some(EncodingFormat::Base64)).await;

    assert_eq!(from_base64.model, model::VOYAGE_CONTEXT_4);
    let array = from_array.results[0].embeddings();
    let base64 = from_base64.results[0].embeddings();
    assert_eq!(base64.len(), 2);
    for (a, b) in array.iter().zip(&base64) {
        assert_eq!(b.len(), DIMENSIONS as usize);
        let norm = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "norm {norm}");
        let similarity = cosine(a, b);
        assert!(similarity > 0.99, "cosine {similarity}");
    }
}

#[tokio::test]
#[ignore = "calls the Voyage AI API; needs VOYAGE_API_KEY"]
async fn default_models_are_accepted() {
    let client = client();

    let embed = client.embed(TEXTS[0]).send().await.unwrap();
    assert_eq!(embed.model, model::VOYAGE);

    let rerank = client
        .rerank("Who keeps memory safe?", TEXTS.as_slice())
        .send()
        .await
        .unwrap();
    assert_eq!(rerank.model, model::RERANK);
    assert_eq!(rerank.results[0].index, 0);

    let context = client
        .contextualized_embed(vec![vec![TEXTS[0]]])
        .send()
        .await
        .unwrap();
    assert_eq!(context.model, model::VOYAGE_CONTEXT_4);
}

#[tokio::test]
#[ignore = "calls the Voyage AI API; needs VOYAGE_API_KEY"]
async fn deprecated_voyage_02_is_accepted() {
    let embed = client()
        .embed(TEXTS[0])
        .model(model::VOYAGE_02)
        .send()
        .await
        .unwrap();
    assert_eq!(embed.model, model::VOYAGE_02);
    assert_eq!(embed.embeddings[0].len(), 1024);
}

#[tokio::test]
#[ignore = "calls the Voyage AI API; needs VOYAGE_API_KEY"]
async fn batch_limit_is_reported_as_request_error() {
    let inputs = vec!["a"; 1001];
    match client()
        .embed(&inputs)
        .model(model::VOYAGE_4_LITE)
        .send()
        .await
        .unwrap_err()
    {
        Error::RequestError { status, body } => {
            assert_eq!(status, 400);
            assert!(body.contains("1000"), "{body}");
        }
        other => panic!("expected RequestError, got: {other:?}"),
    }
}
