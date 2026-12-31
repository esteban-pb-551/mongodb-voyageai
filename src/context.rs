//! Contextualized chunk embedding types.

use serde::{Deserialize, Serialize};
use std::fmt;

use crate::embed::sort_by_index;
use crate::encoding_format::{EncodingFormat, RawEmbedding};
use crate::output_dtype::OutputDtype;
use crate::usage::Usage;

/// A single embedding within a document result.
#[derive(Debug, Clone, Deserialize)]
struct EmbeddingData {
    embedding: Vec<f32>,
}

/// A single result from a contextualized embeddings request.
///
/// Contains the embeddings for a query, document, or document chunks,
/// along with optional chunk texts if a chunking function was used.
#[derive(Debug, Clone, Deserialize)]
pub struct ContextualizedEmbeddingsResult {
    /// The embeddings data for the input texts (query, document, or chunks).
    data: Vec<EmbeddingData>,
    /// The text of the document chunks (only present when chunk_fn is provided).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunk_texts: Option<Vec<String>>,
    /// The index of the query or document in the input list.
    pub index: usize,
}

impl ContextualizedEmbeddingsResult {
    /// Returns the embeddings as a vector of vectors, in chunk order.
    ///
    /// With `output_dtype` set to `binary` or `ubinary` each vector holds
    /// `output_dimension / 8` bit-packed values (see
    /// [`OutputDtype::Binary`]).
    pub fn embeddings(&self) -> Vec<Vec<f32>> {
        self.data.iter().map(|d| d.embedding.clone()).collect()
    }
}

/// A result as it appears in a response body, before Base64 decoding.
#[derive(Debug, Deserialize)]
struct RawResult {
    data: Vec<RawEmbeddingData>,
    chunk_texts: Option<Vec<String>>,
    index: usize,
}

#[derive(Debug, Deserialize)]
struct RawEmbeddingData {
    embedding: RawEmbedding,
    index: Option<usize>,
}

impl RawResult {
    fn decode(
        mut self,
        output_dtype: OutputDtype,
    ) -> Result<ContextualizedEmbeddingsResult, serde_json::Error> {
        sort_by_index(&mut self.data, |d| d.index);
        let data = self
            .data
            .into_iter()
            .map(|d| {
                Ok(EmbeddingData {
                    embedding: d.embedding.into_values(output_dtype)?,
                })
            })
            .collect::<Result<_, serde_json::Error>>()?;
        Ok(ContextualizedEmbeddingsResult {
            data,
            chunk_texts: self.chunk_texts,
            index: self.index,
        })
    }
}

/// The response from a contextualized embeddings request.
///
/// Contains the model used, token usage, and the resulting contextualized
/// embedding vectors for each input.
///
/// # Examples
///
/// Parse a raw JSON response:
///
/// ```rust
/// use mongodb_voyageai::ContextualizedEmbed;
///
/// let json = r#"{
///     "object": "list",
///     "data": [
///         {
///             "object": "list",
///             "data": [
///                 {"object": "embedding", "embedding": [0.1, 0.2], "index": 0}
///             ],
///             "index": 0
///         }
///     ],
///     "model": "voyage-context-3",
///     "usage": {"total_tokens": 10}
/// }"#;
///
/// let embed = ContextualizedEmbed::parse(json).unwrap();
/// assert_eq!(embed.model, "voyage-context-3");
/// assert_eq!(embed.usage.total_tokens, 10);
/// assert_eq!(embed.results.len(), 1);
/// ```
#[derive(Debug, Clone)]
pub struct ContextualizedEmbed {
    /// The model that produced the embeddings.
    pub model: String,

    /// Token usage for this request.
    pub usage: Usage,

    /// The results, one per input (query or document), in input order.
    pub results: Vec<ContextualizedEmbeddingsResult>,
}

#[derive(Debug, Deserialize)]
struct ContextualizedEmbedResponse {
    model: String,
    data: Vec<RawResult>,
    usage: Usage,
}

impl ContextualizedEmbed {
    /// Parses a JSON response body into a [`ContextualizedEmbed`].
    ///
    /// Embeddings encoded as Base64 strings (see [`EncodingFormat`]) are
    /// decoded as `float32`, the API's default `output_dtype`. Use
    /// [`ContextualizedEmbed::parse_with_dtype`] for Base64 responses of other
    /// data types.
    ///
    /// # Errors
    ///
    /// Returns a [`serde_json::Error`] if the JSON is malformed, is missing
    /// required fields (`model`, `data`, `usage`), or holds a Base64
    /// embedding that cannot be decoded.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use mongodb_voyageai::ContextualizedEmbed;
    ///
    /// let json = r#"{
    ///     "object": "list",
    ///     "data": [
    ///         {
    ///             "object": "list",
    ///             "data": [{"object": "embedding", "embedding": [1.0], "index": 0}],
    ///             "index": 0
    ///         }
    ///     ],
    ///     "model": "voyage-context-3",
    ///     "usage": {"total_tokens": 5}
    /// }"#;
    /// let embed = ContextualizedEmbed::parse(json).unwrap();
    /// assert_eq!(embed.results[0].embeddings()[0], vec![1.0]);
    /// ```
    pub fn parse(data: &str) -> Result<Self, serde_json::Error> {
        Self::parse_with_dtype(data, OutputDtype::Float)
    }

    /// Parses a JSON response body into a [`ContextualizedEmbed`], decoding
    /// Base64 embeddings according to the `output_dtype` the request used.
    ///
    /// Embeddings sent as JSON arrays are read as they are, whatever the
    /// `output_dtype`. Results are put in `index` order, and so are the
    /// chunk embeddings of each result when every chunk has an `index`.
    ///
    /// # Errors
    ///
    /// Returns a [`serde_json::Error`] if the JSON is malformed, is missing
    /// required fields (`model`, `data`, `usage`), or holds a Base64
    /// embedding that cannot be decoded.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use mongodb_voyageai::{ContextualizedEmbed, OutputDtype};
    ///
    /// // Base64 of the uint8 bytes [128, 255, 0, 127]
    /// let json = r#"{
    ///     "object": "list",
    ///     "data": [
    ///         {
    ///             "object": "list",
    ///             "data": [{"object": "embedding", "embedding": "gP8Afw==", "index": 0}],
    ///             "index": 0
    ///         }
    ///     ],
    ///     "model": "voyage-context-4",
    ///     "usage": {"total_tokens": 2}
    /// }"#;
    /// let embed = ContextualizedEmbed::parse_with_dtype(json, OutputDtype::Uint8).unwrap();
    /// assert_eq!(embed.results[0].embeddings()[0], vec![128.0, 255.0, 0.0, 127.0]);
    /// ```
    pub fn parse_with_dtype(
        data: &str,
        output_dtype: OutputDtype,
    ) -> Result<Self, serde_json::Error> {
        let response: ContextualizedEmbedResponse = serde_json::from_str(data)?;
        let mut results = response
            .data
            .into_iter()
            .map(|result| result.decode(output_dtype))
            .collect::<Result<Vec<_>, _>>()?;
        results.sort_by_key(|result| result.index);
        Ok(Self {
            model: response.model,
            usage: response.usage,
            results,
        })
    }

    /// Returns the result at the given `index`, or `None` if out of bounds.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use mongodb_voyageai::ContextualizedEmbed;
    /// # let json = r#"{
    /// #     "object": "list",
    /// #     "data": [
    /// #         {
    /// #             "object": "list",
    /// #             "data": [{"object": "embedding", "embedding": [0.5, 0.6], "index": 0}],
    /// #             "index": 0
    /// #         }
    /// #     ],
    /// #     "model": "voyage-context-3",
    /// #     "usage": {"total_tokens": 1}
    /// # }"#;
    /// # let embed = ContextualizedEmbed::parse(json).unwrap();
    /// let first = embed.result(0).unwrap();
    /// assert_eq!(first.embeddings()[0], vec![0.5, 0.6]);
    ///
    /// assert!(embed.result(1).is_none());
    /// ```
    pub fn result(&self, index: usize) -> Option<&ContextualizedEmbeddingsResult> {
        self.results.get(index)
    }
}

impl fmt::Display for ContextualizedEmbed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ContextualizedEmbed {{ model: {:?}, results: {} result(s), usage: {} }}",
            self.model,
            self.results.len(),
            self.usage
        )
    }
}

/// The JSON payload sent to the `/contextualizedembeddings` endpoint.
///
/// # Examples
///
/// ## Pre-chunked documents
///
/// ```rust
/// use mongodb_voyageai::context::ContextualizedEmbedInput;
/// use mongodb_voyageai::OutputDtype;
///
/// let input = ContextualizedEmbedInput {
///     inputs: vec![
///         vec!["chunk 1".into(), "chunk 2".into()],
///         vec!["chunk 3".into()],
///     ],
///     model: "voyage-context-4".into(),
///     input_type: Some("document".into()),
///     output_dimension: None,
///     output_dtype: None,
///     encoding_format: None,
///     enable_auto_chunking: None,
///     chunk_size: None,
///     chunk_overlap: None,
/// };
///
/// let json = serde_json::to_value(&input).unwrap();
/// assert_eq!(json["model"], "voyage-context-4");
/// assert_eq!(json["input_type"], "document");
/// ```
///
/// ## Auto-chunking with backend
///
/// ```rust
/// use mongodb_voyageai::context::ContextualizedEmbedInput;
///
/// let input = ContextualizedEmbedInput {
///     inputs: vec![
///         vec!["This is a full document that will be chunked automatically.".into()],
///     ],
///     model: "voyage-context-4".into(),
///     input_type: Some("document".into()),
///     output_dimension: None,
///     output_dtype: None,
///     encoding_format: None,
///     enable_auto_chunking: Some(true),
///     chunk_size: Some(512),
///     chunk_overlap: Some(50),
/// };
///
/// let json = serde_json::to_value(&input).unwrap();
/// assert_eq!(json["enable_auto_chunking"], true);
/// assert_eq!(json["chunk_size"], 512);
/// ```
#[derive(Debug, Clone, Serialize)]
pub struct ContextualizedEmbedInput {
    /// A list of lists, where each inner list contains texts to be vectorized together.
    pub inputs: Vec<Vec<String>>,

    /// The embedding model to use.
    pub model: String,

    /// Optional input type (`"query"` or `"document"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_type: Option<String>,

    /// Reduce the embedding to this many dimensions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_dimension: Option<u32>,

    /// Output data type for quantization (float, int8, uint8, binary, ubinary).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_dtype: Option<OutputDtype>,

    /// Encoding of the returned embeddings. `None` returns JSON arrays;
    /// [`EncodingFormat::Base64`] returns Base64 strings.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoding_format: Option<EncodingFormat>,

    /// Whether to automatically chunk each input document on the backend.
    ///
    /// When `true`, inputs must be a flat `Vec<Vec<String>>` where each inner vector
    /// contains a single full-document string, and `input_type` must be `"document"`.
    ///
    /// Cannot be combined with client-side chunking.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_auto_chunking: Option<bool>,

    /// Target chunk size in tokens when `enable_auto_chunking` is `true`.
    ///
    /// If omitted, the server defaults to 512 tokens.
    /// Must not exceed 32,000 tokens (per chunk context window).
    /// The actual chunk size may be less than requested but will never exceed it.
    ///
    /// Only valid when `enable_auto_chunking` is `true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunk_size: Option<u32>,

    /// Overlap between chunks in tokens when `enable_auto_chunking` is `true`.
    ///
    /// Must be smaller than `chunk_size`. Defaults to 0 if omitted.
    /// Overlapping tokens are billed as input tokens.
    /// The actual overlap may be less than requested but will never exceed it.
    ///
    /// Only valid when `enable_auto_chunking` is `true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunk_overlap: Option<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_single_result() {
        let json = r#"{
            "object": "list",
            "data": [
                {
                    "object": "list",
                    "data": [
                        {"object": "embedding", "embedding": [0.1, 0.2], "index": 0},
                        {"object": "embedding", "embedding": [0.3, 0.4], "index": 1}
                    ],
                    "index": 0
                }
            ],
            "model": "voyage-context-3",
            "usage": {"total_tokens": 10}
        }"#;
        let embed = ContextualizedEmbed::parse(json).unwrap();
        assert_eq!(embed.model, "voyage-context-3");
        assert_eq!(embed.usage.total_tokens, 10);
        assert_eq!(embed.results.len(), 1);
        assert_eq!(embed.results[0].embeddings().len(), 2);
        assert_eq!(embed.results[0].index, 0);
    }

    #[test]
    fn parse_multiple_results() {
        let json = r#"{
            "object": "list",
            "data": [
                {
                    "object": "list",
                    "data": [
                        {"object": "embedding", "embedding": [0.1, 0.2], "index": 0}
                    ],
                    "index": 0
                },
                {
                    "object": "list",
                    "data": [
                        {"object": "embedding", "embedding": [0.3, 0.4], "index": 0},
                        {"object": "embedding", "embedding": [0.5, 0.6], "index": 1}
                    ],
                    "index": 1
                }
            ],
            "model": "voyage-context-3",
            "usage": {"total_tokens": 20}
        }"#;
        let embed = ContextualizedEmbed::parse(json).unwrap();
        assert_eq!(embed.results.len(), 2);
        assert_eq!(embed.results[0].embeddings().len(), 1);
        assert_eq!(embed.results[1].embeddings().len(), 2);
    }

    #[test]
    fn parse_with_chunk_texts() {
        let json = r#"{
            "object": "list",
            "data": [
                {
                    "object": "list",
                    "data": [
                        {"object": "embedding", "embedding": [0.1, 0.2], "index": 0}
                    ],
                    "chunk_texts": ["chunk 1", "chunk 2"],
                    "index": 0
                }
            ],
            "model": "voyage-context-3",
            "usage": {"total_tokens": 5}
        }"#;
        let embed = ContextualizedEmbed::parse(json).unwrap();
        assert!(embed.results[0].chunk_texts.is_some());
        assert_eq!(
            embed.results[0].chunk_texts.as_ref().unwrap(),
            &vec!["chunk 1", "chunk 2"]
        );
    }

    #[test]
    fn result_accessor() {
        let json = r#"{
            "object": "list",
            "data": [
                {
                    "object": "list",
                    "data": [{"object": "embedding", "embedding": [0.1], "index": 0}],
                    "index": 0
                },
                {
                    "object": "list",
                    "data": [{"object": "embedding", "embedding": [0.2], "index": 0}],
                    "index": 1
                }
            ],
            "model": "voyage-context-3",
            "usage": {"total_tokens": 2}
        }"#;
        let embed = ContextualizedEmbed::parse(json).unwrap();
        assert!(embed.result(0).is_some());
        assert!(embed.result(1).is_some());
        assert!(embed.result(2).is_none());
    }

    #[test]
    fn display() {
        let json = r#"{
            "object": "list",
            "data": [
                {
                    "object": "list",
                    "data": [{"object": "embedding", "embedding": [0.5], "index": 0}],
                    "index": 0
                }
            ],
            "model": "voyage-context-3",
            "usage": {"total_tokens": 3}
        }"#;
        let display = format!("{}", ContextualizedEmbed::parse(json).unwrap());
        assert!(display.contains("voyage-context-3"));
        assert!(display.contains("1 result"));
    }

    #[test]
    fn parse_orders_results_and_chunks_by_index() {
        let json = r#"{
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
        }"#;
        let embed = ContextualizedEmbed::parse(json).unwrap();
        assert_eq!(embed.results[0].index, 0);
        assert_eq!(embed.results[1].index, 1);
        assert_eq!(embed.results[1].embeddings(), vec![vec![1.0], vec![1.1]]);
    }

    #[test]
    fn parse_with_dtype_decodes_base64() {
        // bytes 0x80 0xFF 0x00 0x7F
        let json = r#"{
            "object": "list",
            "data": [
                {
                    "object": "list",
                    "data": [{"object": "embedding", "embedding": "gP8Afw==", "index": 0}],
                    "index": 0
                }
            ],
            "model": "voyage-context-4",
            "usage": {"total_tokens": 1}
        }"#;
        let embed = ContextualizedEmbed::parse_with_dtype(json, OutputDtype::Binary).unwrap();
        assert_eq!(
            embed.results[0].embeddings(),
            vec![vec![-128.0, -1.0, 0.0, 127.0]]
        );
    }

    #[test]
    fn result_still_deserializes_directly() {
        let json = r#"{
            "object": "list",
            "data": [{"object": "embedding", "embedding": [0.25], "index": 0}],
            "chunk_texts": ["only chunk"],
            "index": 3
        }"#;
        let result: ContextualizedEmbeddingsResult = serde_json::from_str(json).unwrap();
        assert_eq!(result.index, 3);
        assert_eq!(result.embeddings(), vec![vec![0.25]]);
        assert_eq!(result.chunk_texts, Some(vec!["only chunk".to_string()]));
    }

    #[test]
    fn input_serializes_encoding_format() {
        let input = ContextualizedEmbedInput {
            inputs: vec![vec!["chunk".into()]],
            model: "voyage-context-4".into(),
            input_type: None,
            output_dimension: None,
            output_dtype: None,
            encoding_format: Some(EncodingFormat::Base64),
            enable_auto_chunking: None,
            chunk_size: None,
            chunk_overlap: None,
        };
        let json = serde_json::to_value(&input).unwrap();
        assert_eq!(json["encoding_format"], "base64");
        assert!(json.get("output_dtype").is_none());
    }
}
