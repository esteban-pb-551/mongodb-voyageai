//! Encoding format of the embeddings returned by the API.

use std::fmt;

use base64::Engine as _;
use base64::alphabet;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
use serde::de::{self, Deserializer, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};

use crate::output_dtype::OutputDtype;

/// Format in which the API encodes the returned embeddings.
///
/// When no encoding format is set (the API default), every embedding comes
/// back as a JSON array of numbers. With [`EncodingFormat::Base64`] each
/// embedding comes back as a Base64 string holding the raw bytes of the
/// vector, which makes the response body smaller.
///
/// The client decodes the Base64 string for you, so
/// [`Embed::embeddings`](crate::Embed::embeddings) holds the same values with
/// either format. The bytes are read according to the requested
/// [`OutputDtype`]:
///
/// | `output_dtype`       | Bytes per value | Decoded as             |
/// |----------------------|-----------------|------------------------|
/// | `float` (default)    | 4               | little-endian `float32`|
/// | `int8`, `binary`     | 1               | `int8`                 |
/// | `uint8`, `ubinary`   | 1               | `uint8`                |
///
/// # Examples
///
/// ```rust
/// use mongodb_voyageai::EncodingFormat;
///
/// let json = serde_json::to_string(&EncodingFormat::Base64).unwrap();
/// assert_eq!(json, r#""base64""#);
/// ```
///
/// ```rust,no_run
/// # use mongodb_voyageai::{Client, EncodingFormat, OutputDtype, model};
/// # #[tokio::main]
/// # async fn main() -> Result<(), mongodb_voyageai::Error> {
/// let client = Client::from_env();
///
/// let embed = client
///     .embed(vec!["compact transfer"])
///     .model(model::VOYAGE_4_LITE)
///     .output_dtype(OutputDtype::Int8)
///     .encoding_format(EncodingFormat::Base64)
///     .send()
///     .await?;
///
/// // Already decoded: one value per dimension, in the int8 range.
/// assert!(embed.embeddings[0].iter().all(|v| (-128.0..=127.0).contains(v)));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum EncodingFormat {
    /// Each embedding is a Base64-encoded NumPy array: `float32` for
    /// `float`, `int8` for `int8` and `binary`, and `uint8` for `uint8` and
    /// `ubinary`.
    Base64,
}

/// Accepts Base64 with or without trailing `=` padding.
const BASE64: GeneralPurpose = GeneralPurpose::new(
    &alphabet::STANDARD,
    GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
);

/// An embedding as it appears in a response body: a JSON array of numbers,
/// or a Base64 string when the request set `encoding_format` to `base64`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum RawEmbedding {
    Values(Vec<f32>),
    Base64(String),
}

impl RawEmbedding {
    /// Returns the embedding values, decoding a Base64 string according to
    /// `output_dtype`.
    pub(crate) fn into_values(
        self,
        output_dtype: OutputDtype,
    ) -> Result<Vec<f32>, serde_json::Error> {
        match self {
            Self::Values(values) => Ok(values),
            Self::Base64(encoded) => decode_base64(&encoded, output_dtype),
        }
    }
}

impl<'de> Deserialize<'de> for RawEmbedding {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RawEmbeddingVisitor;

        impl<'de> Visitor<'de> for RawEmbeddingVisitor {
            type Value = RawEmbedding;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an array of numbers or a base64 string")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut values = Vec::new();
                while let Some(value) = seq.next_element::<f32>()? {
                    values.push(value);
                }
                Ok(RawEmbedding::Values(values))
            }

            fn visit_str<E: de::Error>(self, encoded: &str) -> Result<Self::Value, E> {
                Ok(RawEmbedding::Base64(encoded.to_owned()))
            }

            fn visit_string<E: de::Error>(self, encoded: String) -> Result<Self::Value, E> {
                Ok(RawEmbedding::Base64(encoded))
            }
        }

        deserializer.deserialize_any(RawEmbeddingVisitor)
    }
}

fn decode_base64(encoded: &str, output_dtype: OutputDtype) -> Result<Vec<f32>, serde_json::Error> {
    let bytes = BASE64
        .decode(encoded)
        .map_err(|e| de::Error::custom(format_args!("invalid base64 embedding: {e}")))?;

    match output_dtype {
        OutputDtype::Float => {
            if bytes.len() % 4 != 0 {
                return Err(de::Error::custom(format_args!(
                    "base64 float32 embedding has {} bytes, which is not a multiple of 4",
                    bytes.len()
                )));
            }
            // The length check above makes every chunk exactly 4 bytes long.
            Ok(bytes
                .chunks(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect())
        }
        OutputDtype::Int8 | OutputDtype::Binary => Ok(bytes
            .iter()
            .map(|&b| f32::from(i8::from_le_bytes([b])))
            .collect()),
        OutputDtype::Uint8 | OutputDtype::Ubinary => Ok(bytes.into_iter().map(f32::from).collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(json: &str) -> RawEmbedding {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn serialize_base64() {
        assert_eq!(
            serde_json::to_string(&EncodingFormat::Base64).unwrap(),
            r#""base64""#
        );
    }

    #[test]
    fn deserialize_number_array() {
        assert_eq!(
            raw("[0.5, -1, 2]"),
            RawEmbedding::Values(vec![0.5, -1.0, 2.0])
        );
    }

    #[test]
    fn deserialize_string() {
        assert_eq!(raw(r#""AAAA""#), RawEmbedding::Base64("AAAA".into()));
    }

    #[test]
    fn deserialize_rejects_other_types() {
        assert!(serde_json::from_str::<RawEmbedding>("{}").is_err());
        assert!(serde_json::from_str::<RawEmbedding>("1.0").is_err());
        assert!(serde_json::from_str::<RawEmbedding>(r#"["a"]"#).is_err());
    }

    #[test]
    fn values_ignore_dtype() {
        let values = RawEmbedding::Values(vec![1.0, -2.0]);
        assert_eq!(
            values.into_values(OutputDtype::Binary).unwrap(),
            vec![1.0, -2.0]
        );
    }

    #[test]
    fn decode_float32_little_endian() {
        // numpy.array([0.5, -1.25, 3.0], dtype=numpy.float32).tobytes()
        let encoded = RawEmbedding::Base64("AAAAPwAAoL8AAEBA".into());
        assert_eq!(
            encoded.into_values(OutputDtype::Float).unwrap(),
            vec![0.5, -1.25, 3.0]
        );
    }

    #[test]
    fn decode_signed_bytes() {
        // bytes 0x80 0xFF 0x00 0x7F
        for dtype in [OutputDtype::Int8, OutputDtype::Binary] {
            let encoded = RawEmbedding::Base64("gP8Afw==".into());
            assert_eq!(
                encoded.into_values(dtype).unwrap(),
                vec![-128.0, -1.0, 0.0, 127.0]
            );
        }
    }

    #[test]
    fn decode_unsigned_bytes() {
        for dtype in [OutputDtype::Uint8, OutputDtype::Ubinary] {
            let encoded = RawEmbedding::Base64("gP8Afw==".into());
            assert_eq!(
                encoded.into_values(dtype).unwrap(),
                vec![128.0, 255.0, 0.0, 127.0]
            );
        }
    }

    #[test]
    fn decode_accepts_missing_padding() {
        let encoded = RawEmbedding::Base64("gP8Afw".into());
        assert_eq!(
            encoded.into_values(OutputDtype::Int8).unwrap(),
            vec![-128.0, -1.0, 0.0, 127.0]
        );
    }

    #[test]
    fn decode_empty_string() {
        let encoded = RawEmbedding::Base64(String::new());
        assert!(encoded.into_values(OutputDtype::Float).unwrap().is_empty());
    }

    #[test]
    fn decode_invalid_base64() {
        let err = RawEmbedding::Base64("not base64!".into())
            .into_values(OutputDtype::Float)
            .unwrap_err();
        assert!(err.to_string().contains("invalid base64 embedding"));
    }

    #[test]
    fn decode_float_with_partial_value() {
        // 5 bytes cannot hold whole float32 values.
        let err = RawEmbedding::Base64("AAAAPwA=".into())
            .into_values(OutputDtype::Float)
            .unwrap_err();
        assert!(err.to_string().contains("not a multiple of 4"));
    }
}
