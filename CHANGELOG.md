# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-31

### Added

- **`encoding_format` support** for `/v1/embeddings` and `/v1/contextualizedembeddings`
  - New `EncodingFormat` enum (`EncodingFormat::Base64`), re-exported at the crate root
  - `EmbedBuilder::encoding_format()` and `ContextualizedEmbedBuilder::encoding_format()`
  - New `encoding_format` field in `EmbedInput` and `ContextualizedEmbedInput`
  - Base64 embeddings are decoded transparently according to `output_dtype`
    (little-endian `float32` for `float`, `int8` for `int8`/`binary`, `uint8` for `uint8`/`ubinary`)
  - `Embed::parse_with_dtype()` and `ContextualizedEmbed::parse_with_dtype()` decode Base64 bodies of any data type;
    `parse()` keeps decoding them as `float32`
- `model::VOYAGE_02` constant for the deprecated `voyage-02` model, which the API still accepts
- Integration tests for Base64 decoding, request payloads, error statuses and response ordering
  (`tests/client-embed.rs`, `tests/client-rerank.rs`, `tests/client-contextualized-embed.rs`,
  `tests/encoding-format.rs`, `tests/models.rs`)
- Opt-in live API tests in `tests/live-api.rs` (`cargo test --test live-api -- --ignored`)

### Changed

- **Breaking:** code that builds `EmbedInput` or `ContextualizedEmbedInput` with a struct literal must set
  the new `encoding_format` field (`None` keeps the previous request)
- Embeddings are put in the order of the response `index` field (when present), so `embedding(i)`
  always matches input `i`; contextualized results and their chunks are ordered the same way

### Fixed

- `examples/quantization.rs` divided the already bit-packed `binary`/`ubinary` vectors by 8 again and
  printed 8 bytes and 256× compression; it now reports 64 bytes and 32× for 512 dimensions
- `examples/compare-quantization.rs` compared packed binary bytes and uncentred `uint8` values directly
  with float vectors; it now unpacks the bits and centres `uint8` before computing cosine similarity
- `examples/rag-with-quantization.rs` labelled 512-dimensional float vectors as "2048 dims"
- README and `QUANTIZATION_GUIDE.md` snippets that called `embed(&["..."])`, which does not compile
- Broken link to the Voyage AI quantization docs in `QUANTIZATION_GUIDE.md`

### Documentation

- Quantization model support now lists every supported model: `voyage-4-large`, `voyage-4`, `voyage-4-lite`,
  `voyage-code-4`, `voyage-3-large`, `voyage-3.5`, `voyage-3.5-lite`, `voyage-code-3`
  (plus `voyage-context-4`/`voyage-context-3`) in `OutputDtype`, `EmbedBuilder`, README and the guide
- `OutputDtype::Binary`/`Ubinary` docs explain bit-packing (`output_dimension / 8` values) and offset binary
- Embedding limits documented in `EmbedInput`, `Client::embed` and the README: 1,000 texts per request and
  1M / 320K / 120K total tokens depending on the model
- README model tables split by endpoint (text, contextualized, multimodal) with context length and dimensions;
  `/v1/embeddings` rejects the contextualized and multimodal models
- `truncation` documented as defaulting to `true` on the API side
- `BENCHMARKS.md` network section uses measured JSON and Base64 payload sizes

[0.2.0]: https://github.com/esteban-pb-551/mongodb-voyageai/releases/tag/v0.2.0

## [0.1.5] - 2026-10-02

### Added

- **Voyage Code 4 model support**: New `model::VOYAGE_CODE_4` constant for best-in-class code retrieval
  - Supports agentic and traditional code search
  - Dimensions: 2048, 1024, 512, 256 (Matryoshka) with quantization support
  - Outperforms voyage-code-3 by 27.54% on agentic benchmarks
- **Rerank 3 model support**: New `rerank-3` and `rerank-3-lite` model constants
  - `model::RERANK_3`: Best-in-class reranker with +3.35% improvement on long documents and +2.17% on code retrieval vs rerank-2.5
  - `model::RERANK_3_LITE`: Faster, cheaper variant with +1.86% long-document improvement
  - Both models support 32K context length, instruction-following, and are drop-in replacements for rerank-2.5

### Changed

- **Default rerank model updated from `rerank-2.5` to `rerank-3`**: `model::RERANK` alias now points to `RERANK_3`
- **Default contextualized embedding model updated from `voyage-context-3` to `voyage-context-4`**: `ContextualizedEmbedBuilder` now defaults to `voyage-context-4` (2.08% better retrieval, 33% cheaper)
- Updated `examples/rerank-documents.rs` to use `model::RERANK_3_LITE` for the lite model example
- Updated token limit documentation in `RerankInput` and `RerankBuilder` to include rerank-3 models
- Updated README.md reranking model table and model limits with rerank-3/rerank-3-lite entries

[0.1.5]: https://github.com/esteban-pb-551/mongodb-voyageai/releases/tag/v0.1.5

## [0.1.4] - 2026-07-04

### Added

- **Auto-Chunking Support for Contextualized Embeddings**: New support for backend-side automatic chunking
  - `enable_auto_chunking()` method on `ContextualizedEmbedBuilder` to enable server-side chunking
  - `chunk_size()` method to set target chunk size in tokens (default: 512, max: 32,000)
  - `chunk_overlap()` method to set overlap between chunks in tokens (default: 0)
  - Three new fields in `ContextualizedEmbedInput`:
    - `enable_auto_chunking: Option<bool>`: Enable automatic chunking on backend
    - `chunk_size: Option<u32>`: Target chunk size in tokens
    - `chunk_overlap: Option<u32>`: Overlap between chunks in tokens
  - Full validation rules and constraints documented in-code:
    - `chunk_overlap` must be smaller than `chunk_size`
    - Auto-chunking requires `input_type="document"`
    - Cannot be combined with client-side `chunk_fn`
    - Maximum 1,000 inputs, 120K total tokens, 16K total chunks per request

### Changed

- Updated examples to use latest `voyage-context-4` model
- Enhanced `examples/contextualized-embeddings.rs` with new Example 3 demonstrating auto-chunking:
  - Full document text input
  - Backend-generated chunks with configurable size and overlap
  - Inspection of returned `chunk_texts`
- Improved documentation throughout `context.rs` and `client.rs`:
  - Comprehensive doc comments for all new methods
  - Usage examples for each configuration option
  - Clear explanation of constraints and billing implications

### Documentation

- All new methods include detailed rustdoc with examples
- Added usage constraints and validation rules to `ContextualizedEmbedInput` documentation
- Clarified that overlapping tokens are billed as regular input tokens
- Updated builder pattern documentation with auto-chunking workflow

[0.1.4]: https://github.com/esteban-pb-551/mongodb-voyageai/releases/tag/v0.1.4

## [0.1.3] - 2026-04-04

### Changed

- **Embedding precision: `f64` → `f32`**: All embedding vectors now use `f32` instead of `f64`
  - `Embed.embeddings` type changed from `Vec<Vec<f64>>` to `Vec<Vec<f32>>`
  - `Embed.embedding()` returns `Option<&Vec<f32>>` instead of `Option<&Vec<f64>>`
  - `ContextualizedEmbeddingsResult.embeddings()` returns `Vec<Vec<f32>>`
  - `Reranking.relevance_score` changed from `f64` to `f32`
  - `pairwise::cosine_similarity` module operates on `f32` matrices
  - 50% memory reduction per embedding vector (4 bytes vs 8 bytes per dimension)
  - No precision loss — VoyageAI API returns `float32` values

### Fixed

- Fixed doc test in `normalizer::normalize` missing `use` import
- Fixed doc test in `normalizer::join_soft_line_breaks` referencing private function (marked `ignore`)
- Fixed doc test in `ContextualizedEmbedInput` using incorrect import path (`client::` → `context::`)
- Fixed doc test in `Rerank` struct running an example that requires API key (marked `no_run`)

### Documentation

- Updated `QUANTIZATION_GUIDE.md` code examples from `f64` to `f32`
- Fixed README.md example count ("Four" → "Ten" runnable examples)

[0.1.3]: https://github.com/esteban-pb-551/mongodb-voyageai/releases/tag/v0.1.3

## [0.1.2] - 2026-04-01

### Added

- **Contextualized Chunk Embeddings**: New support for Voyage AI's contextualized chunk embedding models
  - `Client::contextualized_embed()` method for generating context-aware embeddings
  - `ContextualizedEmbed` response type with `results` containing embeddings per document
  - `ContextualizedEmbeddingsResult` with `embeddings()` method to access embedding vectors
  - `ContextualizedEmbedBuilder` with fluent API for configuration:
    - `model()`: Select model (default: `voyage-context-3`)
    - `input_type()`: Specify `"query"` or `"document"`
    - `output_dimension()`: Reduce dimensionality (256, 512, 1024, 2048)
    - `output_dtype()`: Apply quantization (float, int8, uint8, binary, ubinary)
  - `IntoVecVecString` trait for flexible input types:
    - `Vec<Vec<&str>>`: Consumes the vector
    - `Vec<Vec<String>>`: Consumes the vector
    - `&Vec<Vec<&str>>`: Borrows without moving (original stays accessible)
    - `&Vec<Vec<String>>`: Borrows without moving (original stays accessible)
  - New module `context` with complete implementation
  - Example: `examples/contextualized-embeddings.rs` demonstrating document chunks, queries, and quantization
  - Comprehensive documentation: `CONTEXTUALIZED_EMBEDDINGS_GUIDE.md` with:
    - Detailed explanation of contextualized embeddings
    - When and how to use them
    - Complete RAG pipeline example
    - Comparison with standard embeddings
    - Best practices and optimization tips

### Changed

- Updated `README.md` with contextualized embeddings section and usage examples
- Enhanced `lib.rs` to export `context` module and `ContextualizedEmbed` type

### Technical Details

- Correctly handles nested API response structure with `data` arrays
- Maintains document-level context when embedding chunks
- Supports up to 1,000 inputs, 120K total tokens, and 16K total chunks
- Compatible with all quantization options for storage optimization
- Full test coverage with 5 new unit tests (176 total tests passing)

[0.1.2]: https://github.com/esteban-pb-551/mongodb-voyageai/releases/tag/v0.1.2

## [0.1.1] - 2026-03-30

### Added

- `Client::try_from_env()` method for creating a client from environment variables with error handling
- `Client::from_env()` method for creating a client from environment variables (panics if API key is not set)

### Changed

- Improved ergonomics for client creation, eliminating the need for `&Config::new()` pattern

[0.1.1]: https://github.com/esteban-pb-551/mongodb-voyageai/releases/tag/v0.1.1

## [0.1.0] - 2026-03-30

### Added

- **Quantization Support**: Added `OutputDtype` enum for embedding quantization
  - `Float`: Full precision (default)
  - `Int8`: Signed 8-bit integer (4× compression, <2% quality loss)
  - `Uint8`: Unsigned 8-bit integer (4× compression)
  - `Binary`: 1-bit signed (32× compression, 5-10% quality loss)
  - `Ubinary`: 1-bit unsigned (32× compression)
- `output_dtype()` method on `EmbedBuilder` for specifying quantization type
- `output_dtype` field in `EmbedInput` struct
- Comprehensive documentation:
  - `BENCHMARKS.md`: Detailed benchmark results and analysis
  - `PERFORMANCE.md`: Quick performance reference and optimization tips
  - `QUANTIZATION_GUIDE.md`: Complete guide to using quantization

### Changed

- `EmbedInput` struct now includes optional `output_dtype` field
- Enhanced API documentation with quantization usage examples

[0.1.0]: https://github.com/esteban-pb-551/mongodb-voyageai/releases/tag/v0.1.0

## [0.0.6] - 2026-03-26

### Changed
- `Client::embed` now accepts `&[S] where S: AsRef<str>` instead of `Vec<S>`,
  allowing callers to pass a borrowed slice without transferring ownership
- `Client::rerank` now accepts `&[S] where S: AsRef<str>` for `documents` by the same reason
- Both methods internally convert to `Vec<String>`, so the public API of
  `EmbedBuilder` and `RerankBuilder` is unchanged

[0.0.6]: https://github.com/esteban-pb-551/mongodb-voyageai/releases/tag/v0.0.6

## [0.0.5] - 2026-03-26

### Changed
- `Client::embed` and `Client::rerank` now accepts [Method Chaining](https://stackoverflow.com/questions/74965709/chaining-methods-in-rust)

[0.0.5]: https://github.com/esteban-pb-551/mongodb-voyageai/releases/tag/v0.0.5

## [0.0.4] - 2026-03-25

### Changed
- Updated default embedding model from `voyage-3.5` to `voyage-4`
- Updated default rerankking model from `rerank-2` to `rerank-2.5`

[0.0.4]: https://github.com/esteban-pb-551/mongodb-voyageai/releases/tag/v0.0.4

## [0.0.3] - 2026-03-24

### Fixed
- Refactor client setup in examples files and example outputs in README.md

[0.0.3]: https://github.com/esteban-pb-551/mongodb-voyageai/releases/tag/v0.0.3

## [0.0.2] - 2026-03-24

### Fixed
- Resolved incorrect package name in README.md file

[0.0.2]: https://github.com/esteban-pb-551/mongodb-voyageai/releases/tag/v0.0.2

## [0.0.1] - 2026-03-24

### Added

- Async client for the VoyageAI API (`Client`, `Config`)
- Embedding generation via the `/embeddings` endpoint
  - Single and batch embeddings
  - Configurable model, input type, truncation, and output dimension
- Document reranking via the `/rerank` endpoint
  - Configurable model, top-k, and truncation
- Pre-defined model constants in `mongodb_voyageai::model`
  - Embedding: `VOYAGE` (voyage-3.5), `VOYAGE_LITE`, `VOYAGE_3`, `VOYAGE_3_LARGE`, `VOYAGE_3_LITE`, `VOYAGE_FINANCE`, `VOYAGE_MULTILINGUAL`, `VOYAGE_LAW`, `VOYAGE_CODE`
  - Reranking: `RERANK` (rerank-2), `RERANK_LITE`
- Configuration from environment variables (`VOYAGE_API_KEY`, `VOYAGEAI_HOST`, `VOYAGEAI_VERSION`)
- Optional request timeout via `Config.timeout`
- API key masking in `Debug` output
- Typed error handling (`Error::MissingApiKey`, `Error::RequestError`, `Error::Http`, `Error::Json`)
- TLS via `rustls` (no OpenSSL dependency)
- Full rustdoc documentation with examples on every public item
- Four runnable examples: `search`, `embed-single`, `rerank-documents`, `classify-topics`
- Criterion benchmarks for parsing, serialization, client construction, and HTTP round-trips
- Comprehensive test suite (unit, integration, and doc-tests)

[0.0.1]: https://github.com/esteban-pb-551/mongodb-voyageai/releases/tag/v0.0.1
