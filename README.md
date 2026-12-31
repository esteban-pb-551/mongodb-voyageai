[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.txt)
[![Crates.io](https://img.shields.io/crates/v/mongodb-voyageai)](https://crates.io/crates/mongodb-voyageai)
[![docs.rs](https://img.shields.io/docsrs/mongodb-voyageai)](https://docs.rs/mongodb-voyageai)

An async Rust client for the [VoyageAI](https://www.voyageai.com) API — generate embeddings and rerank documents with ease.

> **Note:** Unofficial Voyage AI SDK for Rust. This is a Rust port of the original [voyageai Ruby gem](https://github.com/ksylvest/voyageai) by [Kevin Sylvestre](https://github.com/ksylvest).

## Installation

Add `mongodb-voyageai` to your `Cargo.toml`:

```toml
[dependencies]
mongodb-voyageai = "0.2.0"
tokio = { version = "1", features = ["full"] }
```

Requires **Rust edition 2024** (rustc 1.85+).

## Quick Start

```rust
use mongodb_voyageai::{Client, model};

#[tokio::main]
async fn main() -> Result<(), mongodb_voyageai::Error> {
    // Reads VOYAGE_API_KEY from the environment by default
    let client = Client::from_env();

    // Generate an embedding
    let embed = client
        .embed("A quick brown fox jumps over the lazy dog.")
        .model(model::VOYAGE_4_LITE)
        .send()
        .await?;

    println!("model: {}", embed.model);
    println!("tokens: {}", embed.usage.total_tokens);
    println!("embedding: {:?}", embed.embedding(0));

    Ok(())
}
```

### Multiple Embeddings

```rust
use mongodb_voyageai::Client;

#[tokio::main]
async fn main() -> Result<(), mongodb_voyageai::Error> {
    // Reads VOYAGE_API_KEY from the environment by default
    let client = Client::from_env();

    let input = vec![
        "John is a musician.",
        "Paul is a plumber.",
        "George is a teacher.",
        "Ringo is a doctor.",
    ];

    let embed = client
        .embed(&input)
        .input_type("document")
        .send()
        .await?;

    println!("{}", embed.model);                // "voyage-4"
    println!("{}", embed.usage.total_tokens);    // total tokens used
    println!("{}", embed.embeddings.len());      // 4
    println!("{:?}", embed.embedding(0));        // Some([0.0, ...])

    Ok(())
}
```

### Embed Parameters

| Parameter          | Type              | Default              | Description                            |
|--------------------|-------------------|----------------------|----------------------------------------|
| `embed`            | `Vec<String>`     | *required*           | Texts to embed (max 1,000)             |
| `model`            | `Option<model>`   | `VOYAGE_4`           | Model identifier                       |
| `input_type`       | `Option<&str>`    | `None`               | `"query"` or `"document"`              |
| `truncation`       | `Option<bool>`    | `true` (API)         | Truncate inputs exceeding context       |
| `output_dimension` | `Option<u32>`     | `None`               | Reduce embedding dimensionality (2048, 1024, 512, 256 on supported models) |
| `output_dtype`     | `Option<OutputDtype>` | `None` (float)   | Quantization type (int8, uint8, binary, ubinary) |
| `encoding_format`  | `Option<EncodingFormat>` | `None` (JSON arrays) | `Base64` for smaller responses; decoded automatically |

#### Embedding Limits

The API enforces these limits per request (the client does not check them). A request over a limit fails with `Error::RequestError` and HTTP status 400, so split larger batches across several requests.

| Limit                         | Value | Models |
|-------------------------------|-------|--------|
| Texts per request             | 1,000 | All |
| Total tokens per request      | 1M    | `voyage-4-lite`, `voyage-3.5-lite` |
|                               | 320K  | `voyage-4`, `voyage-3.5`, `voyage-2` |
|                               | 120K  | `voyage-4-large`, `voyage-3-large`, `voyage-code-3`, `voyage-large-2-instruct`, `voyage-finance-2`, `voyage-multilingual-2`, `voyage-law-2` |

Each text must also fit the model's context length (see [Models](#models)). With `truncation` left at the API default (`true`), longer texts are truncated; with `.truncation(false)` the API returns an error instead.

#### Base64 Encoding

By default embeddings arrive as JSON arrays of numbers. `EncodingFormat::Base64` asks the API for Base64 strings instead, which makes the response smaller. The client decodes them using the requested `output_dtype`, so `embed.embeddings` holds the same values with either format:

```rust
use mongodb_voyageai::{Client, EncodingFormat, OutputDtype, model};

#[tokio::main]
async fn main() -> Result<(), mongodb_voyageai::Error> {
    let client = Client::from_env();

    let embed = client
        .embed(vec!["doc one", "doc two"])
        .model(model::VOYAGE_4_LARGE)
        .output_dtype(OutputDtype::Int8)
        .encoding_format(EncodingFormat::Base64)
        .send()
        .await?;

    // Decoded int8 values: whole numbers between -128 and 127
    println!("{:?}", &embed.embeddings[0][..4]);

    Ok(())
}
```

`contextualized_embed()` accepts `.encoding_format(...)` too.

### Contextualized Chunk Embeddings

Voyage AI provides contextualized chunk embeddings that maintain document context when embedding chunks. This is particularly useful for RAG applications where chunks need to preserve their relationship to the parent document.

#### Pre-Chunked Documents

When you have already split your documents into chunks:

```rust
use mongodb_voyageai::Client;

#[tokio::main]
async fn main() -> Result<(), mongodb_voyageai::Error> {
    let client = Client::from_env();

    // Document chunks - each inner list contains chunks from one document
    let documents = vec![
        vec![
            "text_1_1",
            "text_1_2",
        ],
        vec![
            "text_2_1",
            "text_2_2",
        ],
    ];

    let embed = client
        .contextualized_embed(&documents)
        .model("voyage-context-4")
        .input_type("document")
        .send()
        .await?;

    println!("Model: {}", embed.model);
    println!("Documents: {}", embed.results.len());
    
    for (i, result) in embed.results.iter().enumerate() {
        println!(
            "  Document {}: {} chunks",
            i,
            result.embeddings().len()
        );
    }

    Ok(())
}
```

#### Auto-Chunking (Backend)

Let Voyage AI automatically split your documents into optimally-sized chunks:

```rust
use mongodb_voyageai::Client;

#[tokio::main]
async fn main() -> Result<(), mongodb_voyageai::Error> {
    let client = Client::from_env();

    let document = "The Mediterranean diet emphasizes fish, olive oil, and \
                    vegetables, believed to reduce chronic diseases.";

    let result = client
        .contextualized_embed(vec![vec![document]])
        .model("voyage-context-4")
        .input_type("document")
        .enable_auto_chunking(true)       // let voyage-context-4 chunk the document
        .chunk_size(512)                  // target chunk size in tokens (optional)
        .chunk_overlap(64)                // overlap between adjacent chunks (optional)
        .output_dimension(1024)           // Matryoshka dim: 2048 | 1024 | 512 | 256
        .send()
        .await?;

    // One contextualized embedding per (auto-)chunk
    let chunk_embeddings = result.results[0].embeddings();
    
    println!("Generated {} chunks", chunk_embeddings.len());
    
    // Inspect the auto-generated chunks
    if let Some(chunk_texts) = &result.results[0].chunk_texts {
        for (i, text) in chunk_texts.iter().enumerate() {
            println!("Chunk {}: {}", i, text);
        }
    }

    Ok(())
}
```

#### Contextualized Embed Parameters

| Parameter              | Type              | Default              | Description                            |
|------------------------|-------------------|----------------------|----------------------------------------|
| `inputs`               | `Vec<Vec<String>>`| *required*           | List of lists of texts to embed        |
| `model`                | `Option<&str>`    | `"voyage-context-4"` | Model identifier                                  |
| `input_type`           | `Option<&str>`    | `None`               | `"query"` or `"document"`              |
| `output_dimension`     | `Option<u32>`     | `None`               | Reduce embedding dimensionality         |
| `output_dtype`         | `Option<OutputDtype>` | `None` (float)   | Quantization type (int8, uint8, binary, ubinary) |
| `encoding_format`      | `Option<EncodingFormat>` | `None` (JSON arrays) | `Base64` for smaller responses; decoded automatically |
| `enable_auto_chunking` | `Option<bool>`    | `false`              | Let backend automatically chunk documents |
| `chunk_size`           | `Option<u32>`     | `512`                | Target chunk size in tokens (max: 32,000) |
| `chunk_overlap`        | `Option<u32>`     | `0`                  | Overlap between chunks in tokens       |

**Note:** 
- For queries, each inner list should contain a single query. 
- For documents, each inner list typically contains chunks from a single document ordered by their position.
- When `enable_auto_chunking=true`, provide full documents (one string per inner list) and the backend will split them into chunks.
- `chunk_size` and `chunk_overlap` only apply when `enable_auto_chunking=true`.

### Quantization (Storage Optimization)

Voyage AI models with Quantization-Aware Training support multiple output formats that dramatically reduce storage costs:

```rust
use mongodb_voyageai::{Client, model, OutputDtype};

#[tokio::main]
async fn main() -> Result<(), mongodb_voyageai::Error> {
    // Reads VOYAGE_API_KEY from the environment by default
    let client = Client::from_env();

    // 4× storage reduction with minimal quality loss
    let embed = client
        .embed("Efficient storage")
        .model(model::VOYAGE_3_LARGE)
        .output_dimension(512)
        .output_dtype(OutputDtype::Int8)
        .send()
        .await?;

    // 32× compression for maximum efficiency
    let embed_binary = client
        .embed("Ultra compact")
        .model(model::VOYAGE_4_LARGE)
        .output_dimension(512)
        .output_dtype(OutputDtype::Binary)
        .send()
        .await?;

    Ok(())
}
```

`float` works with every model. `int8`, `uint8`, `binary` and `ubinary` are supported by `voyage-4-large`, `voyage-4`, `voyage-4-lite`, `voyage-code-4`, `voyage-3-large`, `voyage-3.5`, `voyage-3.5-lite` and `voyage-code-3` (and by `voyage-context-4`/`voyage-context-3` through `contextualized_embed()`).

#### Storage Comparison (512 dimensions)

| Type     | Bytes | Compression | `embedding.len()` | Use Case                          |
|----------|-------|-------------|-------------------|-----------------------------------|
| `Float`  | 2048  | 1×          | 512               | Maximum precision required        |
| `Int8`   | 512   | 4×          | 512               | Production (minimal quality loss) |
| `Uint8`  | 512   | 4×          | 512               | Production (minimal quality loss) |
| `Binary` | 64    | 32×         | 64                | Large-scale (storage critical)    |
| `Ubinary`| 64    | 32×         | 64                | Large-scale (storage critical)    |

`Binary` and `Ubinary` vectors arrive bit-packed: each value is one byte holding 8 dimensions (most significant bit first), so `embedding.len()` is `output_dimension / 8`. `Ubinary` values are the raw bytes (0 to 255). `Binary` values use offset binary, byte − 128 (-128 to 127), so add 128 to recover the bits. See the [Voyage AI quantization guide](https://docs.voyageai.com/docs/flexible-dimensions-and-quantization) for details.

According to Voyage AI benchmarks, `voyage-3-large` with `int8` at 512 dimensions outperforms OpenAI-v3-large by 8.56% while using only 1/24 the storage.

For detailed performance benchmarks and optimization guidelines, see:
- [PERFORMANCE.md](PERFORMANCE.md) - Quick performance reference
- [BENCHMARKS.md](BENCHMARKS.md) - Detailed benchmark results

### Reranking

```rust
use mongodb_voyageai::Client;

#[tokio::main]
async fn main() -> Result<(), mongodb_voyageai::Error> {
    // Reads VOYAGE_API_KEY from the environment by default
    let client = Client::from_env();

    let query = "Who should I call if my pipes are leaking?";

    let documents = vec![
        "John is a musician.",
        "Paul is a plumber.",
        "George is a teacher.",
        "Ringo is a doctor.",
    ];

    let rerank = client
        .rerank(
            query,
            &documents
        )
        .top_k(3)
        .send()
        .await?;

    println!("Model:        {}", rerank.model);
    println!("Total tokens: {}", rerank.usage.total_tokens);
    println!();

    for result in &rerank.results {
        println!(
            "[{:.4}] {}",
            result.relevance_score, documents[result.index]
        );
    }

    Ok(())
}
```

#### Rerank Parameters

| Parameter       | Type            | Default        | Description                          |
|-----------------|-----------------|----------------|--------------------------------------|
| `query`         | `&str`          | *required*     | The search query                     |
| `documents`     | `Vec<String>`   | *required*     | Documents to rerank (max 1,000)      |
| `model`         | `Option<&str>`  | `"rerank-3"`   | Model identifier                     |
| `top_k`         | `Option<u32>`   | `None`         | Return only the top K results        |
| `truncation`    | `Option<bool>`  | `true` (API)   | Truncate inputs exceeding context    |

#### Rerank Model Limits

| Model           | Context Length | Query Tokens | Query+Doc Tokens | Total Tokens |
|-----------------|----------------|--------------|------------------|--------------|
| rerank-3        | 32,000         | 8,000        | 32,000           | 600K         |
| rerank-3-lite   | 32,000         | 8,000        | 32,000           | 600K         |
| rerank-2.5      | 32,000         | 8,000        | 32,000           | 600K         |
| rerank-2.5-lite | 32,000         | 8,000        | 32,000           | 600K         |
| rerank-2        | 16,000         | 4,000        | 16,000           | 600K         |
| rerank-2-lite   | 8,000          | 2,000        | 8,000            | 600K         |
| rerank-1        | 8,000          | 2,000        | 8,000            | 300K         |
| rerank-lite-1   | 4,000          | 1,000        | 4,000            | 300K         |

**Note:** Total tokens = (query tokens × num documents) + sum of all document tokens

## Configuration

The `Config` struct controls client behavior. All fields read from environment variables by default:

```rust
use std::time::Duration;
use mongodb_voyageai::{Client, Config};

let config = Config {
    api_key: Some("pa-...".into()),                   // or VOYAGE_API_KEY
    host: "https://api.voyageai.com".into(),           // or VOYAGEAI_HOST
    version: "v1".into(),                              // or VOYAGEAI_VERSION
    timeout: Some(Duration::from_secs(15)),
};

let client = Client::new(&config).unwrap();
```

| Field      | Env Variable        | Default                         |
|------------|---------------------|---------------------------------|
| `api_key`  | `VOYAGE_API_KEY`  | `None`                          |
| `host`     | `VOYAGEAI_HOST`     | `https://api.voyageai.com`      |
| `version`  | `VOYAGEAI_VERSION`  | `v1`                            |
| `timeout`  | —                   | `None`                          |

## Models

Pre-defined model constants are available in the `mongodb_voyageai::model` module:

### Text Embedding Models (`client.embed()`)

| Constant                              | Value                     | Context (tokens) | Dimensions                     |
|---------------------------------------|---------------------------|------------------|--------------------------------|
| `model::VOYAGE_4` (default)           | `voyage-4`                | 32,000           | 1024 (default), 256, 512, 2048 |
| `model::VOYAGE_4_LITE`                | `voyage-4-lite`           | 32,000           | 1024 (default), 256, 512, 2048 |
| `model::VOYAGE_4_LARGE`               | `voyage-4-large`          | 32,000           | 1024 (default), 256, 512, 2048 |
| `model::VOYAGE_CODE_4`                | `voyage-code-4`           | 32,000           | 1024 (default), 256, 512, 2048 |
| `model::VOYAGE_FINANCE_2`             | `voyage-finance-2`        | 32,000           | 1024                           |
| `model::VOYAGE_LAW_2`                 | `voyage-law-2`            | 16,000           | 1024                           |
| `model::VOYAGE_3_LARGE`               | `voyage-3-large`          | 32,000           | 1024 (default), 256, 512, 2048 |
| `model::VOYAGE_3_5`                   | `voyage-3.5`              | 32,000           | 1024 (default), 256, 512, 2048 |
| `model::VOYAGE_3_5_LITE`              | `voyage-3.5-lite`         | 32,000           | 1024 (default), 256, 512, 2048 |
| `model::VOYAGE_3`                     | `voyage-3`                | 32,000           | 1024                           |
| `model::VOYAGE_3_LITE`                | `voyage-3-lite`           | 32,000           | 512                            |
| `model::VOYAGE_CODE_3`                | `voyage-code-3`           | 32,000           | 1024 (default), 256, 512, 2048 |
| `model::VOYAGE_MULTILINGUAL_2`        | `voyage-multilingual-2`   | 32,000           | 1024                           |
| `model::VOYAGE_LARGE_2_INSTRUCT`      | `voyage-large-2-instruct` | 16,000           | 1024                           |
| `model::VOYAGE_LARGE_2`               | `voyage-large-2`          | 16,000           | 1536                           |
| `model::VOYAGE_CODE_2`                | `voyage-code-2`           | —                | 1536                           |
| `model::VOYAGE_2`                     | `voyage-2`                | 4,000            | 1024                           |
| `model::VOYAGE_LITE_02_INSTRUCT`      | `voyage-lite-02-instruct` (deprecated) | 4,000            | 1024                           |
| `model::VOYAGE_02`                    | `voyage-02` (deprecated)  | 4,000            | 1024                           |
| `model::VOYAGE_01`                    | `voyage-01` (deprecated)  | 4,000            | 1024                           |
| `model::VOYAGE_LITE_01`               | `voyage-lite-01` (deprecated) | 4,000            | 1024                           |
| `model::VOYAGE_LITE_01_INSTRUCT`      | `voyage-lite-01-instruct` (deprecated) | 4,000            | 1024                           |

The first six rows are Voyage AI's current models; the rest are older models that the API still serves. `voyage-code-2` is no longer listed in the Voyage AI documentation but the API still accepts it.

### Contextualized Chunk Embedding Models (`client.contextualized_embed()`)

| Constant                              | Value                     |
|---------------------------------------|---------------------------|
| `model::VOYAGE_CONTEXT_4` (default)   | `voyage-context-4`        |
| `model::VOYAGE_CONTEXT_3`             | `voyage-context-3`        |

`client.embed()` (`/v1/embeddings`) rejects these models.

### Multimodal Models

| Constant                              | Value                     |
|---------------------------------------|---------------------------|
| `model::VOYAGE_MULTIMODAL_3`          | `voyage-multimodal-3`     |
| `model::VOYAGE_MULTIMODAL_3_5`        | `voyage-multimodal-3.5`   |

These models need the `/v1/multimodalembeddings` endpoint, which this crate does not implement yet. `client.embed()` rejects them.

### Reranking Models

| Constant                         | Value                   |
|----------------------------------|-------------------------|
| `model::RERANK_3` (default)      | `rerank-3`              |
| `model::RERANK_3_LITE`           | `rerank-3-lite`         |
| `model::RERANK_2_5`              | `rerank-2.5`            |
| `model::RERANK_2_5_LITE`         | `rerank-2.5-lite`       |
| `model::RERANK_2`                | `rerank-2`              |
| `model::RERANK_2_LITE`           | `rerank-2-lite`         |
| `model::RERANK_1`                | `rerank-1`              |
| `model::RERANK_1_LITE`           | `rerank-lite-1`         |

**Recommended:** Use `rerank-3` for best quality or `rerank-3-lite` for balanced latency/quality. Both support 32K context length, instruction-following, and improved long-document and code retrieval over previous generations.

## Note for Linux Installation

This crate uses `native-tls`, which depends on OpenSSL on Linux. Before building,
install the required system package for your distribution:

**Debian / Ubuntu**
```bash
sudo apt update && sudo apt install libssl-dev pkg-config
```

**Fedora / RHEL / CentOS**
```bash
sudo dnf install openssl-devel pkg-config
```

**Arch Linux**
```bash
sudo pacman -S openssl pkg-config
```

**Alpine Linux**
```bash
sudo apk add openssl-dev pkgconfig
```

> `pkg-config` is required so the Rust build system can locate the OpenSSL
> headers and libraries on your system.

No additional setup is needed on **Windows** (uses SChannel) or **macOS**
(uses Secure Transport), as both platforms provide a native TLS implementation
out of the box.

## Error Handling

All fallible operations return `Result<T, mongodb_voyageai::Error>`:

```rust
use mongodb_voyageai::Error;

match client.embed("hello").send().await {
    Ok(embed) => println!("Got {} embeddings", embed.embeddings.len()),
    Err(Error::MissingApiKey) => eprintln!("Set VOYAGE_API_KEY"),
    Err(Error::RequestError { status, body }) => eprintln!("HTTP {status}: {body}"),
    Err(Error::Http(e)) => eprintln!("Network error: {e}"),
    Err(Error::Json(e)) => eprintln!("Parse error: {e}"),
}
```

| Variant        | Description                                      |
|----------------|--------------------------------------------------|
| `MissingApiKey`| No API key provided and `VOYAGE_API_KEY` unset |
| `RequestError` | Non-2xx HTTP response (includes status and body) |
| `Http`         | Network / connection level error (from `reqwest`) |
| `Json`         | JSON serialization / deserialization error        |

## Examples

Eleven runnable examples are included in the [examples/](examples/) directory. Each one requires a valid API key:

```bash
export VOYAGE_API_KEY="pa-..."
```

### Contextualized Embeddings

Demonstrates how to use contextualized chunk embeddings to maintain document context when embedding chunks.

```bash
cargo run --example contextualized-embeddings
```

### Semantic Search

Embeds a set of documents, finds the 4 nearest neighbors by Euclidean distance, then reranks the top 2 with the rerank API.

```bash
cargo run --example search
```

### Single Embedding

Demonstrates generating an embedding for a single text and querying with a specific model (`voyage-3`).

```bash
cargo run --example embed-single
```
### Rerank Documents

Shows full ranking, top-k filtering, and model comparison (`rerank-2` vs `rerank-2-lite`).

```bash
cargo run --example rerank-documents
```
### Topic Classification

Zero-shot topic classification using cosine similarity between text embeddings and topic label embeddings.

```bash
cargo run --example classify-topics
```

### Quantization

Demonstrates storage optimization using different quantization types (float, int8, uint8, binary, ubinary).

```bash
cargo run --example quantization
```

### Compare Quantization

Compares embedding quality across different quantization types to help choose the right trade-off.

```bash
cargo run --example compare-quantization
```

### RAG with Quantization

Production-ready RAG pipeline using int8 quantization for 4× storage reduction.

```bash
cargo run --example rag-with-quantization
```

### Code Search

Demonstrates traditional and agentic code search using `voyage-code-4`, Voyage AI's best model for code retrieval.

```bash
cargo run --example code-search
```

### Asymmetric Retrieval

Demonstrates cost optimization by using different models for documents (voyage-4-large) vs queries (voyage-4-lite).

```bash
cargo run --example asymmetric-retrieval
```

## Documentation

Full API docs are generated with rustdoc. Every public item is documented with examples:

```bash
cargo doc --open
```

Or browse online at [docs.rs/mongodb-voyageai](https://docs.rs/mongodb-voyageai/latest/mongodb_voyageai/).

### Additional Resources

- [QUANTIZATION_GUIDE.md](QUANTIZATION_GUIDE.md) - Complete guide to using quantization
- [PERFORMANCE.md](PERFORMANCE.md) - Quick performance reference and optimization tips
- [BENCHMARKS.md](BENCHMARKS.md) - Detailed benchmark results and analysis

## License

Released under the [MIT License](LICENSE.txt).

## Acknowledgements

This crate is a Rust port of the [voyageai](https://github.com/ksylvest/voyageai) Ruby gem by [Kevin Sylvestre](https://github.com/ksylvest).
