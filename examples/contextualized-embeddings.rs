//! Example: Contextualized chunk embeddings
//!
//! This example demonstrates how to use contextualized chunk embeddings
//! to maintain document context when embedding chunks.
//!
//! Run with:
//! ```sh
//! cargo run --example contextualized-embeddings
//! ```

use mongodb_voyageai::{Client, OutputDtype};

#[tokio::main]
async fn main() -> Result<(), mongodb_voyageai::Error> {
    // Create client from environment variable VOYAGEAI_API_KEY
    let client = Client::from_env();

    // Example 1: Document chunks with context
    println!("Example 1: Document chunks with context");
    let documents = vec![
        vec![
            "This is the SEC filing on Greenery Corp.'s Q2 2024 performance.",
            "The company's revenue increased by 7% compared to the previous quarter.",
        ],
        vec![
            "This is the SEC filing on Leafy Inc.'s Q2 2024 performance.",
            "The company's revenue increased by 15% compared to the previous quarter.",
        ],
    ];

    let embed = client
        .contextualized_embed(documents)
        .model("voyage-context-4")
        .input_type("document")
        .send()
        .await?;

    println!("Model: {}", embed.model);
    println!("Total tokens: {}", embed.usage.total_tokens);
    println!("Number of documents: {}", embed.results.len());

    for (i, result) in embed.results.iter().enumerate() {
        println!(
            "  Document {}: {} chunks, {} dimensions",
            i,
            result.embeddings().len(),
            result.embeddings()[0].len()
        );
    }

    // Example 2: Single query (context-agnostic behavior)
    println!("\nExample 2: Single query");
    let query = vec![vec![
        "What was the revenue growth for Leafy Inc. in Q2 2024?",
    ]];

    let query_embed = client
        .contextualized_embed(query)
        .model("voyage-context-4")
        .input_type("query")
        .send()
        .await?;

    println!(
        "Query embedding dimensions: {}",
        query_embed.results[0].embeddings()[0].len()
    );

    // Example 3: Auto-chunking with backend
    println!("\nExample 3: Auto-chunking with backend");
    let full_documents = vec![
        vec![
            "This is the SEC filing on Greenery Corp.'s Q2 2024 performance. \
             The company's revenue increased by 7% compared to the previous quarter. \
             Operating expenses decreased by 3%, contributing to improved margins. \
             The company expects continued growth in Q3 with new product launches."
                .to_string(),
        ],
        vec![
            "This is the SEC filing on Leafy Inc.'s Q2 2024 performance. \
             The company's revenue increased by 15% compared to the previous quarter. \
             Market expansion in Asia contributed significantly to growth. \
             Research and development investments increased by 20%."
                .to_string(),
        ],
    ];

    let auto_chunked_embed = client
        .contextualized_embed(full_documents)
        .model("voyage-context-4")
        .input_type("document")
        .enable_auto_chunking(true)
        .chunk_size(512)
        .chunk_overlap(50)
        .send()
        .await?;

    println!("Model: {}", auto_chunked_embed.model);
    println!("Total tokens: {}", auto_chunked_embed.usage.total_tokens);
    println!("Number of documents: {}", auto_chunked_embed.results.len());

    for (i, result) in auto_chunked_embed.results.iter().enumerate() {
        println!(
            "  Document {}: {} auto-generated chunks",
            i,
            result.embeddings().len()
        );
        if let Some(chunk_texts) = &result.chunk_texts {
            for (j, text) in chunk_texts.iter().enumerate() {
                println!("    Chunk {}: {} chars", j, text.len());
            }
        }
    }

    // Example 4: With quantization for efficient storage
    println!("\nExample 4: With quantization");
    let chunks = vec![vec!["First chunk of document", "Second chunk of document"]];

    let quantized_embed = client
        .contextualized_embed(chunks)
        .model("voyage-context-4")
        .input_type("document")
        .output_dimension(512)
        .output_dtype(OutputDtype::Int8)
        .send()
        .await?;

    println!(
        "Quantized embedding dimensions: {}",
        quantized_embed.results[0].embeddings()[0].len()
    );
    println!("Total tokens used: {}", quantized_embed.usage.total_tokens);

    Ok(())
}
