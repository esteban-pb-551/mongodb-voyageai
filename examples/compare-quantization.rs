//! Compare embedding quality across different quantization types.
//!
//! This example embeds the same text with different quantization settings
//! and compares the results to help you choose the right trade-off between
//! storage cost and quality for your use case.
//!
//! # Key Findings
//!
//! - Int8/Uint8: Minimal quality loss, 4× storage reduction → Best for production
//! - Binary/Ubinary: Significant compression, 32× reduction → Use for massive scale
//! - Float: Maximum precision but 4-32× more expensive storage
//!
//! # Comparing Against Float
//!
//! Quantized values are mapped back before computing cosine similarity:
//! `uint8` values are centred by subtracting 128, and the bit-packed
//! `binary`/`ubinary` vectors (64 values for 512 dimensions) are unpacked
//! into one ±1 value per dimension. Binary vectors keep only the sign of each
//! dimension, so their similarity to the float vector stays around 0.8; judge
//! them by retrieval quality on your own data.

use mongodb_voyageai::{Client, Embed, OutputDtype, model};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Reads VOYAGE_API_KEY from the environment
    let client = Client::try_from_env().unwrap_or_else(|e| {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    });

    // Sample texts for embedding
    let texts = vec![
        "Artificial intelligence is transforming software development.",
        "Machine learning models require large amounts of training data.",
        "Neural networks can learn complex patterns from examples.",
    ];

    println!("=== Quantization Quality Comparison ===\n");
    println!(
        "Embedding {} texts with different quantization types...\n",
        texts.len()
    );

    // ── 1. Float (baseline) ──────────────────────────────────────────────────
    println!("1️⃣  FLOAT (Baseline - Full Precision)");
    let float_result = client
        .embed(&texts)
        .model(model::VOYAGE_4_LARGE)
        .input_type("document")
        .output_dimension(512)
        // No output_dtype = defaults to Float
        .send()
        .await?;

    print_embedding_info(&float_result, OutputDtype::Float);

    // ── 2. Int8 ──────────────────────────────────────────────────────────────
    println!("\n2️⃣  INT8 (Signed 8-bit Integer)");
    let int8_result = client
        .embed(&texts)
        .model(model::VOYAGE_4_LARGE)
        .input_type("document")
        .output_dimension(512)
        .output_dtype(OutputDtype::Int8)
        .send()
        .await?;

    print_embedding_info(&int8_result, OutputDtype::Int8);
    compare_embeddings(&float_result, &int8_result, OutputDtype::Int8);

    // ── 3. Uint8 ─────────────────────────────────────────────────────────────
    println!("\n3️⃣  UINT8 (Unsigned 8-bit Integer)");
    let uint8_result = client
        .embed(&texts)
        .model(model::VOYAGE_4_LARGE)
        .input_type("document")
        .output_dimension(512)
        .output_dtype(OutputDtype::Uint8)
        .send()
        .await?;

    print_embedding_info(&uint8_result, OutputDtype::Uint8);
    compare_embeddings(&float_result, &uint8_result, OutputDtype::Uint8);

    // ── 4. Binary ────────────────────────────────────────────────────────────
    println!("\n4️⃣  BINARY (1-bit Signed)");
    let binary_result = client
        .embed(&texts)
        .model(model::VOYAGE_4_LARGE)
        .input_type("document")
        .output_dimension(512)
        .output_dtype(OutputDtype::Binary)
        .send()
        .await?;

    print_embedding_info(&binary_result, OutputDtype::Binary);
    compare_embeddings(&float_result, &binary_result, OutputDtype::Binary);

    // ── 5. Ubinary ───────────────────────────────────────────────────────────
    println!("\n5️⃣  UBINARY (1-bit Unsigned)");
    let ubinary_result = client
        .embed(&texts)
        .model(model::VOYAGE_4_LARGE)
        .input_type("document")
        .output_dimension(512)
        .output_dtype(OutputDtype::Ubinary)
        .send()
        .await?;

    print_embedding_info(&ubinary_result, OutputDtype::Ubinary);
    compare_embeddings(&float_result, &ubinary_result, OutputDtype::Ubinary);

    // ── Summary ──────────────────────────────────────────────────────────────
    println!("\n{}", "=".repeat(60));
    println!("📊 SUMMARY & RECOMMENDATIONS");
    println!("{}", "=".repeat(60));
    println!();
    println!("Storage for 1M vectors (512 dims):");
    println!("  • Float:   1.95 GB  (baseline)");
    println!("  • Int8:    488 MB   (4× smaller)   ← RECOMMENDED for production");
    println!("  • Uint8:   488 MB   (4× smaller)   ← RECOMMENDED for production");
    println!("  • Binary:  61 MB    (32× smaller)  ← Use for massive scale");
    println!("  • Ubinary: 61 MB    (32× smaller)  ← Use for massive scale");
    println!();
    println!("Quality vs Storage Trade-off:");
    println!("  ✓ Int8/Uint8:  Minimal quality loss (<2%), huge savings");
    println!("  ⚠ Binary:      Noticeable quality loss, maximum compression");
    println!();
    println!("Best Practices:");
    println!("  1. Start with Int8 for most production use cases");
    println!("  2. Use Binary only if storage cost is critical");
    println!("  3. Always use output_dimension(512) with quantization");
    println!("  4. Test on your specific data before deploying");

    Ok(())
}

/// Prints embedding information for a given result.
fn print_embedding_info(result: &Embed, dtype: OutputDtype) {
    // Every returned value takes 4 bytes for float and 1 byte otherwise. The
    // binary types are already bit-packed (8 dimensions per value).
    let bytes_per_value = if dtype == OutputDtype::Float { 4 } else { 1 };
    let values = result.embedding(0).unwrap().len();
    let storage_per_vector = values * bytes_per_value;
    let num_vectors = result.embeddings.len();

    println!("   Model:      {}", result.model);
    match dtype {
        OutputDtype::Binary | OutputDtype::Ubinary => println!(
            "   Dimensions: {} (bit-packed into {} values)",
            values * 8,
            values
        ),
        _ => println!("   Dimensions: {}", values),
    }
    println!("   Vectors:    {}", num_vectors);
    println!("   Storage:    {} bytes/vector", storage_per_vector);
    println!(
        "   Total:      {} bytes for {} vectors",
        storage_per_vector * num_vectors,
        num_vectors
    );
    println!("   Tokens:     {}", result.usage.total_tokens);

    // Show sample values from first embedding
    let first_embedding = result.embedding(0).unwrap();
    println!(
        "   Sample:     [{:.4}, {:.4}, {:.4}, ...]",
        first_embedding[0], first_embedding[1], first_embedding[2]
    );
}

/// Compares a quantized result with the float baseline using cosine similarity.
fn compare_embeddings(float_result: &Embed, quantized_result: &Embed, dtype: OutputDtype) {
    let float_embedding = float_result.embedding(0).unwrap();
    let quantized = to_comparable(quantized_result.embedding(0).unwrap(), dtype);

    let similarity = cosine_similarity(float_embedding, &quantized);

    println!("   Similarity: {:.4} (vs Float)", similarity);

    if similarity > 0.99 {
        println!("   Quality:    ✓ Excellent (>99% preserved)");
    } else if similarity > 0.95 {
        println!("   Quality:    ✓ Very Good (>95% preserved)");
    } else if similarity > 0.90 {
        println!("   Quality:    ⚠ Good (>90% preserved)");
    } else {
        println!("   Quality:    ⚠ Degraded (<90% preserved)");
    }
}

/// Maps quantized values to one signed value per dimension so they can be
/// compared with float embeddings.
fn to_comparable(values: &[f32], dtype: OutputDtype) -> Vec<f32> {
    match dtype {
        OutputDtype::Float | OutputDtype::Int8 => values.to_vec(),
        // uint8 values are centred around 128.
        OutputDtype::Uint8 => values.iter().map(|v| v - 128.0).collect(),
        // `binary` uses offset binary (byte - 128); `ubinary` is the raw byte.
        OutputDtype::Binary => unpack_bits(values.iter().map(|&v| (v as i16 + 128) as u8)),
        OutputDtype::Ubinary => unpack_bits(values.iter().map(|&v| v as u8)),
    }
}

/// Expands packed bytes into one value per bit, most significant bit first:
/// +1 for a set bit (positive dimension), -1 otherwise.
fn unpack_bits(bytes: impl Iterator<Item = u8>) -> Vec<f32> {
    bytes
        .flat_map(|byte| {
            (0..8)
                .rev()
                .map(move |bit| if (byte >> bit) & 1 == 1 { 1.0 } else { -1.0 })
        })
        .collect()
}

/// Computes cosine similarity between two vectors.
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        dot / (norm_a * norm_b)
    }
}
