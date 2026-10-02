//! Code search with voyage-code-4.
//!
//! Demonstrates two retrieval scenarios that `voyage-code-4` excels at:
//!
//! 1. **Traditional code search** — find functions by a direct description
//!    (e.g. "parse JSON from a string").
//! 2. **Agentic code search** — find code starting from a vague, higher-level
//!    goal (e.g. "find everywhere we mishandle empty arrays").
//!
//! The example embeds a small corpus of code snippets, then runs both kinds
//! of queries and ranks results by cosine similarity.

use mongodb_voyageai::{Client, model};

/// Cosine similarity between two vectors.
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

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = Client::try_from_env().unwrap_or_else(|e| {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    });

    // ── Corpus: a small set of code snippets ────────────────────────────────
    let snippets: Vec<(&str, &str)> = vec![
        (
            "parse_json",
            r#"fn parse_json(input: &str) -> Result<Value, serde_json::Error> {
    serde_json::from_str(input)
}"#,
        ),
        (
            "read_csv_rows",
            r#"fn read_csv_rows(path: &Path) -> io::Result<Vec<Vec<String>>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut rows = Vec::new();
    for line in reader.lines() {
        rows.push(line?.split(',').map(String::from).collect());
    }
    Ok(rows)
}"#,
        ),
        (
            "flatten_nested",
            r#"fn flatten_nested(items: &[Vec<i32>]) -> Vec<i32> {
    items.iter().flat_map(|v| v.iter().copied()).collect()
}"#,
        ),
        (
            "retry_with_backoff",
            r#"async fn retry_with_backoff<F, T, E>(mut f: F, max: u32) -> Result<T, E>
where F: FnMut() -> futures::future::BoxFuture<'static, Result<T, E>> {
    let mut delay = Duration::from_millis(100);
    for attempt in 0..max {
        match f().await {
            Ok(v) => return Ok(v),
            Err(e) if attempt + 1 == max => return Err(e),
            _ => {
                tokio::time::sleep(delay).await;
                delay *= 2;
            }
        }
    }
    unreachable!()
}"#,
        ),
        (
            "process_batch",
            r#"fn process_batch(items: &[Item]) -> Vec<Result<Output, Error>> {
    items.iter().map(|item| {
        if item.data.is_empty() {
            return Err(Error::EmptyInput);
        }
        Ok(transform(item))
    }).collect()
}"#,
        ),
        (
            "merge_sorted",
            r#"fn merge_sorted(a: &[i32], b: &[i32]) -> Vec<i32> {
    let (mut i, mut j) = (0, 0);
    let mut out = Vec::with_capacity(a.len() + b.len());
    while i < a.len() && j < b.len() {
        if a[i] <= b[j] { out.push(a[i]); i += 1; }
        else             { out.push(b[j]); j += 1; }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}"#,
        ),
    ];

    let code_texts: Vec<&str> = snippets.iter().map(|(_, code)| *code).collect();

    // ── Embed all snippets with voyage-code-4 ───────────────────────────────
    println!("=== Code Search with voyage-code-4 ===\n");
    println!("Indexing {} code snippets...", code_texts.len());

    let doc_embed = client
        .embed(&code_texts)
        .model(model::VOYAGE_CODE_4)
        .input_type("document")
        .send()
        .await?;

    println!(
        "Model: {}  |  Dimensions: {}  |  Tokens: {}\n",
        doc_embed.model,
        doc_embed.embedding(0).unwrap().len(),
        doc_embed.usage.total_tokens,
    );

    // ── Example 1: traditional code search ──────────────────────────────────
    let traditional_queries = [
        "deserialize JSON from a string",
        "exponential backoff retry logic",
        "merge two sorted arrays",
    ];

    println!("--- Traditional Code Search ---\n");
    for query in &traditional_queries {
        let qe = client
            .embed(*query)
            .model(model::VOYAGE_CODE_4)
            .input_type("query")
            .send()
            .await?;

        let qvec = qe.embedding(0).unwrap();
        let mut scored: Vec<(usize, f32)> = doc_embed
            .embeddings
            .iter()
            .enumerate()
            .map(|(i, emb)| (i, cosine_similarity(qvec, emb)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        println!("  Query: {:?}", query);
        for (idx, score) in scored.iter().take(2) {
            println!("    [{:.4}] {}", score, snippets[*idx].0);
        }
        println!();
    }

    // ── Example 2: agentic code search ──────────────────────────────────────
    let agentic_queries = [
        "find places that could fail silently on empty input",
        "where do we flatten or merge collections without size checks",
        "locate error handling that might swallow retryable failures",
    ];

    println!("--- Agentic Code Search ---\n");
    println!("  (vague, goal-oriented queries that a coding agent might issue)\n");
    for query in &agentic_queries {
        let qe = client
            .embed(*query)
            .model(model::VOYAGE_CODE_4)
            .input_type("query")
            .send()
            .await?;

        let qvec = qe.embedding(0).unwrap();
        let mut scored: Vec<(usize, f32)> = doc_embed
            .embeddings
            .iter()
            .enumerate()
            .map(|(i, emb)| (i, cosine_similarity(qvec, emb)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        println!("  Query: {:?}", query);
        for (idx, score) in scored.iter().take(2) {
            println!("    [{:.4}] {}", score, snippets[*idx].0);
        }
        println!();
    }

    Ok(())
}
