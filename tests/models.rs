//! Model name constants.

use std::collections::HashSet;

use mongodb_voyageai::model;

/// Every model constant that `Client::embed` (`/v1/embeddings`) accepts.
const TEXT_EMBEDDING_MODELS: &[&str] = &[
    model::VOYAGE_4_LARGE,
    model::VOYAGE_4,
    model::VOYAGE_4_LITE,
    model::VOYAGE_CODE_4,
    model::VOYAGE_FINANCE_2,
    model::VOYAGE_LAW_2,
    model::VOYAGE_3_LARGE,
    model::VOYAGE_3_5,
    model::VOYAGE_3_5_LITE,
    model::VOYAGE_3,
    model::VOYAGE_3_LITE,
    model::VOYAGE_CODE_3,
    model::VOYAGE_MULTILINGUAL_2,
    model::VOYAGE_LARGE_2_INSTRUCT,
    model::VOYAGE_LARGE_2,
    model::VOYAGE_CODE_2,
    model::VOYAGE_2,
    model::VOYAGE_LITE_02_INSTRUCT,
    model::VOYAGE_02,
    model::VOYAGE_01,
    model::VOYAGE_LITE_01,
    model::VOYAGE_LITE_01_INSTRUCT,
];

const OTHER_EMBEDDING_MODELS: &[&str] = &[
    model::VOYAGE_CONTEXT_4,
    model::VOYAGE_CONTEXT_3,
    model::VOYAGE_MULTIMODAL_3,
    model::VOYAGE_MULTIMODAL_3_5,
];

const RERANK_MODELS: &[&str] = &[
    model::RERANK_3,
    model::RERANK_3_LITE,
    model::RERANK_2_5,
    model::RERANK_2_5_LITE,
    model::RERANK_2,
    model::RERANK_2_LITE,
    model::RERANK_1,
    model::RERANK_1_LITE,
];

#[test]
fn constants_are_unique() {
    let all: Vec<&str> = TEXT_EMBEDDING_MODELS
        .iter()
        .chain(OTHER_EMBEDDING_MODELS)
        .chain(RERANK_MODELS)
        .copied()
        .collect();
    let unique: HashSet<&str> = all.iter().copied().collect();
    assert_eq!(unique.len(), all.len(), "duplicate model name in {all:?}");
}

#[test]
fn deprecated_voyage_02_is_available() {
    assert_eq!(model::VOYAGE_02, "voyage-02");
    assert_ne!(model::VOYAGE_02, model::VOYAGE_2);
}

#[test]
fn defaults_point_to_latest_models() {
    assert_eq!(model::VOYAGE, model::VOYAGE_4);
    assert_eq!(model::RERANK, model::RERANK_3);
    assert!(TEXT_EMBEDDING_MODELS.contains(&model::VOYAGE));
    assert!(RERANK_MODELS.contains(&model::RERANK));
}

#[test]
fn names_follow_api_naming() {
    for name in TEXT_EMBEDDING_MODELS.iter().chain(OTHER_EMBEDDING_MODELS) {
        assert!(name.starts_with("voyage-"), "{name}");
    }
    for name in RERANK_MODELS {
        assert!(name.starts_with("rerank-"), "{name}");
    }
    for name in TEXT_EMBEDDING_MODELS
        .iter()
        .chain(OTHER_EMBEDDING_MODELS)
        .chain(RERANK_MODELS)
    {
        assert!(
            name.chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '.'),
            "{name}"
        );
    }
}
