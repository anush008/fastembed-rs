#![cfg(feature = "hf-hub")]

use fastembed::{Embed, StaticEmbedding, StaticInitOptions, StaticModel};
use serde_json::Value;

/// Expected vectors from Python fastembed 0.10.1: TextEmbedding("minishlab/potion-base-8M").
#[test]
fn static_embedding_matches_python() {
    let expected: Value =
        serde_json::from_str(include_str!("assets/potion_base_8m_python.json")).unwrap();
    let documents: Vec<&str> = expected["documents"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_str().unwrap())
        .collect();
    let mut model =
        StaticEmbedding::try_new(StaticInitOptions::new(StaticModel::PotionBase8M)).unwrap();
    assert_eq!(model.dim(), StaticModel::PotionBase8M.dim());

    let embeddings = model.embed(&documents).unwrap();
    let python_embeddings = expected["embeddings"].as_array().unwrap();
    assert_eq!(python_embeddings.len(), documents.len());
    assert_eq!(embeddings.len(), documents.len());
    for (embedding, python) in embeddings.iter().zip(python_embeddings) {
        let python = python.as_array().unwrap();
        assert_eq!(embedding.len(), python.len());
        for (value, python) in embedding.iter().zip(python) {
            assert!((f64::from(*value) - python.as_f64().unwrap()).abs() < 1e-6);
        }
    }

    assert_eq!(model.embed_batch(&documents, Some(2)).unwrap(), embeddings);
}

/// Constella Zero keeps special tokens and weighs repeated tokens by the square root of their
/// count. Expected vectors from Python fastembed 0.10.1: TextEmbedding("Qdrant/constella-zero").
#[test]
fn constella_zero_matches_python() {
    let expected: Value =
        serde_json::from_str(include_str!("assets/constella_zero_python.json")).unwrap();
    let queries: Vec<&str> = expected["queries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|q| q.as_str().unwrap())
        .collect();
    let model =
        StaticEmbedding::try_new(StaticInitOptions::new(StaticModel::ConstellaZero)).unwrap();
    assert_eq!(model.dim(), StaticModel::ConstellaZero.dim());

    let embeddings = model.embed(&queries).unwrap();
    let python_embeddings = expected["embeddings"].as_array().unwrap();
    assert_eq!(embeddings.len(), python_embeddings.len());
    for (embedding, python) in embeddings.iter().zip(python_embeddings) {
        let python = python.as_array().unwrap();
        assert_eq!(embedding.len(), python.len());
        for (value, python) in embedding.iter().zip(python) {
            assert!((f64::from(*value) - python.as_f64().unwrap()).abs() < 1e-6);
        }
    }

    // `try_new` downloads to `HF_HOME` when it is set.
    let cache = std::env::var("HF_HOME").unwrap_or_else(|_| fastembed::get_cache_dir());
    let snapshots = std::path::Path::new(&cache)
        .join("models--Qdrant--constella-zero")
        .join("snapshots");
    let dir = std::fs::read_dir(snapshots)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let local = StaticEmbedding::from_dir(dir)
        .unwrap()
        .for_model(StaticModel::ConstellaZero);
    assert_eq!(local.embed(&queries).unwrap(), embeddings);
}
