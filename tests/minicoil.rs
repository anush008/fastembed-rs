#![cfg(all(feature = "onnx", feature = "hf-hub"))]

use fastembed::{SparseEmbedding, SparseInitOptions, SparseModel, SparseTextEmbedding};
use serde_json::Value;

/// Expected vectors from Python fastembed 0.10.1: SparseTextEmbedding("Qdrant/minicoil-v1").
#[test]
fn minicoil_matches_python() {
    let expected: Value =
        serde_json::from_str(include_str!("assets/minicoil_python.json")).unwrap();
    let documents: Vec<&str> = expected["documents"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_str().unwrap())
        .collect();
    let model =
        SparseTextEmbedding::try_new(SparseInitOptions::new(SparseModel::MiniCOILV1)).unwrap();

    let check = |embeddings: Vec<SparseEmbedding>, python: &Value| {
        let python = python.as_array().unwrap();
        assert_eq!(embeddings.len(), documents.len());
        assert_eq!(python.len(), documents.len());
        for ((embedding, python), document) in embeddings.iter().zip(python).zip(&documents) {
            let indices: Vec<usize> = python["indices"]
                .as_array()
                .unwrap()
                .iter()
                .map(|i| i.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(embedding.indices, indices, "{document}");
            let python_values = python["values"].as_array().unwrap();
            assert_eq!(
                embedding.values.len(),
                embedding.indices.len(),
                "{document}"
            );
            assert_eq!(embedding.values.len(), python_values.len(), "{document}");
            for (value, python) in embedding.values.iter().zip(python_values) {
                let python = python.as_f64().unwrap();
                assert!((f64::from(*value) - python).abs() < 1e-4, "{document}");
            }
        }
    };
    check(
        model.embed(&documents, None).unwrap(),
        &expected["embeddings"],
    );
    check(model.query_embed(&documents).unwrap(), &expected["queries"]);
}
