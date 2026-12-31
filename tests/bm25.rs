#![cfg(feature = "hf-hub")]

use fastembed::{Bm25, Bm25Language, Bm25Options};
use serde_json::Value;

/// Expected values from Python fastembed 0.10.1: SparseTextEmbedding("Qdrant/bm25", language=...),
/// and disable_stemmer=True for "nostem".
#[test]
fn bm25_matches_python() {
    let expected: Value = serde_json::from_str(include_str!("assets/bm25_python.json")).unwrap();
    let cases = [
        ("english", Bm25Options::new(Bm25Language::English)),
        ("german", Bm25Options::new(Bm25Language::German)),
        ("russian", Bm25Options::new(Bm25Language::Russian)),
        ("arabic", Bm25Options::new(Bm25Language::Arabic)),
        ("greek", Bm25Options::new(Bm25Language::Greek)),
        ("turkish", Bm25Options::new(Bm25Language::Turkish)),
        ("tamil", Bm25Options::new(Bm25Language::Tamil)),
        ("french", Bm25Options::new(Bm25Language::French)),
        ("nostem", Bm25Options::default().with_stemming(false)),
    ];
    let numbers = |value: &Value| -> Vec<f64> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_f64().unwrap())
            .collect()
    };
    for (name, options) in cases {
        let bm25 = Bm25::try_new(options).unwrap();
        let case = &expected[name];
        let documents: Vec<&str> = case["documents"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_str().unwrap())
            .collect();

        let embeddings = bm25.embed(&documents);
        for (embedding, python) in embeddings
            .iter()
            .zip(case["embeddings"].as_array().unwrap())
        {
            let indices: Vec<usize> = numbers(&python["indices"])
                .iter()
                .map(|&i| i as usize)
                .collect();
            assert_eq!(embedding.indices, indices, "{name}");
            for (value, python) in embedding.values.iter().zip(numbers(&python["values"])) {
                assert!(
                    (f64::from(*value) - python).abs() < 1e-6,
                    "{name}: {value} != {python}"
                );
            }
        }

        let queries = bm25.query_embed(&documents);
        for (query, python) in queries
            .iter()
            .zip(case["query_indices"].as_array().unwrap())
        {
            let mut indices = query.indices.clone();
            indices.sort_unstable();
            let python: Vec<usize> = numbers(python).iter().map(|&i| i as usize).collect();
            assert_eq!(indices, python, "{name}");
            assert!(query.values.iter().all(|&value| value == 1.0));
        }
    }
}
