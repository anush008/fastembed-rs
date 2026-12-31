#![cfg(all(feature = "onnx", feature = "hf-hub"))]

use fastembed::{Bm25, Bm25Language, Bm25Options};

#[test]
fn bm25_matches_python() {
    // Expected values from Python fastembed 0.10.1: SparseTextEmbedding("Qdrant/bm25")
    let bm25 = Bm25::try_new(Bm25Options::new(Bm25Language::English)).unwrap();
    let document = "Qdrant is a vector database, written in Rust! It's FAST.";
    let embedding = &bm25.embed([document])[0];
    assert_eq!(
        embedding.indices,
        [802574768, 1955147705, 1423958341, 1382617884, 326552902, 1935863057]
    );
    for value in &embedding.values {
        assert!((value - 1.6652868).abs() < 1e-6);
    }

    let query = &bm25.query_embed([document])[0];
    assert_eq!(query.indices, embedding.indices);
    assert!(query.values.iter().all(|&value| value == 1.0));
}
