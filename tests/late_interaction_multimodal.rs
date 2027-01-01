#![cfg(all(feature = "image-models", feature = "hf-hub"))]

use fastembed::{
    similarity::max_sim, LateInteractionMultimodalEmbedding, LateInteractionMultimodalInitOptions,
    LateInteractionMultimodalModel,
};

/// Expected values from Python fastembed 0.10.1:
/// LateInteractionMultimodalEmbedding("Qdrant/colmodernvbert").
#[derive(serde::Deserialize)]
struct Expected {
    queries: Vec<String>,
    query_embeddings: Vec<Vec<Vec<f32>>>,
    images: Vec<String>,
    image_tokens: Vec<usize>,
    max_sim: Vec<Vec<f32>>,
}

#[test]
fn colmodernvbert_matches_python() {
    let expected: Expected =
        serde_json::from_str(include_str!("assets/colmodernvbert_python.json")).unwrap();
    let model = LateInteractionMultimodalEmbedding::try_new(
        LateInteractionMultimodalInitOptions::new(LateInteractionMultimodalModel::ColModernVBert),
    )
    .unwrap();

    let queries = model.embed_text(&expected.queries, None).unwrap();
    assert_eq!(queries.len(), expected.query_embeddings.len());
    for (query, expected) in queries.iter().zip(&expected.query_embeddings) {
        assert_eq!(query.len(), expected.len());
        for (vector, expected) in query.iter().zip(expected) {
            assert_eq!((vector.len(), expected.len()), (128, 128));
            for (a, e) in vector.iter().zip(expected) {
                assert!((a - e).abs() < 1e-5, "{a} != {e}");
            }
        }
    }

    let images = model.embed_images(&expected.images, None).unwrap();
    let tokens: Vec<usize> = images.iter().map(Vec::len).collect();
    assert_eq!(tokens, expected.image_tokens);
    assert!(images.iter().flatten().all(|vector| vector.len() == 128));
    // Both images are resized up to 2048 px, which PIL rounds differently from the image crate,
    // so the scores are compared rather than the vectors.
    for (query, expected) in queries.iter().zip(&expected.max_sim) {
        for (image, expected) in images.iter().zip(expected) {
            let score = max_sim(query, image);
            assert!(
                (score - expected).abs() < 5e-3 * expected,
                "{score} != {expected}"
            );
        }
    }

    // Queries of the same length run in one batch.
    let repeated = [&expected.queries[0], &expected.queries[0]];
    for (one, batched) in model
        .embed_text(repeated, Some(1))
        .unwrap()
        .iter()
        .zip(&model.embed_text(repeated, Some(2)).unwrap())
    {
        assert_eq!(one.len(), batched.len());
        for (a, b) in one.iter().flatten().zip(batched.iter().flatten()) {
            assert!((a - b).abs() < 1e-4, "{a} != {b}");
        }
    }

    let bytes: Vec<Vec<u8>> = expected
        .images
        .iter()
        .map(|path| std::fs::read(path).unwrap())
        .collect();
    let bytes: Vec<&[u8]> = bytes.iter().map(Vec::as_slice).collect();
    for (one, batched) in model
        .embed_image_bytes(&bytes, Some(1))
        .unwrap()
        .iter()
        .zip(&images)
    {
        assert_eq!(one.len(), batched.len());
        for (a, b) in one.iter().flatten().zip(batched.iter().flatten()) {
            assert!((a - b).abs() < 1e-4, "{a} != {b}");
        }
    }
}
