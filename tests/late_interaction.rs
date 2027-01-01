#![cfg(all(feature = "onnx", feature = "hf-hub"))]

use fastembed::{
    similarity::max_sim, LateInteractionInitOptions, LateInteractionModel,
    LateInteractionTextEmbedding,
};

const EPS: f32 = 1e-4;

fn assert_close(actual: &[f32], expected: &[f32]) {
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < EPS, "{actual:?} != {expected:?}");
    }
}

#[test]
fn late_interaction_embeddings_match_python() {
    let model = LateInteractionTextEmbedding::try_new(LateInteractionInitOptions::new(
        LateInteractionModel::AnswerAIColbertSmallV1,
    ))
    .unwrap();

    // Expected values from Python fastembed 0.10.1:
    // LateInteractionTextEmbedding("answerdotai/answerai-colbert-small-v1")
    let documents = [
        "Qdrant is a vector database, written in Rust!",
        "ColBERT keeps one vector per token.",
        "short",
    ];
    let embeddings = model.embed(documents, Some(2)).unwrap();
    // Punctuation and padding have no vectors.
    let counts: Vec<usize> = embeddings.iter().map(Vec::len).collect();
    assert_eq!(counts, [13, 9, 4]);
    assert_eq!(embeddings[0][0].len(), 96);
    assert_close(
        &embeddings[0][0],
        &[
            -0.06638138,
            0.04939425,
            -0.04683724,
            0.00383686,
            -0.07941557,
        ],
    );
    assert_close(
        &embeddings[0][12],
        &[
            -0.06638145,
            0.04939436,
            -0.04683667,
            0.00383852,
            -0.07941476,
        ],
    );

    let queries = model
        .query_embed(["which database is written in rust?"], None)
        .unwrap();
    // Short queries are padded with [MASK] to 32 tokens, and each one has a vector.
    assert_eq!(queries[0].len(), 32);
    assert_close(
        &queries[0][0],
        &[
            -0.06710963,
            0.05042196,
            -0.03964455,
            -0.00365298,
            -0.07867277,
        ],
    );
    assert_close(
        &queries[0][31],
        &[
            -0.04774918,
            0.06632238,
            -0.05260761,
            -0.02469205,
            -0.05860012,
        ],
    );

    let scores: Vec<f32> = embeddings
        .iter()
        .map(|document| max_sim(&queries[0], document))
        .collect();
    assert!(scores[0] > scores[1] && scores[0] > scores[2], "{scores:?}");
}

#[test]
fn late_interaction_queries_of_any_length_batch_like_single_ones() {
    let model = LateInteractionTextEmbedding::try_new(LateInteractionInitOptions::new(
        LateInteractionModel::AnswerAIColbertSmallV1,
    ))
    .unwrap();
    let long = "a long query ".repeat(20);
    let queries = ["short", long.as_str(), "another short one"];
    let together = model.query_embed(queries, None).unwrap();
    for (query, batched) in queries.iter().zip(&together) {
        let alone = model.query_embed([query], None).unwrap();
        assert_eq!(alone[0].len(), batched.len());
        for (a, b) in alone[0].iter().zip(batched) {
            assert_close(a, b);
        }
    }
    assert_eq!(together[0].len(), 32);
    assert!(together[1].len() > 32);
}

#[test]
fn colbert_v2_embeddings_match_python() {
    let model = LateInteractionTextEmbedding::try_new(LateInteractionInitOptions::new(
        LateInteractionModel::ColbertV2,
    ))
    .unwrap();

    // Expected values from Python fastembed 0.10.1:
    // LateInteractionTextEmbedding("colbert-ir/colbertv2.0")
    let documents = model
        .embed(["Qdrant is a vector database, written in Rust!"], None)
        .unwrap();
    assert_eq!(documents[0].len(), 13);
    assert_eq!(documents[0][0].len(), 128);
    assert_close(
        &documents[0][0],
        &[0.07158027, 0.02140193, 0.03818231, 0.03244381, 0.06726975],
    );
    assert_close(
        &documents[0][12],
        &[0.04082254, -0.02019321, 0.01280638, 0.01505807, 0.08552346],
    );

    let queries = model
        .query_embed(["which database is written in rust?"], None)
        .unwrap();
    assert_eq!(queries[0].len(), 32);
    assert_close(
        &queries[0][0],
        &[0.1278623, 0.04256866, 0.15813777, -0.05917064, 0.08380291],
    );
}

#[test]
fn jina_colbert_v2_embeddings_match_python() {
    let model = LateInteractionTextEmbedding::try_new(LateInteractionInitOptions::new(
        LateInteractionModel::JinaColbertV2,
    ))
    .unwrap();

    // Expected values from Python fastembed 0.10.1:
    // LateInteractionTextEmbedding("jinaai/jina-colbert-v2")
    let documents = model
        .embed(
            [
                "Qdrant ist eine Vektordatenbank, geschrieben in Rust!",
                "ColBERT keeps one vector per token.",
                "short",
            ],
            Some(2),
        )
        .unwrap();
    let counts: Vec<usize> = documents.iter().map(Vec::len).collect();
    assert_eq!(counts, [17, 15, 4]);
    assert!(documents.iter().flatten().all(|vector| vector.len() == 128));
    assert_close(
        &documents[0][0],
        &[0.1432338, 0.14481984, 0.01230897, -0.14073426, 0.2618375],
    );
    assert_close(
        &documents[0][16],
        &[0.1464545, 0.1451906, 0.03009238, -0.13095076, 0.2616907],
    );

    // The [MASK] padding of queries is attended to, unlike in ColBERTv2.
    let queries = model
        .query_embed(["welche Datenbank ist in Rust geschrieben?"], None)
        .unwrap();
    assert_eq!(queries[0].len(), 32);
    assert!(queries[0].iter().all(|vector| vector.len() == 128));
    assert_close(
        &queries[0][0],
        &[0.11967855, 0.16706935, -0.09807833, -0.11132939, 0.17427933],
    );
    assert_close(
        &queries[0][31],
        &[
            -0.05429809,
            0.10638213,
            -0.08996813,
            -0.03111574,
            -0.07484357,
        ],
    );
}

#[test]
fn pylate_embeddings_match_python() {
    // Expected values from Python fastembed 0.10.1
    let cases = [
        (
            LateInteractionModel::MxbaiEdgeColbert17M,
            48,
            [0.0260302, -0.01801295, 0.19854325, -0.13098966, -0.02745209],
            [
                -0.01411354,
                -0.07155303,
                0.19248468,
                -0.12312465,
                0.02367537,
            ],
            13,
        ),
        (
            LateInteractionModel::LateOn,
            128,
            [0.00230624, 0.01449338, 0.00804002, 0.00368891, 0.01471643],
            [0.00114705, -0.02374231, -6.642e-05, 0.04052422, 0.01876413],
            13,
        ),
        // Keeps punctuation.
        (
            LateInteractionModel::MLateOn,
            128,
            [0.0648367, -0.09626752, -0.00128864, -0.0071595, -0.05150824],
            [0.0751541, -0.10545738, 0.00808827, -0.02684882, -0.03210492],
            15,
        ),
    ];
    for (model, dim, document, query, count) in cases {
        let model =
            LateInteractionTextEmbedding::try_new(LateInteractionInitOptions::new(model)).unwrap();
        let documents = model
            .embed(["Qdrant is a vector database, written in Rust!"], None)
            .unwrap();
        assert_eq!(documents[0].len(), count);
        assert_eq!(documents[0][0].len(), dim);
        assert_close(&documents[0][0], &document);

        // No [MASK] padding: one vector per query token and marker.
        let queries = model
            .query_embed(["which database is written in rust?"], None)
            .unwrap();
        assert_eq!(queries[0].len(), 10);
        assert_close(&queries[0][0], &query);
    }
}

#[test]
fn mxbai_edge_colbert_ignores_case() {
    let model = LateInteractionTextEmbedding::try_new(LateInteractionInitOptions::new(
        LateInteractionModel::MxbaiEdgeColbert17M,
    ))
    .unwrap();
    let embeddings = model.embed(["QDRANT Rust", "qdrant rust"], None).unwrap();
    assert_eq!(embeddings[0], embeddings[1]);
}

#[test]
fn late_interaction_inputs_fit_the_max_length() {
    let model = LateInteractionTextEmbedding::try_new(
        LateInteractionInitOptions::new(LateInteractionModel::MxbaiEdgeColbert17M)
            .with_max_length(8),
    )
    .unwrap();
    let long = "a long text ".repeat(20);
    assert_eq!(model.query_embed([&long], None).unwrap()[0].len(), 8);
}

#[test]
fn colbert_inputs_fit_the_model_above_its_max_length() {
    let model = LateInteractionTextEmbedding::try_new(
        LateInteractionInitOptions::new(LateInteractionModel::AnswerAIColbertSmallV1)
            .with_max_length(1024),
    )
    .unwrap();
    let long = "word ".repeat(700);
    assert_eq!(model.embed([&long], None).unwrap()[0].len(), 512);
    assert_eq!(model.query_embed([&long], None).unwrap()[0].len(), 512);
}
