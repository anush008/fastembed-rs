#![cfg(all(feature = "hf-hub", feature = "embeddinggemma-2"))]
#![allow(clippy::excessive_precision)]

use std::sync::{Mutex, OnceLock};

use candle_core::{DType, Device};
use fastembed::EmbeddingGemma2TextEmbedding as Embedder;

const REPO: &str = "google/embeddinggemma-2";
const TOL: f32 = 1e-5;

/// hf-hub waits only ~5 s for another download's file lock, so parallel tests download one at
/// a time.
static DOWNLOAD: Mutex<()> = Mutex::new(());

fn load(device: &Device, dtype: DType, max_length: usize) -> candle_core::Result<Embedder> {
    let _guard = DOWNLOAD.lock().unwrap_or_else(|e| e.into_inner());
    Embedder::from_hf(REPO, device, dtype, max_length)
}

fn cpu(dtype: DType) -> Embedder {
    load(&Device::Cpu, dtype, 8192).expect("load")
}

fn cpu_f32() -> &'static Embedder {
    static MODEL: OnceLock<Embedder> = OnceLock::new();
    MODEL.get_or_init(|| cpu(DType::F32))
}

#[cfg(feature = "metal")]
fn gpu(dtype: DType) -> &'static Embedder {
    static F32: OnceLock<Embedder> = OnceLock::new();
    static BF16: OnceLock<Embedder> = OnceLock::new();
    let cell = if dtype == DType::BF16 { &BF16 } else { &F32 };
    cell.get_or_init(|| load(&Device::new_metal(0).unwrap(), dtype, 8192).expect("load"))
}

/// Embeds on a shared Metal model. Concurrent first use of the Metal kernels from several
/// threads produced NaN embeddings, so GPU embeds run one at a time.
#[cfg(feature = "metal")]
fn gpu_embed(dtype: DType, texts: &[&str]) -> Vec<Vec<f32>> {
    static LOCK: Mutex<()> = Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    gpu(dtype).embed(texts).unwrap()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn assert_unit_norm(v: &[f32]) {
    assert!(v.iter().all(|x| x.is_finite()), "non-finite values");
    let norm = dot(v, v).sqrt();
    assert!((norm - 1.0).abs() < 1e-5, "norm {norm}");
}

/// First 8 values of the sentence-transformers fp32 CPU reference. Regenerate with
/// `tests/assets/embeddinggemma2/generate_goldens.py`.
const BASELINE: [(&str, [f32; 8]); 6] = [
    (
        "short_hello",
        [
            -0.055697318,
            0.032028317,
            0.055334657,
            -0.031405624,
            -0.044640251,
            0.0355432,
            -0.024264826,
            0.022907056,
        ],
    ),
    (
        "short_rust",
        [
            -0.0090538766,
            0.010072644,
            0.05969898,
            0.0084446846,
            -0.0023687789,
            0.011982623,
            -0.012782091,
            0.024508495,
        ],
    ),
    (
        "long_672",
        [
            -0.012263986,
            0.0040163659,
            -0.021138512,
            -0.0033273906,
            0.028995832,
            0.0097037088,
            0.00016855552,
            -0.013867036,
        ],
    ),
    (
        "long_2032",
        [
            -0.0073303073,
            -0.0049474775,
            -0.027722852,
            -0.010368017,
            0.031482026,
            0.0066110045,
            -0.007390487,
            -0.0022246565,
        ],
    ),
    (
        "prompted_query",
        [
            0.012493869,
            -0.0027801592,
            0.040191047,
            -0.018255884,
            -0.040598117,
            0.010897042,
            -0.011094015,
            -0.010130922,
        ],
    ),
    (
        "prompted_doc",
        [
            0.0073684119,
            -0.0023634427,
            0.04179005,
            0.0015952922,
            -0.0017945505,
            0.013949399,
            0.00027396984,
            -0.042904571,
        ],
    ),
];

fn assert_golden(v: &[f32], key: &str) {
    // Checked first: `max_diff` ignores NaN.
    assert_unit_norm(v);
    assert_eq!(v.len(), 768, "{key}");
    let (_, expected) = BASELINE.iter().find(|(name, _)| *name == key).unwrap();
    let diff = max_diff(v, expected);
    assert!(diff < TOL, "{key}: max abs diff {diff}");
}

/// A deterministic passage, byte-identical to `passage()` in `generate_goldens.py`. 20 units
/// are 672 tokens and 60 units are 2032.
fn passage(units: usize) -> String {
    let base = "The quick brown fox jumps over the lazy dog near the river bank on a bright summer morning.";
    (0..units)
        .map(|i| {
            format!("{base} Sentence number {i} adds more context about the river and its banks.")
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn embed_matches_reference() {
    let v = cpu_f32()
        .embed(&["Hello, world!", "I am a rust programmer now"])
        .unwrap();
    assert_eq!(v.len(), 2);
    assert_golden(&v[0], "short_hello");
    assert_golden(&v[1], "short_rust");
}

/// 672 tokens cross the 512-token sliding window.
#[test]
fn long_input_matches_reference() {
    let v = cpu_f32().embed(&[passage(20)]).unwrap();
    assert_golden(&v[0], "long_672");
}

#[test]
fn prompts_match_reference() {
    let model = cpu_f32();
    let query = model
        .embed_with_prompt(&["What causes the northern lights?"], Some("SearchQuery"))
        .unwrap();
    let doc = model
        .embed_with_prompt(
            &["The northern lights are caused by charged particles from the sun."],
            Some("Document"),
        )
        .unwrap();
    assert_golden(&query[0], "prompted_query");
    assert_golden(&doc[0], "prompted_doc");
    // sentence-transformers gives 0.8707.
    assert!((dot(&query[0], &doc[0]) - 0.8707).abs() < 0.01);
}

/// Every prompt the checkpoint ships loads and changes the embedding.
#[test]
fn all_shipped_prompts_apply() {
    let model = cpu_f32();
    let text = "Hello, world!";
    let raw = &model.embed(&[text]).unwrap()[0];
    for name in [
        "query",
        "document",
        "BitextMining",
        "Classification",
        "Clustering",
        "CodeRetrieval",
        "Document",
        "FactChecking",
        "InstructionRetrieval",
        "MultilabelClassification",
        "PairClassification",
        "QuestionAnswering",
        "Reranking",
        "Retrieval",
        "Retrieval-document",
        "Retrieval-query",
        "STS",
        "SearchQuery",
        "SentenceSimilarity",
        "Summarization",
    ] {
        let v = &model.embed_with_prompt(&[text], Some(name)).unwrap()[0];
        assert_unit_norm(v);
        assert!(max_diff(v, raw) > 1e-3, "{name} had no effect");
    }
    let Err(err) = model.embed_with_prompt(&[text], Some("NotAPrompt")) else {
        panic!("unknown prompt accepted");
    };
    assert!(err.to_string().contains("unknown prompt name"), "{err}");
}

#[test]
fn prompt_prefix_is_prepended() {
    let model = cpu_f32();
    let text = "The northern lights are caused by charged particles from the sun.";
    let prefix = "title: Aurora | text: ";
    let via_api = model.embed_with_prompt_text(&[text], prefix).unwrap();
    let manual = model.embed(&[format!("{prefix}{text}")]).unwrap();
    assert!(max_diff(&via_api[0], &manual[0]) < TOL);
}

/// The model card's high, medium and low similarity pairs keep their order.
#[test]
fn similarity_ordering() {
    let model = cpu_f32();
    let pairs = [
        (
            "The chef prepared a delicious meal for the guests.",
            "A tasty dinner was cooked by the chef for the visitors.",
        ),
        (
            "She is an expert in machine learning.",
            "He has a deep interest in artificial intelligence.",
        ),
        (
            "The weather in Tokyo is sunny today.",
            "I need to buy groceries for the week.",
        ),
    ];
    for prompt in [None, Some("STS")] {
        let scores: Vec<f32> = pairs
            .iter()
            .map(|(a, b)| {
                let v = model.embed_with_prompt(&[*a, *b], prompt).unwrap();
                dot(&v[0], &v[1])
            })
            .collect();
        assert!(scores[0] > 0.85, "{prompt:?}: {scores:?}");
        assert!(scores[0] > scores[1] + 0.05, "{prompt:?}: {scores:?}");
        assert!(scores[1] > scores[2] + 0.05, "{prompt:?}: {scores:?}");
    }
}

/// A text's embedding does not depend on the other texts in its call.
#[test]
fn batch_invariance() {
    let model = cpu_f32();
    let single = model.embed(&["Hello, world!"]).unwrap();
    let batched = model
        .embed(&["I am a rust programmer now", "Hello, world!"])
        .unwrap();
    assert!(max_diff(&single[0], &batched[1]) < TOL);
}

#[test]
fn edge_inputs() {
    let model = cpu_f32();
    assert!(model.embed::<&str>(&[]).unwrap().is_empty());
    let inputs = [
        "",
        "   ",
        "\n\t",
        "héllo wörld 🌍",
        "你好，世界",
        "\u{3000}",
    ];
    let v = model.embed(&inputs).unwrap();
    assert_eq!(v.len(), inputs.len());
    v.iter().for_each(|v| assert_unit_norm(v));
}

#[test]
fn output_dim_truncates_and_renormalizes() {
    let texts = ["Hello, world!", "I am a rust programmer now"];
    let full = cpu_f32().embed(&texts).unwrap();
    for dims in [&[128][..], &[357], &[128, 512]] {
        let mut model = cpu(DType::F32);
        for &dim in dims {
            model = model.with_output_dim(dim).unwrap();
        }
        let dim = model.output_dim();
        for (v, full) in model.embed(&texts).unwrap().iter().zip(&full) {
            assert_eq!(v.len(), dim);
            let head = &full[..dim];
            let norm = dot(head, head).sqrt();
            let expected: Vec<f32> = head.iter().map(|x| x / norm).collect();
            assert!(max_diff(v, &expected) < TOL, "dim {dim}");
        }
    }
    for dim in [127, 769] {
        assert!(cpu(DType::F32).with_output_dim(dim).is_err(), "dim {dim}");
    }
}

#[test]
fn max_length_truncates_and_is_validated() {
    let model = load(&Device::Cpu, DType::F32, 64).unwrap();
    assert_eq!(model.max_length(), 64);
    assert_unit_norm(&model.embed(&[passage(20)]).unwrap()[0]);
    for bad in [0, 8193] {
        let Err(err) = load(&Device::Cpu, DType::F32, bad) else {
            panic!("max_length {bad} accepted");
        };
        assert!(err.to_string().contains("8192"), "{err}");
    }
}

#[test]
fn rejects_unsupported_dtypes() {
    for (dtype, msg) in [
        (DType::F16, "float16"),
        (DType::F64, "only supports BF16 or F32"),
        (DType::U8, "only supports BF16 or F32"),
    ] {
        let Err(err) = load(&Device::Cpu, dtype, 8192) else {
            panic!("{dtype:?} accepted");
        };
        assert!(err.to_string().contains(msg), "{dtype:?}: {err}");
    }
}

#[test]
fn cpu_bf16_agrees_with_f32() {
    let texts = ["Hello, world!", "I am a rust programmer now"];
    let a = cpu_f32().embed(&texts).unwrap();
    let b = cpu(DType::BF16).embed(&texts).unwrap();
    for (x, y) in a.iter().zip(&b) {
        assert!(dot(x, y) > 0.999, "cosine {}", dot(x, y));
    }
}

/// 2032 tokens: the reference, and batch invariance across lengths.
#[test]
fn long_context_matches_reference() {
    let (short, long) = (passage(20), passage(60));
    let single = cpu_f32().embed(&[&long]).unwrap();
    assert_golden(&single[0], "long_2032");
    let batched = cpu_f32().embed(&[&short, &long]).unwrap();
    assert!(max_diff(&single[0], &batched[1]) < TOL);
}

/// Metal F32 against the reference, and BF16 against F32. BF16 runs the attention softmax in
/// BF16, unlike torch, so its bound is a cosine.
#[cfg(feature = "metal")]
#[test]
fn metal_matches_reference() {
    let long = passage(60);
    let texts = ["Hello, world!", "I am a rust programmer now", long.as_str()];
    let a = gpu_embed(DType::F32, &texts);
    assert_golden(&a[0], "short_hello");
    assert_golden(&a[1], "short_rust");
    assert_golden(&a[2], "long_2032");
    let b = gpu_embed(DType::BF16, &texts);
    for (x, y) in a.iter().zip(&b) {
        assert!(dot(x, y) > 0.999, "cosine {}", dot(x, y));
    }
}
