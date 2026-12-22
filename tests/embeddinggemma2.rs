#![cfg(all(feature = "hf-hub", feature = "embeddinggemma-2"))]
#![allow(clippy::excessive_precision)]

#[cfg(feature = "metal")]
use candle_core::backend::BackendDevice;
use candle_core::{DType, Device};
use fastembed::EmbeddingGemma2TextEmbedding;

const REPO: &str = "google/embeddinggemma-2";
const TOL: f32 = 1e-5;

/// Held around every model download in this file. The tests run in parallel and several fetch
/// the same repo; hf-hub 0.5 waits only about 5 seconds for another download's file lock and
/// then fails with `LockAcquisition`, so on a cold cache all but the first would fail.
static HF_DOWNLOAD: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// `f` with the download lock held. A test that panicked while holding it leaves nothing half
/// done that the next load could see, so a poisoned lock is taken as it is.
fn one_download_at_a_time<T>(f: impl FnOnce() -> T) -> T {
    let _guard = HF_DOWNLOAD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    f()
}

/// One load per (device, dtype, `max_length`) combination, shared by every
/// test that needs it. Loading re-parses the safetensors file (~10 s in a
/// debug build), so reloading per test dominated the suite's wall time.
/// `embed` takes `&self` and the model is behind an `RwLock`, so sharing
/// the embedder across test threads is safe. The download lock is held
/// only while a combination is first initialized.
fn load_once(device: &Device, dtype: DType, max_length: usize) -> EmbeddingGemma2TextEmbedding {
    one_download_at_a_time(|| {
        EmbeddingGemma2TextEmbedding::from_hf(REPO, device, dtype, max_length)
    })
    .expect("failed to load google/embeddinggemma-2")
}

static CPU_BF16_8192: std::sync::OnceLock<EmbeddingGemma2TextEmbedding> =
    std::sync::OnceLock::new();
static CPU_F32_8192: std::sync::OnceLock<EmbeddingGemma2TextEmbedding> = std::sync::OnceLock::new();
static CPU_F32_1024: std::sync::OnceLock<EmbeddingGemma2TextEmbedding> = std::sync::OnceLock::new();
static CPU_F32_64: std::sync::OnceLock<EmbeddingGemma2TextEmbedding> = std::sync::OnceLock::new();
static GPU_F32_8192: std::sync::OnceLock<EmbeddingGemma2TextEmbedding> = std::sync::OnceLock::new();
static GPU_BF16_8192: std::sync::OnceLock<EmbeddingGemma2TextEmbedding> =
    std::sync::OnceLock::new();

fn cpu_f32(max_length: usize) -> &'static EmbeddingGemma2TextEmbedding {
    match max_length {
        8192 => CPU_F32_8192.get_or_init(|| load_once(&Device::Cpu, DType::F32, 8192)),
        1024 => CPU_F32_1024.get_or_init(|| load_once(&Device::Cpu, DType::F32, 1024)),
        64 => CPU_F32_64.get_or_init(|| load_once(&Device::Cpu, DType::F32, 64)),
        other => panic!("no shared CPU F32 embedder for max_length {other}"),
    }
}

fn cpu_bf16_8192() -> &'static EmbeddingGemma2TextEmbedding {
    CPU_BF16_8192.get_or_init(|| load_once(&Device::Cpu, DType::BF16, 8192))
}

fn gpu_f32_8192() -> &'static EmbeddingGemma2TextEmbedding {
    GPU_F32_8192.get_or_init(|| load_once(&gpu_device(), DType::F32, 8192))
}

/// Serialize embeds on the shared GPU embedders. Concurrent first-use
/// Metal kernel compilation across the F32 and BF16 handles races and
/// produced NaN embeddings in release builds (debug builds passed only
/// because per-test loads staggered the first forwards). GPU forwards
/// are fast, so the lost parallelism is cheap.
static GPU_EMBED_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu_embed<S: AsRef<str>>(
    embedder: &'static EmbeddingGemma2TextEmbedding,
    texts: &[S],
) -> Vec<Vec<f32>> {
    let _guard = GPU_EMBED_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    embedder.embed(texts).unwrap()
}

fn gpu_bf16_8192() -> &'static EmbeddingGemma2TextEmbedding {
    GPU_BF16_8192.get_or_init(|| load_once(&gpu_device(), DType::BF16, 8192))
}

#[cfg(feature = "metal")]
fn gpu_device() -> Device {
    Device::Metal(candle_core::MetalDevice::new(0).expect("Metal device 0"))
}

// The GPU-gated tests are `ignore`d without the `metal` feature, but still compile.
#[cfg(not(feature = "metal"))]
fn gpu_device() -> Device {
    Device::Cpu
}

fn assert_unit_norm_finite(v: &[f32]) {
    assert!(!v.is_empty());
    assert!(v.iter().all(|x| x.is_finite()));
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5, "norm {norm}");
}

/// First 8 values of the sentence-transformers fp32 reference
/// (transformers 5.27.1, CPU) for each golden input, keyed by input
/// name — the same shape of check as `tests/bert_embedding.rs`. Full
/// 768-component vectors are not stored: the first 8 pin the model,
/// tokenizer and prompt behaviour, while unit-norm and batch-invariance
/// checks cover the rest of the vector. Regenerate with
/// `tests/assets/embeddinggemma2/generate_goldens.py` (see that
/// directory's README).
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

fn baseline(key: &str) -> &'static [f32; 8] {
    BASELINE
        .iter()
        .find(|(name, _)| *name == key)
        .map(|(_, values)| values)
        .unwrap_or_else(|| panic!("missing baseline {key}"))
}

fn assert_golden(v: &[f32], key: &str) {
    // Finite + unit-norm first: the `f32::max` fold below ignores NaN,
    // so an all-NaN vector would otherwise pass with max_diff == 0.
    assert_unit_norm_finite(v);
    assert_eq!(v.len(), 768, "{key}: dim");
    let max_diff = v
        .iter()
        .zip(baseline(key))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < TOL,
        "{key}: first-8 max abs diff {max_diff} >= {TOL}"
    );
}

/// Golden text embeddings vs the sentence-transformers fp32 reference
/// (transformers 5.27.1, CPU). Checkpoint is BF16, so the reference was
/// computed in fp32; observed delta is ~6e-8, tolerance 1e-5 leaves >100x
/// headroom.
#[test]
fn test_embeddinggemma2_embed() {
    let embedder = cpu_f32(8192);
    let embeddings = embedder
        .embed(&["Hello, world!", "I am a rust programmer now"])
        .unwrap();

    assert_eq!(embeddings.len(), 2);
    assert_golden(&embeddings[0], "short_hello");
    assert_golden(&embeddings[1], "short_rust");
}

/// MRL truncation: `with_output_dim` must return the leading `dim`
/// components of the full vector, re-normalized. Expectations are
/// derived from the model's own full 768-dim output (truncation is
/// pure post-processing), so no stored truncated references are
/// needed. 357 pins that any dim in 128..=768 is accepted, not only
/// the four benchmarked sizes.
#[test]
fn test_embeddinggemma2_with_output_dim() {
    let texts = ["Hello, world!", "I am a rust programmer now"];
    let full = cpu_f32(8192).embed(&texts).unwrap();
    assert_eq!(full.len(), 2);
    for dim in [128usize, 256, 357, 512, 768] {
        let embedder = load_once(&Device::Cpu, DType::F32, 8192)
            .with_output_dim(dim)
            .unwrap();
        assert_eq!(embedder.output_dim(), dim);
        let embeddings = embedder.embed(&texts).unwrap();
        assert_eq!(embeddings.len(), 2);
        for (v, full_v) in embeddings.iter().zip(&full) {
            assert_eq!(v.len(), dim, "at dim {dim}");
            assert_unit_norm_finite(v);
            let truncated = &full_v[..dim];
            let norm: f32 = truncated.iter().map(|x| x * x).sum::<f32>().sqrt();
            let max_diff = v
                .iter()
                .zip(truncated)
                .map(|(a, b)| (a - b / norm).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < TOL,
                "at dim {dim}: max abs diff {max_diff} >= {TOL}"
            );
        }
    }
    assert_eq!(cpu_f32(8192).output_dim(), 768);
}

/// `with_output_dim` may be chained: shrinking then growing again on
/// the same embedder must work, since the check is against the full
/// embedding dimension, not the current size.
#[test]
fn test_embeddinggemma2_with_output_dim_can_grow_back() {
    let embedder = load_once(&Device::Cpu, DType::F32, 8192)
        .with_output_dim(128)
        .unwrap()
        .with_output_dim(512)
        .unwrap();
    assert_eq!(embedder.output_dim(), 512);
    let embeddings = embedder
        .embed(&["Hello, world!", "I am a rust programmer now"])
        .unwrap();
    assert_eq!(embeddings.len(), 2);
    assert!(embeddings.iter().all(|v| v.len() == 512));
    assert_eq!(embedder.with_output_dim(768).unwrap().output_dim(), 768);
}

/// `with_output_dim` rejects dims below 128 and above the embedding
/// dimension, before any embedding is produced.
#[test]
fn test_embeddinggemma2_with_output_dim_rejects_out_of_range() {
    for dim in [0usize, 127, 769] {
        let embedder = load_once(&Device::Cpu, DType::F32, 8192);
        assert!(
            embedder.with_output_dim(dim).is_err(),
            "dim {dim} should be rejected"
        );
    }
}

/// Prompted embeddings. Sentence-transformers reference similarity for
/// this (SearchQuery, Document) pair is 0.8707.
#[test]
fn test_embeddinggemma2_embed_with_prompts() {
    let embedder = cpu_f32(8192);
    let query = embedder
        .embed_with_prompt(&["What causes the northern lights?"], Some("SearchQuery"))
        .unwrap();
    let doc = embedder
        .embed_with_prompt(
            &["The northern lights are caused by charged particles from the sun."],
            Some("Document"),
        )
        .unwrap();

    assert_golden(&query[0], "prompted_query");
    assert_golden(&doc[0], "prompted_doc");
    let cosine: f32 = query[0].iter().zip(&doc[0]).map(|(a, b)| a * b).sum();
    println!("prompted cosine: {cosine}");
    assert!(cosine > 0.5);
    assert!((cosine - 0.8707).abs() < 0.01);
}

/// Every prompt name shipped in the checkpoint's
/// `config_sentence_transformers.json` (as listed in the inference
/// guide) must load and actually change the embedding — a dropped or
/// misparsed prompt must fail here, not silently embed raw text.
#[test]
fn test_embeddinggemma2_all_shipped_prompts() {
    let embedder = cpu_f32(8192);
    let text = "Hello, world!";
    let raw = embedder.embed(&[text]).unwrap()[0].clone();
    let names = [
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
    ];
    for name in names {
        let v = embedder
            .embed_with_prompt(&[text], Some(name))
            .unwrap_or_else(|e| panic!("prompt {name} should load: {e}"))[0]
            .clone();
        assert_eq!(v.len(), 768, "{name}");
        assert_unit_norm_finite(&v);
        let max_diff = v
            .iter()
            .zip(&raw)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff > 1e-3, "{name}: prompt had no effect");
    }
}

/// Semantic sanity: the inference guide's high/medium/low similarity
/// pairs (0.9184 / 0.7835 / 0.6880 unprompted; 0.9555 / 0.8628 / 0.7340
/// with the STS prompt) must keep their ordering. Goldens pin numerics;
/// this pins that the embeddings still mean something. Margins are
/// generous because the guide's scores came from CUDA/BF16 runs.
#[test]
fn test_embeddinggemma2_similarity_ordering() {
    let embedder = cpu_f32(8192);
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
    let cosine = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    for prompt in [None, Some("STS")] {
        let scores: Vec<f32> = pairs
            .iter()
            .map(|(a, b)| {
                let v = embedder.embed_with_prompt(&[*a, *b], prompt).unwrap();
                cosine(&v[0], &v[1])
            })
            .collect();
        assert!(scores[0] > 0.85, "{prompt:?}: high pair cosine {scores:?}");
        assert!(scores[0] > scores[1] + 0.05, "{prompt:?}: {scores:?}");
        assert!(scores[1] > scores[2] + 0.05, "{prompt:?}: {scores:?}");
    }
}

/// `embed_with_prompt_text` must agree with manually pre-formatting
/// the text and calling `embed` (the titled-document pattern from the
/// model card), and an empty prefix must equal raw embedding.
#[test]
fn test_embeddinggemma2_custom_prompt_prefix() {
    let embedder = cpu_f32(8192);
    let text = "The northern lights are caused by charged particles from the sun.";
    let prefix = "title: Aurora | text: ";
    let via_api = embedder.embed_with_prompt_text(&[text], prefix).unwrap();
    let manual = embedder.embed(&[format!("{prefix}{text}")]).unwrap();
    let max_diff = via_api[0]
        .iter()
        .zip(&manual[0])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < TOL, "custom prefix mismatch: {max_diff}");
    let empty = embedder.embed_with_prompt_text(&[text], "").unwrap();
    let raw = embedder.embed(&[text]).unwrap();
    let max_diff = empty[0]
        .iter()
        .zip(&raw[0])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < TOL, "empty prefix mismatch: {max_diff}");
}

/// Batch invariance — a single string's embedding must equal its row in
/// a length-grouped batch with a short text (no padding is ever used).
/// The padded `Model::forward` path is covered separately by
/// `test_embeddinggemma2_padded_forward_matches_all_real`.
#[test]
fn test_embeddinggemma2_batch_invariance() {
    let embedder = cpu_f32(8192);
    let single = embedder.embed(&["Hello, world!"]).unwrap();
    let batched = embedder
        .embed(&["I am a rust programmer now", "Hello, world!"])
        .unwrap();

    let max_diff = single[0]
        .iter()
        .zip(&batched[1])
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    println!("batch invariance max diff: {max_diff}");
    assert!(max_diff < TOL);
}

/// Deterministic 672-token passage (20 units of the base sentence, 3189
/// chars) — byte-identical to the Python reference recipe used for the
/// reference baselines. Shared by the long-input tests.
fn long_passage() -> String {
    let base = "The quick brown fox jumps over the lazy dog near the river bank on a bright summer morning.";
    (0..20)
        .map(|i| {
            format!("{base} Sentence number {i} adds more context about the river and its banks.")
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Long-input golden: 672 tokens cross the 512-token sliding-attention
/// band (|i-j| <= 512) many times. Parity vs the fp32 reference: max abs
/// diff ~2.3e-7 (no off-by-one at the 512/513 boundary). Reference:
/// transformers 5.27.1 fp32 CPU, mean-pool + L2.
#[test]
fn test_embeddinggemma2_long_input() {
    let embedder = cpu_f32(8192);
    let passage = long_passage();
    assert_eq!(passage.len(), 3189); // 672 tokens (verified vs reference tokenizer)

    let embeddings = embedder.embed(&[passage.as_str()]).unwrap();
    assert_eq!(embeddings.len(), 1);
    assert_unit_norm_finite(&embeddings[0]);
    assert_golden(&embeddings[0], "long_672");
}

/// Batch invariance at long length: the 672-token passage embedded alone
/// must equal its row in a batch with a short text (length grouping
/// keeps the two forward passes independent).
#[cfg_attr(
    not(feature = "metal"),
    ignore = "CPU-prohibitive; run with --features metal or --ignored"
)]
#[test]
fn test_embeddinggemma2_long_batch_invariance() {
    let embedder = gpu_f32_8192();
    let passage = long_passage();

    let single = gpu_embed(embedder, &[passage.as_str()]);
    let batched = gpu_embed(embedder, &["I am a rust programmer now", passage.as_str()]);

    let max_diff = single[0]
        .iter()
        .zip(&batched[1])
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    println!("long batch invariance max diff: {max_diff}");
    assert!(max_diff < TOL);
}

/// Deterministic 2032-token passage (60 units, 9589 chars) — same base
/// sentence as `long_passage`, extended past the old 1024 truncation cap.
fn long_context_passage() -> String {
    let base = "The quick brown fox jumps over the lazy dog near the river bank on a bright summer morning.";
    (0..60)
        .map(|i| {
            format!("{base} Sentence number {i} adds more context about the river and its banks.")
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Long-context golden: a 2032-token passage exercising the full
/// documented context path end to end (RoPE tables at 8192, sliding band
/// crossed 4x) — well past the 1024-token truncation an earlier default
/// used, which would have silently clipped it. Reference: transformers
/// 5.27.1 fp32 CPU, mean-pool + L2.
#[cfg_attr(
    not(feature = "metal"),
    ignore = "CPU-prohibitive; run with --features metal or --ignored"
)]
#[test]
fn test_embeddinggemma2_long_context() {
    let embedder = gpu_f32_8192();
    let passage = long_context_passage();
    assert_eq!(passage.len(), 9589); // 2032 tokens (verified vs reference tokenizer)

    let embeddings = gpu_embed(embedder, &[passage.as_str()]);
    assert_eq!(embeddings.len(), 1);
    assert_unit_norm_finite(&embeddings[0]);
    assert_golden(&embeddings[0], "long_2032");
}

/// Batch invariance across the old 1024 cap: the 2032-token passage alone
/// must equal its row in a batch with the 672-token passage.
#[cfg_attr(
    not(feature = "metal"),
    ignore = "CPU-prohibitive; run with --features metal or --ignored"
)]
#[test]
fn test_embeddinggemma2_long_context_batch_invariance() {
    let embedder = gpu_f32_8192();
    let short = long_passage();
    let long = long_context_passage();

    let single = gpu_embed(embedder, &[long.as_str()]);
    let batched = gpu_embed(embedder, &[short.as_str(), long.as_str()]);

    let max_diff = single[0]
        .iter()
        .zip(&batched[1])
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    println!("long-context batch invariance max diff: {max_diff}");
    assert!(max_diff < TOL);
}

/// max_length configuration: explicit values are honored, a small value
/// still embeds (and truncates), and out-of-range values are rejected
/// before any download.
#[test]
fn test_embeddinggemma2_max_length_configurable() {
    let embedder = cpu_f32(1024);
    assert_eq!(embedder.max_length(), 1024);
    let embeddings = embedder.embed(&["Hello, world!"]).unwrap();
    assert_unit_norm_finite(&embeddings[0]);

    // Small max_length exercises dynamically-sized RoPE tables.
    let embedder = cpu_f32(64);
    assert_eq!(embedder.max_length(), 64);
    let passage = long_passage();
    let embeddings = embedder.embed(&[passage.as_str()]).unwrap();
    assert_unit_norm_finite(&embeddings[0]);

    for bad in [0, 8193] {
        let err = EmbeddingGemma2TextEmbedding::from_hf(REPO, &Device::Cpu, DType::F32, bad)
            .err()
            .unwrap_or_else(|| panic!("max_length {bad} must be rejected"));
        assert!(err.to_string().contains("8192"), "unexpected error: {err}");
    }
}

/// Model card: float16 is unsafe for EG2 (activations exceed its dynamic
/// range -> NaN or silent degradation, no error raised). The loader must
/// reject F16 instead of producing garbage.
#[test]
fn test_embeddinggemma2_rejects_f16() {
    let err = EmbeddingGemma2TextEmbedding::from_hf(REPO, &Device::Cpu, DType::F16, 8192)
        .err()
        .expect("F16 should be rejected at load time");
    assert!(
        err.to_string().contains("float16"),
        "unexpected error: {err}"
    );
}

/// Only BF16 and F32 are supported: F64, integer, and other dtypes are
/// rejected at load time, before any download, rather than failing deep
/// inside the weight loader with a confusing error.
#[test]
fn test_embeddinggemma2_rejects_non_float_dtypes() {
    for dtype in [DType::F64, DType::I64, DType::U8] {
        let err = EmbeddingGemma2TextEmbedding::from_hf(REPO, &Device::Cpu, dtype, 8192)
            .err()
            .unwrap_or_else(|| panic!("{dtype:?} should be rejected at load time"));
        assert!(
            err.to_string().contains("only supports BF16 or F32"),
            "{dtype:?}: unexpected error: {err}"
        );
    }
}

/// Per-layer attention shapes (layers 5/11/17/23 use head_dim 512 with
/// 1 KV head). A wrong-shape load fails loudly anyway; this documents
/// intent by running a mixed-length batch through the full stack.
#[test]
fn test_embeddinggemma2_per_layer_shapes() {
    let embedder = cpu_f32(8192);
    let embeddings = embedder
        .embed(&[
            "short",
            "a much longer sequence with many more tokens in it than the others",
        ])
        .unwrap();
    for emb in &embeddings {
        assert_unit_norm_finite(emb);
    }
}

/// Edge inputs: an empty batch embeds to an empty vec, and an empty
/// string embeds to a finite, unit-norm vector (special-token-only
/// encoding).
#[test]
fn test_embeddinggemma2_edge_inputs() {
    let embedder = cpu_f32(8192);
    assert!(embedder.embed::<&str>(&[]).unwrap().is_empty());
    let embeddings = embedder.embed(&[""]).unwrap();
    assert_eq!(embeddings.len(), 1);
    assert_unit_norm_finite(&embeddings[0]);
    // Whitespace-only and Unicode inputs tokenize to special tokens plus
    // (at most) a few content tokens; they must still embed to finite
    // unit vectors, one per input.
    let inputs = ["   ", "\n\t", "héllo wörld 🌍", "你好，世界", "\u{3000}"];
    let embeddings = embedder.embed(&inputs).unwrap();
    assert_eq!(embeddings.len(), inputs.len());
    for v in &embeddings {
        assert_unit_norm_finite(v);
    }
}

/// Unknown prompt names are an error, not a silent raw embedding.
#[test]
fn test_embeddinggemma2_unknown_prompt() {
    let embedder = cpu_f32(8192);
    // No `expect_err`: the embedder is not `Debug`, so the `Ok` arm cannot be printed.
    let err = match embedder.embed_with_prompt(&["Hello, world!"], Some("NotAPrompt")) {
        Ok(_) => panic!("unknown prompt should be rejected"),
        Err(err) => err,
    };
    assert!(
        err.to_string().contains("unknown prompt name"),
        "unexpected error: {err}"
    );
}

/// BF16 (GPU) vs F32 agreement on the short golden pair: pins the known
/// structural precision divergence — torch upcasts the attention softmax
/// to fp32, while candle's `softmax_last_dim` runs in the model dtype
/// (BF16). The Rust `RmsNorm` already upcasts internally (matching
/// torch), so softmax is the only structural divergence beyond
/// reduction-order noise.
#[cfg_attr(
    not(feature = "metal"),
    ignore = "GPU-only; run with --features metal or --ignored"
)]
#[test]
fn test_embeddinggemma2_bf16_agreement() {
    let f32_model = gpu_f32_8192();
    let bf16_model = gpu_bf16_8192();

    let texts = ["Hello, world!", "I am a rust programmer now"];
    let a = gpu_embed(f32_model, &texts);
    let b = gpu_embed(bf16_model, &texts);

    for (x, y) in a.iter().zip(&b) {
        let cosine: f32 = x.iter().zip(y).map(|(p, q)| p * q).sum();
        println!("bf16 vs f32 cosine: {cosine}");
        assert!(cosine > 0.999, "BF16/F32 divergence too large: {cosine}");
    }
}

/// CPU BF16 vs CPU F32 agreement on the short pair, plus timing: BF16
/// halves memory on CPU but, unlike on GPU tensor cores, may not be
/// faster (no native BF16 SIMD path in the GEMM kernels). Prints both
/// timings so the README's CPU example can be judged on evidence.
#[test]
fn test_embeddinggemma2_cpu_bf16_agreement() {
    let texts = ["Hello, world!", "I am a rust programmer now"];
    let t0 = std::time::Instant::now();
    let a = cpu_f32(8192).embed(&texts).unwrap();
    println!("CPU F32 embed: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    let t0 = std::time::Instant::now();
    let b = cpu_bf16_8192().embed(&texts).unwrap();
    println!("CPU BF16 embed: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    for (x, y) in a.iter().zip(&b) {
        let cosine: f32 = x.iter().zip(y).map(|(p, q)| p * q).sum();
        println!("CPU BF16 vs F32 cosine: {cosine}");
        assert!(
            cosine > 0.999,
            "CPU BF16/F32 divergence too large: {cosine}"
        );
    }
}

/// BF16 (GPU) vs F32 agreement at long context: the 2032-token passage
/// stresses RoPE positions where BF16 quantization of the position
/// vector is coarsest. With RoPE tables built in F32 (matching HF)
/// this measures 0.99989 on Apple M4 Max / Metal; before that fix it
/// was 0.9882, so the threshold pins the F32-table behavior.
#[cfg_attr(
    not(feature = "metal"),
    ignore = "GPU-only; run with --features metal or --ignored"
)]
#[test]
fn test_embeddinggemma2_bf16_long_context_agreement() {
    let f32_model = gpu_f32_8192();
    let bf16_model = gpu_bf16_8192();

    let passage = long_context_passage();
    assert_eq!(passage.len(), 9589); // 2032 tokens
    let a = gpu_embed(f32_model, &[passage.as_str()]);
    let b = gpu_embed(bf16_model, &[passage.as_str()]);

    let cosine: f32 = a[0].iter().zip(&b[0]).map(|(p, q)| p * q).sum();
    println!("bf16 vs f32 long-context cosine: {cosine}");
    assert!(cosine > 0.999, "BF16/F32 long-context divergence: {cosine}");
}
