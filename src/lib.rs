#![cfg_attr(docsrs, feature(doc_cfg))]
//! Text and image embeddings and reranking, run locally inside your Rust process.
//!
//! A model downloads from the Hugging Face Hub on first use, is cached, and runs in-process on
//! ONNX Runtime, or on candle for a few models.
//!
//! # Quick start
//!
#![cfg_attr(
    all(feature = "onnx", feature = "hf-hub"),
    doc = r#"
```no_run
use fastembed::{similarity::top_k, TextEmbedding};

# fn main() -> fastembed::Result<()> {
let model = TextEmbedding::try_new(Default::default())?;

let documents = ["Qdrant is a vector database written in Rust", "The sky is blue"];
let document_vectors = model.passage_embed(documents, None)?;
let query_vector = &model.query_embed(["Which database is written in Rust?"], None)?[0];

for (index, score) in top_k(query_vector, &document_vectors, 1) {
    println!("{score:.3} {}", documents[index]);
}
# Ok(())
# }
```
"#
)]
//!
//! `query_embed` and `passage_embed` add the prompt a model expects, if it has one, and `embed`
//! adds none.
//!
//! # Which type to use
//!
//! | For | Use |
//! |---|---|
//! | One vector per text, for semantic search | [`TextEmbedding`] |
//! | Sparse vectors, for keyword search | [`SparseTextEmbedding`], or [`Bm25`], which runs no model |
//! | One vector per token, scored with [`similarity::max_sim`] | [`LateInteractionTextEmbedding`] |
//! | Dense, sparse and per-token vectors from one pass | [`Bgem3Embedding`] |
//! | Image vectors, some in the same space as a text model | [`ImageEmbedding`] |
//! | Page images searched by text queries, one vector per token | [`LateInteractionMultimodalEmbedding`] |
//! | Dense vectors looked up per token, with no network to run | [`StaticEmbedding`] |
//! | Candidates reordered by a cross-encoder | [`TextRerank`] |
//!
//! Each type lists its models with `list_supported_models()` and takes a model enum, such as
//! [`EmbeddingModel`], in its init options. A model that is not listed, such as your own
//! fine-tune exported to ONNX, loads with `try_new_from_user_defined`. [`StaticEmbedding`] is
//! the exception: its list is on [`StaticModel`], and its own files load with
//! [`StaticEmbedding::from_dir`] or [`StaticEmbedding::from_bytes`].
//!
//! Every dense text model implements [`Embed`], so code can take any of them.
//!
//! # Feature flags
//!
//! The default features are `onnx`, `ort-download-binaries-native-tls`, `hf-hub-rustls-tls`,
//! `image-models` and `onig`.
//!
//! | Feature | Adds |
//! |---|---|
//! | `onnx` | The ONNX Runtime models. Every `ort-*` feature turns it on. |
//! | `ort-download-binaries-native-tls`, `ort-download-binaries-rustls-tls` | A prebuilt ONNX Runtime, linked statically |
//! | `ort-load-dynamic` | ONNX Runtime loaded at run time from `ORT_DYLIB_PATH` |
//! | `hf-hub-native-tls`, `hf-hub-rustls-tls` | `try_new`, which downloads models from the Hub |
//! | `image-models` | [`ImageEmbedding`] and, with `hf-hub`, [`LateInteractionMultimodalEmbedding`] |
//! | `onig` | The tokenizers' regex engine, needed by most tokenizers |
//! | `directml`, `webgpu` | ONNX Runtime execution providers |
//! | `qwen3`, `nomic-v2-moe`, `bert-text`, `embeddinggemma-2` | Qwen3, Nomic Embed Text v2 MoE, BERT-family and EmbeddingGemma 2 models on candle |
//! | `cuda`, `metal`, `mkl`, `accelerate` | GPU and BLAS backends for the candle models |
//!
//! A build with `default-features = false` and only candle features compiles no ONNX Runtime.
//! `qwen3-text` is the Qwen3 text model and reranker loaded from local files or GGUF, without
//! the Hub client or the image crates.
//!
//! # Threads and async
//!
//! `embed` takes `&self`, so one model can be shared across threads in an `Arc`. Set
//! `with_sessions(n)` in the init options of an ONNX model to let `n` calls run at the same
//! time. Embedding is
//! CPU-bound, so in async code call it from `spawn_blocking` or your runtime's equivalent.
//!
//! # Model cache
//!
//! Models download to `./.fastembed_cache`, then load from there with no network. Set the
//! `FASTEMBED_CACHE_DIR` environment variable or `with_cache_dir` in the init options to move
//! it. `HF_HOME` takes precedence over both. `HF_ENDPOINT` pulls from a mirror, and `HF_TOKEN`
//! reads gated repositories.
//!
//! # Errors
//!
//! The ONNX models return [`Error`], which is `#[non_exhaustive]`. The candle models return
//! `candle_core::Error`, which converts into it with `?`.
//!
// Without `onnx` the ONNX types above are not in the crate, so their links point at docs.rs.
#![cfg_attr(
    not(feature = "onnx"),
    doc = r#"
[`TextEmbedding`]: https://docs.rs/fastembed/latest/fastembed/?search=TextEmbedding
[`SparseTextEmbedding`]: https://docs.rs/fastembed/latest/fastembed/?search=SparseTextEmbedding
[`Bgem3Embedding`]: https://docs.rs/fastembed/latest/fastembed/?search=Bgem3Embedding
[`TextRerank`]: https://docs.rs/fastembed/latest/fastembed/?search=TextRerank
[`LateInteractionTextEmbedding`]: https://docs.rs/fastembed/latest/fastembed/?search=LateInteractionTextEmbedding
[`EmbeddingModel`]: https://docs.rs/fastembed/latest/fastembed/?search=EmbeddingModel
"#
)]
#![cfg_attr(
    not(feature = "image-models"),
    doc = r#"
[`ImageEmbedding`]: https://docs.rs/fastembed/latest/fastembed/?search=ImageEmbedding
"#
)]
#![cfg_attr(
    not(all(feature = "image-models", feature = "hf-hub")),
    doc = r#"
[`LateInteractionMultimodalEmbedding`]: https://docs.rs/fastembed/latest/fastembed/?search=LateInteractionMultimodalEmbedding
"#
)]

mod bm25;
mod common;
mod embed;
mod rerank;

#[cfg(feature = "onnx")]
mod bgem3_embedding;
#[cfg(feature = "image-models")]
mod image_embedding;
#[cfg(feature = "onnx")]
mod init;
#[cfg(feature = "onnx")]
mod late_interaction;
#[cfg(all(feature = "image-models", feature = "hf-hub"))]
mod late_interaction_multimodal;
mod models;
#[cfg(feature = "onnx")]
pub mod output;
#[cfg(feature = "onnx")]
mod pooling;
#[cfg(feature = "onnx")]
mod reranking;
pub mod similarity;
#[cfg(feature = "onnx")]
mod sparse_text_embedding;
mod static_embedding;
#[cfg(feature = "onnx")]
mod text_embedding;

#[cfg(feature = "onnx")]
pub use ort::ep::ExecutionProviderDispatch;
#[cfg(feature = "onnx")]
pub use ort::session::builder::AutoDevicePolicy;

pub use crate::bm25::{Bm25, Bm25Language, Bm25Options};
pub use crate::common::{get_cache_dir, Embedding, Error, Result, SparseEmbedding, TokenizerFiles};
pub use crate::embed::Embed;
pub use crate::rerank::Rerank;
pub use crate::static_embedding::{StaticEmbedding, StaticInitOptions, StaticModel};

#[cfg(feature = "onnx")]
pub use crate::models::{
    model_info::ModelInfo, model_info::RerankerModelInfo, quantization::QuantizationMode,
};
#[cfg(feature = "onnx")]
pub use crate::output::{EmbeddingOutput, OutputKey, OutputPrecedence, SingleBatchOutput};
#[cfg(feature = "onnx")]
pub use crate::pooling::Pooling;
#[cfg(any(
    feature = "qwen3-text",
    feature = "nomic-v2-moe",
    feature = "bert-text",
    feature = "embeddinggemma-2"
))]
pub use candle_core::{DType, Device};

// For all Embedding
#[cfg(feature = "onnx")]
pub use crate::init::{InitOptions as BaseInitOptions, InitOptionsWithLength};
#[cfg(feature = "onnx")]
pub use crate::models::ModelTrait;

// For Text Embedding
#[cfg(feature = "onnx")]
pub use crate::models::text_embedding::EmbeddingModel;
#[cfg(all(feature = "onnx", feature = "hf-hub"))]
pub use crate::text_embedding::HfModel;
#[cfg(feature = "onnx")]
pub use crate::text_embedding::{
    ExternalInitializerFile, InitOptionsUserDefined, TextEmbedding, TextInitOptions,
    UserDefinedEmbeddingModel,
};
#[cfg(feature = "onnx")]
#[deprecated(note = "use `TextInitOptions` instead")]
pub type InitOptions = TextInitOptions;

// For Late Interaction (ColBERT) Text Embedding
#[cfg(feature = "onnx")]
pub use crate::late_interaction::{LateInteractionInitOptions, LateInteractionTextEmbedding};
#[cfg(feature = "onnx")]
pub use crate::models::late_interaction::LateInteractionModel;

// For visual document retrieval: page images and text queries
#[cfg(all(feature = "image-models", feature = "hf-hub"))]
pub use crate::late_interaction_multimodal::{
    LateInteractionMultimodalEmbedding, LateInteractionMultimodalInitOptions,
};
#[cfg(feature = "image-models")]
pub use crate::models::late_interaction_multimodal::LateInteractionMultimodalModel;

// For Sparse Text Embedding
#[cfg(feature = "onnx")]
pub use crate::models::sparse::SparseModel;
#[cfg(feature = "onnx")]
pub use crate::sparse_text_embedding::{
    SparseInitOptions, SparseTextEmbedding, UserDefinedSparseModel,
};

// For BGEM3 Joint Embedding
#[cfg(feature = "onnx")]
pub use crate::bgem3_embedding::{
    Bgem3Embedding, Bgem3EmbeddingOutput, Bgem3InitOptions, UserDefinedBgem3Model,
};
#[cfg(feature = "onnx")]
pub use crate::models::bgem3::Bgem3Model;

// For Image Embedding
#[cfg(feature = "image-models")]
pub use crate::image_embedding::{
    ImageEmbedding, ImageInitOptions, ImageInitOptionsUserDefined, ImagePreprocessor,
    UserDefinedImageEmbeddingModel,
};
#[cfg(feature = "onnx")]
pub use crate::models::image_embedding::ImageEmbeddingModel;

// For Reranking
#[cfg(feature = "onnx")]
pub use crate::models::reranking::RerankerModel;
#[cfg(feature = "onnx")]
pub use crate::reranking::{
    OnnxSource, RerankInitOptions, RerankInitOptionsUserDefined, RerankResult, TextRerank,
    UserDefinedRerankingModel,
};

// For Qwen3 (candle backend)
#[cfg(feature = "qwen3-vl")]
pub use crate::models::qwen3::Qwen3VLEmbedding;
#[cfg(feature = "qwen3-text")]
pub use crate::models::qwen3::{
    Config as Qwen3Config, JinaRerankerV3, Qwen3Model, Qwen3Reranker, Qwen3TextEmbedding,
    QWEN3_RERANKER_DEFAULT_INSTRUCTION,
};

// For BERT-family (candle backend: mxbai-embed-large-v1 and friends)
#[cfg(feature = "bert-text")]
pub use crate::models::bert_embedding::BertTextEmbedding;

// For Nomic Embed Text v2 MoE (candle backend)
#[cfg(feature = "nomic-v2-moe")]
pub use crate::models::nomic_v2_moe::{NomicBertModel, NomicConfig, NomicV2MoeTextEmbedding};

// For EmbeddingGemma 2 (candle backend)
#[cfg(feature = "embeddinggemma-2")]
pub use crate::models::embeddinggemma2::{
    Config as EmbeddingGemma2Config, EmbeddingGemma2TextEmbedding,
};
