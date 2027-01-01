<div align="center">
  <h1><a href="https://crates.io/crates/fastembed">FastEmbed-rs 🦀</a></h1>
  <h3>Rust library for generating vector embeddings, reranking locally!</h3>
  <a href="https://www.greptile.com/?utm_source=oss_badge&utm_medium=readme&utm_campaign=greptile_for_open_source"><img src="https://www.greptile.com/badge.svg" alt="Greptile for Open Source" width="210" height="28"/></a>
</div>

## Features

- Supports synchronous usage. No Tokio runtime needed.
- Uses [@pykeio/ort](https://github.com/pykeio/ort) for performant ONNX inference.
- Uses [@huggingface/tokenizers](https://github.com/huggingface/tokenizers) for fast encodings.

## Not looking for Rust?

- Python: [fastembed](https://github.com/qdrant/fastembed)
- Go: [fastembed-go](https://github.com/Anush008/fastembed-go)
- JavaScript: [fastembed-js](https://github.com/Anush008/fastembed-js)

## Supported Models

### Text Embedding

<details><summary>Click to list models</summary>

- [**BAAI/bge-small-en-v1.5**](https://huggingface.co/BAAI/bge-small-en-v1.5) `EmbeddingModel::BGESmallENV15` - Default
- [**BAAI/bge-base-en-v1.5**](https://huggingface.co/BAAI/bge-base-en-v1.5) `EmbeddingModel::BGEBaseENV15`
- [**BAAI/bge-large-en-v1.5**](https://huggingface.co/BAAI/bge-large-en-v1.5) `EmbeddingModel::BGELargeENV15`
- [**BAAI/bge-small-zh-v1.5**](https://huggingface.co/BAAI/bge-small-zh-v1.5) `EmbeddingModel::BGESmallZHV15`
- [**BAAI/bge-large-zh-v1.5**](https://huggingface.co/BAAI/bge-large-zh-v1.5) `EmbeddingModel::BGELargeZHV15`
- [**BAAI/bge-m3**](https://huggingface.co/BAAI/bge-m3) `EmbeddingModel::BGEM3`
- [**sentence-transformers/all-MiniLM-L6-v2**](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) `EmbeddingModel::AllMiniLML6V2`
- [**sentence-transformers/all-MiniLM-L12-v2**](https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2) `EmbeddingModel::AllMiniLML12V2`
- [**sentence-transformers/all-mpnet-base-v2**](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) `EmbeddingModel::AllMpnetBaseV2`
- [**sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2**](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) `EmbeddingModel::ParaphraseMLMiniLML12V2`
- [**sentence-transformers/paraphrase-multilingual-mpnet-base-v2**](https://huggingface.co/sentence-transformers/paraphrase-multilingual-mpnet-base-v2) `EmbeddingModel::ParaphraseMLMpnetBaseV2`
- [**nomic-ai/nomic-embed-text-v1**](https://huggingface.co/nomic-ai/nomic-embed-text-v1) `EmbeddingModel::NomicEmbedTextV1`
- [**nomic-ai/nomic-embed-text-v1.5**](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) `EmbeddingModel::NomicEmbedTextV15` - pairs with `nomic-embed-vision-v1.5` for image-to-text search
- [**intfloat/multilingual-e5-small**](https://huggingface.co/intfloat/multilingual-e5-small) `EmbeddingModel::MultilingualE5Small`
- [**intfloat/multilingual-e5-base**](https://huggingface.co/intfloat/multilingual-e5-base) `EmbeddingModel::MultilingualE5Base`
- [**intfloat/multilingual-e5-large**](https://huggingface.co/intfloat/multilingual-e5-large) `EmbeddingModel::MultilingualE5Large`
- [**mixedbread-ai/mxbai-embed-large-v1**](https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1) `EmbeddingModel::MxbaiEmbedLargeV1` - also available on the candle backend with the `bert-text` feature
- [**onnx-community/gte-multilingual-base**](https://huggingface.co/onnx-community/gte-multilingual-base) `EmbeddingModel::GTEMultilingualBase`
- [**Snowflake/snowflake-arctic-embed-l-v2.0**](https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0) `EmbeddingModel::SnowflakeArcticEmbedLV2`
- [**Snowflake/snowflake-arctic-embed-m-v2.0**](https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v2.0) `EmbeddingModel::SnowflakeArcticEmbedMV2`
- [**intfloat/e5-small-v2**](https://huggingface.co/intfloat/e5-small-v2) `EmbeddingModel::E5SmallV2`
- [**intfloat/e5-base-v2**](https://huggingface.co/intfloat/e5-base-v2) `EmbeddingModel::E5BaseV2`
- [**intfloat/e5-large-v2**](https://huggingface.co/intfloat/e5-large-v2) `EmbeddingModel::E5LargeV2`
- [**intfloat/multilingual-e5-large-instruct**](https://huggingface.co/intfloat/multilingual-e5-large-instruct) `EmbeddingModel::MultilingualE5LargeInstruct`
- [**thenlper/gte-small**](https://huggingface.co/thenlper/gte-small) `EmbeddingModel::GTESmall`
- [**WhereIsAI/UAE-Large-V1**](https://huggingface.co/WhereIsAI/UAE-Large-V1) `EmbeddingModel::UAELargeV1`
- [**sentence-transformers/paraphrase-MiniLM-L3-v2**](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2) `EmbeddingModel::ParaphraseMiniLML3V2`
- [**sentence-transformers/paraphrase-MiniLM-L6-v2**](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L6-v2) `EmbeddingModel::ParaphraseMiniLML6V2`
- [**sentence-transformers/paraphrase-mpnet-base-v2**](https://huggingface.co/sentence-transformers/paraphrase-mpnet-base-v2) `EmbeddingModel::ParaphraseMpnetBaseV2`
- [**sentence-transformers/multi-qa-MiniLM-L6-cos-v1**](https://huggingface.co/sentence-transformers/multi-qa-MiniLM-L6-cos-v1) `EmbeddingModel::MultiQAMiniLML6CosV1`
- [**sentence-transformers/msmarco-distilbert-base-tas-b**](https://huggingface.co/sentence-transformers/msmarco-distilbert-base-tas-b) `EmbeddingModel::MsMarcoDistilbertBaseTasB`
- [**sentence-transformers/all-distilroberta-v1**](https://huggingface.co/sentence-transformers/all-distilroberta-v1) `EmbeddingModel::AllDistilrobertaV1`
- [**sentence-transformers/all-roberta-large-v1**](https://huggingface.co/sentence-transformers/all-roberta-large-v1) `EmbeddingModel::AllRobertaLargeV1`
- [**Alibaba-NLP/gte-base-en-v1.5**](https://huggingface.co/Alibaba-NLP/gte-base-en-v1.5) `EmbeddingModel::GTEBaseENV15`
- [**Alibaba-NLP/gte-large-en-v1.5**](https://huggingface.co/Alibaba-NLP/gte-large-en-v1.5) `EmbeddingModel::GTELargeENV15`
- [**lightonai/ModernBERT-embed-large**](https://huggingface.co/lightonai/modernbert-embed-large) `EmbeddingModel::ModernBertEmbedLarge`
- [**Qdrant/clip-ViT-B-32-text**](https://huggingface.co/Qdrant/clip-ViT-B-32-text) `EmbeddingModel::ClipVitB32` - pairs with `clip-ViT-B-32-vision` for image-to-text search
- [**google/siglip2-base-patch16-224**](https://huggingface.co/google/siglip2-base-patch16-224) `EmbeddingModel::SigLIP2Base` - pairs with `ImageEmbeddingModel::SigLIP2Base`, texts up to 64 tokens
- [**jinaai/jina-clip-v1**](https://huggingface.co/jinaai/jina-clip-v1) `EmbeddingModel::JinaClipV1` - pairs with `ImageEmbeddingModel::JinaClipV1`
- [**jinaai/jina-embeddings-v2-base-code**](https://huggingface.co/jinaai/jina-embeddings-v2-base-code) `EmbeddingModel::JinaEmbeddingsV2BaseCode`
- [**jinaai/jina-embeddings-v2-base-en**](https://huggingface.co/jinaai/jina-embeddings-v2-base-en) `EmbeddingModel::JinaEmbeddingsV2BaseEN`
- [**jinaai/jina-embeddings-v2-small-en**](https://huggingface.co/Xenova/jina-embeddings-v2-small-en) `EmbeddingModel::JinaEmbeddingsV2SmallEN`
- [**jinaai/jina-embeddings-v2-base-de**](https://huggingface.co/jinaai/jina-embeddings-v2-base-de) `EmbeddingModel::JinaEmbeddingsV2BaseDE`
- [**jinaai/jina-embeddings-v2-base-zh**](https://huggingface.co/jinaai/jina-embeddings-v2-base-zh) `EmbeddingModel::JinaEmbeddingsV2BaseZH`
- [**jinaai/jina-embeddings-v2-base-es**](https://huggingface.co/jinaai/jina-embeddings-v2-base-es) `EmbeddingModel::JinaEmbeddingsV2BaseES`
- [**jinaai/jina-embeddings-v3**](https://huggingface.co/jinaai/jina-embeddings-v3) `EmbeddingModel::JinaEmbeddingsV3` - see `with_task`
- [**Qwen/Qwen3-Embedding-0.6B**](https://huggingface.co/Qdrant/Qwen3-Embedding-0.6B-onnx) `EmbeddingModel::Qwen3Embedding06B`, int8 `Qwen3Embedding06BQ` - `query_embed` adds the model card's web search instruction
- [**papr-ai/papr-embed-code-1-0.6b**](https://huggingface.co/papr-ai/papr-embed-code-1-0.6b) `EmbeddingModel::PaprEmbedCode06B`, int8 `PaprEmbedCode06BQ` - code search, `query_embed` adds the model card's code search instruction
- [**NovaSearch/stella_en_400M_v5**](https://huggingface.co/Qdrant/stella-en-400M-v5-doc-onnx) `EmbeddingModel::StellaEN400MV5` - see [Stella and Constella](#stella-and-constella)
- [**Qdrant/constella-nano**](https://huggingface.co/Qdrant/constella-nano) `EmbeddingModel::ConstellaNano` - queries only, for documents embedded with `StellaEN400MV5`
- [**thenlper/gte-base**](https://huggingface.co/thenlper/gte-base) `EmbeddingModel::GTEBase`
- [**thenlper/gte-large**](https://huggingface.co/Qdrant/gte-large-onnx) `EmbeddingModel::GTELarge`
- [**Qdrant/polaris-embed-base-en-v1**](https://huggingface.co/Qdrant/polaris-embed-base-en-v1) `EmbeddingModel::PolarisEmbedBaseENV1`
- [**Qdrant/polaris-embed-base-en-v1**](https://huggingface.co/Qdrant/polaris-embed-base-en-v1) `EmbeddingModel::PolarisEmbedBaseENV1Q` - int8
- [**ibm-granite/granite-embedding-small-english-r2**](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2) `EmbeddingModel::GraniteEmbeddingSmallENR2`
- [**google/embeddinggemma-300m**](https://huggingface.co/google/embeddinggemma-300m) `EmbeddingModel::EmbeddingGemma300M`
- [**nomic-ai/nomic-embed-text-v2-moe**](https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe) - requires `nomic-v2-moe` feature (candle backend)
- [**google/embeddinggemma-2**](https://huggingface.co/google/embeddinggemma-2) - requires `embeddinggemma-2` feature (candle backend)
- [**Qwen/Qwen3-Embedding-0.6B**](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) on candle - requires `qwen3` feature
- [**Qwen/Qwen3-Embedding-4B**](https://huggingface.co/Qwen/Qwen3-Embedding-4B) - requires `qwen3` feature (candle backend)
- [**Qwen/Qwen3-Embedding-8B**](https://huggingface.co/Qwen/Qwen3-Embedding-8B) - requires `qwen3` feature (candle backend)
- [**Qwen/Qwen3-VL-Embedding-2B**](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B) - requires `qwen3` feature (candle backend, multimodal via `Qwen3VLEmbedding`)
- [**snowflake/snowflake-arctic-embed-xs**](https://huggingface.co/snowflake/snowflake-arctic-embed-xs) `EmbeddingModel::SnowflakeArcticEmbedXS`
- [**snowflake/snowflake-arctic-embed-s**](https://huggingface.co/snowflake/snowflake-arctic-embed-s) `EmbeddingModel::SnowflakeArcticEmbedS`
- [**snowflake/snowflake-arctic-embed-m**](https://huggingface.co/snowflake/snowflake-arctic-embed-m) `EmbeddingModel::SnowflakeArcticEmbedM`
- [**snowflake/snowflake-arctic-embed-m-long**](https://huggingface.co/snowflake/snowflake-arctic-embed-m-long) `EmbeddingModel::SnowflakeArcticEmbedMLong`
- [**snowflake/snowflake-arctic-embed-l**](https://huggingface.co/snowflake/snowflake-arctic-embed-l) `EmbeddingModel::SnowflakeArcticEmbedL`
- [**minishlab/potion-base-8M**](https://huggingface.co/minishlab/potion-base-8M) `StaticModel::PotionBase8M` - [static](#static-embeddings)
- [**minishlab/potion-retrieval-32M**](https://huggingface.co/minishlab/potion-retrieval-32M) `StaticModel::PotionRetrieval32M` - [static](#static-embeddings)
- [**minishlab/potion-multilingual-128M**](https://huggingface.co/minishlab/potion-multilingual-128M) `StaticModel::PotionMultilingual128M` - [static](#static-embeddings)
- [**Qdrant/constella-zero**](https://huggingface.co/Qdrant/constella-zero) `StaticModel::ConstellaZero` - queries only, for documents embedded with `StellaEN400MV5`

Quantized versions are also available for several models above (append `Q` to the model enum variant, e.g., `EmbeddingModel::AllMiniLML6V2Q`). The `Q` variants of the English BGE v1.5 models and of paraphrase-multilingual-MiniLM-L12-v2 are half-precision (fp16) models. They are half the download, but they run slower than the full models on CPUs without fast fp16 math, which is most of them. EmbeddingGemma also ships a 4-bit build as `EmbeddingModel::EmbeddingGemma300MQ4`.

</details>

### Sparse Text Embedding

<details><summary>Click to list models</summary>
  
- [**prithivida/Splade_PP_en_v1**](https://huggingface.co/prithivida/Splade_PP_en_v1) `SparseModel::SPLADEPPV1` - Default
- [**BAAI/bge-m3**](https://huggingface.co/BAAI/bge-m3) `SparseModel::BGEM3`
- [**opensearch-project/opensearch-neural-sparse-encoding-doc-v3-gte**](https://huggingface.co/Qdrant/opensearch-neural-sparse-encoding-doc-v3-gte) `SparseModel::OpenSearchNeuralSparseDocV3Gte` - [Inference-free](#inference-free-sparse-embeddings)
- [**Qdrant/minicoil-v1**](https://huggingface.co/Qdrant/minicoil-v1) `SparseModel::MiniCOILV1` - [miniCOIL](#minicoil)
- [**Qdrant/all_miniLM_L6_v2_with_attentions**](https://huggingface.co/Qdrant/all_miniLM_L6_v2_with_attentions) `SparseModel::Bm42` - BM42
- [**Qdrant/bm25**](https://huggingface.co/Qdrant/bm25) `Bm25` - [BM25](#bm25)

</details>

### Late Interaction (ColBERT)

<details><summary>Click to list models</summary>

- [**answerdotai/answerai-colbert-small-v1**](https://huggingface.co/answerdotai/answerai-colbert-small-v1) `LateInteractionModel::AnswerAIColbertSmallV1` - Default
- [**colbert-ir/colbertv2.0**](https://huggingface.co/colbert-ir/colbertv2.0) `LateInteractionModel::ColbertV2`
- [**mixedbread-ai/mxbai-edge-colbert-v0-17m**](https://huggingface.co/mixedbread-ai/mxbai-edge-colbert-v0-17m) `LateInteractionModel::MxbaiEdgeColbert17M`
- [**lightonai/LateOn**](https://huggingface.co/lightonai/LateOn) `LateInteractionModel::LateOn`
- [**lightonai/mLateOn**](https://huggingface.co/lightonai/mLateOn) `LateInteractionModel::MLateOn`
- [**jinaai/jina-colbert-v2**](https://huggingface.co/jinaai/jina-colbert-v2) `LateInteractionModel::JinaColbertV2`

</details>

### Visual Document Retrieval (ColModernVBERT)

<details><summary>Click to list models</summary>

- [**ModernVBERT/colmodernvbert**](https://huggingface.co/Qdrant/colmodernvbert) `LateInteractionMultimodalModel::ColModernVBert` - Default, page images and English text queries

</details>

### Image Embedding

<details><summary>Click to list models</summary>
  
- [**Qdrant/clip-ViT-B-32-vision**](https://huggingface.co/Qdrant/clip-ViT-B-32-vision) `ImageEmbeddingModel::ClipVitB32` - Default
- [**Qdrant/resnet50-onnx**](https://huggingface.co/Qdrant/resnet50-onnx) `ImageEmbeddingModel::Resnet50`
- [**Qdrant/Unicom-ViT-B-16**](https://huggingface.co/Qdrant/Unicom-ViT-B-16) `ImageEmbeddingModel::UnicomVitB16`
- [**Qdrant/Unicom-ViT-B-32**](https://huggingface.co/Qdrant/Unicom-ViT-B-32) `ImageEmbeddingModel::UnicomVitB32`
- [**nomic-ai/nomic-embed-vision-v1.5**](https://huggingface.co/nomic-ai/nomic-embed-vision-v1.5) `ImageEmbeddingModel::NomicEmbedVisionV15`
- [**google/siglip2-base-patch16-224**](https://huggingface.co/google/siglip2-base-patch16-224) `ImageEmbeddingModel::SigLIP2Base` - pairs with `EmbeddingModel::SigLIP2Base` for multilingual image-to-text search
- [**jinaai/jina-clip-v1**](https://huggingface.co/jinaai/jina-clip-v1) `ImageEmbeddingModel::JinaClipV1` - pairs with `EmbeddingModel::JinaClipV1`

</details>

### Reranking

<details><summary>Click to list models</summary>
  
- [**BAAI/bge-reranker-base**](https://huggingface.co/BAAI/bge-reranker-base) `RerankerModel::BGERerankerBase` - Default
- [**BAAI/bge-reranker-v2-m3**](https://huggingface.co/BAAI/bge-reranker-v2-m3) `RerankerModel::BGERerankerV2M3`, int8 `BGERerankerV2M3Q` - the int8 model is dynamically quantized, so a document's score varies slightly with the other documents in its batch
- [**jinaai/jina-reranker-v1-turbo-en**](https://huggingface.co/jinaai/jina-reranker-v1-turbo-en) `RerankerModel::JINARerankerV1TurboEn`
- [**jinaai/jina-reranker-v2-base-multilingual**](https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual) `RerankerModel::JINARerankerV2BaseMultilingual`
- [**jinaai/jina-reranker-v1-tiny-en**](https://huggingface.co/jinaai/jina-reranker-v1-tiny-en) `RerankerModel::JINARerankerV1TinyEn`
- [**Xenova/ms-marco-MiniLM-L-6-v2**](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2) `RerankerModel::MsMarcoMiniLML6V2`
- [**Xenova/ms-marco-MiniLM-L-12-v2**](https://huggingface.co/Xenova/ms-marco-MiniLM-L-12-v2) `RerankerModel::MsMarcoMiniLML12V2`
- [**Xenova/ms-marco-MiniLM-L-4-v2**](https://huggingface.co/Xenova/ms-marco-MiniLM-L-4-v2) `RerankerModel::MsMarcoMiniLML4V2`
- [**cross-encoder/ms-marco-MiniLM-L2-v2**](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L2-v2) `RerankerModel::MsMarcoMiniLML2V2`
- [**mixedbread-ai/mxbai-rerank-base-v1**](https://huggingface.co/mixedbread-ai/mxbai-rerank-base-v1) `RerankerModel::MxbaiRerankBaseV1`
- [**mixedbread-ai/mxbai-rerank-large-v1**](https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v1) `RerankerModel::MxbaiRerankLargeV1`
- [**onnx-community/gte-multilingual-reranker-base**](https://huggingface.co/onnx-community/gte-multilingual-reranker-base) `RerankerModel::GTEMultilingualRerankerBase`
- [**Alibaba-NLP/gte-reranker-modernbert-base**](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base) `RerankerModel::GTERerankerModernBertBase`
- [**cross-encoder/mmarco-mMiniLMv2-L12-H384-v1**](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) `RerankerModel::MMarcoMiniLMv2L12`
- [**BAAI/bge-reranker-large**](https://huggingface.co/BAAI/bge-reranker-large) `RerankerModel::BGERerankerLarge`
- [**Qwen/Qwen3-Reranker-0.6B**](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) and [**Qwen/Qwen3-Reranker-4B**](https://huggingface.co/Qwen/Qwen3-Reranker-4B) `Qwen3Reranker` - requires `qwen3` feature ([candle backend](#qwen3-and-jina-v3-rerankers))
- [**jinaai/jina-reranker-v3**](https://huggingface.co/jinaai/jina-reranker-v3) `JinaRerankerV3` - requires `qwen3` feature ([candle backend](#qwen3-and-jina-v3-rerankers))

</details>

## ✊ Support

To support the library, please donate to our primary upstream dependency, [`ort`](https://opencollective.com/pyke-osai) - The Rust wrapper for the ONNX runtime.

## Installation

Run the following in your project directory:

```bash
cargo add fastembed
```

Or add the following line to your Cargo.toml:

```toml
[dependencies]
fastembed = "9"
```

### Text Embeddings

```rust
use fastembed::{TextEmbedding, TextInitOptions, EmbeddingModel};

// With default options
let model = TextEmbedding::try_new(Default::default())?;

// With custom options
let model = TextEmbedding::try_new(
    TextInitOptions::new(EmbeddingModel::AllMiniLML6V2).with_show_download_progress(true).with_intra_threads(4),
)?;

let documents = vec![
    "Hello, World!",
    "This is an example passage.",
    "fastembed-rs is licensed under Apache 2.0"
];

 // Generate embeddings with the default batch size, 256
 let embeddings = model.embed(&documents, None)?;

 println!("Embeddings length: {}", embeddings.len()); // -> Embeddings length: 3
 println!("Embedding dimension: {}", embeddings[0].len()); // -> Embedding dimension: 384
```

Texts longer than `max_length` tokens (512 by default) are truncated. `token_counts` finds them:

```rust
let max_length = model.max_length().unwrap_or(usize::MAX);
for (text, tokens) in documents.iter().zip(model.token_counts(&documents)?) {
    if tokens > max_length {
        println!("{text} has {tokens} tokens and will be truncated");
    }
}
```

To embed all of a long text, split it into chunks that fit. The [text-splitter](https://crates.io/crates/text-splitter) crate splits at paragraph, sentence and word boundaries, and `token_counts` can tell it how many tokens each chunk has. Add it with `cargo add text-splitter`:

```rust
use text_splitter::{ChunkConfig, ChunkSizer, TextSplitter};

struct Tokens<'a>(&'a TextEmbedding);

impl ChunkSizer for Tokens<'_> {
    fn size(&self, chunk: &str) -> usize {
        self.0.token_counts([chunk]).map_or(usize::MAX, |counts| counts[0])
    }
}

let max_length = model.max_length().unwrap_or(512);
let splitter = TextSplitter::new(ChunkConfig::new(max_length).with_sizer(Tokens(&model)));
let chunks: Vec<&str> = splitter.chunks(&long_text).collect();
let embeddings = model.embed(&chunks, None)?;
```

nomic-embed-text-v1.5, mxbai-embed-large-v1, EmbeddingGemma-300m, gte-multilingual-base, polaris-embed-base-en-v1, snowflake-arctic-embed-m-v2.0, snowflake-arctic-embed-l-v2.0, jina-embeddings-v3 and Qwen3-Embedding-0.6B can return shorter vectors (Matryoshka), which take less space in a vector database:

```rust
let mut model = TextEmbedding::try_new(TextInitOptions::new(EmbeddingModel::NomicEmbedTextV15))?
    .with_output_dim(256)?;
```

Many retrieval models expect a prompt before queries and documents, like `query: ` and `passage: ` for E5. `query_embed` and `passage_embed` add it for you:

```rust
let query = model.query_embed(["how much protein should a female eat"], None)?;
let documents = model.passage_embed(documents, None)?;
```

jina-embeddings-v3 picks a task adapter instead: `query_embed` and `passage_embed` run the retrieval ones, and `with_task` sets the one `embed` runs:

```rust
let model = TextEmbedding::try_new(TextInitOptions::new(EmbeddingModel::JinaEmbeddingsV3))?
    .with_task("text-matching")?;
let embeddings = model.embed(["How is the weather today?", "Wie ist das Wetter heute?"], None)?;
```

### Sparse Text Embeddings

```rust
use fastembed::{SparseEmbedding, SparseInitOptions, SparseModel, SparseTextEmbedding};

// With default options
let model = SparseTextEmbedding::try_new(Default::default())?;

// With custom options
let model = SparseTextEmbedding::try_new(
    SparseInitOptions::new(SparseModel::SPLADEPPV1).with_show_download_progress(true),
)?;

let documents = vec![
    "Hello, World!",
    "This is an example passage.",
    "fastembed-rs is licensed under Apache 2.0"
];

// Generate embeddings with the default batch size, 32.
// This model emits one score per vocabulary entry per token,
// so a large batch of long documents needs a lot of memory.
let embeddings: Vec<SparseEmbedding> = model.embed(documents, None)?;
```

### BM25

BM25 runs no model, only a stemmer and a stopword list, so it needs no ONNX Runtime. Index its vectors in Qdrant with the `idf` modifier, which adds the inverse document frequency. They work in a collection indexed with the `Qdrant/bm25` model.

```rust
use fastembed::{Bm25, Bm25Language, Bm25Options};

// Downloads the stopword list of the language, a few KB.
let bm25 = Bm25::try_new(Bm25Options::new(Bm25Language::English))?;

let documents = bm25.embed(["Qdrant is a vector database written in Rust"]);
let query = bm25.query_embed(["vector database"]);
```

`Bm25::new` downloads nothing, and drops only the stopwords you pass with `with_stopwords`. `Bm25::try_new` needs only the `hf-hub` feature.

### miniCOIL

miniCOIL keeps BM25's exact keyword matching and adds a 4-dimensional meaning to each word, so "bats that drink blood" scores a document about vampire bats higher than one about a baseball bat, where BM25 weighs "bat" the same in both. Words it doesn't know fall back to BM25. Index its vectors in Qdrant with the `idf` modifier, and embed queries with `query_embed`, which leaves out the term-frequency weighting.

```rust
use fastembed::{SparseInitOptions, SparseModel, SparseTextEmbedding};

let model = SparseTextEmbedding::try_new(SparseInitOptions::new(SparseModel::MiniCOILV1))?;

let documents = model.embed(["Vampire bats feed on blood"], None)?;
let query = model.query_embed(["bats that drink blood"])?;
```

`SparseModel::Bm42` works the same way. It weighs each word of a document by the attention a small transformer pays to it, in place of BM25's count, which helps short texts where most words occur once. Its queries run no model.

### Stella and Constella

Embed documents once with Stella 400M, then pick a query encoder by speed. Stella's own `query_embed` is the most accurate. Constella Nano is a 34.5M-parameter model, and Constella Zero looks up a vector per token with no model to run. All three embed into the same space, so you can switch between them without re-indexing.

```rust
use fastembed::{
    EmbeddingModel, StaticEmbedding, StaticInitOptions, StaticModel, TextEmbedding,
    TextInitOptions,
};

let stella = TextEmbedding::try_new(TextInitOptions::new(EmbeddingModel::StellaEN400MV5))?;
let documents = stella.embed(["You can reset your password from the sign-in page."], None)?;

let nano = TextEmbedding::try_new(TextInitOptions::new(EmbeddingModel::ConstellaNano))?;
let query = nano.query_embed(["I forgot my password"], None)?;

let zero = StaticEmbedding::try_new(StaticInitOptions::new(StaticModel::ConstellaZero))?;
let query = zero.embed(["I forgot my password"])?;
```

### Static Embeddings

Model2Vec models look up a vector for each token and average them. There is no network to run, so they need no ONNX Runtime and embed about as fast as the text tokenizes. They are less accurate than the transformer models above, and suit large corpora, CPUs without much headroom, and a first pass before reranking.

```rust
use fastembed::{StaticEmbedding, StaticInitOptions, StaticModel};

let model = StaticEmbedding::try_new(StaticInitOptions::new(StaticModel::PotionRetrieval32M))?;
let embeddings = model.embed(["Qdrant is a vector database written in Rust"])?;
```

`StaticEmbedding::from_dir` loads any Model2Vec model saved to a directory, and needs no `hf-hub` feature.

### Late Interaction Embeddings

ColBERT models give one vector per token, for multivector search in Qdrant or for reranking with `max_sim`. Queries and documents are embedded differently, so use `query_embed` for queries and `embed` for documents.

```rust
use fastembed::{similarity::max_sim, LateInteractionTextEmbedding};

let model = LateInteractionTextEmbedding::try_new(Default::default())?;

let documents = vec!["Qdrant is a vector database, written in Rust", "ColBERT keeps one vector per token"];
let document_vectors = model.embed(&documents, None)?;
let query_vectors = model.query_embed(["which database is written in Rust?"], None)?;

let scores: Vec<f32> = document_vectors
    .iter()
    .map(|document| max_sim(&query_vectors[0], document))
    .collect();
```

### Visual Document Retrieval

ColModernVBERT embeds page images, such as scanned documents, slides or rendered PDF pages, and text queries into one multivector space, so pages are searched by what they show without OCR. A page gets up to 1149 vectors, depending on its shape.

```rust
use fastembed::{similarity::max_sim, LateInteractionMultimodalEmbedding};

let model = LateInteractionMultimodalEmbedding::try_new(Default::default())?;

let pages = model.embed_images(["tests/assets/image_0.png", "tests/assets/image_1.png"], None)?;
let query = &model.embed_text(["a chart of quarterly revenue"], None)?[0];

let scores: Vec<f32> = pages.iter().map(|page| max_sim(query, page)).collect();
```

`embed_image_bytes` takes encoded images, and `embed_decoded_images` takes `image::DynamicImage`s.

### Image Embeddings

```rust
use fastembed::{ImageEmbedding, ImageInitOptions, ImageEmbeddingModel};

// With default options
let model = ImageEmbedding::try_new(Default::default())?;

// With custom options
let model = ImageEmbedding::try_new(
    ImageInitOptions::new(ImageEmbeddingModel::ClipVitB32).with_show_download_progress(true),
)?;

let images = vec!["tests/assets/image_0.png", "tests/assets/image_1.png"];

// Generate embeddings with the default batch size, 256
let embeddings = model.embed(images, None)?;

println!("Embeddings length: {}", embeddings.len()); // -> Embeddings length: 2
println!("Embedding dimension: {}", embeddings[0].len()); // -> Embedding dimension: 512
```

### Candidates Reranking

```rust
use fastembed::{TextRerank, RerankInitOptions, RerankerModel};

// With default options
let model = TextRerank::try_new(Default::default())?;

// With custom options
let model = TextRerank::try_new(
    RerankInitOptions::new(RerankerModel::BGERerankerBase).with_show_download_progress(true),
)?;

let documents = vec![
    "hi",
    "The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear, is a bear species endemic to China.",
    "panda is animal",
    "i dont know",
    "kind of mammal",
];

// Rerank with the default batch size, 256 and return document contents
let results = model.rerank("what is panda?", documents, true, None)?;
println!("Rerank result: {:?}", results);
```

### Sharing a model across threads

The ONNX models take `&self`, so one model can go in an `Arc` and serve many threads without a `Mutex`. By default calls take turns. `with_sessions(n)` lets `n` calls run in parallel, at the cost of `n` copies of the weights in memory.

```rust
use std::sync::Arc;
use fastembed::{TextEmbedding, TextInitOptions, EmbeddingModel};

let model = Arc::new(TextEmbedding::try_new(
    TextInitOptions::new(EmbeddingModel::BGESmallENV15).with_sessions(4),
)?);

let handles: Vec<_> = (0..4)
    .map(|i| {
        let model = Arc::clone(&model);
        std::thread::spawn(move || model.embed([format!("request {i}")], None))
    })
    .collect();
for handle in handles {
    handle.join().unwrap()?;
}
```

In async code, run `embed` with `tokio::task::spawn_blocking` (or your runtime's equivalent). It is CPU-bound, so calling it directly stalls the other tasks on that worker thread:

```rust
let model = Arc::clone(&model);
let embeddings = tokio::task::spawn_blocking(move || model.embed(texts, None)).await??;
```

### OpenAI-compatible server

[examples/openai-server](examples/openai-server) serves a model at `/v1/embeddings` in the format of OpenAI's embeddings API, so OpenAI clients and tools that take a base URL can get vectors from it. `--model` takes a model name from this crate or a Hugging Face Hub id. `--reranker` adds a `/v1/rerank` endpoint in the format Cohere and Jina use:

```bash
cd examples/openai-server
cargo run --release -- --model BGESmallENV15 --reranker BAAI/bge-reranker-base --address 127.0.0.1:8080
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
vectors = client.embeddings.create(model="bge-small", input=["hello world"])
```

```bash
curl http://127.0.0.1:8080/v1/rerank -H "content-type: application/json" \
  -d '{"query": "what is a panda?", "documents": ["hi", "The giant panda is a bear."], "top_n": 1}'
```

The server embeds text, not token ids, and refuses a text longer than the model's `max_length` instead of truncating it. Rerank scores each query and document pair up to the reranker's `max_length` (512 tokens by default) and ignores the rest. Past 64 requests in flight, it answers with a 503, and it drops a request whose body takes more than 10 seconds to arrive. LangChain's `OpenAIEmbeddings` sends token ids unless you pass `check_embedding_ctx_length=False`.

### Any Sentence Transformers Model on the Hub

`TextEmbedding::from_hf` loads a model that the lists above don't have, from its repo on the Hugging Face Hub, as long as the repo has an ONNX export at `onnx/model.onnx` or `model.onnx`. It takes the pooling, max length and prompts from the repo's sentence-transformers config, so `query_embed` adds the query prompt that the model expects:

```rust
use fastembed::TextEmbedding;

let model = TextEmbedding::from_hf("Snowflake/snowflake-arctic-embed-xs", Default::default())?;
let query = model.query_embed(["what is a vector database?"], None)?;
```

`from_hf` loads the repo's `main` branch. To load a commit you checked, so that the files can't change under you, pass an `HfModel`. For a repo without `1_Pooling/config.json`, give it the pooling from the model card too:

```rust
use fastembed::{HfModel, Pooling, TextEmbedding};

let model = TextEmbedding::from_hf(
    HfModel::new("Snowflake/snowflake-arctic-embed-xs")
        .with_revision("d8c86521100d3556476a063fc2342036d45c106f")
        .with_pooling(Pooling::Cls),
    Default::default(),
)?;
```

Dense layers after pooling, such as the ones of LaBSE and distiluse-base-multilingual-cased, run from the repo's `2_Dense` weights.

`TextRerank::from_hf` does the same for a cross-encoder, and also takes an `HfModel`:

```rust
use fastembed::TextRerank;

let model = TextRerank::from_hf("cross-encoder/ms-marco-MiniLM-L6-v2", Default::default())?;
let results = model.rerank("what is panda?", ["panda is an animal", "i dont know"], true, None)?;
```

### Locally Available Models

To run a model that is not in the lists above, such as your own fine-tune, export it to ONNX (for example with `optimum-cli export onnx --model <repo> <dir>`) and load it with `try_new_from_user_defined`. `TokenizerFiles::from_dir` reads the tokenizer files from that directory:

```rust
use fastembed::{Pooling, TextEmbedding, TokenizerFiles, UserDefinedEmbeddingModel};

let dir = std::path::Path::new("my-model");
let model = UserDefinedEmbeddingModel::new(
    std::fs::read(dir.join("model.onnx"))?,
    TokenizerFiles::from_dir(dir)?,
)
.with_pooling(Pooling::Mean);
let model = TextEmbedding::try_new_from_user_defined(model, Default::default())?;
```

Use the pooling from the model card. The user-defined models of `TextRerank`, `SparseTextEmbedding` and `Bgem3Embedding` take `TokenizerFiles` too.

### Similarity Search

Helpers in the [`similarity`](https://docs.rs/fastembed/latest/fastembed/similarity/) module score and rank the vectors `embed` returns, so a quick in-memory search needs no extra crate:

```rust
use fastembed::similarity::{cosine_similarity, top_k};

// `embeddings` is the Vec<Embedding> from model.embed(...)
let query = &embeddings[0];

// Score two vectors directly ([-1.0, 1.0], higher = closer)
let score = cosine_similarity(query, &embeddings[1]);

// Or rank the corpus: (index, score) pairs, best first
let hits = top_k(query, &embeddings, 5);
println!("Closest: {:?}", hits);
```

For larger corpora or persistence, push the vectors to a vector search engine (e.g. [Qdrant](https://qdrant.tech/)) and query there.

### Inference-free Sparse Embeddings

```rust
use fastembed::{SparseInitOptions, SparseModel, SparseTextEmbedding};

let model = SparseTextEmbedding::try_new(
    SparseInitOptions::new(SparseModel::OpenSearchNeuralSparseDocV3Gte).with_max_length(8192),
)?;

//  This model emits one score per vocabulary entry per token.
// So keep the batch size small.
let documents = model.embed(vec!["Hello World"], Some(4))?;

// Queries are from the tokenizer and a precomputed IDF table alone, without any inference.
let queries = model.query_embed(vec!["Hello World"])?;
```

### Qwen3 Embeddings

Qwen3 embedding models are available behind the `qwen3` feature flag (candle backend).

On CPU, Qwen3-Embedding-0.6B runs faster as the ONNX model `EmbeddingModel::Qwen3Embedding06B`, which gives the same vectors for the same text and needs no feature flag. Its `query_embed` adds the query instruction itself, so pass queries without it. The candle models are for GPUs, and for the 4B, 8B and VL checkpoints.

```toml
[dependencies]
fastembed = { version = "9", features = ["qwen3"] }
```

```rust
use fastembed::{DType, Device, Qwen3TextEmbedding};

let device = Device::Cpu;
let model = Qwen3TextEmbedding::from_hf(
    "Qwen/Qwen3-Embedding-0.6B",
    &device,
    DType::F32,
    512,
)?;

// Text-only usage with the Qwen3-VL embedding checkpoint is also supported. `embed` runs each
// text as given, and `Qwen3VLEmbedding::embed_texts` adds the prompt of the model card.
// let model = Qwen3TextEmbedding::from_hf("Qwen/Qwen3-VL-Embedding-2B", &device, DType::F32, 512)?;

// A query carries its task instruction, and a document goes in as it is.
let embeddings = model.embed(&[
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:What is the capital of China?",
    "The capital of China is Beijing.",
])?;
println!("Embeddings length: {}", embeddings.len());
```

For multimodal text/image usage with `Qwen/Qwen3-VL-Embedding-2B`:

```rust
use fastembed::{DType, Device, Qwen3VLEmbedding};

let device = Device::Cpu;
let model = Qwen3VLEmbedding::from_hf(
    "Qwen/Qwen3-VL-Embedding-2B",
    &device,
    DType::F32,
    2048,
)?;

let image_embeddings = model.embed_images(&["tests/assets/image_0.png", "tests/assets/image_1.png"])?;
let text_embeddings = model.embed_texts(&["blue cat", "red cat"])?;

println!("Image embeddings: {}", image_embeddings.len());
println!("Text embeddings: {}", text_embeddings.len());
```

Quantized GGUF files (for example from `Qwen/Qwen3-Embedding-4B-GGUF` or `Qwen/Qwen3-Embedding-8B-GGUF`) load with the same `qwen3` feature. The weights stay quantized in memory, and the tokenizer comes from the original model's repo:

```rust
use fastembed::{Device, Qwen3TextEmbedding};

let device = Device::Cpu;
let model = Qwen3TextEmbedding::from_hf_gguf(
    "Qwen/Qwen3-Embedding-4B-GGUF",
    "Qwen3-Embedding-4B-Q8_0.gguf",
    "Qwen/Qwen3-Embedding-4B",
    &device,
    512,
)?;

// A query carries its task instruction, and a document goes in as it is.
let embeddings = model.embed(&[
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:What is the capital of China?",
    "The capital of China is Beijing.",
])?;
println!("Embeddings length: {}", embeddings.len());
```

### Qwen3 and Jina v3 Rerankers

Two rerankers built on Qwen3 load with the `qwen3` feature. `Qwen3Reranker` scores each document on its own, as the probability that it answers the query. `JinaRerankerV3` reads the query and the documents in one prompt and scores each document from -1 to 1.

```rust
use fastembed::{DType, Device, JinaRerankerV3, Qwen3Reranker};

let documents = ["The capital of China is Beijing.", "Gravity pulls two bodies together."];

// The last argument caps the tokens of one query and document pair.
let qwen = Qwen3Reranker::from_hf("Qwen/Qwen3-Reranker-0.6B", &Device::Cpu, DType::F32, 8192)?;
// `None` uses the model card's default instruction.
let scores = qwen.score(None, "What is the capital of China?", &documents)?;

// The last argument is about how many tokens one pass through the model takes. More documents
// than fit go in further passes. Queries are cut at 512 tokens and documents at 2048.
let jina = JinaRerankerV3::from_hf("jinaai/jina-reranker-v3", &Device::Cpu, DType::F32, 4096)?;
let scores = jina.score("What is the capital of China?", &documents)?;
```

Both are 0.6B-parameter models, far slower on a CPU than the ONNX rerankers above, so they suit a GPU or a short list of candidates. The memory of one pass of `JinaRerankerV3` grows with the square of its length. The model reads up to 131072 tokens in a pass, so raise the cap where the memory allows.

### Nomic Embed Text v2 MoE

The [nomic-embed-text-v2-moe](https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe) model is available behind the `nomic-v2-moe` feature flag (candle backend). It is the first general-purpose MoE embedding model, and supports 100+ languages.

```toml
[dependencies]
fastembed = { version = "9", features = ["nomic-v2-moe"] }
```

```rust
use fastembed::{DType, Device, NomicV2MoeTextEmbedding};

let device = Device::Cpu;
let model = NomicV2MoeTextEmbedding::from_hf(
    "nomic-ai/nomic-embed-text-v2-moe",
    &device,
    DType::F32,
    512,
)?;

let embeddings = model.embed(&["search_query: ...", "search_document: ..."])?;
println!("Embeddings length: {}", embeddings.len());
```

### BERT Embeddings

BERT-family encoders are available behind the `bert-text` feature flag (candle backend). `BertTextEmbedding` uses CLS pooling and returns L2-normalized vectors. It expects the BERT tensor layout (unprefixed or `bert.`-prefixed) and GELU activation; [`mixedbread-ai/mxbai-embed-large-v1`](https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1) is the tested checkpoint.

```toml
[dependencies]
fastembed = { version = "9", features = ["bert-text"] }
```

```rust
use fastembed::{BertTextEmbedding, DType, Device};

let device = Device::Cpu;
let model = BertTextEmbedding::from_hf(
    "mixedbread-ai/mxbai-embed-large-v1",
    &device,
    DType::F32, // this checkpoint's LayerNorm is not f16-safe
    512,        // truncate inputs longer than this many tokens
)?;

let embeddings = model.embed(&[
    "What is the capital of France?",
    "Paris is the capital of France.",
])?;
println!("Embeddings length: {}", embeddings.len());
println!("Dimensions: {}", embeddings[0].len());
```

On Apple silicon, enable `metal` instead (it enables `bert-text`) and pass `&Device::new_metal(0)?`. On NVIDIA GPUs enable `cuda` and pass `&Device::new_cuda(0)?`. The Metal build runs attention through candle's fused SDPA kernel and fuses the projection bias, residual, LayerNorm and GELU epilogues. CUDA and CPU use plain tensor attention.

### EmbeddingGemma 2

[google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) is available behind the `embeddinggemma-2` feature flag (candle backend). `EmbeddingGemma2TextEmbedding` returns mean-pooled, L2-normalized 768-dim vectors.

```toml
[dependencies]
fastembed = { version = "9", features = ["embeddinggemma-2"] }
```

```rust
use fastembed::{DType, Device, EmbeddingGemma2TextEmbedding};

let model = EmbeddingGemma2TextEmbedding::from_hf(
    "google/embeddinggemma-2",
    &Device::Cpu,
    DType::BF16, // BF16 or F32: activations overflow float16
    8192,        // max_length, 1..=8192
)?;

let embeddings = model.embed(&["Hello, world!", "I am a rust programmer now"])?;

// Task prompts from the repo's config_sentence_transformers.json.
let query = model.embed_with_prompt(&["What causes the northern lights?"], Some("SearchQuery"))?;
let doc = model.embed_with_prompt(&["The northern lights are caused by charged particles from the sun."], Some("Document"))?;
```

`embed` uses no prompt, and an unknown prompt name is an error. `with_output_dim(dim)` shortens the vectors (Matryoshka): any `dim` in `128..=768` works, and the model card benchmarks 768, 512, 256 and 128.

On Apple silicon, enable `metal` instead (it enables `embeddinggemma-2`) and pass `&Device::new_metal(0)?`.

### Switching between models

`TextEmbedding`, `StaticEmbedding`, `Qwen3TextEmbedding`, `NomicV2MoeTextEmbedding`, `BertTextEmbedding` and `EmbeddingGemma2TextEmbedding` all implement `Embed`, so code written against it works with any of them.

```rust
use fastembed::{DType, Device, Embed, Qwen3TextEmbedding, Result, TextEmbedding};

fn index(model: &mut impl Embed, docs: &[&str]) -> Result<Vec<Vec<f32>>> {
    model.embed_batch(docs, Some(32))
}

let mut onnx = TextEmbedding::try_new(Default::default())?;
let mut candle = Qwen3TextEmbedding::from_hf("Qwen/Qwen3-Embedding-0.6B", &Device::Cpu, DType::F32, 512)?;
index(&mut onnx, &["Hello, World!"])?;
index(&mut candle, &["Hello, World!"])?;
```

`embed_batch` adds no prompt; put any query instruction in the text. `Box<dyn Embed>` also works.

`TextRerank`, `Qwen3Reranker` and `JinaRerankerV3` implement `Rerank` the same way. `rerank_scores` gives a score for each document in their order, higher for more relevant, on the model's own scale:

```rust
use fastembed::{Rerank, Result};

fn best<'a>(model: &impl Rerank, query: &str, docs: &[&'a str]) -> Result<Option<&'a str>> {
    let scores = model.rerank_scores(query, docs)?;
    let top = (0..docs.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    Ok(top.map(|i| docs[i]))
}
```

### BGE-M3 Joint Embeddings

BGE-M3 gives dense, sparse and ColBERT embeddings from one forward pass.

```rust
use fastembed::{Bgem3Embedding, Bgem3InitOptions, Bgem3Model};

// With default options
let model = Bgem3Embedding::try_new(Default::default())?;

// With custom options (supporting custom max length up to 8192 tokens)
let model = Bgem3Embedding::try_new(
    Bgem3InitOptions::new(Bgem3Model::BGEM3Q)
        .with_max_length(1024)
        .with_show_download_progress(true),
)?;

let documents = vec![
    "Hello, World!",
    "This is an example passage.",
    "fastembed-rs is licensed under Apache 2.0",
    "i dont know"
];

// Generate all three representations in a single forward pass
let output = model.embed(documents, None)?;

println!("Dense dimension: {}", output.dense[0].len()); // -> Dense dimension: 1024

let sparse_emb = &output.sparse[0];
println!("Sparse non-zero tokens: {}", sparse_emb.indices.len());

println!("ColBERT token count: {}", output.colbert[0].len());
```

`Bgem3Model::BGEM3Q` is dynamically quantized, so the vectors of a text vary slightly with the other texts in its batch.

## Model cache

Models download on first use, then load from the cache with no network.

- `FASTEMBED_CACHE_DIR`: the cache location (default: `.fastembed_cache`). `TextInitOptions::with_cache_dir` overrides this for the model.
- `HF_HOME`: if set, models are cached directly in this directory, ahead of the settings above.
- `HF_ENDPOINT`: the base URL of a Hugging Face mirror, for restricted networks.
- `HF_TOKEN`: a Hugging Face access token, for gated repositories and higher rate limits. Without it, the token saved by `huggingface-cli login` is used when present.

### Using the ONNX Runtime from Microsoft

By default, `ort` downloads a prebuilt ONNX Runtime and links it statically. With the same ONNX Runtime version (1.31), Microsoft's own build can run faster on CPU, for single short texts and for batches on large models such as jina-embeddings-v3, so it is worth measuring on your hardware.

To use it, turn off the default features, enable `ort-load-dynamic`, and point `ORT_DYLIB_PATH` at `libonnxruntime.so` (`.dylib` on macOS, `.dll` on Windows) from a [release](https://github.com/microsoft/onnxruntime/releases). Versions 1.31 and 1.32 both work:

```toml
[dependencies]
fastembed = { version = "9", default-features = false, features = ["ort-load-dynamic", "hf-hub-rustls-tls", "image-models", "onig"] }
```

```bash
ORT_DYLIB_PATH=/path/to/onnxruntime-linux-x64-1.31.1/lib/libonnxruntime.so cargo run --release
```

### DirectML (Windows)

To run models on a GPU via DirectML on Windows, enable the `directml` feature:

```toml
[dependencies]
fastembed = { version = "9", features = ["directml"] }
# The ort version that fastembed uses, for the execution provider.
ort = "=2.0.0-rc.15"
```

Then pass a DirectML execution provider when initializing a model:

```rust
use fastembed::{TextEmbedding, TextInitOptions, EmbeddingModel};
use ort::ep::DirectML;

let model = TextEmbedding::try_new(
    TextInitOptions::new(EmbeddingModel::AllMiniLML6V2)
        .with_execution_providers(vec![DirectML::default().into()]),
)?;
```

When DirectML is detected, fastembed automatically disables memory pattern optimization and parallel execution on the ONNX Runtime session, as required by the DirectML execution provider.

### Automatic device selection

When no execution provider is registered, ort enables ONNX Runtime's automatic device selection with `AutoDevicePolicy::MaxEfficiency`, which registers CoreML on macOS. Registering `ort::ep::CPU` does not prevent this, because the CPU provider is built in and registers nothing. Set a policy to control the selection:

```rust
use fastembed::{AutoDevicePolicy, EmbeddingModel, TextEmbedding, TextInitOptions};

let model = TextEmbedding::try_new(
    TextInitOptions::new(EmbeddingModel::AllMiniLML6V2)
        .with_auto_device(AutoDevicePolicy::PreferCPU),
)?;
```

`AutoDevicePolicy::PreferCPU` selects a CPU device, which in a standard ONNX Runtime build is the built-in CPU execution provider.

## Error handling

The ONNX models return [`fastembed::Error`](https://docs.rs/fastembed/latest/fastembed/enum.Error.html), re-exported from the crate root. It is `#[non_exhaustive]`, so a minor release can add variants without breaking your `match` arms. The candle models return `candle_core::Error`, which converts into `fastembed::Error` with `?`.

```rust
use fastembed::{Error, Result, TextEmbedding};

fn load() -> Result<TextEmbedding> {
    let model = TextEmbedding::try_new(Default::default())?;
    Ok(model)
    // ...
}
```

To handle an error, match on the variant that applies:

```rust
use fastembed::{Error, TextEmbedding, TextInitOptions, EmbeddingModel};

match TextEmbedding::try_new(TextInitOptions::new(EmbeddingModel::AllMiniLML6V2)) {
    Ok(model) => { /* ... */ }
    Err(Error::ModelRetrieval { repo, file, source, .. }) => {
        eprintln!("could not fetch {file} from {repo}: {source}");
    }
    /*
    ...
    */
    Err(Error::Ort(err)) => {
        eprintln!("ONNX runtime error: {err}");
    }
    Err(e) => eprintln!("{e}"),
}
```

## LICENSE

[Apache 2.0](https://github.com/Anush008/fastembed-rs/blob/main/LICENSE)
