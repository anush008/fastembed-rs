use std::{collections::HashMap, convert::TryFrom, fmt::Display, str::FromStr, sync::OnceLock};

use super::{model_info::ModelInfo, ModelTrait};

const BGE_QUERY: &str = "Represent this sentence for searching relevant passages: ";
/// The web search instruction of the Qwen3-Embedding model card.
const QWEN3_QUERY: &str =
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:";
/// The repository code search instruction of the papr-embed-code model card.
const PAPR_CODE_QUERY: &str = "Instruct: Given a code search query about a repository, retrieve the source code file that must be read or edited\nQuery:";
/// The `s2p_query` prompt of stella_en_400M_v5.
const STELLA_QUERY: &str =
    "Instruct: Given a web search query, retrieve relevant passages that answer the query.\nQuery: ";
const BGE_ZH_QUERY: &str = "为这个句子生成表示以用于检索相关文章：";

/// Lazy static list of all available models.
static MODEL_MAP: OnceLock<HashMap<EmbeddingModel, ModelInfo<EmbeddingModel>>> = OnceLock::new();

#[derive(Default, Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EmbeddingModel {
    /// sentence-transformers/all-MiniLM-L6-v2
    AllMiniLML6V2,
    /// Quantized sentence-transformers/all-MiniLM-L6-v2
    AllMiniLML6V2Q,
    /// sentence-transformers/all-MiniLM-L12-v2
    AllMiniLML12V2,
    /// Quantized sentence-transformers/all-MiniLM-L12-v2
    AllMiniLML12V2Q,
    /// sentence-transformers/all-mpnet-base-v2
    AllMpnetBaseV2,
    /// BAAI/bge-base-en-v1.5
    BGEBaseENV15,
    /// Half-precision (fp16) BAAI/bge-base-en-v1.5
    ///
    /// Half the download, but slower than the full model on most CPUs.
    BGEBaseENV15Q,
    /// BAAI/bge-large-en-v1.5
    BGELargeENV15,
    /// Half-precision (fp16) BAAI/bge-large-en-v1.5
    ///
    /// Half the download, but slower than the full model on most CPUs.
    BGELargeENV15Q,
    /// BAAI/bge-small-en-v1.5 - Default
    #[default]
    BGESmallENV15,
    /// Half-precision (fp16) BAAI/bge-small-en-v1.5
    ///
    /// Half the download, but slower than the full model on most CPUs.
    BGESmallENV15Q,
    /// nomic-ai/nomic-embed-text-v1
    NomicEmbedTextV1,
    /// nomic-ai/nomic-embed-text-v1.5
    NomicEmbedTextV15,
    /// Quantized v1.5 nomic-ai/nomic-embed-text-v1.5
    NomicEmbedTextV15Q,
    /// sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
    ParaphraseMLMiniLML12V2,
    /// Half-precision (fp16) sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
    ///
    /// Half the download, but slower than the full model on most CPUs.
    ParaphraseMLMiniLML12V2Q,
    /// sentence-transformers/paraphrase-multilingual-mpnet-base-v2
    ParaphraseMLMpnetBaseV2,
    /// BAAI/bge-small-zh-v1.5
    BGESmallZHV15,
    /// BAAI/bge-large-zh-v1.5
    BGELargeZHV15,
    /// BAAI/bge-m3
    BGEM3,
    /// lightonai/modernbert-embed-large
    ModernBertEmbedLarge,
    /// intfloat/multilingual-e5-small
    MultilingualE5Small,
    /// intfloat/multilingual-e5-base
    MultilingualE5Base,
    /// intfloat/multilingual-e5-large
    MultilingualE5Large,
    /// mixedbread-ai/mxbai-embed-large-v1
    MxbaiEmbedLargeV1,
    /// Quantized mixedbread-ai/mxbai-embed-large-v1
    MxbaiEmbedLargeV1Q,
    /// Alibaba-NLP/gte-base-en-v1.5
    GTEBaseENV15,
    /// Quantized Alibaba-NLP/gte-base-en-v1.5
    GTEBaseENV15Q,
    /// Alibaba-NLP/gte-large-en-v1.5
    GTELargeENV15,
    /// Quantized Alibaba-NLP/gte-large-en-v1.5
    GTELargeENV15Q,
    /// onnx-community/gte-multilingual-base, an ONNX export of Alibaba-NLP/gte-multilingual-base
    GTEMultilingualBase,
    /// Snowflake/snowflake-arctic-embed-l-v2.0
    SnowflakeArcticEmbedLV2,
    /// intfloat/e5-small-v2
    E5SmallV2,
    /// intfloat/e5-base-v2
    E5BaseV2,
    /// intfloat/e5-large-v2
    E5LargeV2,
    /// intfloat/multilingual-e5-large-instruct
    MultilingualE5LargeInstruct,
    /// thenlper/gte-small
    GTESmall,
    /// WhereIsAI/UAE-Large-V1
    UAELargeV1,
    /// sentence-transformers/paraphrase-MiniLM-L3-v2
    ParaphraseMiniLML3V2,
    /// sentence-transformers/paraphrase-MiniLM-L6-v2
    ParaphraseMiniLML6V2,
    /// sentence-transformers/paraphrase-mpnet-base-v2
    ParaphraseMpnetBaseV2,
    /// sentence-transformers/multi-qa-MiniLM-L6-cos-v1
    MultiQAMiniLML6CosV1,
    /// sentence-transformers/all-distilroberta-v1
    AllDistilrobertaV1,
    /// sentence-transformers/all-roberta-large-v1
    AllRobertaLargeV1,
    /// sentence-transformers/msmarco-distilbert-base-tas-b
    MsMarcoDistilbertBaseTasB,
    /// Snowflake/snowflake-arctic-embed-m-v2.0
    SnowflakeArcticEmbedMV2,
    /// Qdrant/clip-ViT-B-32-text
    ClipVitB32,
    /// google/siglip2-base-patch16-224, pairs with `ImageEmbeddingModel::SigLIP2Base`
    SigLIP2Base,
    /// jinaai/jina-clip-v1, pairs with `ImageEmbeddingModel::JinaClipV1`
    JinaClipV1,
    /// jinaai/jina-embeddings-v2-base-code
    JinaEmbeddingsV2BaseCode,
    /// jinaai/jina-embeddings-v2-base-en
    JinaEmbeddingsV2BaseEN,
    /// jinaai/jina-embeddings-v2-small-en
    JinaEmbeddingsV2SmallEN,
    /// jinaai/jina-embeddings-v2-base-de
    JinaEmbeddingsV2BaseDE,
    /// jinaai/jina-embeddings-v2-base-zh
    JinaEmbeddingsV2BaseZH,
    /// jinaai/jina-embeddings-v2-base-es
    JinaEmbeddingsV2BaseES,
    /// jinaai/jina-embeddings-v3
    JinaEmbeddingsV3,
    /// Qwen/Qwen3-Embedding-0.6B
    Qwen3Embedding06B,
    /// Qwen/Qwen3-Embedding-0.6B with int8 weights
    Qwen3Embedding06BQ,
    /// papr-ai/papr-embed-code-1-0.6b
    PaprEmbedCode06B,
    /// papr-ai/papr-embed-code-1-0.6b with int8 weights
    PaprEmbedCode06BQ,
    /// NovaSearch/stella_en_400M_v5, the document side, from Qdrant/stella-en-400M-v5-doc-onnx
    StellaEN400MV5,
    /// Qdrant/constella-nano, a small query encoder for documents embedded with `StellaEN400MV5`
    ConstellaNano,
    /// thenlper/gte-base
    GTEBase,
    /// thenlper/gte-large
    GTELarge,
    /// Qdrant/polaris-embed-base-en-v1
    PolarisEmbedBaseENV1,
    /// Quantized Qdrant/polaris-embed-base-en-v1
    PolarisEmbedBaseENV1Q,
    /// ibm-granite/granite-embedding-small-english-r2
    GraniteEmbeddingSmallENR2,
    /// onnx-community/embeddinggemma-300m-ONNX
    EmbeddingGemma300M,
    /// Quantized (4-bit) onnx-community/embeddinggemma-300m-ONNX
    EmbeddingGemma300MQ4,
    /// Quantized onnx-community/embeddinggemma-300m-ONNX
    EmbeddingGemma300MQ,
    /// snowflake/snowflake-arctic-embed-xs
    SnowflakeArcticEmbedXS,
    /// Quantized snowflake/snowflake-arctic-embed-xs
    SnowflakeArcticEmbedXSQ,
    /// snowflake/snowflake-arctic-embed-s
    SnowflakeArcticEmbedS,
    /// Quantized snowflake/snowflake-arctic-embed-s
    SnowflakeArcticEmbedSQ,
    /// snowflake/snowflake-arctic-embed-m
    SnowflakeArcticEmbedM,
    /// Quantized snowflake/snowflake-arctic-embed-m
    SnowflakeArcticEmbedMQ,
    /// snowflake/snowflake-arctic-embed-m-long
    SnowflakeArcticEmbedMLong,
    /// Quantized snowflake/snowflake-arctic-embed-m-long
    SnowflakeArcticEmbedMLongQ,
    /// snowflake/snowflake-arctic-embed-l
    SnowflakeArcticEmbedL,
    /// Quantized snowflake/snowflake-arctic-embed-l
    SnowflakeArcticEmbedLQ,
}

/// Get a list of all available models, in the order of this table.
pub fn models_list() -> Vec<ModelInfo<EmbeddingModel>> {
    vec![
        ModelInfo {
            model: EmbeddingModel::AllMiniLML6V2,
            dim: 384,
            description: String::from("Sentence Transformer model, MiniLM-L6-v2"),
            model_code: String::from("Qdrant/all-MiniLM-L6-v2-onnx"),
            model_file: String::from("model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::AllMiniLML6V2Q,
            dim: 384,
            description: String::from("Quantized Sentence Transformer model, MiniLM-L6-v2"),
            model_code: String::from("Xenova/all-MiniLM-L6-v2"),
            model_file: String::from("onnx/model_quantized.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::AllMiniLML12V2,
            dim: 384,
            description: String::from("Sentence Transformer model, MiniLM-L12-v2"),
            model_code: String::from("Xenova/all-MiniLM-L12-v2"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::AllMiniLML12V2Q,
            dim: 384,
            description: String::from("Quantized Sentence Transformer model, MiniLM-L12-v2"),
            model_code: String::from("Xenova/all-MiniLM-L12-v2"),
            model_file: String::from("onnx/model_quantized.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::AllMpnetBaseV2,
            dim: 768,
            description: String::from("Sentence Transformer model, mpnet-base-v2"),
            model_code: String::from("Xenova/all-mpnet-base-v2"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::BGEBaseENV15,
            dim: 768,
            description: String::from("v1.5 release of the base English model"),
            model_code: String::from("Xenova/bge-base-en-v1.5"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::BGEBaseENV15Q,
            dim: 768,
            description: String::from(
                "Half-precision (fp16) v1.5 release of the base English model",
            ),
            model_code: String::from("Qdrant/bge-base-en-v1.5-onnx-Q"),
            model_file: String::from("model_optimized.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::BGELargeENV15,
            dim: 1024,
            description: String::from("v1.5 release of the large English model"),
            model_code: String::from("Xenova/bge-large-en-v1.5"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::BGELargeENV15Q,
            dim: 1024,
            description: String::from(
                "Half-precision (fp16) v1.5 release of the large English model",
            ),
            model_code: String::from("Qdrant/bge-large-en-v1.5-onnx-Q"),
            model_file: String::from("model_optimized.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::BGESmallENV15,
            dim: 384,
            description: String::from("v1.5 release of the fast and default English model"),
            model_code: String::from("Xenova/bge-small-en-v1.5"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::BGESmallENV15Q,
            dim: 384,
            description: String::from(
                "Half-precision (fp16) v1.5 release of the fast and default English model",
            ),
            model_code: String::from("Qdrant/bge-small-en-v1.5-onnx-Q"),
            model_file: String::from("model_optimized.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::NomicEmbedTextV1,
            dim: 768,
            description: String::from("8192 context length english model"),
            model_code: String::from("nomic-ai/nomic-embed-text-v1"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from("search_query: ")),
            passage_prompt: Some(String::from("search_document: ")),
        },
        ModelInfo {
            model: EmbeddingModel::NomicEmbedTextV15,
            dim: 768,
            description: String::from("v1.5 release of the 8192 context length english model"),
            model_code: String::from("nomic-ai/nomic-embed-text-v1.5"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from("search_query: ")),
            passage_prompt: Some(String::from("search_document: ")),
        },
        ModelInfo {
            model: EmbeddingModel::NomicEmbedTextV15Q,
            dim: 768,
            description: String::from(
                "Quantized v1.5 release of the 8192 context length english model",
            ),
            model_code: String::from("nomic-ai/nomic-embed-text-v1.5"),
            model_file: String::from("onnx/model_quantized.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from("search_query: ")),
            passage_prompt: Some(String::from("search_document: ")),
        },
        ModelInfo {
            model: EmbeddingModel::ParaphraseMLMiniLML12V2Q,
            dim: 384,
            description: String::from("Half-precision (fp16) multi-lingual model"),
            model_code: String::from("Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q"),
            model_file: String::from("model_optimized.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::ParaphraseMLMiniLML12V2,
            dim: 384,
            description: String::from("Multi-lingual model"),
            model_code: String::from("Xenova/paraphrase-multilingual-MiniLM-L12-v2"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::ParaphraseMLMpnetBaseV2,
            dim: 768,
            description: String::from(
                "Sentence-transformers model for tasks like clustering or semantic search",
            ),
            model_code: String::from("Xenova/paraphrase-multilingual-mpnet-base-v2"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::BGESmallZHV15,
            dim: 512,
            description: String::from("v1.5 release of the small Chinese model"),
            model_code: String::from("Xenova/bge-small-zh-v1.5"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_ZH_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::BGELargeZHV15,
            dim: 1024,
            description: String::from("v1.5 release of the large Chinese model"),
            model_code: String::from("Xenova/bge-large-zh-v1.5"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_ZH_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::BGEM3,
            dim: 1024,
            description: String::from(
                "Multilingual M3 model with 8192 context length, supports 100+ languages",
            ),
            model_code: String::from("BAAI/bge-m3"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec![
                "onnx/model.onnx_data".to_string(),
                "onnx/Constant_7_attr__value".to_string(),
            ],
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::ModernBertEmbedLarge,
            dim: 1024,
            description: String::from("Large model of ModernBert Text Embeddings"),
            model_code: String::from("lightonai/modernbert-embed-large"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from("search_query: ")),
            passage_prompt: Some(String::from("search_document: ")),
        },
        ModelInfo {
            model: EmbeddingModel::MultilingualE5Small,
            dim: 384,
            description: String::from("Small model of multilingual E5 Text Embeddings"),
            model_code: String::from("intfloat/multilingual-e5-small"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from("query: ")),
            passage_prompt: Some(String::from("passage: ")),
        },
        ModelInfo {
            model: EmbeddingModel::MultilingualE5Base,
            dim: 768,
            description: String::from("Base model of multilingual E5 Text Embeddings"),
            model_code: String::from("intfloat/multilingual-e5-base"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from("query: ")),
            passage_prompt: Some(String::from("passage: ")),
        },
        ModelInfo {
            model: EmbeddingModel::MultilingualE5Large,
            dim: 1024,
            description: String::from("Large model of multilingual E5 Text Embeddings"),
            model_code: String::from("Qdrant/multilingual-e5-large-onnx"),
            model_file: String::from("model.onnx"),
            additional_files: vec!["model.onnx_data".to_string()],
            output_key: None,
            query_prompt: Some(String::from("query: ")),
            passage_prompt: Some(String::from("passage: ")),
        },
        ModelInfo {
            model: EmbeddingModel::MxbaiEmbedLargeV1,
            dim: 1024,
            description: String::from("Large English embedding model from Mixedbread"),
            model_code: String::from("mixedbread-ai/mxbai-embed-large-v1"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::MxbaiEmbedLargeV1Q,
            dim: 1024,
            description: String::from("Quantized Large English embedding model from Mixedbread"),
            model_code: String::from("mixedbread-ai/mxbai-embed-large-v1"),
            model_file: String::from("onnx/model_quantized.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::GTEMultilingualBase,
            dim: 768,
            description: String::from("Multilingual embedding model from Alibaba, 70+ languages"),
            model_code: String::from("onnx-community/gte-multilingual-base"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::SnowflakeArcticEmbedLV2,
            dim: 1024,
            description: String::from("Multilingual retrieval model from Snowflake, 74 languages"),
            model_code: String::from("Snowflake/snowflake-arctic-embed-l-v2.0"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec![String::from("onnx/model.onnx_data")],
            output_key: None,
            query_prompt: Some(String::from("query: ")),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::SnowflakeArcticEmbedMV2,
            dim: 768,
            description: String::from("Multilingual retrieval model from Snowflake, 74 languages"),
            model_code: String::from("Snowflake/snowflake-arctic-embed-m-v2.0"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from("query: ")),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::MsMarcoDistilbertBaseTasB,
            dim: 768,
            description: String::from("DistilBERT model trained on MS MARCO for passage retrieval"),
            model_code: String::from("sentence-transformers/msmarco-distilbert-base-tas-b"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::E5SmallV2,
            dim: 384,
            description: String::from("Small English E5 model"),
            model_code: String::from("intfloat/e5-small-v2"),
            model_file: String::from("model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from("query: ")),
            passage_prompt: Some(String::from("passage: ")),
        },
        ModelInfo {
            model: EmbeddingModel::E5BaseV2,
            dim: 768,
            description: String::from("Base English E5 model"),
            model_code: String::from("intfloat/e5-base-v2"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from("query: ")),
            passage_prompt: Some(String::from("passage: ")),
        },
        ModelInfo {
            model: EmbeddingModel::E5LargeV2,
            dim: 1024,
            description: String::from("Large English E5 model"),
            model_code: String::from("Xenova/e5-large-v2"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from("query: ")),
            passage_prompt: Some(String::from("passage: ")),
        },
        ModelInfo {
            model: EmbeddingModel::MultilingualE5LargeInstruct,
            dim: 1024,
            description: String::from("Multilingual E5 model trained with instructions"),
            model_code: String::from("intfloat/multilingual-e5-large-instruct"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec![String::from("onnx/model.onnx_data")],
            output_key: None,
            query_prompt: Some(String::from("Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ")),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::GTESmall,
            dim: 384,
            description: String::from("Small English GTE model"),
            model_code: String::from("thenlper/gte-small"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::UAELargeV1,
            dim: 1024,
            description: String::from("Universal AnglE embedding model"),
            model_code: String::from("WhereIsAI/UAE-Large-V1"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::ParaphraseMiniLML3V2,
            dim: 384,
            description: String::from("Smallest paraphrase MiniLM model"),
            model_code: String::from("sentence-transformers/paraphrase-MiniLM-L3-v2"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::ParaphraseMiniLML6V2,
            dim: 384,
            description: String::from("Small paraphrase MiniLM model"),
            model_code: String::from("sentence-transformers/paraphrase-MiniLM-L6-v2"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::ParaphraseMpnetBaseV2,
            dim: 768,
            description: String::from("English paraphrase MPNet model"),
            model_code: String::from("sentence-transformers/paraphrase-mpnet-base-v2"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::MultiQAMiniLML6CosV1,
            dim: 384,
            description: String::from("MiniLM model trained on question-answer pairs"),
            model_code: String::from("sentence-transformers/multi-qa-MiniLM-L6-cos-v1"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::AllDistilrobertaV1,
            dim: 768,
            description: String::from("Sentence Transformer model, DistilRoBERTa"),
            model_code: String::from("sentence-transformers/all-distilroberta-v1"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::AllRobertaLargeV1,
            dim: 1024,
            description: String::from("Sentence Transformer model, RoBERTa large"),
            model_code: String::from("sentence-transformers/all-roberta-large-v1"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::GTEBaseENV15,
            dim: 768,
            description: String::from("Base English embedding model from Alibaba"),
            model_code: String::from("Alibaba-NLP/gte-base-en-v1.5"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::GTEBaseENV15Q,
            dim: 768,
            description: String::from("Quantized base English embedding model from Alibaba"),
            model_code: String::from("Alibaba-NLP/gte-base-en-v1.5"),
            model_file: String::from("onnx/model_quantized.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::GTELargeENV15,
            dim: 1024,
            description: String::from("Large English embedding model from Alibaba"),
            model_code: String::from("Alibaba-NLP/gte-large-en-v1.5"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::GTELargeENV15Q,
            dim: 1024,
            description: String::from("Quantized large English embedding model from Alibaba"),
            model_code: String::from("Alibaba-NLP/gte-large-en-v1.5"),
            model_file: String::from("onnx/model_quantized.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::ClipVitB32,
            dim: 512,
            description: String::from("CLIP text encoder based on ViT-B/32"),
            model_code: String::from("Qdrant/clip-ViT-B-32-text"),
            model_file: String::from("model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::SigLIP2Base,
            dim: 768,
            description: String::from(
                "SigLIP 2 text encoder, multilingual, 64 tokens, pairs with ImageEmbeddingModel::SigLIP2Base",
            ),
            model_code: String::from("onnx-community/siglip2-base-patch16-224-ONNX"),
            model_file: String::from("onnx/text_model.onnx"),
            additional_files: Vec::new(),
            output_key: Some(crate::OutputKey::ByName("pooler_output")),
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::JinaClipV1,
            dim: 768,
            description: String::from(
                "Jina CLIP v1 text encoder, English, pairs with ImageEmbeddingModel::JinaClipV1",
            ),
            model_code: String::from("jinaai/jina-clip-v1"),
            model_file: String::from("onnx/text_model.onnx"),
            additional_files: Vec::new(),
            output_key: Some(crate::OutputKey::ByName("text_embeds")),
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::JinaEmbeddingsV2BaseCode,
            dim: 768,
            description: String::from("Jina embeddings v2 base code"),
            model_code: String::from("jinaai/jina-embeddings-v2-base-code"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::JinaEmbeddingsV2BaseEN,
            dim: 768,
            description: String::from("Jina embeddings v2 base English"),
            model_code: String::from("jinaai/jina-embeddings-v2-base-en"),
            model_file: String::from("model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::JinaEmbeddingsV2SmallEN,
            dim: 512,
            description: String::from("Jina embeddings v2 small English"),
            model_code: String::from("Xenova/jina-embeddings-v2-small-en"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::JinaEmbeddingsV2BaseDE,
            dim: 768,
            description: String::from("Jina embeddings v2 base German and English"),
            model_code: String::from("jinaai/jina-embeddings-v2-base-de"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::JinaEmbeddingsV2BaseZH,
            dim: 768,
            description: String::from("Jina embeddings v2 base Chinese and English"),
            model_code: String::from("jinaai/jina-embeddings-v2-base-zh"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::JinaEmbeddingsV2BaseES,
            dim: 768,
            description: String::from("Jina embeddings v2 base Spanish and English"),
            model_code: String::from("jinaai/jina-embeddings-v2-base-es"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::JinaEmbeddingsV3,
            dim: 1024,
            description: String::from(
                "Multilingual multi-task embeddings, 8192 tokens, see TextEmbedding::with_task",
            ),
            model_code: String::from("jinaai/jina-embeddings-v3"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec!["onnx/model.onnx_data".to_string()],
            output_key: Some(crate::OutputKey::ByName("text_embeds")),
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::Qwen3Embedding06B,
            dim: 1024,
            description: String::from("Multilingual embeddings from a 0.6B decoder, 32768 tokens"),
            model_code: String::from("Qdrant/Qwen3-Embedding-0.6B-onnx"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec!["onnx/model.onnx_data".to_string()],
            output_key: None,
            query_prompt: Some(String::from(QWEN3_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::Qwen3Embedding06BQ,
            dim: 1024,
            description: String::from(
                "Qwen3-Embedding-0.6B with int8 weights, half the size of the full model",
            ),
            model_code: String::from("Qdrant/Qwen3-Embedding-0.6B-onnx"),
            model_file: String::from("onnx/model_quantized.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(QWEN3_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::PaprEmbedCode06B,
            dim: 1024,
            description: String::from(
                "Code search embeddings, Qwen3-Embedding-0.6B tuned on code retrieval, 8192 tokens",
            ),
            model_code: String::from("papr-ai/papr-embed-code-1-0.6b"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec!["onnx/model.onnx_data".to_string()],
            output_key: None,
            query_prompt: Some(String::from(PAPR_CODE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::PaprEmbedCode06BQ,
            dim: 1024,
            description: String::from(
                "papr-embed-code-1-0.6b with int8 weights, half the size of the full model",
            ),
            model_code: String::from("papr-ai/papr-embed-code-1-0.6b"),
            model_file: String::from("onnx/model_quantized.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(PAPR_CODE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::StellaEN400MV5,
            dim: 1024,
            description: String::from(
                "English retrieval embeddings, 512 tokens. Queries can also use the much faster \
                 ConstellaNano or StaticModel::ConstellaZero",
            ),
            model_code: String::from("Qdrant/stella-en-400M-v5-doc-onnx"),
            model_file: String::from("model.onnx"),
            additional_files: Vec::new(),
            output_key: Some(crate::OutputKey::ByName("embedding")),
            query_prompt: Some(String::from(STELLA_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::ConstellaNano,
            dim: 1024,
            description: String::from(
                "34.5M-parameter English query encoder for documents embedded with StellaEN400MV5",
            ),
            model_code: String::from("Qdrant/constella-nano"),
            model_file: String::from("model.onnx"),
            additional_files: Vec::new(),
            output_key: Some(crate::OutputKey::ByName("token_embeddings")),
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::GTEBase,
            dim: 768,
            description: String::from("General text embeddings base, English"),
            model_code: String::from("thenlper/gte-base"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::GTELarge,
            dim: 1024,
            description: String::from("General text embeddings large, English"),
            model_code: String::from("Qdrant/gte-large-onnx"),
            model_file: String::from("model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::PolarisEmbedBaseENV1,
            dim: 768,
            description: String::from("Polaris embed base, English, 8192 tokens"),
            model_code: String::from("Qdrant/polaris-embed-base-en-v1"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: Some(crate::OutputKey::ByName("sentence_embedding")),
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::PolarisEmbedBaseENV1Q,
            dim: 768,
            description: String::from("Quantized Polaris embed base, English, 8192 tokens"),
            model_code: String::from("Qdrant/polaris-embed-base-en-v1"),
            model_file: String::from("onnx/model_qint8.onnx"),
            additional_files: Vec::new(),
            output_key: Some(crate::OutputKey::ByName("sentence_embedding")),
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::GraniteEmbeddingSmallENR2,
            dim: 384,
            description: String::from("Granite embedding small R2, English, 8192 tokens"),
            model_code: String::from("onnx-community/granite-embedding-small-english-r2-ONNX"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec!["onnx/model.onnx_data".to_string()],
            output_key: Some(crate::OutputKey::ByName("sentence_embedding")),
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::EmbeddingGemma300M,
            dim: 768,
            description: String::from("EmbeddingGemma is a 300M parameter from Google"),
            model_code: String::from("onnx-community/embeddinggemma-300m-ONNX"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec!["onnx/model.onnx_data".to_string()],
            output_key: Some(crate::OutputKey::ByName("sentence_embedding")),
            query_prompt: Some(String::from("task: search result | query: ")),
            passage_prompt: Some(String::from("title: none | text: ")),
        },
        ModelInfo {
            model: EmbeddingModel::EmbeddingGemma300MQ4,
            dim: 768,
            description: String::from(
                "Quantized (4-bit) EmbeddingGemma is a 300M parameter from Google",
            ),
            model_code: String::from("onnx-community/embeddinggemma-300m-ONNX"),
            model_file: String::from("onnx/model_q4.onnx"),
            additional_files: vec!["onnx/model_q4.onnx_data".to_string()],
            output_key: Some(crate::OutputKey::ByName("sentence_embedding")),
            query_prompt: Some(String::from("task: search result | query: ")),
            passage_prompt: Some(String::from("title: none | text: ")),
        },
        ModelInfo {
            model: EmbeddingModel::EmbeddingGemma300MQ,
            dim: 768,
            description: String::from("Quantized EmbeddingGemma is a 300M parameter from Google"),
            model_code: String::from("onnx-community/embeddinggemma-300m-ONNX"),
            model_file: String::from("onnx/model_quantized.onnx"),
            additional_files: vec!["onnx/model_quantized.onnx_data".to_string()],
            output_key: Some(crate::OutputKey::ByName("sentence_embedding")),
            query_prompt: Some(String::from("task: search result | query: ")),
            passage_prompt: Some(String::from("title: none | text: ")),
        },
        ModelInfo {
            model: EmbeddingModel::SnowflakeArcticEmbedXS,
            dim: 384,
            description: String::from("Snowflake Arctic embed model, xs"),
            model_code: String::from("snowflake/snowflake-arctic-embed-xs"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::SnowflakeArcticEmbedXSQ,
            dim: 384,
            description: String::from("Quantized Snowflake Arctic embed model, xs"),
            model_code: String::from("snowflake/snowflake-arctic-embed-xs"),
            model_file: String::from("onnx/model_quantized.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::SnowflakeArcticEmbedS,
            dim: 384,
            description: String::from("Snowflake Arctic embed model, small"),
            model_code: String::from("snowflake/snowflake-arctic-embed-s"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::SnowflakeArcticEmbedSQ,
            dim: 384,
            description: String::from("Quantized Snowflake Arctic embed model, small"),
            model_code: String::from("snowflake/snowflake-arctic-embed-s"),
            model_file: String::from("onnx/model_quantized.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::SnowflakeArcticEmbedM,
            dim: 768,
            description: String::from("Snowflake Arctic embed model, medium"),
            model_code: String::from("Snowflake/snowflake-arctic-embed-m"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::SnowflakeArcticEmbedMQ,
            dim: 768,
            description: String::from("Quantized Snowflake Arctic embed model, medium"),
            model_code: String::from("Snowflake/snowflake-arctic-embed-m"),
            model_file: String::from("onnx/model_quantized.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::SnowflakeArcticEmbedMLong,
            dim: 768,
            description: String::from("Snowflake Arctic embed model, medium with 2048 context"),
            model_code: String::from("snowflake/snowflake-arctic-embed-m-long"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::SnowflakeArcticEmbedMLongQ,
            dim: 768,
            description: String::from(
                "Quantized Snowflake Arctic embed model, medium with 2048 context",
            ),
            model_code: String::from("snowflake/snowflake-arctic-embed-m-long"),
            model_file: String::from("onnx/model_quantized.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::SnowflakeArcticEmbedL,
            dim: 1024,
            description: String::from("Snowflake Arctic embed model, large"),
            model_code: String::from("snowflake/snowflake-arctic-embed-l"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
        ModelInfo {
            model: EmbeddingModel::SnowflakeArcticEmbedLQ,
            dim: 1024,
            description: String::from("Quantized Snowflake Arctic embed model, large"),
            model_code: String::from("snowflake/snowflake-arctic-embed-l"),
            model_file: String::from("onnx/model_quantized.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: Some(String::from(BGE_QUERY)),
            passage_prompt: None,
        },
    ]
}

/// Get a map of all available models.
pub fn models_map() -> &'static HashMap<EmbeddingModel, ModelInfo<EmbeddingModel>> {
    MODEL_MAP.get_or_init(|| {
        models_list()
            .into_iter()
            .map(|model| (model.model.clone(), model))
            .collect()
    })
}

impl ModelTrait for EmbeddingModel {
    type Model = Self;

    /// Get model information by model code.
    fn get_model_info(model: &EmbeddingModel) -> Option<&ModelInfo<EmbeddingModel>> {
        models_map().get(model)
    }
}

impl Display for EmbeddingModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self)
    }
}

impl FromStr for EmbeddingModel {
    type Err = crate::Error;

    /// Parses a variant name such as `BGESmallENV15`, or a model code such as
    /// `Xenova/bge-small-en-v1.5` when only one variant has that code.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if let Some(model) = models_map()
            .keys()
            .find(|m| format!("{:?}", m).eq_ignore_ascii_case(s))
        {
            return Ok(model.clone());
        }
        let mut same_code = models_list()
            .into_iter()
            .filter(|m| m.model_code.eq_ignore_ascii_case(s))
            .map(|m| m.model);
        match (same_code.next(), same_code.next()) {
            (Some(model), None) => Ok(model),
            (Some(first), Some(second)) => {
                let names: Vec<String> = [first, second]
                    .into_iter()
                    .chain(same_code)
                    .map(|m| format!("{m:?}"))
                    .collect();
                Err(crate::Error::UnknownModel {
                    kind: "embedding model",
                    name: s.to_string(),
                    expected: format!("one of {}, which share that model code", names.join(", ")),
                })
            }
            _ => Err(crate::Error::UnknownModel {
                kind: "embedding model",
                name: s.to_string(),
                expected: format!("a variant name such as {:?}", Self::default()),
            }),
        }
    }
}

impl TryFrom<String> for EmbeddingModel {
    type Error = crate::Error;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        value.parse()
    }
}

#[cfg(test)]
pub(crate) fn all_variants() -> Vec<EmbeddingModel> {
    fn _exhaustive_guard(m: &EmbeddingModel) {
        match m {
            EmbeddingModel::AllMiniLML6V2 => (),
            EmbeddingModel::AllMiniLML6V2Q => (),
            EmbeddingModel::AllMiniLML12V2 => (),
            EmbeddingModel::AllMiniLML12V2Q => (),
            EmbeddingModel::AllMpnetBaseV2 => (),
            EmbeddingModel::BGEBaseENV15 => (),
            EmbeddingModel::BGEBaseENV15Q => (),
            EmbeddingModel::BGELargeENV15 => (),
            EmbeddingModel::BGELargeENV15Q => (),
            EmbeddingModel::BGESmallENV15 => (),
            EmbeddingModel::BGESmallENV15Q => (),
            EmbeddingModel::NomicEmbedTextV1 => (),
            EmbeddingModel::NomicEmbedTextV15 => (),
            EmbeddingModel::NomicEmbedTextV15Q => (),
            EmbeddingModel::ParaphraseMLMiniLML12V2 => (),
            EmbeddingModel::ParaphraseMLMiniLML12V2Q => (),
            EmbeddingModel::ParaphraseMLMpnetBaseV2 => (),
            EmbeddingModel::BGESmallZHV15 => (),
            EmbeddingModel::BGELargeZHV15 => (),
            EmbeddingModel::BGEM3 => (),
            EmbeddingModel::ModernBertEmbedLarge => (),
            EmbeddingModel::MultilingualE5Small => (),
            EmbeddingModel::MultilingualE5Base => (),
            EmbeddingModel::MultilingualE5Large => (),
            EmbeddingModel::MxbaiEmbedLargeV1 => (),
            EmbeddingModel::MxbaiEmbedLargeV1Q => (),
            EmbeddingModel::GTEBaseENV15 => (),
            EmbeddingModel::GTEMultilingualBase => (),
            EmbeddingModel::SnowflakeArcticEmbedLV2 => (),
            EmbeddingModel::E5SmallV2 => (),
            EmbeddingModel::E5BaseV2 => (),
            EmbeddingModel::E5LargeV2 => (),
            EmbeddingModel::MultilingualE5LargeInstruct => (),
            EmbeddingModel::GTESmall => (),
            EmbeddingModel::UAELargeV1 => (),
            EmbeddingModel::ParaphraseMiniLML3V2 => (),
            EmbeddingModel::ParaphraseMiniLML6V2 => (),
            EmbeddingModel::ParaphraseMpnetBaseV2 => (),
            EmbeddingModel::MultiQAMiniLML6CosV1 => (),
            EmbeddingModel::AllDistilrobertaV1 => (),
            EmbeddingModel::AllRobertaLargeV1 => (),
            EmbeddingModel::MsMarcoDistilbertBaseTasB => (),
            EmbeddingModel::SnowflakeArcticEmbedMV2 => (),
            EmbeddingModel::GTEBaseENV15Q => (),
            EmbeddingModel::GTELargeENV15 => (),
            EmbeddingModel::GTELargeENV15Q => (),
            EmbeddingModel::ClipVitB32 => (),
            EmbeddingModel::SigLIP2Base => (),
            EmbeddingModel::JinaClipV1 => (),
            EmbeddingModel::JinaEmbeddingsV2BaseCode => (),
            EmbeddingModel::JinaEmbeddingsV2BaseEN => (),
            EmbeddingModel::JinaEmbeddingsV2SmallEN => (),
            EmbeddingModel::JinaEmbeddingsV2BaseDE => (),
            EmbeddingModel::JinaEmbeddingsV2BaseZH => (),
            EmbeddingModel::JinaEmbeddingsV2BaseES => (),
            EmbeddingModel::JinaEmbeddingsV3 => (),
            EmbeddingModel::Qwen3Embedding06B => (),
            EmbeddingModel::Qwen3Embedding06BQ => (),
            EmbeddingModel::PaprEmbedCode06B => (),
            EmbeddingModel::PaprEmbedCode06BQ => (),
            EmbeddingModel::StellaEN400MV5 => (),
            EmbeddingModel::ConstellaNano => (),
            EmbeddingModel::GTEBase => (),
            EmbeddingModel::GTELarge => (),
            EmbeddingModel::PolarisEmbedBaseENV1 => (),
            EmbeddingModel::PolarisEmbedBaseENV1Q => (),
            EmbeddingModel::GraniteEmbeddingSmallENR2 => (),
            EmbeddingModel::EmbeddingGemma300M => (),
            EmbeddingModel::EmbeddingGemma300MQ4 => (),
            EmbeddingModel::EmbeddingGemma300MQ => (),
            EmbeddingModel::SnowflakeArcticEmbedXS => (),
            EmbeddingModel::SnowflakeArcticEmbedXSQ => (),
            EmbeddingModel::SnowflakeArcticEmbedS => (),
            EmbeddingModel::SnowflakeArcticEmbedSQ => (),
            EmbeddingModel::SnowflakeArcticEmbedM => (),
            EmbeddingModel::SnowflakeArcticEmbedMQ => (),
            EmbeddingModel::SnowflakeArcticEmbedMLong => (),
            EmbeddingModel::SnowflakeArcticEmbedMLongQ => (),
            EmbeddingModel::SnowflakeArcticEmbedL => (),
            EmbeddingModel::SnowflakeArcticEmbedLQ => (),
        }
    }
    vec![
        EmbeddingModel::AllMiniLML6V2,
        EmbeddingModel::AllMiniLML6V2Q,
        EmbeddingModel::AllMiniLML12V2,
        EmbeddingModel::AllMiniLML12V2Q,
        EmbeddingModel::AllMpnetBaseV2,
        EmbeddingModel::BGEBaseENV15,
        EmbeddingModel::BGEBaseENV15Q,
        EmbeddingModel::BGELargeENV15,
        EmbeddingModel::BGELargeENV15Q,
        EmbeddingModel::BGESmallENV15,
        EmbeddingModel::BGESmallENV15Q,
        EmbeddingModel::NomicEmbedTextV1,
        EmbeddingModel::NomicEmbedTextV15,
        EmbeddingModel::NomicEmbedTextV15Q,
        EmbeddingModel::ParaphraseMLMiniLML12V2,
        EmbeddingModel::ParaphraseMLMiniLML12V2Q,
        EmbeddingModel::ParaphraseMLMpnetBaseV2,
        EmbeddingModel::BGESmallZHV15,
        EmbeddingModel::BGELargeZHV15,
        EmbeddingModel::BGEM3,
        EmbeddingModel::ModernBertEmbedLarge,
        EmbeddingModel::MultilingualE5Small,
        EmbeddingModel::MultilingualE5Base,
        EmbeddingModel::MultilingualE5Large,
        EmbeddingModel::MxbaiEmbedLargeV1,
        EmbeddingModel::MxbaiEmbedLargeV1Q,
        EmbeddingModel::GTEBaseENV15,
        EmbeddingModel::GTEBaseENV15Q,
        EmbeddingModel::GTEMultilingualBase,
        EmbeddingModel::SnowflakeArcticEmbedLV2,
        EmbeddingModel::E5SmallV2,
        EmbeddingModel::E5BaseV2,
        EmbeddingModel::E5LargeV2,
        EmbeddingModel::MultilingualE5LargeInstruct,
        EmbeddingModel::GTESmall,
        EmbeddingModel::UAELargeV1,
        EmbeddingModel::ParaphraseMiniLML3V2,
        EmbeddingModel::ParaphraseMiniLML6V2,
        EmbeddingModel::ParaphraseMpnetBaseV2,
        EmbeddingModel::MultiQAMiniLML6CosV1,
        EmbeddingModel::AllDistilrobertaV1,
        EmbeddingModel::AllRobertaLargeV1,
        EmbeddingModel::MsMarcoDistilbertBaseTasB,
        EmbeddingModel::SnowflakeArcticEmbedMV2,
        EmbeddingModel::GTELargeENV15,
        EmbeddingModel::GTELargeENV15Q,
        EmbeddingModel::ClipVitB32,
        EmbeddingModel::SigLIP2Base,
        EmbeddingModel::JinaClipV1,
        EmbeddingModel::JinaEmbeddingsV2BaseCode,
        EmbeddingModel::JinaEmbeddingsV2BaseEN,
        EmbeddingModel::JinaEmbeddingsV2SmallEN,
        EmbeddingModel::JinaEmbeddingsV2BaseDE,
        EmbeddingModel::JinaEmbeddingsV2BaseZH,
        EmbeddingModel::JinaEmbeddingsV2BaseES,
        EmbeddingModel::JinaEmbeddingsV3,
        EmbeddingModel::Qwen3Embedding06B,
        EmbeddingModel::Qwen3Embedding06BQ,
        EmbeddingModel::PaprEmbedCode06B,
        EmbeddingModel::PaprEmbedCode06BQ,
        EmbeddingModel::StellaEN400MV5,
        EmbeddingModel::ConstellaNano,
        EmbeddingModel::GTEBase,
        EmbeddingModel::GTELarge,
        EmbeddingModel::PolarisEmbedBaseENV1,
        EmbeddingModel::PolarisEmbedBaseENV1Q,
        EmbeddingModel::GraniteEmbeddingSmallENR2,
        EmbeddingModel::EmbeddingGemma300M,
        EmbeddingModel::EmbeddingGemma300MQ4,
        EmbeddingModel::EmbeddingGemma300MQ,
        EmbeddingModel::SnowflakeArcticEmbedXS,
        EmbeddingModel::SnowflakeArcticEmbedXSQ,
        EmbeddingModel::SnowflakeArcticEmbedS,
        EmbeddingModel::SnowflakeArcticEmbedSQ,
        EmbeddingModel::SnowflakeArcticEmbedM,
        EmbeddingModel::SnowflakeArcticEmbedMQ,
        EmbeddingModel::SnowflakeArcticEmbedMLong,
        EmbeddingModel::SnowflakeArcticEmbedMLongQ,
        EmbeddingModel::SnowflakeArcticEmbedL,
        EmbeddingModel::SnowflakeArcticEmbedLQ,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_variant_has_model_info() {
        let listed: Vec<_> = models_list().into_iter().map(|i| i.model).collect();
        for variant in all_variants() {
            assert!(
                listed.contains(&variant),
                "{variant:?} is missing from models_list()"
            );
        }
    }

    #[test]
    fn a_model_code_parses_when_one_variant_has_it() {
        assert_eq!(
            "xenova/bge-small-en-v1.5"
                .parse::<EmbeddingModel>()
                .unwrap(),
            EmbeddingModel::BGESmallENV15
        );
        let err = "nomic-ai/nomic-embed-text-v1.5"
            .parse::<EmbeddingModel>()
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("NomicEmbedTextV15, NomicEmbedTextV15Q"),
            "{err}"
        );
    }

    #[test]
    fn models_list_keeps_the_table_order() {
        let models: Vec<_> = models_list().into_iter().map(|info| info.model).collect();
        assert_eq!(models[0], EmbeddingModel::AllMiniLML6V2);
        assert_eq!(models.last(), Some(&EmbeddingModel::SnowflakeArcticEmbedLQ));
        assert_eq!(models.len(), models_map().len());
    }
}
