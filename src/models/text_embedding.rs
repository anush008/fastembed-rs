use std::{convert::TryFrom, fmt::Display, str::FromStr, sync::OnceLock};

use super::{model_info::ModelInfo, ModelTrait};
use crate::{
    pooling::Pooling::{Cls, Mean},
    QuantizationMode as Q,
};

model_table! {
    #[derive(Default, Debug, Clone, PartialEq, Eq, Hash)]
    pub enum EmbeddingModel {
        /// sentence-transformers/all-MiniLM-L6-v2
        AllMiniLML6V2 = row(384, "Qdrant/all-MiniLM-L6-v2-onnx", "model.onnx",
            "Sentence Transformer model, MiniLM-L6-v2").text(Mean, Q::None),
        /// Quantized sentence-transformers/all-MiniLM-L6-v2
        AllMiniLML6V2Q = row(384, "Xenova/all-MiniLM-L6-v2", "onnx/model_quantized.onnx",
            "Quantized Sentence Transformer model, MiniLM-L6-v2").text(Mean, Q::Dynamic),
        /// sentence-transformers/all-MiniLM-L12-v2
        AllMiniLML12V2 = row(384, "Xenova/all-MiniLM-L12-v2", "onnx/model.onnx",
            "Sentence Transformer model, MiniLM-L12-v2").text(Mean, Q::None),
        /// Quantized sentence-transformers/all-MiniLM-L12-v2
        AllMiniLML12V2Q = row(384, "Xenova/all-MiniLM-L12-v2", "onnx/model_quantized.onnx",
            "Quantized Sentence Transformer model, MiniLM-L12-v2").text(Mean, Q::Dynamic),
        /// sentence-transformers/all-mpnet-base-v2
        AllMpnetBaseV2 = row(768, "Xenova/all-mpnet-base-v2", "onnx/model.onnx",
            "Sentence Transformer model, mpnet-base-v2").text(Mean, Q::None),
        /// BAAI/bge-base-en-v1.5
        BGEBaseENV15 = row(768, "Xenova/bge-base-en-v1.5", "onnx/model.onnx",
            "v1.5 release of the base English model").text(Cls, Q::None),
        /// Half-precision (fp16) BAAI/bge-base-en-v1.5
        BGEBaseENV15Q = row(768, "Qdrant/bge-base-en-v1.5-onnx-Q", "model_optimized.onnx",
            "Quantized v1.5 release of the base English model").text(Cls, Q::Static),
        /// BAAI/bge-large-en-v1.5
        BGELargeENV15 = row(1024, "Xenova/bge-large-en-v1.5", "onnx/model.onnx",
            "v1.5 release of the large English model").text(Cls, Q::None),
        /// Half-precision (fp16) BAAI/bge-large-en-v1.5
        BGELargeENV15Q = row(1024, "Qdrant/bge-large-en-v1.5-onnx-Q", "model_optimized.onnx",
            "Quantized v1.5 release of the large English model").text(Cls, Q::Static),
        /// BAAI/bge-small-en-v1.5 - Default
        #[default]
        BGESmallENV15 = row(384, "Xenova/bge-small-en-v1.5", "onnx/model.onnx",
            "v1.5 release of the fast and default English model").text(Cls, Q::None),
        /// Half-precision (fp16) BAAI/bge-small-en-v1.5
        BGESmallENV15Q = row(384, "Qdrant/bge-small-en-v1.5-onnx-Q", "model_optimized.onnx",
            "Quantized v1.5 release of the fast and default English model").text(Cls, Q::Static),
        /// nomic-ai/nomic-embed-text-v1
        NomicEmbedTextV1 = row(768, "nomic-ai/nomic-embed-text-v1", "onnx/model.onnx",
            "8192 context length english model").text(Mean, Q::None),
        /// nomic-ai/nomic-embed-text-v1.5
        NomicEmbedTextV15 = row(768, "nomic-ai/nomic-embed-text-v1.5", "onnx/model.onnx",
            "v1.5 release of the 8192 context length english model").text(Mean, Q::None),
        /// Quantized v1.5 nomic-ai/nomic-embed-text-v1.5
        NomicEmbedTextV15Q = row(768, "nomic-ai/nomic-embed-text-v1.5", "onnx/model_quantized.onnx",
            "Quantized v1.5 release of the 8192 context length english model").text(Mean, Q::Dynamic),
        /// sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
        ParaphraseMLMiniLML12V2 = row(384, "Xenova/paraphrase-multilingual-MiniLM-L12-v2", "onnx/model.onnx",
            "Multi-lingual model").text(Mean, Q::None),
        /// Half-precision (fp16) sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
        ParaphraseMLMiniLML12V2Q = row(384, "Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q", "model_optimized.onnx",
            "Quantized Multi-lingual model").text(Mean, Q::Static),
        /// sentence-transformers/paraphrase-multilingual-mpnet-base-v2
        ParaphraseMLMpnetBaseV2 = row(768, "Xenova/paraphrase-multilingual-mpnet-base-v2", "onnx/model.onnx",
            "Sentence-transformers model for tasks like clustering or semantic search")
            .text(Mean, Q::None),
        /// BAAI/bge-small-zh-v1.5
        BGESmallZHV15 = row(512, "Xenova/bge-small-zh-v1.5", "onnx/model.onnx",
            "v1.5 release of the small Chinese model").text(Cls, Q::None),
        /// BAAI/bge-large-zh-v1.5
        BGELargeZHV15 = row(1024, "Xenova/bge-large-zh-v1.5", "onnx/model.onnx",
            "v1.5 release of the large Chinese model").text(Cls, Q::None),
        /// BAAI/bge-m3
        BGEM3 = row(1024, "BAAI/bge-m3", "onnx/model.onnx",
            "Multilingual M3 model with 8192 context length, supports 100+ languages")
            .text(Cls, Q::None)
            .files(&["onnx/model.onnx_data", "onnx/Constant_7_attr__value"]),
        /// lightonai/modernbert-embed-large
        ModernBertEmbedLarge = row(1024, "lightonai/modernbert-embed-large", "onnx/model.onnx",
            "Large model of ModernBert Text Embeddings").text(Mean, Q::None),
        /// intfloat/multilingual-e5-small
        MultilingualE5Small = row(384, "intfloat/multilingual-e5-small", "onnx/model.onnx",
            "Small model of multilingual E5 Text Embeddings").text(Mean, Q::None),
        /// intfloat/multilingual-e5-base
        MultilingualE5Base = row(768, "intfloat/multilingual-e5-base", "onnx/model.onnx",
            "Base model of multilingual E5 Text Embeddings").text(Mean, Q::None),
        /// intfloat/multilingual-e5-large
        MultilingualE5Large = row(1024, "Qdrant/multilingual-e5-large-onnx", "model.onnx",
            "Large model of multilingual E5 Text Embeddings")
            .text(Mean, Q::None)
            .files(&["model.onnx_data"]),
        /// mixedbread-ai/mxbai-embed-large-v1
        MxbaiEmbedLargeV1 = row(1024, "mixedbread-ai/mxbai-embed-large-v1", "onnx/model.onnx",
            "Large English embedding model from Mixedbread").text(Cls, Q::None),
        /// Quantized mixedbread-ai/mxbai-embed-large-v1
        MxbaiEmbedLargeV1Q = row(1024, "mixedbread-ai/mxbai-embed-large-v1", "onnx/model_quantized.onnx",
            "Quantized Large English embedding model from Mixedbread").text(Cls, Q::Dynamic),
        /// Alibaba-NLP/gte-base-en-v1.5
        GTEBaseENV15 = row(768, "Alibaba-NLP/gte-base-en-v1.5", "onnx/model.onnx",
            "Base English embedding model from Alibaba").text(Cls, Q::None),
        /// Quantized Alibaba-NLP/gte-base-en-v1.5
        GTEBaseENV15Q = row(768, "Alibaba-NLP/gte-base-en-v1.5", "onnx/model_quantized.onnx",
            "Quantized base English embedding model from Alibaba").text(Cls, Q::Dynamic),
        /// Alibaba-NLP/gte-large-en-v1.5
        GTELargeENV15 = row(1024, "Alibaba-NLP/gte-large-en-v1.5", "onnx/model.onnx",
            "Large English embedding model from Alibaba").text(Cls, Q::None),
        /// Quantized Alibaba-NLP/gte-large-en-v1.5
        GTELargeENV15Q = row(1024, "Alibaba-NLP/gte-large-en-v1.5", "onnx/model_quantized.onnx",
            "Quantized large English embedding model from Alibaba").text(Cls, Q::Dynamic),
        /// Qdrant/clip-ViT-B-32-text
        ClipVitB32 = row(512, "Qdrant/clip-ViT-B-32-text", "model.onnx",
            "CLIP text encoder based on ViT-B/32").text(Mean, Q::None),
        /// jinaai/jina-embeddings-v2-base-code
        JinaEmbeddingsV2BaseCode = row(768, "jinaai/jina-embeddings-v2-base-code", "onnx/model.onnx",
            "Jina embeddings v2 base code").text(Mean, Q::None),
        /// jinaai/jina-embeddings-v2-base-en
        JinaEmbeddingsV2BaseEN = row(768, "jinaai/jina-embeddings-v2-base-en", "model.onnx",
            "Jina embeddings v2 base English").text(Mean, Q::None),
        /// onnx-community/embeddinggemma-300m-ONNX
        EmbeddingGemma300M = row(768, "onnx-community/embeddinggemma-300m-ONNX", "onnx/model.onnx",
            "EmbeddingGemma is a 300M parameter from Google")
            .text(Mean, Q::None)
            .files(&["onnx/model.onnx_data"])
            .output_key("sentence_embedding"),
        /// Quantized (4-bit) onnx-community/embeddinggemma-300m-ONNX
        EmbeddingGemma300MQ4 = row(768, "onnx-community/embeddinggemma-300m-ONNX", "onnx/model_q4.onnx",
            "Quantized (4-bit) EmbeddingGemma is a 300M parameter from Google")
            // 4-bit static quantization: batching-safe, so not Dynamic
            .text(Mean, Q::None)
            .files(&["onnx/model_q4.onnx_data"])
            .output_key("sentence_embedding"),
        /// Quantized onnx-community/embeddinggemma-300m-ONNX
        EmbeddingGemma300MQ = row(768, "onnx-community/embeddinggemma-300m-ONNX", "onnx/model_quantized.onnx",
            "Quantized EmbeddingGemma is a 300M parameter from Google")
            // Int8 weights with float activations: batching-safe, so not Dynamic
            .text(Mean, Q::Static)
            .files(&["onnx/model_quantized.onnx_data"])
            .output_key("sentence_embedding"),
        /// snowflake/snowflake-arctic-embed-xs
        SnowflakeArcticEmbedXS = row(384, "snowflake/snowflake-arctic-embed-xs", "onnx/model.onnx",
            "Snowflake Arctic embed model, xs").text(Cls, Q::None),
        /// Quantized snowflake/snowflake-arctic-embed-xs
        SnowflakeArcticEmbedXSQ = row(384, "snowflake/snowflake-arctic-embed-xs", "onnx/model_quantized.onnx",
            "Quantized Snowflake Arctic embed model, xs").text(Cls, Q::Dynamic),
        /// snowflake/snowflake-arctic-embed-s
        SnowflakeArcticEmbedS = row(384, "snowflake/snowflake-arctic-embed-s", "onnx/model.onnx",
            "Snowflake Arctic embed model, small").text(Cls, Q::None),
        /// Quantized snowflake/snowflake-arctic-embed-s
        SnowflakeArcticEmbedSQ = row(384, "snowflake/snowflake-arctic-embed-s", "onnx/model_quantized.onnx",
            "Quantized Snowflake Arctic embed model, small").text(Cls, Q::Dynamic),
        /// snowflake/snowflake-arctic-embed-m
        SnowflakeArcticEmbedM = row(768, "Snowflake/snowflake-arctic-embed-m", "onnx/model.onnx",
            "Snowflake Arctic embed model, medium").text(Cls, Q::None),
        /// Quantized snowflake/snowflake-arctic-embed-m
        SnowflakeArcticEmbedMQ = row(768, "Snowflake/snowflake-arctic-embed-m", "onnx/model_quantized.onnx",
            "Quantized Snowflake Arctic embed model, medium").text(Cls, Q::Dynamic),
        /// snowflake/snowflake-arctic-embed-m-long
        SnowflakeArcticEmbedMLong = row(768, "snowflake/snowflake-arctic-embed-m-long", "onnx/model.onnx",
            "Snowflake Arctic embed model, medium with 2048 context").text(Cls, Q::None),
        /// Quantized snowflake/snowflake-arctic-embed-m-long
        SnowflakeArcticEmbedMLongQ = row(768, "snowflake/snowflake-arctic-embed-m-long", "onnx/model_quantized.onnx",
            "Quantized Snowflake Arctic embed model, medium with 2048 context").text(Cls, Q::Dynamic),
        /// snowflake/snowflake-arctic-embed-l
        SnowflakeArcticEmbedL = row(1024, "snowflake/snowflake-arctic-embed-l", "onnx/model.onnx",
            "Snowflake Arctic embed model, large").text(Cls, Q::None),
        /// Quantized snowflake/snowflake-arctic-embed-l
        SnowflakeArcticEmbedLQ = row(1024, "snowflake/snowflake-arctic-embed-l", "onnx/model_quantized.onnx",
            "Quantized Snowflake Arctic embed model, large").text(Cls, Q::Dynamic),
    }
}

/// Get a list of all available models, in the order of this table.
pub fn models_list() -> Vec<ModelInfo<EmbeddingModel>> {
    let mut list: Vec<_> = EmbeddingModel::ALL
        .iter()
        .map(|model| model.spec().info(model.clone()))
        .collect();
    // The list names the quantized multilingual MiniLM before the full-precision one.
    let full = EmbeddingModel::ALL
        .iter()
        .position(|model| *model == EmbeddingModel::ParaphraseMLMiniLML12V2);
    if let Some(full) = full {
        list.swap(full, full + 1);
    }
    list
}

impl ModelTrait for EmbeddingModel {
    type Model = Self;

    /// Get model information by model code.
    fn get_model_info(model: &EmbeddingModel) -> Option<&ModelInfo<EmbeddingModel>> {
        static INFO: OnceLock<Vec<ModelInfo<EmbeddingModel>>> = OnceLock::new();
        super::cached_info(&INFO, models_list, model)
    }
}

impl Display for EmbeddingModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self)
    }
}

impl FromStr for EmbeddingModel {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .iter()
            .find(|m| format!("{:?}", m).eq_ignore_ascii_case(s))
            .cloned()
            .ok_or_else(|| format!("Unknown embedding model: {s}"))
    }
}

impl TryFrom<String> for EmbeddingModel {
    type Error = String;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        value.parse()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_list_keeps_the_table_order() {
        let models: Vec<_> = models_list().into_iter().map(|info| info.model).collect();
        assert_eq!(models[0], EmbeddingModel::AllMiniLML6V2);
        assert_eq!(models[14], EmbeddingModel::ParaphraseMLMiniLML12V2Q);
        assert_eq!(models[15], EmbeddingModel::ParaphraseMLMiniLML12V2);
        assert_eq!(models.last(), Some(&EmbeddingModel::SnowflakeArcticEmbedLQ));
        assert_eq!(models.len(), EmbeddingModel::ALL.len());
    }
}
