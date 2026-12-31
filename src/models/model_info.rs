use crate::{OutputKey, RerankerModel};

/// Data struct about the available models
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ModelInfo<T> {
    pub model: T,
    pub dim: usize,
    pub description: String,
    pub model_code: String,
    pub model_file: String,
    pub additional_files: Vec<String>,
    pub output_key: Option<OutputKey>,
    /// Query prefix from the model card, added by
    /// [`TextEmbedding::query_embed`](crate::TextEmbedding::query_embed).
    pub query_prompt: Option<String>,
    /// Document prefix from the model card, added by
    /// [`TextEmbedding::passage_embed`](crate::TextEmbedding::passage_embed).
    pub passage_prompt: Option<String>,
}

/// Data struct about the available reranker models
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RerankerModelInfo {
    pub model: RerankerModel,
    pub description: String,
    pub model_code: String,
    pub model_file: String,
    pub additional_files: Vec<String>,
}
