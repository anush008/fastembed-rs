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
    /// The prompt the model card says to put before a search query, if any.
    /// [`TextEmbedding::query_embed`](crate::TextEmbedding::query_embed) adds it.
    pub query_prompt: Option<String>,
    /// The prompt the model card says to put before a document (passage) to be searched,
    /// if any. [`TextEmbedding::passage_embed`](crate::TextEmbedding::passage_embed) adds it.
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
