use crate::Result;

/// Reranking with the same signature for the ONNX and candle rerankers.
///
/// Implemented by `TextRerank`, `Qwen3Reranker` and `JinaRerankerV3`, as their features enable
/// them.
pub trait Rerank {
    /// A score for each document against `query`, in the order of `documents`. A higher score is
    /// more relevant. The scale is the model's own: `TextRerank` gives the cross-encoder's logit,
    /// `Qwen3Reranker` a probability and `JinaRerankerV3` a cosine.
    fn rerank_scores(&self, query: &str, documents: &[&str]) -> Result<Vec<f32>>;
}

#[cfg(feature = "onnx")]
impl Rerank for crate::TextRerank {
    fn rerank_scores(&self, query: &str, documents: &[&str]) -> Result<Vec<f32>> {
        let mut scores = vec![0.0; documents.len()];
        for result in self.rerank(query, documents, false, None)? {
            scores[result.index] = result.score;
        }
        Ok(scores)
    }
}

#[cfg(feature = "qwen3-text")]
impl Rerank for crate::Qwen3Reranker {
    fn rerank_scores(&self, query: &str, documents: &[&str]) -> Result<Vec<f32>> {
        Ok(self.score(None, query, documents)?)
    }
}

#[cfg(feature = "qwen3-text")]
impl Rerank for crate::JinaRerankerV3 {
    fn rerank_scores(&self, query: &str, documents: &[&str]) -> Result<Vec<f32>> {
        Ok(self.score(query, documents)?)
    }
}
