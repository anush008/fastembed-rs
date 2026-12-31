use crate::{Embedding, Result};

/// Dense text embedding with the same signature for the ONNX, candle and static models.
///
/// Implemented by `TextEmbedding`, `StaticEmbedding`, `Qwen3TextEmbedding`,
/// `NomicV2MoeTextEmbedding`, `BertTextEmbedding` and `EmbeddingGemma2TextEmbedding`, as their
/// features enable them.
pub trait Embed {
    /// One vector per text, in order. `None` uses the model's default: 256 texts per batch for
    /// ONNX models (the whole slice for dynamically quantized ones), and the whole slice in one
    /// call for candle models.
    fn embed_batch(&mut self, texts: &[&str], batch_size: Option<usize>) -> Result<Vec<Embedding>>;
}

#[cfg(feature = "onnx")]
impl Embed for crate::TextEmbedding {
    fn embed_batch(&mut self, texts: &[&str], batch_size: Option<usize>) -> Result<Vec<Embedding>> {
        self.embed(texts, batch_size)
    }
}

#[cfg(any(
    feature = "qwen3-text",
    feature = "nomic-v2-moe",
    feature = "bert-text",
    feature = "embeddinggemma-2"
))]
fn in_chunks(
    texts: &[&str],
    batch_size: Option<usize>,
    mut embed: impl FnMut(&[&str]) -> candle_core::Result<Vec<Embedding>>,
) -> Result<Vec<Embedding>> {
    match batch_size {
        Some(0) => Err(crate::Error::InvalidArgument(
            "batch_size must be at least 1".into(),
        )),
        None => Ok(embed(texts)?),
        Some(n) => {
            let mut out = Vec::with_capacity(texts.len());
            for chunk in texts.chunks(n) {
                out.extend(embed(chunk)?);
            }
            Ok(out)
        }
    }
}

macro_rules! impl_candle_embed {
    ($feature:literal, $ty:ty) => {
        #[cfg(feature = $feature)]
        impl Embed for $ty {
            fn embed_batch(
                &mut self,
                texts: &[&str],
                batch_size: Option<usize>,
            ) -> Result<Vec<Embedding>> {
                in_chunks(texts, batch_size, |chunk| self.embed(chunk))
            }
        }
    };
}

impl_candle_embed!("qwen3-text", crate::Qwen3TextEmbedding);
impl_candle_embed!("nomic-v2-moe", crate::NomicV2MoeTextEmbedding);
impl_candle_embed!("bert-text", crate::BertTextEmbedding);
impl_candle_embed!("embeddinggemma-2", crate::EmbeddingGemma2TextEmbedding);

#[cfg(all(
    test,
    any(
        feature = "qwen3-text",
        feature = "nomic-v2-moe",
        feature = "bert-text",
        feature = "embeddinggemma-2"
    )
))]
mod tests {
    use super::*;

    #[test]
    fn chunks_keep_order_and_reject_zero() {
        let texts = ["a", "bb", "ccc", "dddd", "eeeee"];
        let mut calls = Vec::new();
        let out = in_chunks(&texts, Some(2), |chunk| {
            calls.push(chunk.len());
            Ok(chunk.iter().map(|t| vec![t.len() as f32]).collect())
        })
        .unwrap();
        assert_eq!(calls, [2, 2, 1]);
        assert_eq!(out, (1..=5).map(|n| vec![n as f32]).collect::<Vec<_>>());

        assert!(matches!(
            in_chunks(&texts, Some(0), |_| Ok(vec![])),
            Err(crate::Error::InvalidArgument(_))
        ));
    }
}
