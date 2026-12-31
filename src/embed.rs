//! [`Embed`], the dense text embedding call that every text embedding model shares.

use crate::{Embedding, Result};

/// Dense text embedding, the same call for the ONNX and the candle models.
///
/// Code written against this trait runs on any of them, so moving from one model to another
/// changes only the line that loads it:
///
/// ```ignore
/// use fastembed::{Embed, Result};
///
/// fn index(model: &mut impl Embed, docs: &[&str]) -> Result<()> {
///     let vectors = model.embed_batch(docs, None)?;
///     // ...
///     Ok(())
/// }
///
/// // ONNX Runtime
/// let mut model = fastembed::TextEmbedding::try_new(Default::default())?;
/// // or candle
/// let mut model = fastembed::Qwen3TextEmbedding::from_hf(
///     "Qwen/Qwen3-Embedding-0.6B", &fastembed::Device::Cpu, fastembed::DType::F32, 512)?;
/// index(&mut model, &docs)?;
/// ```
///
/// The trait is dyn compatible, so the model can also be chosen at run time as a
/// `Box<dyn Embed>`.
///
/// It is implemented by `TextEmbedding` (`onnx` feature),
/// `Qwen3TextEmbedding` (`qwen3-text`), `NomicV2MoeTextEmbedding` (`nomic-v2-moe`),
/// `BertTextEmbedding` (`bert-text`) and `EmbeddingGemma2TextEmbedding` (`embeddinggemma-2`).
/// Each model's own `embed` stays as it is. Task prompts and instructions are not added here:
/// put them in the texts, or use the model's own prompt methods.
pub trait Embed {
    /// One vector per text, in the order of `texts`.
    ///
    /// `batch_size` is how many texts go through the model at once. `None` uses the model's
    /// default: 256 texts for the ONNX models, and the whole slice in one call for the candle
    /// models, which is what their own `embed` does. `Some(0)` is an error.
    fn embed_batch(&mut self, texts: &[&str], batch_size: Option<usize>) -> Result<Vec<Embedding>>;
}

impl<T: Embed + ?Sized> Embed for &mut T {
    fn embed_batch(&mut self, texts: &[&str], batch_size: Option<usize>) -> Result<Vec<Embedding>> {
        (**self).embed_batch(texts, batch_size)
    }
}

impl<T: Embed + ?Sized> Embed for Box<T> {
    fn embed_batch(&mut self, texts: &[&str], batch_size: Option<usize>) -> Result<Vec<Embedding>> {
        (**self).embed_batch(texts, batch_size)
    }
}

#[cfg(feature = "onnx")]
impl Embed for crate::TextEmbedding {
    fn embed_batch(&mut self, texts: &[&str], batch_size: Option<usize>) -> Result<Vec<Embedding>> {
        self.embed(texts, batch_size)
    }
}

/// Runs `embed` on `texts` in chunks of `batch_size`, all at once when it is `None`.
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

#[cfg(test)]
mod tests {
    use super::*;

    struct Lengths;

    impl Embed for Lengths {
        fn embed_batch(
            &mut self,
            texts: &[&str],
            _batch_size: Option<usize>,
        ) -> Result<Vec<Embedding>> {
            Ok(texts.iter().map(|t| vec![t.len() as f32]).collect())
        }
    }

    #[test]
    fn boxed_and_borrowed_models_embed() {
        let mut boxed: Box<dyn Embed> = Box::new(Lengths);
        assert_eq!(boxed.embed_batch(&["ab"], None).unwrap(), vec![vec![2.0]]);
        let mut model = Lengths;
        let mut borrowed = &mut model;
        assert_eq!(
            Embed::embed_batch(&mut borrowed, &["abc"], None).unwrap(),
            vec![vec![3.0]]
        );
    }

    #[cfg(any(
        feature = "qwen3-text",
        feature = "nomic-v2-moe",
        feature = "bert-text",
        feature = "embeddinggemma-2"
    ))]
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

        let whole = in_chunks(&texts, None, |chunk| Ok(vec![vec![chunk.len() as f32]])).unwrap();
        assert_eq!(whole, vec![vec![5.0]]);

        assert!(matches!(
            in_chunks(&texts, Some(0), |_| Ok(vec![])),
            Err(crate::Error::InvalidArgument(_))
        ));
    }
}
