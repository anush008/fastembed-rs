//! Output types and functions for the [`TextEmbedding`] model.
//!
use crate::{
    common::{normalize, Embedding, Error, Result},
    output::{OutputKey, OutputPrecedence, SingleBatchOutput},
    pooling::Pooling,
};

#[cfg(doc)]
use super::TextEmbedding;

/// The default output precedence for the TextEmbedding model.
pub const OUTPUT_TYPE_PRECEDENCE: &[OutputKey] = &[
    OutputKey::OnlyOne,
    OutputKey::ByName("text_embeds"),
    OutputKey::ByName("last_hidden_state"),
    OutputKey::ByName("sentence_embedding"),
    // Better not to expose this unless the user explicitly asks for it.
    // OutputKey::ByName("token_embeddings"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Matryoshka {
    pub(crate) min_dim: usize,
    /// nomic-embed-text-v1.5 layer-normalizes the pooled vector before it is cut.
    pub(crate) layer_norm: bool,
}

fn shorten(row: &[f32], dim: usize, matryoshka: Matryoshka) -> Result<Vec<f32>> {
    if row.len() < dim {
        return Err(Error::InvalidShape(format!(
            "Expected vectors of at least {dim} values, got {}",
            row.len()
        )));
    }
    if !matryoshka.layer_norm {
        return Ok(row[..dim].to_vec());
    }
    // F.layer_norm over the full vector, as in the nomic-embed-text-v1.5 model card.
    let n = row.len() as f32;
    let mean = row.iter().sum::<f32>() / n;
    let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let scale = 1.0 / (var + 1e-5).sqrt();
    Ok(row[..dim].iter().map(|v| (v - mean) * scale).collect())
}

/// Generates the default array transformer for the [`TextEmbedding`] model using the
/// provided output precedence.
pub fn transformer_with_precedence(
    output_precedence: impl OutputPrecedence,
    pooling: Option<Pooling>,
    output_dim: Option<(usize, Matryoshka)>,
) -> impl Fn(&[SingleBatchOutput]) -> Result<Vec<Embedding>> {
    move |batches| {
        // Not using `par_iter` here: the operations here is probably not
        // computationally expensive enough to warrant spinning up costs of the threads.
        batches
            .iter()
            .map(|batch| {
                batch
                    .select_and_pool_output(&output_precedence, pooling.clone())
                    .and_then(|array| {
                        let texts = batch.attention_mask_array.nrows();
                        if array.nrows() != texts {
                            return Err(Error::InvalidShape(format!(
                                "Expected one embedding row per text, got shape {:?} for {texts} texts",
                                array.shape()
                            )));
                        }

                        array
                            .rows()
                            .into_iter()
                            .map(|row| {
                                let row = row.as_slice().ok_or_else(|| {
                                    Error::Other("Failed to convert array row to slice".into())
                                })?;
                                match output_dim {
                                    Some((dim, matryoshka)) => {
                                        Ok(normalize(&shorten(row, dim, matryoshka)?))
                                    }
                                    None => Ok(normalize(row)),
                                }
                            })
                            .collect::<Result<Vec<Embedding>>>()
                    })
            })
            .try_fold(Vec::new(), |mut acc, res| {
                acc.extend(res?);
                Ok(acc)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shorten_cuts_and_layer_norms_over_the_whole_vector() {
        let row = [1.0, 2.0, 3.0, 4.0];
        let plain = Matryoshka {
            min_dim: 1,
            layer_norm: false,
        };
        assert_eq!(shorten(&row, 2, plain).unwrap(), [1.0, 2.0]);
        assert!(shorten(&row, 5, plain).is_err());

        let nomic = Matryoshka {
            layer_norm: true,
            ..plain
        };
        let scale = 1.0 / (1.25f32 + 1e-5).sqrt();
        let short = shorten(&row, 2, nomic).unwrap();
        for (actual, expected) in short.iter().zip([-1.5 * scale, -0.5 * scale]) {
            assert!((actual - expected).abs() < 1e-6, "{short:?}");
        }
    }
}
