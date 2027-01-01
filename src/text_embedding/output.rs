//! Output types and functions for the [`TextEmbedding`] model.
//!
use crate::{
    common::{normalize, Embedding, Error, Result},
    output::{OutputKey, OutputPrecedence, SingleBatchOutput},
    pooling::Pooling,
};

use super::dense::Dense;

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
        return Ok(normalize(&row[..dim]));
    }
    // F.layer_norm over the full vector, as in the nomic-embed-text-v1.5 model card.
    let n = row.len() as f32;
    let mean = row.iter().sum::<f32>() / n;
    let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let scale = 1.0 / (var + 1e-5).sqrt();
    let short: Vec<f32> = row[..dim].iter().map(|v| (v - mean) * scale).collect();
    Ok(normalize(&short))
}

/// One unit-length vector per text of `batches`: pooled, run through `dense`, then cut to
/// `output_dim`.
pub(crate) fn transform(
    batches: &[SingleBatchOutput],
    output_precedence: &impl OutputPrecedence,
    pooling: Option<Pooling>,
    output_dim: Option<(usize, Matryoshka)>,
    dense: &[Dense],
) -> Result<Vec<Embedding>> {
    let mut embeddings = Vec::new();
    for batch in batches {
        let array = batch.select_and_pool_output(output_precedence, pooling.clone())?;
        let texts = batch.attention_mask_array.nrows();
        if array.nrows() != texts {
            return Err(Error::InvalidShape(format!(
                "Expected one embedding row per text, got shape {:?} for {texts} texts",
                array.shape()
            )));
        }
        for row in array.rows() {
            let row = row
                .as_slice()
                .ok_or_else(|| Error::Other("Failed to convert array row to slice".into()))?;
            let mut projected = None;
            for layer in dense {
                projected = Some(layer.apply(projected.as_deref().unwrap_or(row))?);
            }
            let row = projected.as_deref().unwrap_or(row);
            embeddings.push(match output_dim {
                Some((dim, matryoshka)) => shorten(row, dim, matryoshka)?,
                None => normalize(row),
            });
        }
    }
    Ok(embeddings)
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
        assert_eq!(shorten(&row, 2, plain).unwrap(), normalize(&[1.0, 2.0]));
        assert!(shorten(&row, 5, plain).is_err());

        // The mean of all four values is 2.5, so the first two become -1.5 and -0.5.
        let nomic = Matryoshka {
            layer_norm: true,
            ..plain
        };
        let short = shorten(&row, 2, nomic).unwrap();
        for (actual, expected) in short.iter().zip(normalize(&[-1.5, -0.5])) {
            assert!((actual - expected).abs() < 1e-6, "{short:?}");
        }
    }
}
