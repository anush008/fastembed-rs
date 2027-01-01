#[cfg(feature = "onnx")]
use crate::ModelInfo;

#[cfg(feature = "onnx")]
pub mod bgem3;
#[cfg(feature = "onnx")]
pub mod image_embedding;
#[cfg(feature = "onnx")]
pub mod late_interaction;
#[cfg(feature = "image-models")]
pub mod late_interaction_multimodal;
#[cfg(feature = "onnx")]
pub mod model_info;
#[cfg(feature = "onnx")]
pub mod quantization;
#[cfg(feature = "onnx")]
pub mod reranking;
#[cfg(feature = "onnx")]
pub mod sparse;
#[cfg(feature = "onnx")]
pub mod text_embedding;

#[cfg(feature = "qwen3-text")]
pub mod qwen3;
#[cfg(any(
    feature = "qwen3-text",
    all(feature = "embeddinggemma-2", feature = "metal")
))]
pub(crate) mod qwen3_qk_norm_rope;
#[cfg(any(
    feature = "qwen3-text",
    feature = "bert-text",
    all(feature = "embeddinggemma-2", feature = "metal")
))]
pub(crate) mod qwen3_sdpa_bthd;
#[cfg(feature = "qwen3-text")]
pub(crate) mod qwen3_silu_mul;
#[cfg(feature = "qwen3-vl")]
pub mod qwen3_vl;

#[cfg(feature = "nomic-v2-moe")]
pub mod nomic_v2_moe;

#[cfg(all(feature = "embeddinggemma-2", feature = "metal"))]
pub(crate) mod eg2_gelu_mul;
#[cfg(feature = "embeddinggemma-2")]
pub mod embeddinggemma2;

#[cfg(feature = "bert-text")]
pub mod bert_embedding;
#[cfg(feature = "bert-text")]
pub(crate) mod bert_fused_ops;

#[cfg(feature = "onnx")]
pub trait ModelTrait {
    type Model;
    fn get_model_info(model: &Self::Model) -> Option<&ModelInfo<Self::Model>>;
}

#[cfg(feature = "onnx")]
impl ModelTrait for bgem3::Bgem3Model {
    type Model = Self;

    fn get_model_info(model: &Self) -> Option<&ModelInfo<Self>> {
        static ONCE: std::sync::OnceLock<
            std::collections::HashMap<bgem3::Bgem3Model, ModelInfo<bgem3::Bgem3Model>>,
        > = std::sync::OnceLock::new();
        let map = ONCE.get_or_init(|| {
            bgem3::models_list()
                .into_iter()
                .map(|info| (info.model.clone(), info))
                .collect()
        });
        map.get(model)
    }
}

#[cfg(all(test, feature = "onnx"))]
mod tests {
    use super::*;
    use std::{fmt::Debug, str::FromStr};

    fn parses_from_name_and_display<M: FromStr + Debug + std::fmt::Display + PartialEq>(
        models: impl IntoIterator<Item = M>,
    ) where
        M::Err: Debug,
    {
        for model in models {
            assert_eq!(format!("{model:?}").parse::<M>().unwrap(), model);
            assert_eq!(model.to_string().parse::<M>().unwrap(), model);
        }
    }

    fn models<M>(list: Vec<ModelInfo<M>>) -> impl Iterator<Item = M> {
        list.into_iter().map(|m| m.model)
    }

    #[test]
    fn models_parse_from_their_name_and_their_display() {
        parses_from_name_and_display(crate::models::text_embedding::all_variants());
        parses_from_name_and_display(models(bgem3::models_list()));
        parses_from_name_and_display(models(image_embedding::models_list()));
        parses_from_name_and_display(models(late_interaction::models_list()));
        parses_from_name_and_display(models(sparse::models_list()));
        parses_from_name_and_display(
            reranking::reranker_model_list()
                .into_iter()
                .map(|m| m.model),
        );
        #[cfg(feature = "image-models")]
        parses_from_name_and_display(models(late_interaction_multimodal::models_list()));
    }
}
