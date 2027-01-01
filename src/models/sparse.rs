use std::{fmt::Display, str::FromStr};

use crate::ModelInfo;

/// Sidecar file with the per-token IDF weights used to embed queries without inference.
pub(crate) const IDF_FILE: &str = "idf.json";

#[derive(Default, Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SparseModel {
    /// prithivida/Splade_PP_en_v1
    #[default]
    SPLADEPPV1,
    /// BAAI/bge-m3
    BGEM3,
    /// opensearch-project/opensearch-neural-sparse-encoding-doc-v3-gte
    OpenSearchNeuralSparseDocV3Gte,
    /// Qdrant/minicoil-v1
    MiniCOILV1,
    /// Qdrant/all_miniLM_L6_v2_with_attentions
    Bm42,
}

pub fn models_list() -> Vec<ModelInfo<SparseModel>> {
    vec![
        ModelInfo {
            model: SparseModel::SPLADEPPV1,
            dim: 0,
            description: String::from("Splade sparse vector model for commercial use, v1"),
            model_code: String::from("Qdrant/Splade_PP_en_v1"),
            model_file: String::from("model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: SparseModel::BGEM3,
            dim: 0,
            description: String::from(
                "BGE-M3 sparse embedding model with an 8192-token context, supporting 100+ languages",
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
            model: SparseModel::OpenSearchNeuralSparseDocV3Gte,
            dim: 0,
            description: String::from(
                "Inference-free SPLADE model. Documents are expanded with an ONNX encoder, \
                 queries are encoded with a tokenizer and an IDF lookup table only",
            ),
            model_code: String::from("Qdrant/opensearch-neural-sparse-encoding-doc-v3-gte"),
            model_file: String::from("model.onnx"),
            additional_files: vec![IDF_FILE.to_string()],
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: SparseModel::MiniCOILV1,
            dim: 0,
            description: String::from(
                "Sparse model that keeps BM25's exact keyword matching and adds a 4-dimensional \
                 meaning per word, English",
            ),
            model_code: String::from("Qdrant/minicoil-v1"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec![
                "stopwords.txt".to_string(),
                "minicoil.triplet.model.npy".to_string(),
                "minicoil.triplet.model.vocab".to_string(),
            ],
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: SparseModel::Bm42,
            dim: 0,
            description: String::from(
                "BM25 with words weighted by attention instead of counts, for short texts. \
                 English, use it with Qdrant's IDF modifier",
            ),
            model_code: String::from("Qdrant/all_miniLM_L6_v2_with_attentions"),
            model_file: String::from("model_attention_mask.onnx"),
            additional_files: vec!["stopwords.txt".to_string()],
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
    ]
}

impl Display for SparseModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let model_info = models_list()
            .into_iter()
            .find(|model| model.model == *self)
            .ok_or(std::fmt::Error)?;
        write!(f, "{}", model_info.model_code)
    }
}

impl FromStr for SparseModel {
    type Err = crate::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut models = models_list();
        let by_code = models
            .iter()
            .position(|m| m.model_code.eq_ignore_ascii_case(s));
        by_code
            .or_else(|| {
                models
                    .iter()
                    .position(|m| format!("{:?}", m.model).eq_ignore_ascii_case(s))
            })
            .map(|i| models.swap_remove(i).model)
            .ok_or_else(|| crate::Error::UnknownModel {
                kind: "sparse model",
                name: s.to_string(),
                expected: format!(
                    "a model code such as {0} or a name such as {0:?}",
                    Self::default()
                ),
            })
    }
}

impl TryFrom<String> for SparseModel {
    type Error = crate::Error;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        value.parse()
    }
}

#[cfg(test)]
pub(crate) fn all_variants() -> Vec<SparseModel> {
    fn _exhaustive_guard(m: &SparseModel) {
        match m {
            SparseModel::SPLADEPPV1 => (),
            SparseModel::BGEM3 => (),
            SparseModel::OpenSearchNeuralSparseDocV3Gte => (),
            SparseModel::MiniCOILV1 => (),
            SparseModel::Bm42 => (),
        }
    }
    vec![
        SparseModel::SPLADEPPV1,
        SparseModel::BGEM3,
        SparseModel::OpenSearchNeuralSparseDocV3Gte,
        SparseModel::MiniCOILV1,
        SparseModel::Bm42,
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
                "{variant:?} is missing from models_list(); get_model_info would panic"
            );
        }
    }
}
