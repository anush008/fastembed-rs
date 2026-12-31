use std::{fmt::Display, str::FromStr};

use crate::ModelInfo;

#[derive(Default, Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum LateInteractionModel {
    /// answerdotai/answerai-colbert-small-v1
    #[default]
    AnswerAIColbertSmallV1,
    /// colbert-ir/colbertv2.0
    ColbertV2,
}

pub fn models_list() -> Vec<ModelInfo<LateInteractionModel>> {
    vec![
        ModelInfo {
            model: LateInteractionModel::AnswerAIColbertSmallV1,
            dim: 96,
            description: String::from("Small English ColBERT model, 96 dimensions per token"),
            model_code: String::from("answerdotai/answerai-colbert-small-v1"),
            model_file: String::from("vespa_colbert.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: LateInteractionModel::ColbertV2,
            dim: 128,
            description: String::from("English ColBERTv2, 128 dimensions per token"),
            model_code: String::from("colbert-ir/colbertv2.0"),
            model_file: String::from("model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
    ]
}

impl Display for LateInteractionModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let model_info = models_list()
            .into_iter()
            .find(|model| model.model == *self)
            .ok_or(std::fmt::Error)?;
        write!(f, "{}", model_info.model_code)
    }
}

impl FromStr for LateInteractionModel {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        models_list()
            .into_iter()
            .find(|m| m.model_code.eq_ignore_ascii_case(s))
            .map(|m| m.model)
            .ok_or_else(|| format!("Unknown late interaction model: {s}"))
    }
}

impl TryFrom<String> for LateInteractionModel {
    type Error = String;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        value.parse()
    }
}
