use std::{fmt::Display, str::FromStr};

use crate::ModelInfo;

/// Models that embed page images and text queries into the same multivector space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum LateInteractionMultimodalModel {
    /// ModernVBERT/colmodernvbert, from Qdrant/colmodernvbert
    #[default]
    ColModernVBert,
}

pub fn models_list() -> Vec<ModelInfo<LateInteractionMultimodalModel>> {
    vec![ModelInfo {
        model: LateInteractionMultimodalModel::ColModernVBert,
        dim: 128,
        description: String::from(
            "English visual document retrieval: page images and text queries, 128 dimensions \
             per token",
        ),
        model_code: String::from("Qdrant/colmodernvbert"),
        model_file: String::from("model_v2.onnx"),
        additional_files: Vec::new(),
        output_key: None,
        query_prompt: None,
        passage_prompt: None,
    }]
}

impl Display for LateInteractionMultimodalModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let model_info = models_list()
            .into_iter()
            .find(|model| model.model == *self)
            .ok_or(std::fmt::Error)?;
        write!(f, "{}", model_info.model_code)
    }
}

impl FromStr for LateInteractionMultimodalModel {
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
                kind: "late interaction multimodal model",
                name: s.to_string(),
                expected: format!(
                    "a model code such as {0} or a name such as {0:?}",
                    Self::default()
                ),
            })
    }
}

impl TryFrom<String> for LateInteractionMultimodalModel {
    type Error = crate::Error;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        value.parse()
    }
}
