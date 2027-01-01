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
    /// mixedbread-ai/mxbai-edge-colbert-v0-17m
    MxbaiEdgeColbert17M,
    /// lightonai/LateOn
    LateOn,
    /// lightonai/mLateOn
    MLateOn,
    /// jinaai/jina-colbert-v2
    JinaColbertV2,
}

/// How a model family marks and pads its inputs.
pub(crate) struct Style {
    pub(crate) query_marker: i64,
    pub(crate) document_marker: i64,
    /// Short queries are padded with `[MASK]` to 32 tokens, and those get vectors too.
    pub(crate) query_expansion: bool,
    /// The `[MASK]` padding of queries is attended to.
    pub(crate) attend_query_expansion: bool,
    /// The model was trained on lowercased text.
    pub(crate) lowercase: bool,
    /// Punctuation in documents gets no vectors.
    #[cfg_attr(not(feature = "hf-hub"), allow(dead_code))]
    pub(crate) skip_punctuation: bool,
}

impl LateInteractionModel {
    pub(crate) fn style(&self) -> Style {
        match self {
            Self::AnswerAIColbertSmallV1 | Self::ColbertV2 => Style {
                query_marker: 1,
                document_marker: 2,
                query_expansion: true,
                attend_query_expansion: false,
                lowercase: false,
                skip_punctuation: true,
            },
            Self::JinaColbertV2 => Style {
                query_marker: 250002,
                document_marker: 250003,
                query_expansion: true,
                attend_query_expansion: true,
                lowercase: false,
                skip_punctuation: true,
            },
            // PyLate exports, with their own [Q] and [D] tokens.
            Self::MxbaiEdgeColbert17M | Self::LateOn => Style {
                query_marker: 50368,
                document_marker: 50369,
                query_expansion: false,
                attend_query_expansion: false,
                lowercase: matches!(self, Self::MxbaiEdgeColbert17M),
                skip_punctuation: true,
            },
            Self::MLateOn => Style {
                query_marker: 256000,
                document_marker: 256001,
                query_expansion: false,
                attend_query_expansion: false,
                lowercase: false,
                skip_punctuation: false,
            },
        }
    }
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
        ModelInfo {
            model: LateInteractionModel::MxbaiEdgeColbert17M,
            dim: 48,
            description: String::from("Tiny English ColBERT model, 48 dimensions per token"),
            model_code: String::from("mixedbread-ai/mxbai-edge-colbert-v0-17m"),
            model_file: String::from("model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: LateInteractionModel::LateOn,
            dim: 128,
            description: String::from(
                "English ModernBERT ColBERT model, 128 dimensions per token, 300 token context",
            ),
            model_code: String::from("lightonai/LateOn"),
            model_file: String::from("model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: LateInteractionModel::MLateOn,
            dim: 128,
            description: String::from(
                "Multilingual and code ColBERT model, 128 dimensions per token, 8192 token context",
            ),
            model_code: String::from("lightonai/mLateOn"),
            model_file: String::from("model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: LateInteractionModel::JinaColbertV2,
            dim: 128,
            description: String::from(
                "Multilingual ColBERT model, 128 dimensions per token, 8192 token context",
            ),
            model_code: String::from("jinaai/jina-colbert-v2"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec!["onnx/model.onnx_data".to_string()],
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
                kind: "late interaction model",
                name: s.to_string(),
                expected: format!(
                    "a model code such as {0} or a name such as {0:?}",
                    Self::default()
                ),
            })
    }
}

impl TryFrom<String> for LateInteractionModel {
    type Error = crate::Error;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        value.parse()
    }
}
