use crate::ModelInfo;
use std::{fmt::Display, str::FromStr};

#[derive(Default, Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Bgem3Model {
    /// gpahal/bge-m3-onnx-int8
    #[default]
    BGEM3Q,
}

pub fn models_list() -> Vec<ModelInfo<Bgem3Model>> {
    vec![
        ModelInfo {
            model: Bgem3Model::BGEM3Q,
            dim: 1024,
            description: String::from("BGE-M3 model quantized to INT8, outputs dense, sparse, and ColBERT embeddings in a single forward pass"),
            model_code: String::from("gpahal/bge-m3-onnx-int8"),
            model_file: String::from("model_quantized.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        }
    ]
}

impl Display for Bgem3Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let model_info = models_list()
            .into_iter()
            .find(|model| model.model == *self)
            .ok_or(std::fmt::Error)?;
        write!(f, "{}", model_info.model_code)
    }
}

impl FromStr for Bgem3Model {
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
                kind: "BGE-M3 model",
                name: s.to_string(),
                expected: format!(
                    "a model code such as {0} or a name such as {0:?}",
                    Self::default()
                ),
            })
    }
}

impl TryFrom<String> for Bgem3Model {
    type Error = crate::Error;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        value.parse()
    }
}

#[cfg(test)]
pub(crate) fn all_variants() -> Vec<Bgem3Model> {
    fn _exhaustive_guard(m: &Bgem3Model) {
        match m {
            Bgem3Model::BGEM3Q => (),
        }
    }
    vec![Bgem3Model::BGEM3Q]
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
