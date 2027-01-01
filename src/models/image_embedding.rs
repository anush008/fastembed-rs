use std::{fmt::Display, str::FromStr};

use super::model_info::ModelInfo;

#[derive(Debug, Default, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ImageEmbeddingModel {
    /// Qdrant/clip-ViT-B-32-vision
    #[default]
    ClipVitB32,
    /// Qdrant/resnet50-onnx
    Resnet50,
    /// Qdrant/Unicom-ViT-B-16
    UnicomVitB16,
    /// Qdrant/Unicom-ViT-B-32
    UnicomVitB32,
    /// nomic-ai/nomic-embed-vision-v1.5
    NomicEmbedVisionV15,
    /// google/siglip2-base-patch16-224
    SigLIP2Base,
    /// jinaai/jina-clip-v1
    JinaClipV1,
}

pub fn models_list() -> Vec<ModelInfo<ImageEmbeddingModel>> {
    let models_list = vec![
        ModelInfo {
            model: ImageEmbeddingModel::ClipVitB32,
            dim: 512,
            description: String::from("CLIP vision encoder based on ViT-B/32"),
            model_code: String::from("Qdrant/clip-ViT-B-32-vision"),
            model_file: String::from("model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: ImageEmbeddingModel::Resnet50,
            dim: 2048,
            description: String::from("ResNet-50 from `Deep Residual Learning for Image Recognition <https://arxiv.org/abs/1512.03385>`__."),
            model_code: String::from("Qdrant/resnet50-onnx"),
            model_file: String::from("model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: ImageEmbeddingModel::UnicomVitB16,
            dim: 768,
            description: String::from("Unicom-ViT-B-16 from Open Metric Learning"),
            model_code: String::from("Qdrant/Unicom-ViT-B-16"),
            model_file: String::from("model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: ImageEmbeddingModel::UnicomVitB32,
            dim: 512,
            description: String::from("Unicom-ViT-B-32 from Open Metric Learning"),
            model_code: String::from("Qdrant/Unicom-ViT-B-32"),
            model_file: String::from("model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: ImageEmbeddingModel::NomicEmbedVisionV15,
            dim: 768,
            description: String::from("Nomic Embed Vision v1.5"),
            model_code: String::from("nomic-ai/nomic-embed-vision-v1.5"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: ImageEmbeddingModel::SigLIP2Base,
            dim: 768,
            description: String::from(
                "SigLIP 2 vision encoder, pairs with EmbeddingModel::SigLIP2Base",
            ),
            model_code: String::from("onnx-community/siglip2-base-patch16-224-ONNX"),
            model_file: String::from("onnx/vision_model.onnx"),
            additional_files: Vec::new(),
            output_key: Some(crate::OutputKey::ByName("pooler_output")),
            query_prompt: None,
            passage_prompt: None,
        },
        ModelInfo {
            model: ImageEmbeddingModel::JinaClipV1,
            dim: 768,
            description: String::from(
                "Jina CLIP v1 vision encoder, pairs with EmbeddingModel::JinaClipV1",
            ),
            model_code: String::from("jinaai/jina-clip-v1"),
            model_file: String::from("onnx/vision_model.onnx"),
            additional_files: Vec::new(),
            output_key: None,
            query_prompt: None,
            passage_prompt: None,
        },
    ];

    models_list
}

impl Display for ImageEmbeddingModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let model_info = models_list()
            .into_iter()
            .find(|model| model.model == *self)
            .ok_or(std::fmt::Error)?;
        write!(f, "{}", model_info.model_code)
    }
}

impl FromStr for ImageEmbeddingModel {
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
                kind: "image embedding model",
                name: s.to_string(),
                expected: format!(
                    "a model code such as {0} or a name such as {0:?}",
                    Self::default()
                ),
            })
    }
}

impl TryFrom<String> for ImageEmbeddingModel {
    type Error = crate::Error;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        value.parse()
    }
}

#[cfg(test)]
pub(crate) fn all_variants() -> Vec<ImageEmbeddingModel> {
    fn _exhaustive_guard(m: &ImageEmbeddingModel) {
        match m {
            ImageEmbeddingModel::ClipVitB32 => (),
            ImageEmbeddingModel::Resnet50 => (),
            ImageEmbeddingModel::UnicomVitB16 => (),
            ImageEmbeddingModel::UnicomVitB32 => (),
            ImageEmbeddingModel::NomicEmbedVisionV15 => (),
            ImageEmbeddingModel::SigLIP2Base => (),
            ImageEmbeddingModel::JinaClipV1 => (),
        }
    }
    vec![
        ImageEmbeddingModel::ClipVitB32,
        ImageEmbeddingModel::Resnet50,
        ImageEmbeddingModel::UnicomVitB16,
        ImageEmbeddingModel::UnicomVitB32,
        ImageEmbeddingModel::NomicEmbedVisionV15,
        ImageEmbeddingModel::SigLIP2Base,
        ImageEmbeddingModel::JinaClipV1,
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

    #[test]
    fn an_unknown_model_code_is_an_error_that_names_a_known_one() {
        fn parse(code: &str) -> Result<ImageEmbeddingModel, Box<dyn std::error::Error>> {
            Ok(code.parse()?)
        }
        assert_eq!(
            parse("Qdrant/clip-ViT-B-32-vision").unwrap(),
            ImageEmbeddingModel::ClipVitB32
        );
        assert_eq!(
            parse("clip").unwrap_err().to_string(),
            "unknown image embedding model `clip`, expected a model code such as Qdrant/clip-ViT-B-32-vision or a name such as ClipVitB32"
        );
    }
}
