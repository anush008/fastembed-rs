use std::{fmt::Display, str::FromStr};

use crate::RerankerModelInfo;

#[derive(Debug, Default, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum RerankerModel {
    /// BAAI/bge-reranker-base
    #[default]
    BGERerankerBase,
    /// rozgo/bge-reranker-v2-m3
    BGERerankerV2M3,
    /// BAAI/bge-reranker-v2-m3 with int8 weights, from onnx-community/bge-reranker-v2-m3-ONNX.
    /// It is dynamically quantized, so a document's score varies slightly with the other
    /// documents in its batch.
    BGERerankerV2M3Q,
    /// jinaai/jina-reranker-v1-turbo-en
    JINARerankerV1TurboEn,
    /// jinaai/jina-reranker-v2-base-multilingual
    JINARerankerV2BaseMultilingual,
    /// Xenova/ms-marco-MiniLM-L-6-v2
    MsMarcoMiniLML6V2,
    /// Xenova/ms-marco-MiniLM-L-12-v2
    MsMarcoMiniLML12V2,
    /// jinaai/jina-reranker-v1-tiny-en
    JINARerankerV1TinyEn,
    /// onnx-community/gte-multilingual-reranker-base, an ONNX export of
    /// Alibaba-NLP/gte-multilingual-reranker-base
    GTEMultilingualRerankerBase,
    /// Alibaba-NLP/gte-reranker-modernbert-base
    GTERerankerModernBertBase,
    /// cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
    MMarcoMiniLMv2L12,
    /// BAAI/bge-reranker-large
    BGERerankerLarge,
    /// Xenova/ms-marco-MiniLM-L-4-v2
    MsMarcoMiniLML4V2,
    /// cross-encoder/ms-marco-MiniLM-L2-v2
    MsMarcoMiniLML2V2,
    /// mixedbread-ai/mxbai-rerank-base-v1
    MxbaiRerankBaseV1,
    /// mixedbread-ai/mxbai-rerank-large-v1
    MxbaiRerankLargeV1,
}

impl RerankerModel {
    #[allow(non_upper_case_globals)]
    #[deprecated(note = "use `JINARerankerV2BaseMultilingual` instead")]
    pub const JINARerankerV2BaseMultiligual: Self = Self::JINARerankerV2BaseMultilingual;
}

pub fn reranker_model_list() -> Vec<RerankerModelInfo> {
    let reranker_model_list = vec![
        RerankerModelInfo {
            model: RerankerModel::BGERerankerBase,
            description: String::from("reranker model for English and Chinese"),
            model_code: String::from("BAAI/bge-reranker-base"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec![],
        },
        RerankerModelInfo {
            model: RerankerModel::BGERerankerV2M3,
            description: String::from("Multilingual reranker model"),
            model_code: String::from("rozgo/bge-reranker-v2-m3"),
            model_file: String::from("model.onnx"),
            additional_files: vec![String::from("model.onnx.data")],
        },
        RerankerModelInfo {
            model: RerankerModel::BGERerankerV2M3Q,
            description: String::from(
                "Multilingual reranker model with int8 weights, a quarter of the size",
            ),
            model_code: String::from("onnx-community/bge-reranker-v2-m3-ONNX"),
            model_file: String::from("onnx/model_int8.onnx"),
            additional_files: vec![],
        },
        RerankerModelInfo {
            model: RerankerModel::JINARerankerV1TurboEn,
            description: String::from("reranker model for English"),
            model_code: String::from("jinaai/jina-reranker-v1-turbo-en"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec![],
        },
        RerankerModelInfo {
            model: RerankerModel::JINARerankerV2BaseMultilingual,
            description: String::from("Multilingual reranker model"),
            model_code: String::from("jinaai/jina-reranker-v2-base-multilingual"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec![],
        },
        RerankerModelInfo {
            model: RerankerModel::MsMarcoMiniLML6V2,
            description: String::from("small, fast reranker model for English"),
            model_code: String::from("Xenova/ms-marco-MiniLM-L-6-v2"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec![],
        },
        RerankerModelInfo {
            model: RerankerModel::MsMarcoMiniLML12V2,
            description: String::from("small reranker model for English"),
            model_code: String::from("Xenova/ms-marco-MiniLM-L-12-v2"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec![],
        },
        RerankerModelInfo {
            model: RerankerModel::JINARerankerV1TinyEn,
            description: String::from("small, fast reranker model for English with 8K context"),
            model_code: String::from("jinaai/jina-reranker-v1-tiny-en"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec![],
        },
        RerankerModelInfo {
            model: RerankerModel::GTEMultilingualRerankerBase,
            description: String::from("Multilingual reranker model from Alibaba, 70+ languages"),
            model_code: String::from("onnx-community/gte-multilingual-reranker-base"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec![],
        },
        RerankerModelInfo {
            model: RerankerModel::GTERerankerModernBertBase,
            description: String::from("reranker model for English and code with 8K context"),
            model_code: String::from("Alibaba-NLP/gte-reranker-modernbert-base"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec![],
        },
        RerankerModelInfo {
            model: RerankerModel::MMarcoMiniLMv2L12,
            description: String::from("small, fast multilingual reranker model"),
            model_code: String::from("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec![],
        },
        RerankerModelInfo {
            model: RerankerModel::BGERerankerLarge,
            description: String::from("reranker model for English and Chinese, large"),
            model_code: String::from("BAAI/bge-reranker-large"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec![String::from("onnx/model.onnx_data")],
        },
        RerankerModelInfo {
            model: RerankerModel::MsMarcoMiniLML4V2,
            description: String::from("smallest, fastest reranker model for English"),
            model_code: String::from("Xenova/ms-marco-MiniLM-L-4-v2"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec![],
        },
        RerankerModelInfo {
            model: RerankerModel::MsMarcoMiniLML2V2,
            description: String::from("2-layer MiniLM reranker for English"),
            model_code: String::from("cross-encoder/ms-marco-MiniLM-L2-v2"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec![],
        },
        RerankerModelInfo {
            model: RerankerModel::MxbaiRerankBaseV1,
            description: String::from("DeBERTa reranker for English from Mixedbread, base"),
            model_code: String::from("mixedbread-ai/mxbai-rerank-base-v1"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec![],
        },
        RerankerModelInfo {
            model: RerankerModel::MxbaiRerankLargeV1,
            description: String::from("DeBERTa reranker for English from Mixedbread, large"),
            model_code: String::from("mixedbread-ai/mxbai-rerank-large-v1"),
            model_file: String::from("onnx/model.onnx"),
            additional_files: vec![],
        },
    ];
    reranker_model_list
}

impl Display for RerankerModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let model_info = reranker_model_list()
            .into_iter()
            .find(|model| model.model == *self)
            .ok_or(std::fmt::Error)?;
        write!(f, "{}", model_info.model_code)
    }
}

impl FromStr for RerankerModel {
    type Err = crate::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut models = reranker_model_list();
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
                kind: "reranker model",
                name: s.to_string(),
                expected: format!(
                    "a model code such as {0} or a name such as {0:?}",
                    Self::default()
                ),
            })
    }
}

impl TryFrom<String> for RerankerModel {
    type Error = crate::Error;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        value.parse()
    }
}

#[cfg(test)]
pub(crate) fn all_variants() -> Vec<RerankerModel> {
    fn _exhaustive_guard(m: &RerankerModel) {
        match m {
            RerankerModel::BGERerankerBase => (),
            RerankerModel::BGERerankerV2M3 => (),
            RerankerModel::BGERerankerV2M3Q => (),
            RerankerModel::JINARerankerV1TurboEn => (),
            RerankerModel::JINARerankerV2BaseMultilingual => (),
            RerankerModel::MsMarcoMiniLML6V2 => (),
            RerankerModel::MsMarcoMiniLML12V2 => (),
            RerankerModel::JINARerankerV1TinyEn => (),
            RerankerModel::GTEMultilingualRerankerBase => (),
            RerankerModel::GTERerankerModernBertBase => (),
            RerankerModel::MMarcoMiniLMv2L12 => (),
            RerankerModel::BGERerankerLarge => (),
            RerankerModel::MsMarcoMiniLML4V2 => (),
            RerankerModel::MsMarcoMiniLML2V2 => (),
            RerankerModel::MxbaiRerankBaseV1 => (),
            RerankerModel::MxbaiRerankLargeV1 => (),
        }
    }
    vec![
        RerankerModel::BGERerankerBase,
        RerankerModel::BGERerankerV2M3,
        RerankerModel::BGERerankerV2M3Q,
        RerankerModel::JINARerankerV1TurboEn,
        RerankerModel::JINARerankerV2BaseMultilingual,
        RerankerModel::MsMarcoMiniLML6V2,
        RerankerModel::MsMarcoMiniLML12V2,
        RerankerModel::JINARerankerV1TinyEn,
        RerankerModel::GTEMultilingualRerankerBase,
        RerankerModel::GTERerankerModernBertBase,
        RerankerModel::MMarcoMiniLMv2L12,
        RerankerModel::BGERerankerLarge,
        RerankerModel::MsMarcoMiniLML4V2,
        RerankerModel::MsMarcoMiniLML2V2,
        RerankerModel::MxbaiRerankBaseV1,
        RerankerModel::MxbaiRerankLargeV1,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_variant_has_model_info() {
        let listed: Vec<_> = reranker_model_list().into_iter().map(|i| i.model).collect();
        for variant in all_variants() {
            assert!(
                listed.contains(&variant),
                "{variant:?} is missing from reranker_model_list(); get_model_info would panic"
            );
        }
    }
}
