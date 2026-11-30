use crate::RerankerModelInfo;

model_table! {
    #[derive(Debug, Default, Clone, PartialEq, Eq)]
    pub enum RerankerModel {
        /// BAAI/bge-reranker-base
        #[default]
        BGERerankerBase = row(0, "BAAI/bge-reranker-base", "onnx/model.onnx",
            "reranker model for English and Chinese"),
        /// rozgo/bge-reranker-v2-m3
        BGERerankerV2M3 = row(0, "rozgo/bge-reranker-v2-m3", "model.onnx",
            "Multilingual reranker model").files(&["model.onnx.data"]),
        /// jinaai/jina-reranker-v1-turbo-en
        JINARerankerV1TurboEn = row(0, "jinaai/jina-reranker-v1-turbo-en", "onnx/model.onnx",
            "reranker model for English"),
        /// jinaai/jina-reranker-v2-base-multilingual
        JINARerankerV2BaseMultilingual = row(0, "jinaai/jina-reranker-v2-base-multilingual",
            "onnx/model.onnx", "Multilingual reranker model"),
    }
}

impl RerankerModel {
    #[allow(non_upper_case_globals)]
    #[deprecated(note = "use `JINARerankerV2BaseMultilingual` instead")]
    pub const JINARerankerV2BaseMultiligual: Self = Self::JINARerankerV2BaseMultilingual;
}

named_by_code!(RerankerModel, "reranker");

pub fn reranker_model_list() -> Vec<RerankerModelInfo> {
    let info = |model: &RerankerModel| {
        let info = model.spec().info(model.clone());
        RerankerModelInfo {
            model: info.model,
            description: info.description,
            model_code: info.model_code,
            model_file: info.model_file,
            additional_files: info.additional_files,
        }
    };
    RerankerModel::ALL.iter().map(info).collect()
}
