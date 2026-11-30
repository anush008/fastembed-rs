use crate::ModelInfo;

/// Sidecar file with the per-token IDF weights used to embed queries without inference.
pub(crate) const IDF_FILE: &str = "idf.json";

model_table! {
    #[derive(Default, Debug, Clone, PartialEq, Eq)]
    pub enum SparseModel {
        /// prithivida/Splade_PP_en_v1
        #[default]
        SPLADEPPV1 = row(0, "Qdrant/Splade_PP_en_v1", "model.onnx",
            "Splade sparse vector model for commercial use, v1"),
        /// BAAI/bge-m3
        BGEM3 = row(0, "BAAI/bge-m3", "onnx/model.onnx",
            "BGE-M3 sparse embedding model with an 8192-token context, supporting 100+ languages")
            .files(&["onnx/model.onnx_data", "onnx/Constant_7_attr__value"]),
        /// opensearch-project/opensearch-neural-sparse-encoding-doc-v3-gte
        OpenSearchNeuralSparseDocV3Gte = row(0,
            "Qdrant/opensearch-neural-sparse-encoding-doc-v3-gte", "model.onnx",
            "Inference-free SPLADE model. Documents are expanded with an ONNX encoder, \
             queries are encoded with a tokenizer and an IDF lookup table only")
            .files(&[IDF_FILE]),
    }
}

named_by_code!(SparseModel, "sparse");

pub fn models_list() -> Vec<ModelInfo<SparseModel>> {
    SparseModel::ALL
        .iter()
        .map(|model| model.spec().info(model.clone()))
        .collect()
}
