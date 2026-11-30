use crate::ModelInfo;

model_table! {
    #[derive(Default, Debug, Clone, PartialEq, Eq, Hash)]
    pub enum Bgem3Model {
        /// gpahal/bge-m3-onnx-int8
        #[default]
        BGEM3Q = row(1024, "gpahal/bge-m3-onnx-int8", "model_quantized.onnx",
            "BGE-M3 model quantized to INT8, outputs dense, sparse, and ColBERT embeddings in a single forward pass"),
    }
}

named_by_code!(Bgem3Model, "BGEM3");

pub fn models_list() -> Vec<ModelInfo<Bgem3Model>> {
    Bgem3Model::ALL
        .iter()
        .map(|model| model.spec().info(model.clone()))
        .collect()
}
