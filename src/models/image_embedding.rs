model_table! {
    #[derive(Debug, Default, Clone, PartialEq, Eq)]
    pub enum ImageEmbeddingModel {
        /// Qdrant/clip-ViT-B-32-vision
        #[default]
        ClipVitB32 = row(512, "Qdrant/clip-ViT-B-32-vision", "model.onnx",
            "CLIP vision encoder based on ViT-B/32"),
        /// Qdrant/resnet50-onnx
        Resnet50 = row(2048, "Qdrant/resnet50-onnx", "model.onnx",
            "ResNet-50 from `Deep Residual Learning for Image Recognition <https://arxiv.org/abs/1512.03385>`__."),
        /// Qdrant/Unicom-ViT-B-16
        UnicomVitB16 = row(768, "Qdrant/Unicom-ViT-B-16", "model.onnx",
            "Unicom-ViT-B-16 from Open Metric Learning"),
        /// Qdrant/Unicom-ViT-B-32
        UnicomVitB32 = row(512, "Qdrant/Unicom-ViT-B-32", "model.onnx",
            "Unicom-ViT-B-32 from Open Metric Learning"),
        /// nomic-ai/nomic-embed-vision-v1.5
        NomicEmbedVisionV15 = row(768, "nomic-ai/nomic-embed-vision-v1.5", "onnx/model.onnx",
            "Nomic Embed Vision v1.5"),
    }
}

named_by_code!(ImageEmbeddingModel, "embedding");
