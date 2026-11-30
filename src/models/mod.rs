#[cfg(feature = "onnx")]
use crate::{pooling::Pooling, ModelInfo, OutputKey, QuantizationMode};

/// A model enum and its table: each variant names the [`Row`] that describes it.
/// The table order is the order of the supported-models list.
#[cfg(feature = "onnx")]
macro_rules! model_table {
    ($(#[$meta:meta])* pub enum $Enum:ident {
        $($(#[$attr:meta])* $Variant:ident = $row:expr,)*
    }) => {
        $(#[$meta])*
        pub enum $Enum {
            $($(#[$attr])* $Variant,)*
        }

        impl $Enum {
            /// Every model, in table order.
            pub(crate) const ALL: &[Self] = &[$(Self::$Variant),*];

            pub(crate) fn spec(&self) -> $crate::models::Row {
                use $crate::models::row;
                match self {
                    $(Self::$Variant => $row,)*
                }
            }
        }
    };
}

/// `Display` gives the model code, and `FromStr` and `TryFrom<String>` take it in any case.
#[cfg(feature = "onnx")]
macro_rules! named_by_code {
    ($Enum:ident, $kind:literal) => {
        impl std::fmt::Display for $Enum {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "{}", self.spec().code)
            }
        }

        impl std::str::FromStr for $Enum {
            type Err = String;

            fn from_str(s: &str) -> Result<Self, Self::Err> {
                Self::ALL
                    .iter()
                    .find(|m| m.spec().code.eq_ignore_ascii_case(s))
                    .cloned()
                    .ok_or_else(|| format!(concat!("Unknown ", $kind, " model: {}"), s))
            }
        }

        impl TryFrom<String> for $Enum {
            type Error = String;

            fn try_from(value: String) -> Result<Self, Self::Error> {
                value.parse()
            }
        }
    };
}

#[cfg(feature = "onnx")]
pub mod bgem3;
#[cfg(feature = "onnx")]
pub mod image_embedding;
#[cfg(feature = "onnx")]
pub mod model_info;
#[cfg(feature = "onnx")]
pub mod quantization;
#[cfg(feature = "onnx")]
pub mod reranking;
#[cfg(feature = "onnx")]
pub mod sparse;
#[cfg(feature = "onnx")]
pub mod text_embedding;

#[cfg(feature = "qwen3-text")]
pub mod qwen3;
#[cfg(feature = "qwen3-text")]
pub(crate) mod qwen3_qk_norm_rope;
#[cfg(any(feature = "qwen3-text", feature = "bert-text"))]
pub(crate) mod qwen3_sdpa_bthd;
#[cfg(feature = "qwen3-text")]
pub(crate) mod qwen3_silu_mul;
#[cfg(feature = "qwen3-vl")]
pub mod qwen3_vl;

#[cfg(feature = "nomic-v2-moe")]
pub mod nomic_v2_moe;

#[cfg(feature = "bert-text")]
pub mod bert_embedding;
#[cfg(feature = "bert-text")]
pub(crate) mod bert_fused_ops;

/// One model of a table: the [`ModelInfo`] fields, plus the defaults of a text model.
#[cfg(feature = "onnx")]
pub(crate) struct Row {
    pub dim: usize,
    pub description: &'static str,
    pub code: &'static str,
    pub file: &'static str,
    pub files: &'static [&'static str],
    pub output_key: Option<OutputKey>,
    pub pooling: Option<Pooling>,
    pub quantization: QuantizationMode,
}

#[cfg(feature = "onnx")]
pub(crate) fn row(
    dim: usize,
    code: &'static str,
    file: &'static str,
    description: &'static str,
) -> Row {
    Row {
        dim,
        description,
        code,
        file,
        files: &[],
        output_key: None,
        pooling: None,
        quantization: QuantizationMode::None,
    }
}

#[cfg(feature = "onnx")]
impl Row {
    /// The files that the model file needs next to it.
    pub(crate) fn files(self, files: &'static [&'static str]) -> Self {
        Self { files, ..self }
    }

    /// The defaults of a text embedding model.
    pub(crate) fn text(self, pooling: Pooling, quantization: QuantizationMode) -> Self {
        let pooling = Some(pooling);
        Self {
            pooling,
            quantization,
            ..self
        }
    }

    pub(crate) fn output_key(self, name: &'static str) -> Self {
        let output_key = Some(OutputKey::ByName(name));
        Self { output_key, ..self }
    }

    pub(crate) fn info<T>(&self, model: T) -> ModelInfo<T> {
        ModelInfo {
            model,
            dim: self.dim,
            description: self.description.into(),
            model_code: self.code.into(),
            model_file: self.file.into(),
            additional_files: self.files.iter().map(|&file| file.into()).collect(),
            output_key: self.output_key.clone(),
        }
    }
}

#[cfg(feature = "onnx")]
pub trait ModelTrait {
    type Model;
    fn get_model_info(model: &Self::Model) -> Option<&ModelInfo<Self::Model>>;
}

/// The `ModelInfo` of `model` in `list`, built once.
#[cfg(feature = "onnx")]
fn cached_info<T: PartialEq + Send + Sync>(
    cell: &'static std::sync::OnceLock<Vec<ModelInfo<T>>>,
    list: fn() -> Vec<ModelInfo<T>>,
    model: &T,
) -> Option<&'static ModelInfo<T>> {
    cell.get_or_init(list)
        .iter()
        .find(|info| &info.model == model)
}

#[cfg(feature = "onnx")]
impl ModelTrait for bgem3::Bgem3Model {
    type Model = Self;

    fn get_model_info(model: &Self) -> Option<&ModelInfo<Self>> {
        static INFO: std::sync::OnceLock<Vec<ModelInfo<bgem3::Bgem3Model>>> =
            std::sync::OnceLock::new();
        cached_info(&INFO, bgem3::models_list, model)
    }
}
