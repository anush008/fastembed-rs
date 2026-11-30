//! Initialization options for the text embedding models.
//!

use crate::{
    common::TokenizerFiles,
    init::{
        field_doc, options_struct, session_setters, user_defined_setters, HasMaxLength,
        InitOptionsWithLength,
    },
    pooling::Pooling,
    EmbeddingModel, OutputKey, QuantizationMode,
};
use ort::{
    environment::Environment,
    ep::ExecutionProviderDispatch,
    session::{builder::AutoDevicePolicy, Session},
};
use tokenizers::Tokenizer;

use super::DEFAULT_MAX_LENGTH;

impl HasMaxLength for EmbeddingModel {
    const MAX_LENGTH: usize = DEFAULT_MAX_LENGTH;
}

/// Options for initializing the TextEmbedding model
pub type TextInitOptions = InitOptionsWithLength<EmbeddingModel>;

options_struct! {
    /// Options for initializing a user-defined embedding model.
    ///
    /// Model files are held by the UserDefinedEmbeddingModel struct
    #[derive(Clone)]
    #[non_exhaustive]
    pub struct InitOptionsUserDefined {
        pub environment: Option<Environment>,
        pub execution_providers: Vec<ExecutionProviderDispatch>,
        pub max_length: usize,
        #[doc = field_doc!(intra_threads)]
        pub intra_threads: Option<usize>,
        /// Refuse session creation when any graph node would fall back to the CPU
        /// execution provider. This is useful for accelerator conformance tests
        /// and for applications where silent partial placement is incorrect.
        pub disable_cpu_fallback: bool,
        /// Override named free dimensions before ORT optimizes and places the
        /// graph. Static-shape execution providers such as QNN can use this with
        /// one user-defined model session per admitted shape.
        pub dimension_overrides: Vec<(String, i64)>,
        #[doc = field_doc!(session_config)]
        pub session_config: Vec<(String, String)>,
        #[doc = field_doc!(auto_device)]
        pub auto_device: Option<AutoDevicePolicy>,
    }
}

impl InitOptionsUserDefined {
    pub fn new() -> Self {
        Self {
            ..Default::default()
        }
    }

    session_setters!();
    user_defined_setters!();
}

impl Default for InitOptionsUserDefined {
    fn default() -> Self {
        Self {
            environment: None,
            execution_providers: Default::default(),
            max_length: DEFAULT_MAX_LENGTH,
            intra_threads: None,
            disable_cpu_fallback: false,
            dimension_overrides: Vec::new(),
            session_config: Vec::new(),
            auto_device: None,
        }
    }
}

/// Convert InitOptions to InitOptionsUserDefined
///
/// This is useful for when the user wants to use the same options for both the default and user-defined models
impl From<TextInitOptions> for InitOptionsUserDefined {
    fn from(options: TextInitOptions) -> Self {
        InitOptionsUserDefined {
            environment: options.environment,
            execution_providers: options.execution_providers,
            max_length: options.max_length,
            intra_threads: options.intra_threads,
            disable_cpu_fallback: false,
            dimension_overrides: Vec::new(),
            session_config: options.session_config,
            auto_device: options.auto_device,
        }
    }
}

/// Struct for "bring your own" embedding models
///
/// The `onnx_file` and `tokenizer_files` fields contain the file contents as bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserDefinedEmbeddingModel {
    pub onnx_file: Vec<u8>,
    pub external_initializers: Vec<ExternalInitializerFile>,
    pub tokenizer_files: TokenizerFiles,
    pub pooling: Option<Pooling>,
    pub quantization: QuantizationMode,
    pub output_key: Option<OutputKey>,
}

/// Struct for adding external initializers to "bring your own" embedding models
///
/// The buffer contains the external initializer's data, and `file_name` must
/// match the name referenced by the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalInitializerFile {
    pub file_name: String,
    pub buffer: Vec<u8>,
}

impl UserDefinedEmbeddingModel {
    pub fn new(onnx_file: Vec<u8>, tokenizer_files: TokenizerFiles) -> Self {
        Self {
            onnx_file,
            external_initializers: Vec::new(),
            tokenizer_files,
            quantization: QuantizationMode::None,
            pooling: None,
            output_key: None,
        }
    }

    pub fn with_quantization(mut self, quantization: QuantizationMode) -> Self {
        self.quantization = quantization;
        self
    }

    pub fn with_pooling(mut self, pooling: Pooling) -> Self {
        self.pooling = Some(pooling);
        self
    }

    pub fn with_external_initializer(mut self, file_name: String, buffer: Vec<u8>) -> Self {
        self.external_initializers
            .push(ExternalInitializerFile { file_name, buffer });
        self
    }
}

/// Rust representation of the TextEmbedding model
pub struct TextEmbedding {
    pub tokenizer: Tokenizer,
    pub(crate) pooling: Option<Pooling>,
    pub(crate) session: Session,
    pub(crate) need_token_type_ids: bool,
    pub(crate) quantization: QuantizationMode,
    pub(crate) output_key: Option<OutputKey>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_defined_session_controls_are_opt_in_and_composable() {
        let defaults = InitOptionsUserDefined::default();
        assert!(!defaults.disable_cpu_fallback);
        assert!(defaults.dimension_overrides.is_empty());

        let configured = InitOptionsUserDefined::new()
            .with_disable_cpu_fallback(true)
            .with_dimension_override("batch_size", 1)
            .with_dimension_override("sequence_length", 512);
        assert!(configured.disable_cpu_fallback);
        assert_eq!(
            configured.dimension_overrides,
            [
                ("batch_size".to_string(), 1),
                ("sequence_length".to_string(), 512)
            ]
        );
    }

    #[test]
    fn session_config_is_collected_and_carried_by_from() {
        let opts = TextInitOptions::new(EmbeddingModel::AllMiniLML6V2)
            .with_session_config("a", "1")
            .with_session_config("b", "2");
        assert_eq!(
            opts.session_config,
            vec![("a".into(), "1".into()), ("b".into(), "2".into())]
        );

        let user_defined = InitOptionsUserDefined::from(opts);
        assert_eq!(
            user_defined.session_config,
            vec![("a".into(), "1".into()), ("b".into(), "2".into())]
        );
    }

    #[test]
    fn auto_device_defaults_to_none_and_is_carried_by_from() {
        assert_eq!(
            TextInitOptions::new(EmbeddingModel::AllMiniLML6V2).auto_device,
            None
        );

        let opts = TextInitOptions::new(EmbeddingModel::AllMiniLML6V2)
            .with_auto_device(AutoDevicePolicy::PreferCPU);
        assert_eq!(opts.auto_device, Some(AutoDevicePolicy::PreferCPU));

        let user_defined = InitOptionsUserDefined::from(opts);
        assert_eq!(user_defined.auto_device, Some(AutoDevicePolicy::PreferCPU));
    }
}
