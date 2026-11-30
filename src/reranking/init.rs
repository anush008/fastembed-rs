use super::DEFAULT_MAX_LENGTH;
use crate::{
    init::{
        field_doc, options_struct, session_setters, user_defined_setters, HasMaxLength,
        InitOptionsWithLength,
    },
    RerankerModel, TokenizerFiles,
};
use ort::{
    environment::Environment,
    ep::ExecutionProviderDispatch,
    session::{builder::AutoDevicePolicy, Session},
};
use std::path::PathBuf;
use tokenizers::Tokenizer;

#[derive(Debug)]
pub struct TextRerank {
    pub tokenizer: Tokenizer,
    pub(crate) session: Session,
    pub(crate) need_token_type_ids: bool,
}

impl HasMaxLength for RerankerModel {
    const MAX_LENGTH: usize = DEFAULT_MAX_LENGTH;
}

/// Options for initializing the reranking models
pub type RerankInitOptions = InitOptionsWithLength<RerankerModel>;

options_struct! {
    /// Options for initializing a user-defined reranking model.
    ///
    /// Model files are held by the [`UserDefinedRerankingModel`] struct.
    #[derive(Clone)]
    #[non_exhaustive]
    pub struct RerankInitOptionsUserDefined {
        pub environment: Option<Environment>,
        pub execution_providers: Vec<ExecutionProviderDispatch>,
        pub max_length: usize,
        #[doc = field_doc!(intra_threads)]
        pub intra_threads: Option<usize>,
        /// Refuse session creation when any graph node would fall back to ORT's
        /// default CPU execution provider.
        pub disable_cpu_fallback: bool,
        /// Override named free dimensions before ORT optimizes and places the
        /// user-defined reranker graph.
        pub dimension_overrides: Vec<(String, i64)>,
        #[doc = field_doc!(session_config)]
        pub session_config: Vec<(String, String)>,
        #[doc = field_doc!(auto_device)]
        pub auto_device: Option<AutoDevicePolicy>,
    }
}

impl Default for RerankInitOptionsUserDefined {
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

impl RerankInitOptionsUserDefined {
    pub fn new() -> Self {
        Self::default()
    }

    session_setters!();
    user_defined_setters!();
}

/// Convert RerankInitOptions to RerankInitOptionsUserDefined
///
/// This is useful for when the user wants to use the same options for both the default and user-defined models
impl From<RerankInitOptions> for RerankInitOptionsUserDefined {
    fn from(options: RerankInitOptions) -> Self {
        RerankInitOptionsUserDefined {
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

/// Enum for the source of the onnx file
///
/// User-defined models can either be in memory or on disk
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OnnxSource {
    Memory(Vec<u8>),
    File(PathBuf),
}

impl From<Vec<u8>> for OnnxSource {
    fn from(bytes: Vec<u8>) -> Self {
        OnnxSource::Memory(bytes)
    }
}

impl From<PathBuf> for OnnxSource {
    fn from(path: PathBuf) -> Self {
        OnnxSource::File(path)
    }
}

/// Struct for "bring your own" reranking models
///
/// `onnx_source` holds the ONNX model as bytes or as a file path. `tokenizer_files` holds the
/// contents of the tokenizer files as bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct UserDefinedRerankingModel {
    pub onnx_source: OnnxSource,
    pub tokenizer_files: TokenizerFiles,
}

impl UserDefinedRerankingModel {
    pub fn new(onnx_source: impl Into<OnnxSource>, tokenizer_files: TokenizerFiles) -> Self {
        Self {
            onnx_source: onnx_source.into(),
            tokenizer_files,
        }
    }
}

/// Rerank result.
#[derive(Debug, PartialEq, Clone)]
pub struct RerankResult {
    pub document: Option<String>,
    pub score: f32,
    pub index: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_defined_builders_set_fields() {
        let o = RerankInitOptionsUserDefined::new()
            .with_max_length(128)
            .with_intra_threads(2)
            .with_disable_cpu_fallback(true)
            .with_dimension_override("sequence_length", 128);
        assert_eq!(o.max_length, 128);
        assert_eq!(o.intra_threads, Some(2));
        assert!(o.disable_cpu_fallback);
        assert_eq!(o.dimension_overrides, vec![("sequence_length".into(), 128)]);
    }

    #[test]
    fn session_config_is_collected_and_carried_by_from() {
        let opts = RerankInitOptions::new(RerankerModel::default())
            .with_session_config("a", "1")
            .with_session_config("b", "2");
        assert_eq!(
            opts.session_config,
            vec![("a".into(), "1".into()), ("b".into(), "2".into())]
        );

        let user_defined = RerankInitOptionsUserDefined::from(opts);
        assert_eq!(
            user_defined.session_config,
            vec![("a".into(), "1".into()), ("b".into(), "2".into())]
        );
    }

    #[test]
    fn auto_device_defaults_to_none_and_is_carried_by_from() {
        assert_eq!(
            RerankInitOptions::new(RerankerModel::default()).auto_device,
            None
        );

        let opts = RerankInitOptions::new(RerankerModel::default())
            .with_auto_device(AutoDevicePolicy::PreferCPU);
        assert_eq!(opts.auto_device, Some(AutoDevicePolicy::PreferCPU));

        let user_defined = RerankInitOptionsUserDefined::from(opts);
        assert_eq!(user_defined.auto_device, Some(AutoDevicePolicy::PreferCPU));
    }
}
