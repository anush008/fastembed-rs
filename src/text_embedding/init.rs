//! Initialization options for the text embedding models.
//!

use crate::{
    common::{init_session_builder, Error, Result, SessionPool, TokenizerFiles},
    init::{HasMaxLength, InitOptionsWithLength, ProviderNames},
    pooling::Pooling,
    EmbeddingModel, OutputKey, QuantizationMode,
};
use ort::{
    environment::Environment,
    ep::ExecutionProviderDispatch,
    session::builder::{AutoDevicePolicy, SessionBuilder},
};
use tokenizers::Tokenizer;

use super::DEFAULT_MAX_LENGTH;

impl HasMaxLength for EmbeddingModel {
    const MAX_LENGTH: usize = DEFAULT_MAX_LENGTH;
}

/// Options for initializing the TextEmbedding model
pub type TextInitOptions = InitOptionsWithLength<EmbeddingModel>;

/// Options for initializing a user-defined embedding model.
///
/// Model files are held by the UserDefinedEmbeddingModel struct
#[derive(Clone)]
#[non_exhaustive]
pub struct InitOptionsUserDefined {
    pub environment: Option<Environment>,
    pub execution_providers: Vec<ExecutionProviderDispatch>,
    pub max_length: usize,
    /// Number of intra-op threads for ONNX Runtime. `None` (the default) uses
    /// every available CPU core via `std::thread::available_parallelism`, split
    /// between `sessions`, or ONNX Runtime's own default when the core count
    /// cannot be read.
    /// Set this to cap CPU usage (e.g. on laptops) at the cost of throughput.
    pub intra_threads: Option<usize>,
    /// Refuse session creation when any graph node would fall back to the CPU
    /// execution provider. This is useful for accelerator conformance tests
    /// and for applications where silent partial placement is incorrect.
    pub disable_cpu_fallback: bool,
    /// Override named free dimensions before ORT optimizes and places the
    /// graph. Static-shape execution providers such as QNN can use this with
    /// one user-defined model session per admitted shape.
    pub dimension_overrides: Vec<(String, i64)>,
    /// ONNX Runtime session configuration entries, applied with
    /// `SessionBuilder::with_config_entry`. Use this for settings that have
    /// no dedicated builder method, such as `mlas.disable_kleidiai`.
    pub session_config: Vec<(String, String)>,
    /// Policy for ONNX Runtime's automatic execution provider selection,
    /// applied with `SessionBuilder::with_auto_device`. `None` (the default)
    /// keeps ort's default, `AutoDevicePolicy::MaxEfficiency`, which registers
    /// CoreML on macOS. `Some(AutoDevicePolicy::PreferCPU)` never registers an
    /// execution provider automatically. Execution providers passed through
    /// `execution_providers` take precedence over automatic selection.
    pub auto_device: Option<AutoDevicePolicy>,
    /// Number of sessions, so that this many calls can run in parallel. Default 1.
    /// Each session holds its own copy of the model weights. Unless `intra_threads`
    /// is set, the cores are split between them.
    pub sessions: usize,
}

impl std::fmt::Debug for InitOptionsUserDefined {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InitOptionsUserDefined")
            .field("environment", &self.environment)
            .field(
                "execution_providers",
                &ProviderNames(&self.execution_providers),
            )
            .field("max_length", &self.max_length)
            .field("intra_threads", &self.intra_threads)
            .field("disable_cpu_fallback", &self.disable_cpu_fallback)
            .field("dimension_overrides", &self.dimension_overrides)
            .field("session_config", &self.session_config)
            .field("auto_device", &self.auto_device)
            .field("sessions", &self.sessions)
            .finish()
    }
}

impl InitOptionsUserDefined {
    pub fn new() -> Self {
        Self {
            ..Default::default()
        }
    }

    pub fn with_environment(mut self, environment: Environment) -> Self {
        self.environment = Some(environment);
        self
    }

    pub fn with_execution_providers(
        mut self,
        execution_providers: Vec<ExecutionProviderDispatch>,
    ) -> Self {
        self.execution_providers = execution_providers;
        self
    }

    pub fn with_max_length(mut self, max_length: usize) -> Self {
        self.max_length = max_length;
        self
    }

    /// Set the number of intra-op threads ONNX Runtime uses. By default
    /// (`None`) the number of available CPU cores is used, or ONNX Runtime's
    /// default if it cannot be determined. Capping this can limit CPU usage at
    /// the cost of per-inference throughput.
    pub fn with_intra_threads(mut self, intra_threads: usize) -> Self {
        self.intra_threads = Some(intra_threads);
        self
    }

    pub fn with_disable_cpu_fallback(mut self, disable: bool) -> Self {
        self.disable_cpu_fallback = disable;
        self
    }

    pub fn with_dimension_override(mut self, name: impl Into<String>, size: i64) -> Self {
        self.dimension_overrides.push((name.into(), size));
        self
    }

    /// Add an ONNX Runtime session configuration entry, applied with
    /// `SessionBuilder::with_config_entry`. Call it once per entry.
    /// Example: `.with_session_config("mlas.disable_kleidiai", "1")`.
    pub fn with_session_config(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.session_config.push((key.into(), value.into()));
        self
    }

    /// Set the policy for ONNX Runtime's automatic execution provider
    /// selection, applied with `SessionBuilder::with_auto_device`.
    /// Example: `.with_auto_device(AutoDevicePolicy::PreferCPU)` keeps every
    /// node on the CPU when no execution provider is registered explicitly.
    pub fn with_auto_device(mut self, policy: AutoDevicePolicy) -> Self {
        self.auto_device = Some(policy);
        self
    }

    /// Set the number of sessions, so that this many calls can run in parallel.
    pub fn with_sessions(mut self, sessions: usize) -> Self {
        self.sessions = sessions;
        self
    }

    /// A session builder with every option applied, plus the max length and session count.
    pub(crate) fn into_session_builder(self) -> Result<(SessionBuilder, usize, usize)> {
        let Self {
            environment,
            execution_providers,
            max_length,
            intra_threads,
            disable_cpu_fallback,
            dimension_overrides,
            session_config,
            auto_device,
            sessions,
        } = self;

        let builder_error = |err: ort::Error<SessionBuilder>| Error::OrtBuilder(err.to_string());
        let mut builder = init_session_builder(
            environment,
            execution_providers,
            intra_threads,
            session_config,
            auto_device,
            sessions,
        )?;
        if disable_cpu_fallback {
            builder = builder.with_disable_cpu_fallback().map_err(builder_error)?;
        }
        for (name, size) in dimension_overrides {
            builder = builder
                .with_dimension_override(name, size)
                .map_err(builder_error)?;
        }
        Ok((builder, max_length, sessions))
    }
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
            sessions: 1,
        }
    }
}

/// Convert InitOptions to InitOptionsUserDefined
///
/// This is useful when the user wants to use the same options for both the default and user-defined models.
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
            sessions: options.sessions,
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
    /// Not used when embedding: models of every quantization are batched the same way.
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

/// A sentence-transformers repo on the Hugging Face Hub, for [`TextEmbedding::from_hf`]. A `&str`
/// or `String` with the repo id converts into one.
#[cfg(feature = "hf-hub")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfModel {
    pub(crate) repo_id: String,
    pub(crate) revision: Option<String>,
    pub(crate) pooling: Option<Pooling>,
}

#[cfg(feature = "hf-hub")]
impl HfModel {
    pub fn new(repo_id: impl Into<String>) -> Self {
        Self {
            repo_id: repo_id.into(),
            revision: None,
            pooling: None,
        }
    }

    /// Loads this branch, tag or commit of the repo instead of `main`. With a commit hash, the
    /// files can't change under you.
    pub fn with_revision(mut self, revision: impl Into<String>) -> Self {
        self.revision = Some(revision.into());
        self
    }

    /// Pools this way instead of by the repo's `1_Pooling/config.json`, for a repo that has none.
    pub fn with_pooling(mut self, pooling: Pooling) -> Self {
        self.pooling = Some(pooling);
        self
    }
}

#[cfg(feature = "hf-hub")]
impl From<&str> for HfModel {
    fn from(repo_id: &str) -> Self {
        Self::new(repo_id)
    }
}

#[cfg(feature = "hf-hub")]
impl From<String> for HfModel {
    fn from(repo_id: String) -> Self {
        Self::new(repo_id)
    }
}

/// Rust representation of the TextEmbedding model
pub struct TextEmbedding {
    pub tokenizer: Tokenizer,
    pub(crate) pooling: Option<Pooling>,
    pub(crate) session: SessionPool,
    pub(crate) need_token_type_ids: bool,
    /// The sequence length of a model that takes only one.
    pub(crate) input_shape: crate::common::InputShape,
    pub(crate) output_key: Option<OutputKey>,
    pub(crate) query_prompt: Option<String>,
    pub(crate) passage_prompt: Option<String>,
    /// The prompt that [`TextEmbedding::embed`] adds, a repo's `default_prompt_name`.
    pub(crate) default_prompt: Option<String>,
    pub(crate) dim: Option<usize>,
    pub(crate) matryoshka: Option<super::output::Matryoshka>,
    pub(crate) output_dim: Option<usize>,
    /// The task names of a multi-task model, in the order of their ids.
    pub(crate) tasks: &'static [&'static str],
    /// The task [`TextEmbedding::embed`] runs, for a multi-task model.
    pub(crate) task: Option<i64>,
    /// The Dense layers that run after pooling, in order.
    pub(crate) dense: Vec<super::dense::Dense>,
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
