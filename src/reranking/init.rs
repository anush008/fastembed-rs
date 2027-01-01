use super::DEFAULT_MAX_LENGTH;
use crate::{
    common::{init_session_builder, Error, Result},
    init::{HasMaxLength, InitOptionsWithLength, ProviderNames},
    RerankerModel, TokenizerFiles,
};
use ort::{
    environment::Environment,
    ep::ExecutionProviderDispatch,
    session::builder::{AutoDevicePolicy, SessionBuilder},
};
use std::path::PathBuf;
use tokenizers::Tokenizer;

pub struct TextRerank {
    pub tokenizer: Tokenizer,
    pub(crate) session: crate::common::SessionPool,
    pub(crate) need_token_type_ids: bool,
    pub(crate) input_shape: crate::common::InputShape,
}

// `tokenizers::Tokenizer` has no `Debug` in 1.0, so the tokenizer is left out.
impl std::fmt::Debug for TextRerank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextRerank")
            .field("session", &self.session)
            .field("need_token_type_ids", &self.need_token_type_ids)
            .finish_non_exhaustive()
    }
}

impl HasMaxLength for RerankerModel {
    const MAX_LENGTH: usize = DEFAULT_MAX_LENGTH;
}

/// Options for initializing the reranking models
pub type RerankInitOptions = InitOptionsWithLength<RerankerModel>;

/// Options for initializing a user-defined reranking model.
///
/// Model files are held by the [`UserDefinedRerankingModel`] struct.
#[derive(Clone)]
#[non_exhaustive]
pub struct RerankInitOptionsUserDefined {
    pub environment: Option<Environment>,
    pub execution_providers: Vec<ExecutionProviderDispatch>,
    pub max_length: usize,
    /// Number of intra-op threads for ONNX Runtime. `None` (the default) uses
    /// every available CPU core via `std::thread::available_parallelism`, split
    /// between `sessions`, or ONNX Runtime's own default when the core count
    /// cannot be read.
    /// Set this to cap CPU usage (e.g. on laptops) at the cost of throughput.
    pub intra_threads: Option<usize>,
    /// Refuse session creation when any graph node would fall back to ORT's
    /// default CPU execution provider.
    pub disable_cpu_fallback: bool,
    /// Override named free dimensions before ORT optimizes and places the
    /// user-defined reranker graph.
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
            sessions: 1,
        }
    }
}

impl std::fmt::Debug for RerankInitOptionsUserDefined {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RerankInitOptionsUserDefined")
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

impl RerankInitOptionsUserDefined {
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

    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_environment(mut self, environment: Environment) -> Self {
        self.environment = Some(environment);
        self
    }

    /// Set the execution providers for the model
    pub fn with_execution_providers(
        mut self,
        execution_providers: Vec<ExecutionProviderDispatch>,
    ) -> Self {
        self.execution_providers = execution_providers;
        self
    }

    /// Set the maximum sequence length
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
}

/// Convert RerankInitOptions to RerankInitOptionsUserDefined
///
/// This is useful when the user wants to use the same options for both the default and user-defined models.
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
            sessions: options.sessions,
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
