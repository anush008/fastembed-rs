use crate::get_cache_dir;
use ort::{
    environment::Environment, ep::ExecutionProviderDispatch, session::builder::AutoDevicePolicy,
};
use std::{fmt, path::PathBuf};

pub(crate) struct ProviderNames<'a>(pub(crate) &'a [ExecutionProviderDispatch]);

impl fmt::Debug for ProviderNames<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(self.0.iter().map(|ep| ep.name()))
            .finish()
    }
}

pub trait HasMaxLength {
    const MAX_LENGTH: usize;
}

#[derive(Clone)]
#[non_exhaustive]
pub struct InitOptionsWithLength<M> {
    pub model_name: M,
    pub environment: Option<Environment>,
    pub execution_providers: Vec<ExecutionProviderDispatch>,
    pub cache_dir: PathBuf,
    pub show_download_progress: bool,
    pub max_length: usize,
    /// Number of intra-op threads for ONNX Runtime. `None` (the default) uses
    /// every available CPU core via `std::thread::available_parallelism`, or
    /// ONNX Runtime's own default when the core count cannot be read.
    /// Set this to cap CPU usage (e.g. on laptops) at the cost of throughput.
    pub intra_threads: Option<usize>,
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
    /// Number of ONNX Runtime sessions the model keeps, 1 by default. Calls made from
    /// different threads at once run on different sessions in parallel, and wait for a free
    /// session when all are busy. Each session holds its own copy of the model weights, so
    /// memory grows with this number. When `intra_threads` is `None`, the CPU cores are split
    /// evenly between the sessions.
    pub sessions: usize,
}

#[derive(Clone)]
#[non_exhaustive]
pub struct InitOptions<M> {
    pub model_name: M,
    pub environment: Option<Environment>,
    pub execution_providers: Vec<ExecutionProviderDispatch>,
    pub cache_dir: PathBuf,
    pub show_download_progress: bool,
    /// Number of intra-op threads for ONNX Runtime. `None` (the default) uses
    /// every available CPU core via `std::thread::available_parallelism`, or
    /// ONNX Runtime's own default when the core count cannot be read.
    /// Set this to cap CPU usage (e.g. on laptops) at the cost of throughput.
    pub intra_threads: Option<usize>,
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
    /// Number of ONNX Runtime sessions the model keeps, 1 by default. Calls made from
    /// different threads at once run on different sessions in parallel, and wait for a free
    /// session when all are busy. Each session holds its own copy of the model weights, so
    /// memory grows with this number. When `intra_threads` is `None`, the CPU cores are split
    /// evenly between the sessions.
    pub sessions: usize,
}

impl<M: fmt::Debug> fmt::Debug for InitOptionsWithLength<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InitOptionsWithLength")
            .field("model_name", &self.model_name)
            .field("environment", &self.environment)
            .field(
                "execution_providers",
                &ProviderNames(&self.execution_providers),
            )
            .field("cache_dir", &self.cache_dir)
            .field("show_download_progress", &self.show_download_progress)
            .field("max_length", &self.max_length)
            .field("intra_threads", &self.intra_threads)
            .field("session_config", &self.session_config)
            .field("auto_device", &self.auto_device)
            .field("sessions", &self.sessions)
            .finish()
    }
}

impl<M: fmt::Debug> fmt::Debug for InitOptions<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InitOptions")
            .field("model_name", &self.model_name)
            .field("environment", &self.environment)
            .field(
                "execution_providers",
                &ProviderNames(&self.execution_providers),
            )
            .field("cache_dir", &self.cache_dir)
            .field("show_download_progress", &self.show_download_progress)
            .field("intra_threads", &self.intra_threads)
            .field("session_config", &self.session_config)
            .field("auto_device", &self.auto_device)
            .field("sessions", &self.sessions)
            .finish()
    }
}

impl<M: Default + HasMaxLength> Default for InitOptionsWithLength<M> {
    fn default() -> Self {
        Self {
            model_name: M::default(),
            environment: None,
            execution_providers: Default::default(),
            cache_dir: get_cache_dir().into(),
            show_download_progress: true,
            max_length: M::MAX_LENGTH,
            intra_threads: None,
            session_config: Vec::new(),
            auto_device: None,
            sessions: 1,
        }
    }
}

impl<M: Default> Default for InitOptions<M> {
    fn default() -> Self {
        Self {
            model_name: M::default(),
            environment: None,
            execution_providers: Default::default(),
            cache_dir: get_cache_dir().into(),
            show_download_progress: true,
            intra_threads: None,
            session_config: Vec::new(),
            auto_device: None,
            sessions: 1,
        }
    }
}

impl<M: Default + HasMaxLength> InitOptionsWithLength<M> {
    /// Create a new InitOptionsWithLength with the given model name
    pub fn new(model_name: M) -> Self {
        Self {
            model_name,
            ..Default::default()
        }
    }

    /// Set the maximum length
    pub fn with_max_length(mut self, max_length: usize) -> Self {
        self.max_length = max_length;
        self
    }

    /// Set the cache directory for the model file
    pub fn with_cache_dir(mut self, cache_dir: PathBuf) -> Self {
        self.cache_dir = cache_dir;
        self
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

    /// Set the number of intra-op threads ONNX Runtime uses. By default
    /// (`None`) the number of available CPU cores is used, or ONNX Runtime's
    /// default if it cannot be determined. Capping this can limit CPU usage at
    /// the cost of per-inference throughput.
    pub fn with_intra_threads(mut self, intra_threads: usize) -> Self {
        self.intra_threads = Some(intra_threads);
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

    /// Set the number of ONNX Runtime sessions the model keeps, so that this many calls from
    /// different threads can run at the same time. Each session holds its own copy of the
    /// model weights. See the `sessions` field.
    pub fn with_sessions(mut self, sessions: usize) -> Self {
        self.sessions = sessions;
        self
    }

    /// Set whether to show download progress
    pub fn with_show_download_progress(mut self, show_download_progress: bool) -> Self {
        self.show_download_progress = show_download_progress;
        self
    }
}

impl<M: Default> InitOptions<M> {
    /// Create a new InitOptions with the given model name
    pub fn new(model_name: M) -> Self {
        Self {
            model_name,
            ..Default::default()
        }
    }

    /// Set the cache directory for the model file
    pub fn with_cache_dir(mut self, cache_dir: PathBuf) -> Self {
        self.cache_dir = cache_dir;
        self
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

    /// Set the number of intra-op threads ONNX Runtime uses. By default
    /// (`None`) the number of available CPU cores is used, or ONNX Runtime's
    /// default if it cannot be determined. Capping this can limit CPU usage at
    /// the cost of per-inference throughput.
    pub fn with_intra_threads(mut self, intra_threads: usize) -> Self {
        self.intra_threads = Some(intra_threads);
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

    /// Set the number of ONNX Runtime sessions the model keeps, so that this many calls from
    /// different threads can run at the same time. Each session holds its own copy of the
    /// model weights. See the `sessions` field.
    pub fn with_sessions(mut self, sessions: usize) -> Self {
        self.sessions = sessions;
        self
    }

    /// Set whether to show download progress
    pub fn with_show_download_progress(mut self, show_download_progress: bool) -> Self {
        self.show_download_progress = show_download_progress;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intra_threads_defaults_none_and_builder_sets() {
        let o = InitOptions::<crate::ImageEmbeddingModel>::default();
        assert_eq!(o.intra_threads, None);
        let o = o.with_intra_threads(4);
        assert_eq!(o.intra_threads, Some(4));
    }
}
