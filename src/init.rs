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

/// The docs of the session fields that every options struct has.
macro_rules! field_doc {
    (intra_threads) => {
        "Number of intra-op threads for ONNX Runtime. `None` (the default) uses
every available CPU core via `std::thread::available_parallelism`, or
ONNX Runtime's own default when the core count cannot be read.
Set this to cap CPU usage (e.g. on laptops) at the cost of throughput."
    };
    (session_config) => {
        "ONNX Runtime session configuration entries, applied with
`SessionBuilder::with_config_entry`. Use this for settings that have
no dedicated builder method, such as `mlas.disable_kleidiai`."
    };
    (auto_device) => {
        "Policy for ONNX Runtime's automatic execution provider selection,
applied with `SessionBuilder::with_auto_device`. `None` (the default)
keeps ort's default, `AutoDevicePolicy::MaxEfficiency`, which registers
CoreML on macOS. `Some(AutoDevicePolicy::PreferCPU)` never registers an
execution provider automatically. Execution providers passed through
`execution_providers` take precedence over automatic selection."
    };
}
pub(crate) use field_doc;

/// The `Debug` value of an options field. Execution providers show by name.
macro_rules! debug_value {
    (execution_providers, $value:expr) => {
        &$crate::init::ProviderNames(&$value)
    };
    ($field:ident, $value:expr) => {
        &$value
    };
}
pub(crate) use debug_value;

/// An options struct with its `Debug` and `session_builder`. The struct has the fields
/// `environment`, `execution_providers`, `intra_threads`, `session_config`, and `auto_device`.
macro_rules! options_struct {
    ($(#[$meta:meta])* pub struct $Name:ident $(<$M:ident>)? {
        $($(#[$field_meta:meta])* pub $field:ident: $ty:ty,)*
    }) => {
        $(#[$meta])*
        pub struct $Name $(<$M>)? {
            $($(#[$field_meta])* pub $field: $ty,)*
        }

        impl $(<$M: std::fmt::Debug>)? std::fmt::Debug for $Name $(<$M>)? {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct(stringify!($Name))
                    $(.field(stringify!($field), $crate::init::debug_value!($field, self.$field)))*
                    .finish()
            }
        }

        impl $(<$M>)? $Name $(<$M>)? {
            /// A session builder with the session options, which it takes out of `self`.
            #[allow(dead_code)]
            pub(crate) fn session_builder(
                &mut self,
            ) -> $crate::Result<ort::session::builder::SessionBuilder> {
                $crate::common::init_session_builder(
                    self.environment.take(),
                    std::mem::take(&mut self.execution_providers),
                    self.intra_threads,
                    std::mem::take(&mut self.session_config),
                    self.auto_device.take(),
                )
            }
        }
    };
}
pub(crate) use options_struct;

/// The setters of the session fields that every options struct has.
macro_rules! session_setters {
    () => {
        pub fn with_environment(mut self, environment: ort::environment::Environment) -> Self {
            self.environment = Some(environment);
            self
        }

        /// Set the execution providers for the model
        pub fn with_execution_providers(
            mut self,
            execution_providers: Vec<ort::ep::ExecutionProviderDispatch>,
        ) -> Self {
            self.execution_providers = execution_providers;
            self
        }

        /// Set the number of intra-op threads ONNX Runtime uses. By default
        /// (`None`) all available CPU cores are used. Capping this limits CPU
        /// usage at the cost of per-inference throughput.
        pub fn with_intra_threads(mut self, intra_threads: usize) -> Self {
            self.intra_threads = Some(intra_threads);
            self
        }

        /// Add an ONNX Runtime session configuration entry, applied with
        /// `SessionBuilder::with_config_entry`. Call it once per entry.
        /// Example: `.with_session_config("mlas.disable_kleidiai", "1")`.
        pub fn with_session_config(
            mut self,
            key: impl Into<String>,
            value: impl Into<String>,
        ) -> Self {
            self.session_config.push((key.into(), value.into()));
            self
        }

        /// Set the policy for ONNX Runtime's automatic execution provider
        /// selection, applied with `SessionBuilder::with_auto_device`.
        /// Example: `.with_auto_device(AutoDevicePolicy::PreferCPU)` keeps every
        /// node on the CPU when no execution provider is registered explicitly.
        pub fn with_auto_device(mut self, policy: ort::session::builder::AutoDevicePolicy) -> Self {
            self.auto_device = Some(policy);
            self
        }
    };
}
pub(crate) use session_setters;

/// The setters of the options of a user-defined text model.
macro_rules! user_defined_setters {
    () => {
        /// Set the maximum sequence length
        pub fn with_max_length(mut self, max_length: usize) -> Self {
            self.max_length = max_length;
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

        /// A session builder with every option applied, plus the requested tokenizer max length.
        pub(crate) fn into_session_builder(
            mut self,
        ) -> crate::Result<(ort::session::builder::SessionBuilder, usize)> {
            let builder_error = |err: ort::Error<ort::session::builder::SessionBuilder>| {
                crate::Error::OrtBuilder(err.to_string())
            };
            let mut builder = self.session_builder()?;
            if self.disable_cpu_fallback {
                builder = builder.with_disable_cpu_fallback().map_err(builder_error)?;
            }
            for (name, size) in self.dimension_overrides {
                builder = builder
                    .with_dimension_override(name, size)
                    .map_err(builder_error)?;
            }
            Ok((builder, self.max_length))
        }
    };
}
pub(crate) use user_defined_setters;

/// The setters of the options of a model from the Hugging Face Hub.
macro_rules! model_setters {
    ($Name:ident) => {
        #[doc = concat!("Create a new ", stringify!($Name), " with the given model name")]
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

        /// Set whether to show download progress
        pub fn with_show_download_progress(mut self, show_download_progress: bool) -> Self {
            self.show_download_progress = show_download_progress;
            self
        }

        $crate::init::session_setters!();
    };
}

pub trait HasMaxLength {
    const MAX_LENGTH: usize;
}

options_struct! {
    #[derive(Clone)]
    #[non_exhaustive]
    pub struct InitOptionsWithLength<M> {
        pub model_name: M,
        pub environment: Option<Environment>,
        pub execution_providers: Vec<ExecutionProviderDispatch>,
        pub cache_dir: PathBuf,
        pub show_download_progress: bool,
        pub max_length: usize,
        #[doc = field_doc!(intra_threads)]
        pub intra_threads: Option<usize>,
        #[doc = field_doc!(session_config)]
        pub session_config: Vec<(String, String)>,
        #[doc = field_doc!(auto_device)]
        pub auto_device: Option<AutoDevicePolicy>,
    }
}

options_struct! {
    #[derive(Clone)]
    #[non_exhaustive]
    pub struct InitOptions<M> {
        pub model_name: M,
        pub environment: Option<Environment>,
        pub execution_providers: Vec<ExecutionProviderDispatch>,
        pub cache_dir: PathBuf,
        pub show_download_progress: bool,
        #[doc = field_doc!(intra_threads)]
        pub intra_threads: Option<usize>,
        #[doc = field_doc!(session_config)]
        pub session_config: Vec<(String, String)>,
        #[doc = field_doc!(auto_device)]
        pub auto_device: Option<AutoDevicePolicy>,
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
        }
    }
}

impl<M: Default + HasMaxLength> InitOptionsWithLength<M> {
    model_setters!(InitOptionsWithLength);

    /// Set the maximum length
    pub fn with_max_length(mut self, max_length: usize) -> Self {
        self.max_length = max_length;
        self
    }
}

impl<M: Default> InitOptions<M> {
    model_setters!(InitOptions);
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
