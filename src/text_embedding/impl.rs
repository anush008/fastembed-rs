//! The definition of the main struct for text embeddings - [`TextEmbedding`].

#[cfg(feature = "hf-hub")]
use crate::common::HubRepo;
#[cfg(feature = "hf-hub")]
use crate::common::{init_session_builder, load_tokenizer_hf_hub};
use crate::{
    common::{
        encode_unpadded, load_tokenizer, pad_to_batch, run_length_sorted, token_counts,
        EncodedBatch, Error, Result, SessionPool,
    },
    models::{text_embedding::models_list, ModelTrait},
    pooling::Pooling,
    Embedding, EmbeddingModel, EmbeddingOutput, ModelInfo, OutputKey, QuantizationMode,
    SingleBatchOutput,
};
#[cfg(feature = "hf-hub")]
use std::path::PathBuf;
use tokenizers::Tokenizer;

use super::{
    output, InitOptionsUserDefined, TextEmbedding, UserDefinedEmbeddingModel, DEFAULT_BATCH_SIZE,
};
#[cfg(feature = "hf-hub")]
use super::{HfModel, TextInitOptions};

impl TextEmbedding {
    /// Try to create a new TextEmbedding instance
    ///
    /// Uses the highest level of Graph optimization
    ///
    /// By default, uses the number of available CPU cores for intra-op threads, or
    /// ONNX Runtime's default if that count is unavailable. Set `options.intra_threads`
    /// to override it.
    #[cfg(feature = "hf-hub")]
    pub fn try_new(options: TextInitOptions) -> Result<Self> {
        let TextInitOptions {
            max_length,
            model_name,
            environment,
            execution_providers,
            cache_dir,
            show_download_progress,
            intra_threads,
            session_config,
            auto_device,
            sessions,
        } = options;

        let model_repo = TextEmbedding::retrieve_model(
            model_name.clone(),
            cache_dir.clone(),
            show_download_progress,
        )?;

        let model_info = TextEmbedding::get_model_info(&model_name)?;
        let model_file_reference = crate::common::onnx_model_file(
            &model_repo,
            &model_info.model_file,
            &model_info.additional_files,
        )?;

        let post_processing = TextEmbedding::get_default_pooling_method(&model_name);

        let mut session_builder = init_session_builder(
            environment,
            execution_providers,
            intra_threads,
            session_config,
            auto_device,
            sessions,
        )?;
        let session = SessionPool::build(sessions, || {
            Ok(session_builder.commit_from_file(&model_file_reference)?)
        })?;

        // SigLIP pools the last position, so its texts are padded to the length it was trained on,
        // whatever they are truncated to.
        let fixed_length = (model_name == EmbeddingModel::SigLIP2Base).then_some(64);
        let max_length = fixed_length
            .or(max_seq_length(&model_name))
            .map_or(max_length, |length| max_length.min(length));
        let tokenizer = load_tokenizer_hf_hub(model_repo, max_length)?;
        let mut model = Self::new(
            tokenizer,
            session,
            post_processing,
            model_info.output_key.clone(),
        );
        model.query_prompt = model_info.query_prompt.clone();
        model.passage_prompt = model_info.passage_prompt.clone();
        model.dim = Some(model_info.dim);
        model.matryoshka = matryoshka(&model_name);
        if fixed_length.is_some() {
            model.input_shape.length = fixed_length;
        }
        if model_name == EmbeddingModel::JinaEmbeddingsV3 {
            model.tasks = &[
                "retrieval.query",
                "retrieval.passage",
                "separation",
                "classification",
                "text-matching",
            ];
            model.task = model.task_id("retrieval.passage");
        }
        Ok(model)
    }

    /// Downloads a sentence-transformers model from the Hugging Face Hub, if it is not in the
    /// cache, and loads it: `onnx/model.onnx` or `model.onnx` with its external data, the
    /// tokenizer, the pooling of `1_Pooling/config.json`, the `max_seq_length` of
    /// `sentence_bert_config.json` and the query and document prompts of
    /// `config_sentence_transformers.json`, which [`Self::query_embed`] and
    /// [`Self::passage_embed`] add. [`Self::embed`] adds the prompt that `default_prompt_name`
    /// names, if any. Dense layers after pooling run from their `model.safetensors`. Vectors
    /// are L2-normalized.
    ///
    /// Use it for a model that [`EmbeddingModel`] doesn't list. The cache is the one of
    /// [`TextInitOptions`]. Pass an [`HfModel`] to pin a commit, or to give the pooling of the
    /// model card for a repo without `1_Pooling/config.json`.
    #[cfg(feature = "hf-hub")]
    pub fn from_hf(model: impl Into<HfModel>, options: InitOptionsUserDefined) -> Result<Self> {
        let HfModel {
            repo_id,
            revision,
            pooling,
        } = model.into();
        let repo_id = repo_id.as_str();
        let repo = crate::common::pull_from_hf_revision(
            repo_id.to_string(),
            revision,
            PathBuf::from(crate::common::get_cache_dir()),
            true,
        )?;
        let tokenizer_path = repo.file("tokenizer.json")?;
        let optional = |file: &str| -> Result<Option<PathBuf>> {
            repo.get_optional(file, &tokenizer_path)
                .map_err(|e| Error::ModelRetrieval {
                    repo: repo_id.to_string(),
                    file: file.to_string(),
                    source: Box::new(e),
                })
        };
        let json = |file: &str| -> Result<Option<serde_json::Value>> {
            let Some(path) = optional(file)? else {
                return Ok(None);
            };
            let bytes = std::fs::read(&path).map_err(|e| crate::common::read_error(&path, e))?;
            serde_json::from_slice(&bytes)
                .map(Some)
                .map_err(|e| Error::Other(format!("{file} of {repo_id}: {e}")))
        };

        let model_path = crate::common::hf_onnx_model(&repo, &tokenizer_path)?;

        let (mut session_builder, max_length, sessions) = options.into_session_builder()?;
        let session = SessionPool::build(sessions, || {
            Ok(session_builder.commit_from_file(&model_path)?)
        })?;
        let outputs: Vec<String> = session
            .get()
            .outputs()
            .iter()
            .map(|output| output.name().to_string())
            .collect();

        let modules = json("modules.json")?;
        let pooling_config = json("1_Pooling/config.json")?;
        let max_seq_length = json("sentence_bert_config.json")?
            .and_then(|config| config["max_seq_length"].as_u64())
            .map_or(max_length, |length| max_length.min(length as usize));
        let config = json("config_sentence_transformers.json")?.unwrap_or_default();
        let prompts = &config["prompts"];
        let prompt = |names: &[&str]| names.iter().find_map(|name| prompts[*name].as_str());
        let default_prompt = config["default_prompt_name"]
            .as_str()
            .and_then(|name| prompt(&[name]));
        // A role without a prompt of its own gets the default one, and an empty prompt is none.
        let or_default = |role: Option<&str>| {
            role.or(default_prompt)
                .filter(|prompt| !prompt.is_empty())
                .map(String::from)
        };
        let query_prompt = or_default(prompt(&["query"]));
        let passage_prompt = or_default(prompt(&["document", "passage", "corpus"]));
        let default_prompt = or_default(None);
        let prompted =
            query_prompt.is_some() || passage_prompt.is_some() || default_prompt.is_some();
        let (pooling, output_key, dense) = pipeline(
            repo_id,
            &outputs,
            modules.as_ref(),
            pooling_config.as_ref(),
            pooling,
            prompted,
        )?;

        let dense = dense
            .iter()
            .map(|path| {
                let config = json(&format!("{path}/config.json"))?.unwrap_or_default();
                let file = format!("{path}/model.safetensors");
                let weights = optional(&file)?.ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "{repo_id} has no {file}, the only format of Dense weights that \
                        fastembed reads"
                    ))
                })?;
                let weights =
                    std::fs::read(&weights).map_err(|e| crate::common::read_error(&weights, e))?;
                super::dense::Dense::new(&config, &weights)
            })
            .collect::<Result<Vec<_>>>()?;
        let tokenizer = load_tokenizer_hf_hub(repo, max_seq_length)?;
        let mut model = Self::new(tokenizer, session, pooling, output_key);
        model.query_prompt = query_prompt;
        model.passage_prompt = passage_prompt;
        model.default_prompt = default_prompt;
        model.dense = dense;
        Ok(model)
    }

    /// Create a TextEmbedding instance from model files provided by the user.
    ///
    /// This can be used for 'bring your own' embedding models
    pub fn try_new_from_user_defined(
        model: UserDefinedEmbeddingModel,
        options: InitOptionsUserDefined,
    ) -> Result<Self> {
        let (mut session_builder, max_length, sessions) = options.into_session_builder()?;
        for external_initializer_file in model.external_initializers {
            session_builder = session_builder
                .with_external_initializer_file_in_memory(
                    external_initializer_file.file_name,
                    external_initializer_file.buffer.into(),
                )
                .map_err(|err| Error::OrtBuilder(err.to_string()))?;
        }
        let session = SessionPool::build(sessions, || {
            Ok(session_builder.commit_from_memory(&model.onnx_file)?)
        })?;

        let tokenizer = load_tokenizer(model.tokenizer_files, max_length)?;
        Ok(Self::new(
            tokenizer,
            session,
            model.pooling,
            model.output_key,
        ))
    }

    /// Private method to return an instance
    fn new(
        tokenizer: Tokenizer,
        session: SessionPool,
        post_process: Option<Pooling>,
        output_key: Option<OutputKey>,
    ) -> Self {
        let need_token_type_ids = session
            .input_names()
            .iter()
            .any(|name| name == "token_type_ids");
        let input_shape = session.input_shape();

        Self {
            tokenizer,
            session,
            need_token_type_ids,
            input_shape,
            pooling: post_process,
            output_key,
            query_prompt: None,
            passage_prompt: None,
            default_prompt: None,
            dim: None,
            matryoshka: None,
            output_dim: None,
            tasks: &[],
            dense: Vec::new(),
            task: None,
        }
    }

    /// Sets the task that [`TextEmbedding::embed`] runs, for a model trained on several. For
    /// jina-embeddings-v3: `retrieval.query`, `retrieval.passage` (the default), `separation`,
    /// `classification` and `text-matching`. [`TextEmbedding::query_embed`] and
    /// [`TextEmbedding::passage_embed`] always run the retrieval tasks.
    pub fn with_task(mut self, task: &str) -> Result<Self> {
        if self.tasks.is_empty() {
            return Err(Error::InvalidArgument(
                "This model has no tasks to choose from".into(),
            ));
        }
        self.task = Some(self.task_id(task).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "Unknown task {task}, expected one of {}",
                self.tasks.join(", ")
            ))
        })?);
        Ok(self)
    }

    fn task_id(&self, task: &str) -> Option<i64> {
        self.tasks
            .iter()
            .position(|&name| name == task)
            .map(|id| id as i64)
    }

    /// Shortens the vectors returned by [`TextEmbedding::embed`] to their first `dim` values,
    /// re-normalized (Matryoshka). Supported models and sizes, from their model cards:
    /// nomic-embed-text-v1.5 `64..=768`, mxbai-embed-large-v1 `128..=1024`,
    /// embeddinggemma-300m `128..=768`, gte-multilingual-base `128..=768`,
    /// polaris-embed-base-en-v1 `256..=768`, snowflake-arctic-embed-m-v2.0 `256..=768`,
    /// snowflake-arctic-embed-l-v2.0 `256..=1024`, and
    /// jina-embeddings-v3 and Qwen3-Embedding-0.6B `32..=1024`, including their quantized
    /// variants.
    pub fn with_output_dim(mut self, dim: usize) -> Result<Self> {
        let (Some(full), Some(matryoshka)) = (self.dim, self.matryoshka) else {
            return Err(Error::InvalidArgument(
                "This model does not support shorter vectors (Matryoshka)".into(),
            ));
        };
        if !(matryoshka.min_dim..=full).contains(&dim) {
            return Err(Error::InvalidArgument(format!(
                "Output dim {dim} must be between {} and {full}",
                matryoshka.min_dim
            )));
        }
        self.output_dim = (dim < full).then_some(dim);
        Ok(self)
    }

    /// The size of the vectors returned by [`TextEmbedding::embed`]. `None` for user-defined models.
    pub fn output_dim(&self) -> Option<usize> {
        self.output_dim.or(self.dim)
    }
    /// Return the TextEmbedding model's directory from cache or remote retrieval
    #[cfg(feature = "hf-hub")]
    fn retrieve_model(
        model: EmbeddingModel,
        cache_dir: PathBuf,
        show_download_progress: bool,
    ) -> Result<HubRepo> {
        use crate::common::pull_from_hf;

        let model_code = TextEmbedding::get_model_info(&model)?.model_code.clone();
        pull_from_hf(model_code, cache_dir, show_download_progress)
    }

    pub fn get_default_pooling_method(model_name: &EmbeddingModel) -> Option<Pooling> {
        match model_name {
            EmbeddingModel::AllMiniLML6V2 => Some(Pooling::Mean),
            EmbeddingModel::AllMiniLML6V2Q => Some(Pooling::Mean),
            EmbeddingModel::AllMiniLML12V2 => Some(Pooling::Mean),
            EmbeddingModel::AllMiniLML12V2Q => Some(Pooling::Mean),

            EmbeddingModel::BGEBaseENV15 => Some(Pooling::Cls),
            EmbeddingModel::BGEBaseENV15Q => Some(Pooling::Cls),
            EmbeddingModel::BGELargeENV15 => Some(Pooling::Cls),
            EmbeddingModel::BGELargeENV15Q => Some(Pooling::Cls),
            EmbeddingModel::BGESmallENV15 => Some(Pooling::Cls),
            EmbeddingModel::BGESmallENV15Q => Some(Pooling::Cls),
            EmbeddingModel::BGESmallZHV15 => Some(Pooling::Cls),
            EmbeddingModel::BGELargeZHV15 => Some(Pooling::Cls),
            EmbeddingModel::BGEM3 => Some(Pooling::Cls),

            EmbeddingModel::NomicEmbedTextV1 => Some(Pooling::Mean),
            EmbeddingModel::NomicEmbedTextV15 => Some(Pooling::Mean),
            EmbeddingModel::NomicEmbedTextV15Q => Some(Pooling::Mean),

            EmbeddingModel::ParaphraseMLMiniLML12V2 => Some(Pooling::Mean),
            EmbeddingModel::ParaphraseMLMiniLML12V2Q => Some(Pooling::Mean),
            EmbeddingModel::ParaphraseMLMpnetBaseV2 => Some(Pooling::Mean),
            EmbeddingModel::AllMpnetBaseV2 => Some(Pooling::Mean),

            EmbeddingModel::ModernBertEmbedLarge => Some(Pooling::Mean),

            EmbeddingModel::MultilingualE5Base => Some(Pooling::Mean),
            EmbeddingModel::MultilingualE5Small => Some(Pooling::Mean),
            EmbeddingModel::MultilingualE5Large => Some(Pooling::Mean),

            EmbeddingModel::MxbaiEmbedLargeV1 => Some(Pooling::Cls),
            EmbeddingModel::MxbaiEmbedLargeV1Q => Some(Pooling::Cls),

            EmbeddingModel::GTEBaseENV15 => Some(Pooling::Cls),
            EmbeddingModel::GTEMultilingualBase => Some(Pooling::Cls),
            EmbeddingModel::SnowflakeArcticEmbedLV2 => Some(Pooling::Cls),
            EmbeddingModel::E5SmallV2 => Some(Pooling::Mean),
            EmbeddingModel::E5BaseV2 => Some(Pooling::Mean),
            EmbeddingModel::E5LargeV2 => Some(Pooling::Mean),
            EmbeddingModel::MultilingualE5LargeInstruct => Some(Pooling::Mean),
            EmbeddingModel::GTESmall => Some(Pooling::Mean),
            EmbeddingModel::UAELargeV1 => Some(Pooling::Cls),
            EmbeddingModel::ParaphraseMiniLML3V2 => Some(Pooling::Mean),
            EmbeddingModel::ParaphraseMiniLML6V2 => Some(Pooling::Mean),
            EmbeddingModel::ParaphraseMpnetBaseV2 => Some(Pooling::Mean),
            EmbeddingModel::MultiQAMiniLML6CosV1 => Some(Pooling::Mean),
            EmbeddingModel::AllDistilrobertaV1 => Some(Pooling::Mean),
            EmbeddingModel::AllRobertaLargeV1 => Some(Pooling::Mean),
            EmbeddingModel::MsMarcoDistilbertBaseTasB => Some(Pooling::Cls),
            EmbeddingModel::SnowflakeArcticEmbedMV2 => Some(Pooling::Cls),
            EmbeddingModel::GTEBaseENV15Q => Some(Pooling::Cls),
            EmbeddingModel::GTELargeENV15 => Some(Pooling::Cls),
            EmbeddingModel::GTELargeENV15Q => Some(Pooling::Cls),

            EmbeddingModel::ClipVitB32 => Some(Pooling::Mean),

            EmbeddingModel::SigLIP2Base => Some(Pooling::Cls),
            EmbeddingModel::JinaClipV1 => Some(Pooling::Cls),
            EmbeddingModel::JinaEmbeddingsV2BaseCode => Some(Pooling::Mean),
            EmbeddingModel::JinaEmbeddingsV2BaseEN => Some(Pooling::Mean),
            EmbeddingModel::JinaEmbeddingsV2SmallEN => Some(Pooling::Mean),
            EmbeddingModel::JinaEmbeddingsV2BaseDE => Some(Pooling::Mean),
            EmbeddingModel::JinaEmbeddingsV2BaseZH => Some(Pooling::Mean),
            EmbeddingModel::JinaEmbeddingsV2BaseES => Some(Pooling::Mean),
            EmbeddingModel::JinaEmbeddingsV3 => Some(Pooling::Mean),
            EmbeddingModel::Qwen3Embedding06B => Some(Pooling::LastToken),
            EmbeddingModel::Qwen3Embedding06BQ => Some(Pooling::LastToken),
            EmbeddingModel::PaprEmbedCode06B => Some(Pooling::LastToken),
            EmbeddingModel::PaprEmbedCode06BQ => Some(Pooling::LastToken),
            // The ONNX graph pools and projects.
            EmbeddingModel::StellaEN400MV5 => Some(Pooling::Cls),
            EmbeddingModel::ConstellaNano => Some(Pooling::Mean),
            EmbeddingModel::GTEBase => Some(Pooling::Mean),
            EmbeddingModel::GTELarge => Some(Pooling::Mean),
            EmbeddingModel::PolarisEmbedBaseENV1 => Some(Pooling::Cls),
            EmbeddingModel::PolarisEmbedBaseENV1Q => Some(Pooling::Cls),
            EmbeddingModel::GraniteEmbeddingSmallENR2 => Some(Pooling::Cls),

            EmbeddingModel::EmbeddingGemma300M => Some(Pooling::Mean),
            EmbeddingModel::EmbeddingGemma300MQ4 => Some(Pooling::Mean),
            EmbeddingModel::EmbeddingGemma300MQ => Some(Pooling::Mean),

            EmbeddingModel::SnowflakeArcticEmbedXS => Some(Pooling::Cls),
            EmbeddingModel::SnowflakeArcticEmbedXSQ => Some(Pooling::Cls),
            EmbeddingModel::SnowflakeArcticEmbedS => Some(Pooling::Cls),
            EmbeddingModel::SnowflakeArcticEmbedSQ => Some(Pooling::Cls),
            EmbeddingModel::SnowflakeArcticEmbedM => Some(Pooling::Cls),
            EmbeddingModel::SnowflakeArcticEmbedMQ => Some(Pooling::Cls),
            EmbeddingModel::SnowflakeArcticEmbedMLong => Some(Pooling::Cls),
            EmbeddingModel::SnowflakeArcticEmbedMLongQ => Some(Pooling::Cls),
            EmbeddingModel::SnowflakeArcticEmbedL => Some(Pooling::Cls),
            EmbeddingModel::SnowflakeArcticEmbedLQ => Some(Pooling::Cls),
        }
    }

    /// Get the quantization mode of the model.
    ///
    /// A dynamically quantized model fits its value range to each batch, so the vector of a text
    /// varies slightly with the other texts in its batch. The `Q` variants of these models are
    /// dynamically quantized:
    /// - Alibaba-NLP/gte-base-en-v1.5
    /// - Alibaba-NLP/gte-large-en-v1.5
    /// - mixedbread-ai/mxbai-embed-large-v1
    /// - nomic-ai/nomic-embed-text-v1.5
    /// - snowflake/snowflake-arctic-embed (xs, s, m, m-long, l)
    /// - Xenova/all-MiniLM-L12-v2
    /// - Xenova/all-MiniLM-L6-v2
    ///
    // TODO: Update this list when more models are added
    pub fn get_quantization_mode(model_name: &EmbeddingModel) -> QuantizationMode {
        match model_name {
            EmbeddingModel::AllMiniLML6V2Q => QuantizationMode::Dynamic,
            EmbeddingModel::AllMiniLML12V2Q => QuantizationMode::Dynamic,
            EmbeddingModel::BGEBaseENV15Q => QuantizationMode::Static,
            EmbeddingModel::BGELargeENV15Q => QuantizationMode::Static,
            EmbeddingModel::BGESmallENV15Q => QuantizationMode::Static,
            EmbeddingModel::NomicEmbedTextV15Q => QuantizationMode::Dynamic,
            EmbeddingModel::ParaphraseMLMiniLML12V2Q => QuantizationMode::Static,
            EmbeddingModel::MxbaiEmbedLargeV1Q => QuantizationMode::Dynamic,
            EmbeddingModel::GTEBaseENV15Q => QuantizationMode::Dynamic,
            EmbeddingModel::GTELargeENV15Q => QuantizationMode::Dynamic,
            EmbeddingModel::SnowflakeArcticEmbedXSQ => QuantizationMode::Dynamic,
            EmbeddingModel::SnowflakeArcticEmbedSQ => QuantizationMode::Dynamic,
            EmbeddingModel::SnowflakeArcticEmbedMQ => QuantizationMode::Dynamic,
            EmbeddingModel::SnowflakeArcticEmbedMLongQ => QuantizationMode::Dynamic,
            EmbeddingModel::SnowflakeArcticEmbedLQ => QuantizationMode::Dynamic,
            EmbeddingModel::PolarisEmbedBaseENV1Q => QuantizationMode::Dynamic,
            // Int8 weights with float activations: batching-safe, so not Dynamic
            EmbeddingModel::EmbeddingGemma300MQ => QuantizationMode::Static,
            // 4-bit static quantization: batching-safe, so not Dynamic
            EmbeddingModel::EmbeddingGemma300MQ4 => QuantizationMode::None,
            EmbeddingModel::AllMiniLML6V2
            | EmbeddingModel::AllMiniLML12V2
            | EmbeddingModel::AllMpnetBaseV2
            | EmbeddingModel::BGEBaseENV15
            | EmbeddingModel::BGELargeENV15
            | EmbeddingModel::BGESmallENV15
            | EmbeddingModel::BGESmallZHV15
            | EmbeddingModel::BGELargeZHV15
            | EmbeddingModel::BGEM3
            | EmbeddingModel::NomicEmbedTextV1
            | EmbeddingModel::NomicEmbedTextV15
            | EmbeddingModel::ParaphraseMLMiniLML12V2
            | EmbeddingModel::ParaphraseMLMpnetBaseV2
            | EmbeddingModel::ModernBertEmbedLarge
            | EmbeddingModel::MultilingualE5Small
            | EmbeddingModel::MultilingualE5Base
            | EmbeddingModel::MultilingualE5Large
            | EmbeddingModel::MxbaiEmbedLargeV1
            | EmbeddingModel::GTEBaseENV15
            | EmbeddingModel::GTEMultilingualBase
            | EmbeddingModel::SnowflakeArcticEmbedLV2
            | EmbeddingModel::E5SmallV2
            | EmbeddingModel::E5BaseV2
            | EmbeddingModel::E5LargeV2
            | EmbeddingModel::MultilingualE5LargeInstruct
            | EmbeddingModel::GTESmall
            | EmbeddingModel::UAELargeV1
            | EmbeddingModel::ParaphraseMiniLML3V2
            | EmbeddingModel::ParaphraseMiniLML6V2
            | EmbeddingModel::ParaphraseMpnetBaseV2
            | EmbeddingModel::MultiQAMiniLML6CosV1
            | EmbeddingModel::AllDistilrobertaV1
            | EmbeddingModel::AllRobertaLargeV1
            | EmbeddingModel::MsMarcoDistilbertBaseTasB
            | EmbeddingModel::SnowflakeArcticEmbedMV2
            | EmbeddingModel::GTELargeENV15
            | EmbeddingModel::ClipVitB32
            | EmbeddingModel::SigLIP2Base
            | EmbeddingModel::JinaClipV1
            | EmbeddingModel::JinaEmbeddingsV2BaseCode
            | EmbeddingModel::JinaEmbeddingsV2BaseEN
            | EmbeddingModel::JinaEmbeddingsV2SmallEN
            | EmbeddingModel::JinaEmbeddingsV2BaseDE
            | EmbeddingModel::JinaEmbeddingsV2BaseZH
            | EmbeddingModel::JinaEmbeddingsV2BaseES
            | EmbeddingModel::JinaEmbeddingsV3
            | EmbeddingModel::Qwen3Embedding06B
            | EmbeddingModel::Qwen3Embedding06BQ
            | EmbeddingModel::PaprEmbedCode06B
            | EmbeddingModel::PaprEmbedCode06BQ
            | EmbeddingModel::StellaEN400MV5
            | EmbeddingModel::ConstellaNano
            | EmbeddingModel::GTEBase
            | EmbeddingModel::GTELarge
            | EmbeddingModel::PolarisEmbedBaseENV1
            | EmbeddingModel::GraniteEmbeddingSmallENR2
            | EmbeddingModel::EmbeddingGemma300M
            | EmbeddingModel::SnowflakeArcticEmbedXS
            | EmbeddingModel::SnowflakeArcticEmbedS
            | EmbeddingModel::SnowflakeArcticEmbedM
            | EmbeddingModel::SnowflakeArcticEmbedMLong
            | EmbeddingModel::SnowflakeArcticEmbedL => QuantizationMode::None,
        }
    }

    /// Retrieve a list of supported models
    pub fn list_supported_models() -> Vec<ModelInfo<EmbeddingModel>> {
        models_list()
    }

    /// Get ModelInfo from EmbeddingModel
    pub fn get_model_info(model: &EmbeddingModel) -> Result<&ModelInfo<EmbeddingModel>> {
        EmbeddingModel::get_model_info(model).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "Model {model:?} not found. Please check if the model is supported \
                by the current version."
            ))
        })
    }

    /// Texts longer than this many tokens are truncated. `None` if the tokenizer doesn't truncate.
    pub fn max_length(&self) -> Option<usize> {
        self.tokenizer
            .get_truncation()
            .map(|truncation| truncation.max_length)
    }

    /// Token count of each text before truncation, special tokens included, with the prompt that
    /// [`Self::embed`] adds. Counts above [`Self::max_length`] mean the text gets truncated when
    /// embedded.
    pub fn token_counts<S: AsRef<str>>(&self, texts: impl AsRef<[S]>) -> Result<Vec<usize>> {
        match &self.default_prompt {
            Some(prompt) => {
                let texts: Vec<String> = texts
                    .as_ref()
                    .iter()
                    .map(|text| format!("{prompt}{}", text.as_ref()))
                    .collect();
                token_counts(&self.tokenizer, &texts)
            }
            None => token_counts(&self.tokenizer, texts.as_ref()),
        }
    }

    /// Method to generate the raw session outputs wrapped in an [`EmbeddingOutput`]
    /// instance, which can be used to extract the embeddings with default or custom
    /// methods as well as output key precedence.
    ///
    /// # Note
    ///
    /// This is a lower level method than [`TextEmbedding::embed`], and is useful
    /// when you need to extract the session outputs in a custom way.
    ///
    /// If you want to extract the embeddings directly, use [`TextEmbedding::embed`].
    ///
    /// If you want to use the raw session outputs, use [`EmbeddingOutput::into_raw`]
    /// on the output of this method.
    ///
    /// If you want to choose a different export key or customize the way the batch
    /// arrays are aggregated, you can define your own array transformer
    /// and use it on [`EmbeddingOutput::export_with_transformer`] to extract the
    /// embeddings with your custom output type.
    pub fn transform<S: AsRef<str> + Send + Sync>(
        &self,
        texts: impl AsRef<[S]>,
        batch_size: Option<usize>,
    ) -> Result<EmbeddingOutput> {
        let texts = texts.as_ref();
        let Some(batch_size) = self.batch_size_for(texts.len(), batch_size)? else {
            return Ok(EmbeddingOutput::new([]));
        };

        let batches = texts
            .chunks(batch_size)
            .map(|batch| self.run_batch(batch, self.default_prompt.as_deref(), self.task))
            .collect::<Result<Vec<_>>>()?;

        Ok(EmbeddingOutput::new(batches))
    }

    /// The number of texts in one session run. `None` when there is no text to run.
    fn batch_size_for(&self, texts: usize, batch_size: Option<usize>) -> Result<Option<usize>> {
        if texts == 0 && batch_size != Some(0) {
            return Ok(None);
        }
        let batch_size = batch_size.unwrap_or(DEFAULT_BATCH_SIZE);
        if batch_size == 0 {
            return Err(Error::InvalidArgument(
                "batch_size must be greater than 0".into(),
            ));
        }
        Ok(Some(batch_size))
    }

    fn run_batch<S: AsRef<str> + Send + Sync>(
        &self,
        batch: &[S],
        prompt: Option<&str>,
        task: Option<i64>,
    ) -> Result<SingleBatchOutput> {
        let prompted: Vec<String>;
        let inputs: Vec<&str> = match prompt {
            Some(prompt) => {
                prompted = batch
                    .iter()
                    .map(|text| format!("{prompt}{}", text.as_ref()))
                    .collect();
                prompted.iter().map(String::as_str).collect()
            }
            None => batch.iter().map(|text| text.as_ref()).collect(),
        };
        let encodings = encode_unpadded(&self.tokenizer, inputs)?;
        let encoded = pad_to_batch(&self.tokenizer, encodings, self.input_shape.length)?;
        self.run_encoded(encoded, task)
    }

    fn run_encoded(
        &self,
        mut encoded: EncodedBatch,
        task: Option<i64>,
    ) -> Result<SingleBatchOutput> {
        let mut session_inputs = encoded.session_inputs(self.need_token_type_ids)?;
        let input_names = self.session.input_names();
        session_inputs.retain(|(name, _)| input_names.iter().any(|input| input == name));
        if let Some(task) = task {
            session_inputs.push((
                "task_id".into(),
                ort::value::Value::from_array(ndarray::arr0(task))?.into(),
            ));
        }

        let outputs_map = self
            .session
            .get()
            .run(session_inputs)
            .map_err(|e| Error::OrtSession(e.to_string()))?
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        Ok(SingleBatchOutput {
            outputs: outputs_map,
            attention_mask_array: encoded.attention_mask,
        })
    }

    /// Method to generate sentence embeddings for a collection of texts.
    ///
    /// Accepts anything that can be referenced as a slice of elements implementing
    /// [`AsRef<str>`], such as `Vec<String>`, `Vec<&str>`, `&[String]`, or `&[&str]`.
    ///
    /// The output is a [`Vec`] with one [`Embedding`] per input text.
    ///
    /// Texts longer than [`TextEmbedding::max_length`] tokens are truncated, see
    /// [`TextEmbedding::token_counts`].
    ///
    /// # Note
    ///
    /// This is [`TextEmbedding::transform`] with the model's default output precedence and
    /// array transformer.
    pub fn embed<S: AsRef<str> + Send + Sync>(
        &self,
        texts: impl AsRef<[S]>,
        batch_size: Option<usize>,
    ) -> Result<Vec<Embedding>> {
        let prompt = self.default_prompt.as_deref();
        self.embed_with_prompt(prompt, self.task, texts.as_ref(), batch_size)
    }

    /// Like [`TextEmbedding::embed`], with [`ModelInfo::query_prompt`] put before each text.
    pub fn query_embed<S: AsRef<str> + Send + Sync>(
        &self,
        texts: impl AsRef<[S]>,
        batch_size: Option<usize>,
    ) -> Result<Vec<Embedding>> {
        let task = self.task_id("retrieval.query");
        self.embed_with_prompt(
            self.query_prompt.as_deref(),
            task,
            texts.as_ref(),
            batch_size,
        )
    }

    /// Like [`TextEmbedding::embed`], with [`ModelInfo::passage_prompt`] put before each text.
    pub fn passage_embed<S: AsRef<str> + Send + Sync>(
        &self,
        texts: impl AsRef<[S]>,
        batch_size: Option<usize>,
    ) -> Result<Vec<Embedding>> {
        let task = self.task_id("retrieval.passage");
        self.embed_with_prompt(
            self.passage_prompt.as_deref(),
            task,
            texts.as_ref(),
            batch_size,
        )
    }

    fn embed_with_prompt<S: AsRef<str> + Send + Sync>(
        &self,
        prompt: Option<&str>,
        task: Option<i64>,
        texts: &[S],
        batch_size: Option<usize>,
    ) -> Result<Vec<Embedding>> {
        let Some(batch_size) = self.batch_size_for(texts.len(), batch_size)? else {
            return Ok(Vec::new());
        };
        let precedence = match &self.output_key {
            Some(output_key) => vec![output_key.clone()],
            None => output::OUTPUT_TYPE_PRECEDENCE.to_vec(),
        };
        let output_dim = self.output_dim.zip(self.matryoshka);
        let transformer = |batches: &[_]| {
            output::transform(
                batches,
                &precedence.as_slice(),
                self.pooling.clone(),
                output_dim,
                &self.dense,
            )
        };

        let mut embeddings = vec![Embedding::new(); texts.len()];
        // A session error in a later batch is returned before a pooling error.
        let mut pooling_error = None;
        run_length_sorted(
            &self.tokenizer,
            texts.len(),
            batch_size,
            self.input_shape,
            |range| match prompt {
                Some(prompt) => {
                    let prompted: Vec<String> = texts[range]
                        .iter()
                        .map(|text| format!("{prompt}{}", text.as_ref()))
                        .collect();
                    let inputs: Vec<&str> = prompted.iter().map(String::as_str).collect();
                    encode_unpadded(&self.tokenizer, inputs)
                }
                None => {
                    let inputs: Vec<&str> = texts[range].iter().map(|text| text.as_ref()).collect();
                    encode_unpadded(&self.tokenizer, inputs)
                }
            },
            |rows, batch| {
                let output = self.run_encoded(batch, task)?;
                if pooling_error.is_none() {
                    match transformer(std::slice::from_ref(&output)) {
                        Ok(vectors) => {
                            for (&row, vector) in rows.iter().zip(vectors) {
                                embeddings[row] = vector;
                            }
                        }
                        Err(error) => pooling_error = Some(error),
                    }
                }
                Ok(())
            },
        )?;
        match pooling_error {
            Some(error) => Err(error),
            None => Ok(embeddings),
        }
    }
}

/// The `max_seq_length` of a model's sentence-transformers config, where it is below the
/// tokenizer's `model_max_length`.
#[cfg(feature = "hf-hub")]
fn max_seq_length(model: &EmbeddingModel) -> Option<usize> {
    match model {
        EmbeddingModel::AllMiniLML12V2
        | EmbeddingModel::AllMiniLML12V2Q
        | EmbeddingModel::ParaphraseMLMiniLML12V2
        | EmbeddingModel::ParaphraseMLMiniLML12V2Q
        | EmbeddingModel::ParaphraseMLMpnetBaseV2
        | EmbeddingModel::ParaphraseMiniLML3V2
        | EmbeddingModel::ParaphraseMiniLML6V2 => Some(128),
        EmbeddingModel::AllRobertaLargeV1 => Some(256),
        EmbeddingModel::AllMpnetBaseV2 => Some(384),
        _ => None,
    }
}

#[cfg(feature = "hf-hub")]
fn matryoshka(model: &EmbeddingModel) -> Option<output::Matryoshka> {
    use output::Matryoshka;
    match model {
        EmbeddingModel::NomicEmbedTextV15 | EmbeddingModel::NomicEmbedTextV15Q => {
            Some(Matryoshka {
                min_dim: 64,
                layer_norm: true,
            })
        }
        EmbeddingModel::JinaEmbeddingsV3
        | EmbeddingModel::Qwen3Embedding06B
        | EmbeddingModel::Qwen3Embedding06BQ => Some(Matryoshka {
            min_dim: 32,
            layer_norm: false,
        }),
        EmbeddingModel::PolarisEmbedBaseENV1 | EmbeddingModel::PolarisEmbedBaseENV1Q => {
            Some(Matryoshka {
                min_dim: 256,
                layer_norm: false,
            })
        }
        EmbeddingModel::MxbaiEmbedLargeV1
        | EmbeddingModel::MxbaiEmbedLargeV1Q
        | EmbeddingModel::EmbeddingGemma300M
        | EmbeddingModel::EmbeddingGemma300MQ
        | EmbeddingModel::EmbeddingGemma300MQ4
        | EmbeddingModel::GTEMultilingualBase => Some(Matryoshka {
            min_dim: 128,
            layer_norm: false,
        }),
        EmbeddingModel::SnowflakeArcticEmbedLV2 | EmbeddingModel::SnowflakeArcticEmbedMV2 => {
            Some(Matryoshka {
                min_dim: 256,
                layer_norm: false,
            })
        }
        _ => None,
    }
}

/// The pooling that a sentence-transformers `1_Pooling/config.json` turns on.
/// The pooling and output of a sentence-transformers model whose ONNX export has `outputs`, or
/// an error when fastembed can't compute what sentence-transformers does.
#[cfg(feature = "hf-hub")]
fn pipeline(
    repo_id: &str,
    outputs: &[String],
    modules: Option<&serde_json::Value>,
    pooling_config: Option<&serde_json::Value>,
    pooling: Option<Pooling>,
    prompted: bool,
) -> Result<(Option<Pooling>, Option<OutputKey>, Vec<String>)> {
    // An export with the whole sentence-transformers pipeline outputs the pooled vector.
    if outputs.iter().any(|name| name == "sentence_embedding") {
        return Ok((
            None,
            Some(OutputKey::ByName("sentence_embedding")),
            Vec::new(),
        ));
    }
    let modules: Vec<&serde_json::Value> = modules
        .and_then(|m| m.as_array())
        .into_iter()
        .flatten()
        .collect();
    // By class name, which older and newer sentence-transformers put after different paths.
    fn class(module: &serde_json::Value) -> Option<&str> {
        module["type"].as_str()?.rsplit('.').next()
    }
    let pooled = modules.iter().position(|m| class(m) == Some("Pooling"));
    let mut dense = Vec::new();
    let mut unsupported = Vec::new();
    let mut normalized = false;
    for (i, module) in modules.iter().enumerate() {
        let in_repo = |path: &&str| {
            std::path::Path::new(path)
                .components()
                .all(|part| matches!(part, std::path::Component::Normal(_)))
                && !path.is_empty()
        };
        match (class(module), module["path"].as_str().filter(in_repo)) {
            (Some("Transformer" | "Pooling"), _) => {}
            (Some("Normalize"), _) => normalized = true,
            // Dense takes the pooled vector before it is normalized.
            (Some("Dense"), Some(path)) if pooled.is_some_and(|p| p < i) && !normalized => {
                dense.push(path.to_string())
            }
            _ => unsupported.push(module["type"].as_str().unwrap_or("an unnamed module")),
        }
    }
    if !unsupported.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "{repo_id} runs {} after the transformer, and its ONNX model has no \
            sentence_embedding output that includes it",
            unsupported.join(", ")
        )));
    }
    let pooling = match pooling {
        Some(pooling) => pooling,
        None => pooling_config.and_then(pooling_of_config).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "{repo_id} has no 1_Pooling/config.json with CLS, mean or last-token pooling. \
                Pass the pooling of its model card with HfModel::with_pooling"
            ))
        })?,
    };
    // sentence-transformers then leaves the prompt's tokens out of the mean.
    let include_prompt = pooling_config
        .and_then(|config| config["include_prompt"].as_bool())
        .unwrap_or(true);
    if !include_prompt && prompted && pooling == Pooling::Mean {
        return Err(Error::InvalidArgument(format!(
            "{repo_id} leaves its prompts out of mean pooling, which fastembed doesn't do"
        )));
    }
    Ok((Some(pooling), None, dense))
}

/// The pooling that a sentence-transformers `1_Pooling/config.json` turns on, when it is one
/// that fastembed has.
#[cfg(feature = "hf-hub")]
fn pooling_of_config(config: &serde_json::Value) -> Option<Pooling> {
    // Newer sentence-transformers write `pooling_mode`, older ones a flag per mode.
    let modes: Vec<&str> = match &config["pooling_mode"] {
        serde_json::Value::String(mode) => vec![mode.as_str()],
        serde_json::Value::Array(modes) => modes.iter().filter_map(|m| m.as_str()).collect(),
        serde_json::Value::Null => config
            .as_object()?
            .iter()
            .filter(|(_, on)| on.as_bool() == Some(true))
            .filter_map(|(key, _)| key.strip_prefix("pooling_mode_"))
            .collect(),
        _ => return None,
    };
    match modes.as_slice() {
        ["cls" | "cls_token"] => Some(Pooling::Cls),
        ["mean" | "mean_tokens"] => Some(Pooling::Mean),
        ["lasttoken"] => Some(Pooling::LastToken),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "hf-hub")]
    #[test]
    fn the_pooling_of_a_sentence_transformers_config_is_the_one_mode_it_turns_on() {
        let config = |cls: bool, mean: bool, last: bool| {
            serde_json::json!({
                "word_embedding_dimension": 384,
                "pooling_mode_cls_token": cls,
                "pooling_mode_mean_tokens": mean,
                "pooling_mode_max_tokens": false,
                "pooling_mode_lasttoken": last,
            })
        };
        assert_eq!(
            pooling_of_config(&config(true, false, false)),
            Some(Pooling::Cls)
        );
        assert_eq!(
            pooling_of_config(&config(false, true, false)),
            Some(Pooling::Mean)
        );
        assert_eq!(
            pooling_of_config(&config(false, false, true)),
            Some(Pooling::LastToken)
        );
        // Max pooling, or two modes at once, is not one fastembed runs.
        assert_eq!(pooling_of_config(&config(false, false, false)), None);
        assert_eq!(pooling_of_config(&config(true, true, false)), None);
        let mut mean_and_max = config(false, true, false);
        mean_and_max["pooling_mode_max_tokens"] = true.into();
        assert_eq!(pooling_of_config(&mean_and_max), None);
    }

    #[cfg(feature = "hf-hub")]
    #[test]
    fn the_pooling_of_a_newer_sentence_transformers_config_is_its_pooling_mode() {
        let config = |mode: serde_json::Value| serde_json::json!({ "pooling_mode": mode });
        assert_eq!(pooling_of_config(&config("cls".into())), Some(Pooling::Cls));
        assert_eq!(
            pooling_of_config(&config(serde_json::json!(["lasttoken"]))),
            Some(Pooling::LastToken)
        );
        assert_eq!(pooling_of_config(&config("max".into())), None);
        assert_eq!(
            pooling_of_config(&config(serde_json::json!(["mean", "max"]))),
            None
        );
    }

    #[cfg(feature = "hf-hub")]
    #[test]
    fn from_hf_refuses_a_pipeline_whose_vectors_it_cant_reproduce() {
        let hidden = ["last_hidden_state".to_string()];
        let mean = serde_json::json!({ "pooling_mode": "mean", "include_prompt": false });
        let modules = serde_json::json!([
            { "type": "sentence_transformers.models.Transformer" },
            { "type": "sentence_transformers.models.Pooling" },
            { "type": "sentence_transformers.models.Dense" },
        ]);
        let plan = |outputs: &[String], modules, prompted| {
            pipeline("repo", outputs, modules, Some(&mean), None, prompted)
        };

        let dense = plan(&hidden, Some(&modules), false)
            .unwrap_err()
            .to_string();
        assert!(
            dense.contains("sentence_transformers.models.Dense"),
            "{dense}"
        );
        let with_path = serde_json::json!([
            { "type": "sentence_transformers.models.Transformer" },
            { "type": "sentence_transformers.models.Pooling", "path": "1_Pooling" },
            { "type": "sentence_transformers.models.Dense", "path": "2_Dense" },
            { "type": "sentence_transformers.models.Normalize", "path": "3_Normalize" },
        ]);
        assert_eq!(
            plan(&hidden, Some(&with_path), false).unwrap().2,
            vec!["2_Dense".to_string()]
        );
        let after_normalize = serde_json::json!([
            { "type": "sentence_transformers.models.Pooling", "path": "1_Pooling" },
            { "type": "sentence_transformers.models.Normalize", "path": "2_Normalize" },
            { "type": "sentence_transformers.models.Dense", "path": "3_Dense" },
        ]);
        assert!(plan(&hidden, Some(&after_normalize), false).is_err());
        let outside = serde_json::json!([
            { "type": "sentence_transformers.models.Pooling", "path": "1_Pooling" },
            { "type": "sentence_transformers.models.Dense", "path": "../2_Dense" },
        ]);
        assert!(plan(&hidden, Some(&outside), false).is_err());
        let empty = serde_json::json!([
            { "type": "sentence_transformers.models.Pooling", "path": "1_Pooling" },
            { "type": "sentence_transformers.models.Dense", "path": "" },
        ]);
        assert!(plan(&hidden, Some(&empty), false).is_err());
        let prompts = plan(&hidden, None, true).unwrap_err().to_string();
        assert!(prompts.contains("leaves its prompts out"), "{prompts}");
        assert_eq!(
            plan(&hidden, None, false).unwrap(),
            (Some(Pooling::Mean), None, Vec::new())
        );
        let newer = serde_json::json!([
            { "type": "sentence_transformers.sentence_transformer.modules.transformer.Transformer" },
            { "type": "sentence_transformers.sentence_transformer.modules.pooling.Pooling" },
            { "type": "sentence_transformers.sentence_transformer.modules.normalize.Normalize" },
        ]);
        assert!(plan(&hidden, Some(&newer), false).is_ok());

        // An export that includes the whole pipeline outputs the vector to use.
        let pooled = ["sentence_embedding".to_string()];
        assert_eq!(
            plan(&pooled, Some(&modules), true).unwrap(),
            (
                None,
                Some(OutputKey::ByName("sentence_embedding")),
                Vec::new()
            )
        );
        let none = pipeline("repo", &hidden, None, None, None, false).unwrap_err();
        assert!(none.to_string().contains("HfModel::with_pooling"), "{none}");
        assert_eq!(
            pipeline("repo", &hidden, None, None, Some(Pooling::Cls), false).unwrap(),
            (Some(Pooling::Cls), None, Vec::new())
        );
    }

    #[test]
    fn token_counts_include_the_default_prompt() {
        let mut model = token_ids_model(None, None);
        let plain = model.token_counts(["hello"]).unwrap();
        model.default_prompt = Some("hello hello ".to_string());
        assert_eq!(model.token_counts(["hello"]).unwrap(), [plain[0] + 2]);
    }

    #[test]
    fn quantized_variants_have_explicit_pooling() {
        for variant in crate::models::text_embedding::all_variants() {
            assert!(
                TextEmbedding::get_default_pooling_method(&variant).is_some(),
                "{variant:?}"
            );
            let _ = TextEmbedding::get_quantization_mode(&variant);
        }
    }

    fn model(quantization: QuantizationMode) -> TextEmbedding {
        use crate::common::tests::{bert_tokenizer_files, relu_model_bytes};

        let model = UserDefinedEmbeddingModel::new(relu_model_bytes(), bert_tokenizer_files())
            .with_quantization(quantization);
        TextEmbedding::try_new_from_user_defined(model, Default::default()).unwrap()
    }

    #[cfg(feature = "hf-hub")]
    #[test]
    fn qwen3_models_embed_queries_with_an_instruction() {
        for model in [
            EmbeddingModel::Qwen3Embedding06B,
            EmbeddingModel::Qwen3Embedding06BQ,
            EmbeddingModel::PaprEmbedCode06B,
            EmbeddingModel::PaprEmbedCode06BQ,
        ] {
            let qwen3 = matches!(
                model,
                EmbeddingModel::Qwen3Embedding06B | EmbeddingModel::Qwen3Embedding06BQ
            );
            let task = if qwen3 {
                "Given a web search query, retrieve relevant passages that answer the query"
            } else {
                "Given a code search query about a repository, retrieve the source code file \
                 that must be read or edited"
            };
            let info = TextEmbedding::get_model_info(&model).unwrap();
            assert_eq!(info.query_prompt, Some(format!("Instruct: {task}\nQuery:")));
            // The code model card doesn't say that its vectors can be shortened.
            let min_dim = qwen3.then_some(32);
            assert_eq!(matryoshka(&model).map(|m| m.min_dim), min_dim);
            assert_eq!(
                TextEmbedding::get_default_pooling_method(&model),
                Some(Pooling::LastToken)
            );
        }
    }

    #[test]
    fn with_task_needs_a_model_with_that_task() {
        assert!(model(QuantizationMode::None)
            .with_task("retrieval.query")
            .is_err());

        let mut multitask = model(QuantizationMode::None);
        multitask.tasks = &["retrieval.query", "text-matching"];
        let multitask = multitask.with_task("text-matching").unwrap();
        assert_eq!(multitask.task, Some(1));
        assert!(multitask.with_task("classification").is_err());
    }

    #[test]
    fn no_texts_embed_to_nothing_whatever_the_quantization() {
        for quantization in [QuantizationMode::None, QuantizationMode::Dynamic] {
            let model = model(quantization);
            let no_texts: [&str; 0] = [];
            for batch_size in [None, Some(1)] {
                assert!(model.embed(no_texts, batch_size).unwrap().is_empty());
                let output = model.transform(no_texts, batch_size).unwrap();
                assert!(output.into_raw().is_empty());
            }
            assert!(matches!(
                model.embed(no_texts, Some(0)),
                Err(Error::InvalidArgument(_))
            ));
        }
    }

    #[test]
    fn dynamic_models_default_to_the_usual_batch_size() {
        let model = model(QuantizationMode::Dynamic);
        assert_eq!(
            model.batch_size_for(DEFAULT_BATCH_SIZE + 1, None).unwrap(),
            Some(DEFAULT_BATCH_SIZE)
        );
    }

    /// A model that embeds each text to its token ids: `[0, 2, .., 1]`, one 2 for each word.
    fn token_ids_model(tokens: Option<u8>, output_key: Option<OutputKey>) -> TextEmbedding {
        use crate::common::tests::{bert_tokenizer_files, token_ids_model_bytes};

        let mut model = UserDefinedEmbeddingModel::new(
            token_ids_model_bytes(tokens, false),
            bert_tokenizer_files(),
        );
        model.output_key = output_key;
        TextEmbedding::try_new_from_user_defined(model, Default::default()).unwrap()
    }

    #[test]
    fn embed_gives_the_vectors_of_transform_in_one_batch() {
        let mut model = token_ids_model(None, None);
        let texts = ["hello", "hello hello hello", "hello hello"];
        for (default_prompt, batch_size) in [
            (None, None),
            (None, Some(usize::MAX)),
            (Some("hello "), None),
        ] {
            model.default_prompt = default_prompt.map(String::from);
            let embedded = model.embed(texts, batch_size).unwrap();
            let transformed = model
                .transform(texts, batch_size)
                .unwrap()
                .export_with_transformer(|batches| {
                    output::transform(batches, &output::OUTPUT_TYPE_PRECEDENCE, None, None, &[])
                })
                .unwrap();
            assert_eq!(embedded, transformed, "{default_prompt:?}, {batch_size:?}");
        }
        model.default_prompt = None;
        // One text alone: its ids 0, 2 and 1, normalized.
        let alone = &model.embed(["hello"], None).unwrap()[0];
        let norm = 5f32.sqrt();
        for (value, id) in alone.iter().zip([0.0, 2.0, 1.0]) {
            assert!((value - id / norm).abs() < 1e-6, "{alone:?}");
        }
    }

    #[test]
    fn embed_batches_texts_by_length_and_keeps_their_order() {
        let model = token_ids_model(None, None);
        let texts = ["hello", "hello hello hello", "hello hello"].repeat(34);
        let alone: Vec<Embedding> = texts[..3]
            .iter()
            .map(|text| model.embed([text], None).unwrap().remove(0))
            .collect();
        // Padding shows up as trailing zeros.
        let unpadded = |v: &Embedding| v[..=v.iter().rposition(|&x| x != 0.0).unwrap()].to_vec();
        for batch_size in [None, Some(1), Some(2), Some(4)] {
            let embedded = model.embed(&texts, batch_size).unwrap();
            assert_eq!(embedded.len(), texts.len());
            for (vector, alone) in embedded.iter().zip(alone.iter().cycle()) {
                assert_eq!(&unpadded(vector), alone, "batch size {batch_size:?}");
            }
        }
        // Two texts of each length in batches of two: nothing is padded.
        let embedded = model.embed(&texts[..6], Some(2)).unwrap();
        assert_eq!(embedded, [alone.clone(), alone].concat());
    }

    #[test]
    fn embed_rejects_models_that_return_fewer_rows_than_texts() {
        use crate::common::tests::{bert_tokenizer_files, token_ids_model_bytes};

        let model = UserDefinedEmbeddingModel::new(
            token_ids_model_bytes(None, true),
            bert_tokenizer_files(),
        );
        let options = crate::TextInitOptions::default()
            .with_auto_device(crate::AutoDevicePolicy::PreferCPU)
            .into();
        let model = TextEmbedding::try_new_from_user_defined(model, options).unwrap();
        let texts = ["hello", "hello hello"];
        assert_eq!(model.embed(texts, Some(1)).unwrap().len(), texts.len());
        let error = model.embed(texts, Some(2)).unwrap_err();
        assert!(matches!(error, Error::InvalidShape(message)
            if message.contains("[1, 4]") && message.contains("2 texts")));
    }

    #[test]
    fn an_error_in_a_later_batch_comes_before_a_pooling_error() {
        // Rows of three tokens run. No output has the name asked for, so pooling fails.
        let model = token_ids_model(Some(3), Some(OutputKey::ByName("missing")));
        let (fits, too_long) = ("hello", "hello hello hello");

        assert!(matches!(model.embed([fits], Some(1)), Err(Error::Other(_))));
        for texts in [[fits, too_long], [too_long, fits]] {
            assert!(matches!(
                model.embed(texts, Some(1)),
                Err(Error::InvalidShape(_))
            ));
        }

        let model = token_ids_model(Some(3), None);
        assert_eq!(model.embed([fits, fits], Some(1)).unwrap().len(), 2);

        // Texts shorter than a fixed-length model's input are padded to it.
        let model = token_ids_model(Some(5), None);
        let texts = [fits, too_long].repeat(2);
        assert_eq!(model.embed(&texts, Some(2)).unwrap().len(), 4);

        // Without padding, batches keep the given order.
        let mut model = token_ids_model(None, None);
        let file = crate::common::tests::bert_tokenizer_files().tokenizer_file;
        model.tokenizer = tokenizers::from_bytes(&file).unwrap();
        assert!(model.tokenizer.get_padding().is_none());
        let texts = ["hello hello", "hello hello", "hello"];
        assert_eq!(model.embed(texts, Some(2)).unwrap().len(), 3);

        // With left padding too: no text gains padding in front of it.
        let mut json: serde_json::Value = serde_json::from_slice(&file).unwrap();
        json["padding"] = serde_json::json!({"strategy": "BatchLongest", "direction": "Left",
            "pad_to_multiple_of": null, "pad_id": 0, "pad_type_id": 0, "pad_token": "[PAD]"});
        model.tokenizer = tokenizers::from_bytes(serde_json::to_vec(&json).unwrap()).unwrap();
        let embedded = model.embed(texts, Some(2)).unwrap();
        assert_eq!(embedded[2], model.embed(["hello"], None).unwrap()[0]);
    }

    #[test]
    fn query_and_passage_embed_put_the_prompt_before_each_text() {
        let mut model = token_ids_model(None, None);
        let texts = ["hello", "hello hello"];
        let plain = model.embed(texts, None).unwrap();
        assert_eq!(model.query_embed(texts, None).unwrap(), plain);
        assert_eq!(model.passage_embed(texts, None).unwrap(), plain);

        model.query_prompt = Some("hello ".into());
        model.passage_prompt = Some("hello hello ".into());
        for batch_size in [None, Some(1)] {
            assert_eq!(
                model.query_embed(texts, batch_size).unwrap(),
                model
                    .embed(["hello hello", "hello hello hello"], batch_size)
                    .unwrap()
            );
            assert_eq!(
                model.passage_embed(texts, batch_size).unwrap(),
                model
                    .embed(["hello hello hello", "hello hello hello hello"], batch_size)
                    .unwrap()
            );
        }
    }

    #[test]
    fn token_counts_ignore_truncation() {
        let model = token_ids_model(None, None);
        let texts = ["hello", "hello hello hello hello hello"];
        assert_eq!(model.max_length(), Some(512));
        assert_eq!(model.token_counts(texts).unwrap(), [3, 7]);
        assert!(model.token_counts(Vec::<&str>::new()).unwrap().is_empty());

        let model = UserDefinedEmbeddingModel::new(
            crate::common::tests::token_ids_model_bytes(None, false),
            crate::common::tests::bert_tokenizer_files(),
        );
        let options = InitOptionsUserDefined::default().with_max_length(5);
        let model = TextEmbedding::try_new_from_user_defined(model, options).unwrap();
        assert_eq!(model.max_length(), Some(5));
        assert_eq!(model.token_counts(texts).unwrap(), [3, 7]);
        assert_eq!(model.embed(texts, None).unwrap()[1].len(), 5);
    }

    #[test]
    fn embed_splits_texts_into_batches() {
        let model = token_ids_model(None, None);
        let texts = ["hello", "hello hello", "hello hello hello"];
        let one_by_one: Vec<Embedding> = texts
            .iter()
            .map(|text| model.embed([text], None).unwrap().remove(0))
            .collect();
        assert_eq!(model.embed(texts, Some(1)).unwrap(), one_by_one);
    }

    #[test]
    fn one_model_embeds_from_many_threads_at_once() {
        use crate::common::tests::{bert_tokenizer_files, token_ids_model_bytes};

        let texts: Vec<String> = (1..=8)
            .map(|words| vec!["hello"; words].join(" "))
            .collect();
        for sessions in [1, 3] {
            let model = UserDefinedEmbeddingModel::new(
                token_ids_model_bytes(None, false),
                bert_tokenizer_files(),
            );
            let options = InitOptionsUserDefined::new()
                .with_intra_threads(1)
                .with_sessions(sessions);
            let model = TextEmbedding::try_new_from_user_defined(model, options).unwrap();
            let expected: Vec<_> = texts
                .iter()
                .map(|text| model.embed([text], None).unwrap())
                .collect();
            let model = &model;
            std::thread::scope(|scope| {
                let handles: Vec<_> = texts
                    .iter()
                    .map(|text| scope.spawn(move || model.embed([text], None).unwrap()))
                    .collect();
                for (handle, expected) in handles.into_iter().zip(&expected) {
                    assert_eq!(&handle.join().unwrap(), expected, "{sessions} sessions");
                }
            });
        }
    }
}
