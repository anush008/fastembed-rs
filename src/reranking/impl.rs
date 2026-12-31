#[cfg(feature = "hf-hub")]
use crate::common::load_tokenizer_hf_hub;
use crate::{
    common::{
        check_pair_truncation, encode_unpadded, init_session_builder, load_tokenizer,
        run_length_sorted, Error, Result, SessionPool,
    },
    models::reranking::reranker_model_list,
    similarity::by_score_descending,
    RerankerModel, RerankerModelInfo,
};
use ndarray::{s, ArrayViewD};
use tokenizers::Tokenizer;

#[cfg(feature = "hf-hub")]
use super::RerankInitOptions;
use super::{
    OnnxSource, RerankInitOptionsUserDefined, RerankResult, TextRerank, UserDefinedRerankingModel,
    DEFAULT_BATCH_SIZE,
};

impl TextRerank {
    fn new(tokenizer: Tokenizer, session: SessionPool) -> Self {
        let need_token_type_ids = session
            .input_names()
            .iter()
            .any(|name| name == "token_type_ids");
        let fixed_length = session.fixed_length();
        Self {
            tokenizer,
            session,
            need_token_type_ids,
            fixed_length,
        }
    }

    pub fn get_model_info(model: &RerankerModel) -> RerankerModelInfo {
        TextRerank::list_supported_models()
            .into_iter()
            .find(|m| &m.model == model)
            .expect("Model not found in supported models list. This is a bug - please report it.")
    }

    pub fn list_supported_models() -> Vec<RerankerModelInfo> {
        reranker_model_list()
    }

    #[cfg(feature = "hf-hub")]
    pub fn try_new(options: RerankInitOptions) -> Result<TextRerank> {
        use super::RerankInitOptions;
        use crate::common::pull_from_hf;

        let RerankInitOptions {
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

        let model_repo = pull_from_hf(model_name.to_string(), cache_dir, show_download_progress)?;

        let model_info = TextRerank::get_model_info(&model_name);
        let model_file_reference =
            model_repo
                .get(&model_info.model_file)
                .map_err(|e| Error::ModelRetrieval {
                    file: model_info.model_file.clone(),
                    source: Box::new(e),
                })?;
        for additional_file in &model_info.additional_files {
            model_repo
                .get(additional_file)
                .map_err(|e| Error::ModelRetrieval {
                    file: additional_file.clone(),
                    source: Box::new(e),
                })?;
        }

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

        let tokenizer = load_tokenizer_hf_hub(model_repo, max_length)?;
        check_pair_truncation(&tokenizer)?;
        Ok(Self::new(tokenizer, session))
    }

    /// Create a TextRerank instance from model files provided by the user.
    ///
    /// This can be used for 'bring your own' reranking models
    pub fn try_new_from_user_defined(
        model: UserDefinedRerankingModel,
        options: RerankInitOptionsUserDefined,
    ) -> Result<Self> {
        let RerankInitOptionsUserDefined {
            environment,
            execution_providers,
            max_length,
            intra_threads,
            disable_cpu_fallback,
            dimension_overrides,
            session_config,
            auto_device,
            sessions,
        } = options;

        let mut session_builder = init_session_builder(
            environment,
            execution_providers,
            intra_threads,
            session_config,
            auto_device,
            sessions,
        )?;
        let builder_error = |err: ort::Error<ort::session::builder::SessionBuilder>| {
            Error::OrtBuilder(err.to_string())
        };
        if disable_cpu_fallback {
            session_builder = session_builder
                .with_disable_cpu_fallback()
                .map_err(builder_error)?;
        }
        for (name, size) in dimension_overrides {
            session_builder = session_builder
                .with_dimension_override(name, size)
                .map_err(builder_error)?;
        }
        let session = SessionPool::build(sessions, || {
            Ok(match &model.onnx_source {
                OnnxSource::Memory(bytes) => session_builder.commit_from_memory(bytes)?,
                OnnxSource::File(path) => session_builder.commit_from_file(path)?,
            })
        })?;

        let tokenizer = load_tokenizer(model.tokenizer_files, max_length)?;
        check_pair_truncation(&tokenizer)?;
        Ok(Self::new(tokenizer, session))
    }

    /// Rerank documents using the reranker model and return the results sorted by score in descending order.
    ///
    /// Accepts a query and a collection of documents implementing [`AsRef<str>`]. They don't
    /// have to be the same type, so a `&str` query goes with `Vec<String>` documents.
    pub fn rerank<Q: AsRef<str>, D: AsRef<str> + Send + Sync>(
        &self,
        query: Q,
        documents: impl AsRef<[D]>,
        return_documents: bool,
        batch_size: Option<usize>,
    ) -> Result<Vec<RerankResult>> {
        let documents = documents.as_ref();
        let batch_size = batch_size.unwrap_or(DEFAULT_BATCH_SIZE);
        if batch_size == 0 {
            return Err(Error::InvalidArgument(
                "batch_size must be greater than 0".into(),
            ));
        }
        let q = query.as_ref();

        let mut scores = vec![0.0; documents.len()];
        run_length_sorted(
            &self.tokenizer,
            documents.len(),
            batch_size,
            self.fixed_length,
            |range| {
                let inputs: Vec<(&str, &str)> =
                    documents[range].iter().map(|d| (q, d.as_ref())).collect();
                encode_unpadded(&self.tokenizer, inputs.as_slice())
            },
            |rows, mut encoded| {
                let session_inputs = encoded.session_inputs(self.need_token_type_ids)?;
                let mut session = self.session.get();
                let outputs = session
                    .run(session_inputs)
                    .map_err(|e| Error::OrtSession(e.to_string()))?;
                let outputs = outputs
                    .get("logits")
                    .ok_or_else(|| Error::OutputKeyMissing {
                        key: "logits".into(),
                    })?
                    .try_extract_array::<f32>()
                    .map_err(|e| {
                        Error::TensorExtraction(format!("Failed to extract logits tensor: {e}"))
                    })?;
                for (&row, score) in rows.iter().zip(logits_to_scores(&outputs, rows.len())?) {
                    scores[row] = score;
                }
                Ok(())
            },
        )?;

        // Return top_n_result of type Vec<RerankResult> ordered by score in descending order, don't use binary heap
        let mut top_n_result: Vec<RerankResult> = scores
            .into_iter()
            .enumerate()
            .map(|(index, score)| RerankResult {
                document: return_documents.then(|| documents[index].as_ref().to_string()),
                score,
                index,
            })
            .collect();
        top_n_result.sort_by(|a, b| by_score_descending(a.score, b.score));
        Ok(top_n_result)
    }
}

/// One score per document: `[batch]` logits, or the first column of `[batch, n]` logits.
fn logits_to_scores(logits: &ArrayViewD<f32>, documents: usize) -> Result<Vec<f32>> {
    let scores: Vec<f32> = match logits.shape() {
        [_] => logits.iter().copied().collect(),
        [_, width] if *width > 0 => logits.slice(s![.., 0]).iter().copied().collect(),
        shape => {
            return Err(Error::InvalidShape(format!(
                "Expected logits of shape [batch] or [batch, n], got {shape:?}"
            )))
        }
    };
    if scores.len() != documents {
        return Err(Error::InvalidShape(format!(
            "Expected one score per document, got logits of shape {:?} for {documents} documents",
            logits.shape()
        )));
    }
    Ok(scores)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::tests::{bert_tokenizer_files, relu_model_bytes};
    use ndarray::{arr1, arr2, Array3};

    #[test]
    fn a_max_length_below_the_special_tokens_of_a_pair_is_refused() {
        let build = |max_length| {
            TextRerank::try_new_from_user_defined(
                UserDefinedRerankingModel::new(relu_model_bytes(), bert_tokenizer_files()),
                RerankInitOptionsUserDefined::default().with_max_length(max_length),
            )
        };
        assert!(matches!(build(2), Err(Error::InvalidArgument(_))));
        assert!(build(3).is_ok());
    }

    // Compiles only if the query and the documents can be different string types.
    #[allow(dead_code)]
    fn rerank_takes_a_str_query_with_string_documents(
        model: &TextRerank,
        documents: Vec<String>,
    ) -> Result<Vec<RerankResult>> {
        model.rerank("query", &documents, false, None)
    }

    #[test]
    fn logits_to_scores_takes_batch_and_batch_by_one() {
        let flat = arr1(&[0.5f32, -1.0]).into_dyn();
        assert_eq!(logits_to_scores(&flat.view(), 2).unwrap(), [0.5, -1.0]);
        let column = arr2(&[[0.5f32], [-1.0]]).into_dyn();
        assert_eq!(logits_to_scores(&column.view(), 2).unwrap(), [0.5, -1.0]);
        let wide = arr2(&[[0.5f32, 9.0], [-1.0, 9.0]]).into_dyn();
        assert_eq!(logits_to_scores(&wide.view(), 2).unwrap(), [0.5, -1.0]);
    }

    #[test]
    fn logits_to_scores_rejects_other_shapes() {
        let rank3 = Array3::<f32>::zeros((2, 1, 1)).into_dyn();
        assert!(logits_to_scores(&rank3.view(), 2).is_err());
        let scalar = ndarray::arr0(1f32).into_dyn();
        assert!(logits_to_scores(&scalar.view(), 1).is_err());
        let empty_width = ndarray::Array2::<f32>::zeros((2, 0)).into_dyn();
        assert!(logits_to_scores(&empty_width.view(), 2).is_err());
        let short = arr1(&[0.5f32]).into_dyn();
        assert!(logits_to_scores(&short.view(), 2).is_err());
    }
}
