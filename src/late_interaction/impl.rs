use std::collections::BTreeMap;

use ndarray::{Array2, ArrayView3};

#[cfg(feature = "hf-hub")]
use crate::common::SessionPool;
#[cfg(feature = "hf-hub")]
use crate::common::{init_session_builder, load_tokenizer_hf_hub, model_max_length, pull_from_hf};
use crate::{
    common::{encode_unpadded, normalize, run_length_sorted, EncodedBatch, Error, Result},
    models::late_interaction::{models_list, LateInteractionModel},
    Embedding, ModelInfo,
};

#[cfg(feature = "hf-hub")]
use super::LateInteractionInitOptions;
use super::{LateInteractionTextEmbedding, DEFAULT_BATCH_SIZE};

/// With query expansion, queries shorter than this many tokens, before the marker, are padded
/// with `[MASK]` up to it.
const MIN_QUERY_LENGTH: usize = 31;

impl LateInteractionTextEmbedding {
    /// Downloads the model, if it is not in the cache, and loads it.
    #[cfg(feature = "hf-hub")]
    pub fn try_new(options: LateInteractionInitOptions) -> Result<Self> {
        let LateInteractionInitOptions {
            max_length,
            model_name,
            cache_dir,
            show_download_progress,
            environment,
            execution_providers,
            intra_threads,
            session_config,
            auto_device,
            sessions,
        } = options;

        let model_repo = pull_from_hf(model_name.to_string(), cache_dir, show_download_progress)?;
        let model_info = Self::get_model_info(&model_name);
        let model_path =
            model_repo
                .get(&model_info.model_file)
                .map_err(|e| Error::ModelRetrieval {
                    file: model_info.model_file.clone(),
                    source: Box::new(e),
                })?;
        for file in &model_info.additional_files {
            model_repo.get(file).map_err(|e| Error::ModelRetrieval {
                file: file.clone(),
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
            Ok(session_builder.commit_from_file(&model_path)?)
        })?;
        // Leaves room for the query or document marker. PyLate's `model_max_length` already does,
        // and the tokenizer applies the lower of the two. ColBERT's is the model's own limit, so
        // the marker's room comes off the lower of the two.
        let max_length = match model_name.style().query_expansion {
            true => max_length.min(model_max_length(&model_repo)?),
            false => max_length,
        };
        let tokenizer = load_tokenizer_hf_hub(model_repo, max_length.saturating_sub(1))?;

        let mask_token_id = tokenizer
            .token_to_id("[MASK]")
            .or_else(|| tokenizer.token_to_id("<mask>"))
            .ok_or_else(|| Error::Other("The tokenizer of the model has no mask token".into()))?
            as i64;
        let pad_token_id = tokenizer
            .get_padding()
            .map_or(0, |padding| padding.pad_id as i64);
        // As ColBERT does: the first token of each punctuation mark encoded on its own.
        let skip_ids = match model_name.style().skip_punctuation {
            true => {
                let mut options = tokenizers::EncodeOptions::default();
                options.add_special_tokens = false;
                options.padding = tokenizers::Override::Off;
                let marks: Vec<String> = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
                    .chars()
                    .map(String::from)
                    .collect();
                tokenizer
                    .encode(marks, &options)
                    .wait()
                    .map_err(|e| Error::Tokenization(e.to_string()))?
                    .iter()
                    .filter_map(|encoding| encoding.ids().first().map(|&id| i64::from(id)))
                    .collect()
            }
            false => Vec::new(),
        };
        let input_shape = session.input_shape();

        Ok(Self {
            tokenizer,
            session,
            input_shape,
            model: model_name,
            mask_token_id,
            pad_token_id,
            skip_ids,
        })
    }

    pub fn list_supported_models() -> Vec<ModelInfo<LateInteractionModel>> {
        models_list()
    }

    pub fn get_model_info(model: &LateInteractionModel) -> ModelInfo<LateInteractionModel> {
        models_list()
            .into_iter()
            .find(|m| &m.model == model)
            .expect("Model not found in supported models list. This is a bug - please report it.")
    }

    pub fn model(&self) -> &LateInteractionModel {
        &self.model
    }

    /// One normalized vector per token of each document, without padding. Punctuation has no
    /// vectors either, except in [`LateInteractionModel::MLateOn`].
    ///
    /// `batch_size` defaults to 32.
    pub fn embed<S: AsRef<str> + Send + Sync>(
        &self,
        documents: impl AsRef<[S]>,
        batch_size: Option<usize>,
    ) -> Result<Vec<Vec<Embedding>>> {
        let documents = documents.as_ref();
        let batch_size = check_batch_size(batch_size)?;
        let mut output = vec![Vec::new(); documents.len()];
        run_length_sorted(
            &self.tokenizer,
            documents.len(),
            batch_size,
            self.input_shape,
            |range| self.encode(&documents[range]),
            |rows, encoded| {
                let marker = self.model.style().document_marker;
                let input_ids = with_marker(&encoded.input_ids, marker);
                let attention_mask = with_marker(&encoded.attention_mask, 1);
                self.run(&input_ids, &attention_mask, |batch| {
                    for ((&row, vectors), (ids, mask)) in rows
                        .iter()
                        .zip(batch.outer_iter())
                        .zip(input_ids.outer_iter().zip(attention_mask.outer_iter()))
                    {
                        output[row] = vectors
                            .outer_iter()
                            .zip(ids.iter().zip(mask.iter()))
                            .filter(|(_, (id, &mask))| {
                                mask == 1
                                    && **id != self.pad_token_id
                                    && !self.skip_ids.contains(id)
                            })
                            .map(|(vector, _)| normalize(&vector.to_vec()))
                            .collect();
                    }
                    Ok(())
                })
            },
        )?;
        Ok(output)
    }

    /// One vector per token of each query. For [`LateInteractionModel::AnswerAIColbertSmallV1`],
    /// [`LateInteractionModel::ColbertV2`] and [`LateInteractionModel::JinaColbertV2`], a query
    /// shorter than 32 tokens is padded with `[MASK]` tokens up to 32, and each of them gets a
    /// vector too. The vectors of the other models are normalized.
    ///
    /// `batch_size` defaults to 32.
    pub fn query_embed<S: AsRef<str> + Send + Sync>(
        &self,
        queries: impl AsRef<[S]>,
        batch_size: Option<usize>,
    ) -> Result<Vec<Vec<Embedding>>> {
        let queries = queries.as_ref();
        let batch_size = check_batch_size(batch_size)?;
        let style = self.model.style();
        let encodings = self.encode(queries)?;

        // Queries of the same length after any [MASK] padding run together.
        let min_length = if style.query_expansion {
            MIN_QUERY_LENGTH
        } else {
            0
        };
        let mut by_length: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (row, encoding) in encodings.iter().enumerate() {
            by_length
                .entry(encoding.len().max(min_length))
                .or_default()
                .push(row);
        }

        let mut output = vec![Vec::new(); queries.len()];
        for (length, rows) in by_length {
            for rows in rows.chunks(batch_size) {
                let mut input_ids = Array2::from_elem((rows.len(), length), self.mask_token_id);
                let mut attention_mask = Array2::from_elem(
                    (rows.len(), length),
                    i64::from(style.attend_query_expansion),
                );
                for (i, &row) in rows.iter().enumerate() {
                    for (j, &id) in encodings[row].ids().iter().enumerate() {
                        input_ids[[i, j]] = i64::from(id);
                        attention_mask[[i, j]] = 1;
                    }
                }
                let input_ids = with_marker(&input_ids, style.query_marker);
                let attention_mask = with_marker(&attention_mask, 1);
                self.run(&input_ids, &attention_mask, |batch| {
                    for (&row, vectors) in rows.iter().zip(batch.outer_iter()) {
                        output[row] = vectors
                            .outer_iter()
                            .map(|vector| match style.query_expansion {
                                true => vector.to_vec(),
                                false => normalize(&vector.to_vec()),
                            })
                            .collect();
                    }
                    Ok(())
                })?;
            }
        }
        Ok(output)
    }

    /// Tokenizes `texts` without padding, lowercased first for a model trained on lowercase text.
    fn encode<S: AsRef<str>>(&self, texts: &[S]) -> Result<Vec<tokenizers::Encoding>> {
        if self.model.style().lowercase {
            let lowered: Vec<String> = texts.iter().map(|t| t.as_ref().to_lowercase()).collect();
            let inputs: Vec<&str> = lowered.iter().map(String::as_str).collect();
            encode_unpadded(&self.tokenizer, inputs)
        } else {
            let inputs: Vec<&str> = texts.iter().map(|t| t.as_ref()).collect();
            encode_unpadded(&self.tokenizer, inputs)
        }
    }

    /// Runs one batch and passes its `[batch, tokens, dim]` output to `read`.
    fn run(
        &self,
        input_ids: &Array2<i64>,
        attention_mask: &Array2<i64>,
        read: impl FnOnce(ArrayView3<f32>) -> Result<()>,
    ) -> Result<()> {
        let need_token_type_ids = self
            .session
            .input_names()
            .iter()
            .any(|name| name == "token_type_ids");
        let mut batch = EncodedBatch {
            input_ids: input_ids.clone(),
            attention_mask: attention_mask.clone(),
            token_type_ids: Array2::zeros(input_ids.dim()),
        };
        let inputs = batch.session_inputs(need_token_type_ids)?;
        let mut session = self.session.get();
        let outputs = session
            .run(inputs)
            .map_err(|e| Error::OrtSession(e.to_string()))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::TensorExtraction(e.to_string()))?;
        let (rows, tokens) = input_ids.dim();
        let shape = match **shape {
            [b, t, d] if b as usize == rows && t as usize == tokens => (rows, tokens, d as usize),
            _ => {
                return Err(Error::InvalidShape(format!(
                    "expected a [{rows}, {tokens}, dim] output, got {shape:?}"
                )))
            }
        };
        let view =
            ArrayView3::from_shape(shape, data).map_err(|e| Error::InvalidShape(e.to_string()))?;
        read(view)
    }
}

fn check_batch_size(batch_size: Option<usize>) -> Result<usize> {
    match batch_size.unwrap_or(DEFAULT_BATCH_SIZE) {
        0 => Err(Error::InvalidArgument(
            "batch_size must be greater than 0".into(),
        )),
        batch_size => Ok(batch_size),
    }
}

/// `columns` with `value` inserted after the first column, where ColBERT puts its marker token.
fn with_marker(columns: &Array2<i64>, value: i64) -> Array2<i64> {
    let (rows, length) = columns.dim();
    let mut marked = Array2::from_elem((rows, length + 1), value);
    marked.column_mut(0).assign(&columns.column(0));
    marked
        .slice_mut(ndarray::s![.., 2..])
        .assign(&columns.slice(ndarray::s![.., 1..]));
    marked
}
