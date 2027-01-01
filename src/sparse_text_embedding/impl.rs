#[cfg(feature = "hf-hub")]
use crate::common::HubRepo;
#[cfg(feature = "hf-hub")]
use crate::common::{init_session_builder, load_tokenizer_hf_hub};
#[cfg(feature = "hf-hub")]
use crate::models::sparse::IDF_FILE;
use crate::{
    common::{
        encode_unpadded, load_tokenizer, run_length_sorted, token_counts, Error, Result,
        SessionPool,
    },
    models::sparse::{models_list, SparseModel},
    text_embedding::InitOptionsUserDefined,
    ModelInfo, SparseEmbedding,
};
use ndarray::{Array2, ArrayView1, ArrayViewD};
use ort::session::SessionOutputs;
use std::collections::{HashMap, HashSet};
#[cfg(feature = "hf-hub")]
use std::path::PathBuf;
use tokenizers::{EncodeOptions, Tokenizer};

use super::bm42::Bm42;
use super::minicoil::MiniCoil;
#[cfg(feature = "hf-hub")]
use super::SparseInitOptions;
use super::{SparseTextEmbedding, UserDefinedSparseModel, DEFAULT_BATCH_SIZE};

impl SparseTextEmbedding {
    /// Try to create a new SparseTextEmbedding instance
    ///
    /// Uses the highest level of Graph optimization
    ///
    /// By default, uses the number of available CPU cores for intra-op threads, or
    /// ONNX Runtime's default if that count is unavailable. Set `options.intra_threads`
    /// to override it.
    #[cfg(feature = "hf-hub")]
    pub fn try_new(options: SparseInitOptions) -> Result<Self> {
        let SparseInitOptions {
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

        let model_repo = SparseTextEmbedding::retrieve_model(
            model_name.clone(),
            cache_dir.clone(),
            show_download_progress,
        )?;

        let model_info = SparseTextEmbedding::get_model_info(&model_name);
        let model_file_name = &model_info.model_file;
        let model_file_reference =
            model_repo
                .get(model_file_name)
                .map_err(|e| Error::ModelRetrieval {
                    file: model_file_name.clone(),
                    source: Box::new(e),
                })?;

        // Download additional files if needed (e.g., model.onnx.data for large models)
        let mut additional_files: HashMap<&str, PathBuf> = HashMap::new();
        for file in &model_info.additional_files {
            let reference = model_repo.get(file).map_err(|e| Error::ModelRetrieval {
                file: file.clone(),
                source: Box::new(e),
            })?;
            additional_files.insert(file, reference);
        }
        let read = |file: &str| -> Result<Option<Vec<u8>>> {
            additional_files
                .get(file)
                .map(|path| std::fs::read(path).map_err(|e| crate::common::read_error(path, e)))
                .transpose()
        };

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
        // Models declaring an `idf.json` embed queries from a lookup table instead of
        // running inference, so the table is loaded up front alongside the tokenizer.
        let token_id_to_idf = read(IDF_FILE)?
            .map(|bytes| Self::load_idf(&bytes, &tokenizer))
            .transpose()?;
        let minicoil = match (
            read(super::minicoil::WEIGHTS_FILE)?,
            read(super::minicoil::VOCAB_FILE)?,
            read(super::minicoil::STOPWORDS_FILE)?,
        ) {
            (Some(weights), Some(vocab), Some(stopwords)) => Some(MiniCoil::new(
                &weights,
                &vocab,
                &String::from_utf8_lossy(&stopwords),
                &tokenizer,
            )?),
            _ => None,
        };

        let bm42 = match model_name {
            SparseModel::Bm42 => {
                let stopwords = read(super::bm42::STOPWORDS_FILE)?.unwrap_or_default();
                Some(Bm42::new(&String::from_utf8_lossy(&stopwords), &tokenizer))
            }
            _ => None,
        };

        let mut model = Self::new(tokenizer, session, model_name, token_id_to_idf);
        model.minicoil = minicoil;
        model.bm42 = bm42;
        Ok(model)
    }

    /// Create a SparseTextEmbedding instance from model files provided by the user.
    ///
    /// This can be used for 'bring your own' sparse embedding models
    pub fn try_new_from_user_defined(
        model: UserDefinedSparseModel,
        options: InitOptionsUserDefined,
    ) -> Result<Self> {
        match model.model {
            SparseModel::MiniCOILV1 => {
                return Err(Error::InvalidArgument(
                    "miniCOIL needs its vocabulary and word weights, load it with `try_new`".into(),
                ))
            }
            SparseModel::Bm42 => {
                return Err(Error::InvalidArgument(
                    "BM42 needs its stopwords, load it with `try_new`".into(),
                ))
            }
            _ => {}
        }
        let (mut session_builder, max_length, sessions) = options.into_session_builder()?;
        let session = SessionPool::build(sessions, || {
            Ok(session_builder.commit_from_memory(&model.onnx_file)?)
        })?;

        let tokenizer = load_tokenizer(model.tokenizer_files, max_length)?;
        let token_id_to_idf = model
            .idf_file
            .map(|bytes| Self::load_idf(&bytes, &tokenizer))
            .transpose()?;

        Ok(Self::new(tokenizer, session, model.model, token_id_to_idf))
    }

    /// Private method to return an instance
    fn new(
        tokenizer: Tokenizer,
        session: SessionPool,
        model: SparseModel,
        token_id_to_idf: Option<HashMap<usize, f32>>,
    ) -> Self {
        let need_token_type_ids = session
            .input_names()
            .iter()
            .any(|name| name == "token_type_ids");
        let special_token_ids = tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .filter(|(_, token)| token.special)
            .map(|(id, _)| id as usize)
            .collect();
        let input_shape = session.input_shape();
        Self {
            tokenizer,
            session,
            need_token_type_ids,
            input_shape,
            model,
            special_token_ids,
            token_id_to_idf,
            minicoil: None,
            bm42: None,
        }
    }

    /// Parse `idf.json`, resolving token strings to ids. Unknown tokens are dropped.
    fn load_idf(idf_json: &[u8], tokenizer: &Tokenizer) -> Result<HashMap<usize, f32>> {
        let token_to_idf: HashMap<String, f32> = serde_json::from_slice(idf_json)
            .map_err(|e| Error::Other(format!("Failed to parse the idf.json of the model: {e}")))?;

        let vocab: HashMap<String, u32> = tokenizer.get_vocab(true).collect();
        Ok(token_to_idf
            .into_iter()
            .filter_map(|(token, idf)| vocab.get(&token).map(|&id| (id as usize, idf)))
            .collect())
    }

    /// Return the SparseTextEmbedding model's directory from cache or remote retrieval
    #[cfg(feature = "hf-hub")]
    fn retrieve_model(
        model: SparseModel,
        cache_dir: PathBuf,
        show_download_progress: bool,
    ) -> Result<HubRepo> {
        use crate::common::pull_from_hf;

        pull_from_hf(model.to_string(), cache_dir, show_download_progress)
    }

    /// Retrieve a list of supported models
    pub fn list_supported_models() -> Vec<ModelInfo<SparseModel>> {
        models_list()
    }

    /// Get ModelInfo from SparseModel
    pub fn get_model_info(model: &SparseModel) -> ModelInfo<SparseModel> {
        SparseTextEmbedding::list_supported_models()
            .into_iter()
            .find(|m| &m.model == model)
            .expect("Model not found in supported models list. This is a bug - please report it.")
    }

    /// Texts longer than this many tokens are truncated. `None` if the tokenizer doesn't truncate.
    pub fn max_length(&self) -> Option<usize> {
        self.tokenizer
            .get_truncation()
            .map(|truncation| truncation.max_length)
    }

    /// Token count of each text before truncation, special tokens included. Counts above
    /// [`Self::max_length`] mean the text gets truncated when embedded.
    pub fn token_counts<S: AsRef<str>>(&self, texts: impl AsRef<[S]>) -> Result<Vec<usize>> {
        token_counts(&self.tokenizer, texts.as_ref())
    }

    /// Method to generate sentence embeddings for a collection of texts.
    ///
    /// Accepts anything that can be referenced as a slice of elements implementing
    /// [`AsRef<str>`], such as `Vec<String>`, `Vec<&str>`, `&[String]`, or `&[&str]`.
    ///
    /// Texts longer than [`SparseTextEmbedding::max_length`] tokens are truncated, see
    /// [`SparseTextEmbedding::token_counts`].
    ///
    /// `batch_size` defaults to 32. SPLADE-style models emit one value per vocabulary entry per
    /// token, so their output takes about 60 MB for each 512-token text.
    pub fn embed<S: AsRef<str> + Send + Sync>(
        &self,
        texts: impl AsRef<[S]>,
        batch_size: Option<usize>,
    ) -> Result<Vec<SparseEmbedding>> {
        self.run(texts.as_ref(), batch_size, false)
    }

    fn run<S: AsRef<str>>(
        &self,
        texts: &[S],
        batch_size: Option<usize>,
        query: bool,
    ) -> Result<Vec<SparseEmbedding>> {
        // Determine the batch size, default if not specified
        let batch_size = batch_size.unwrap_or(DEFAULT_BATCH_SIZE);
        if batch_size == 0 {
            return Err(Error::InvalidArgument(
                "batch_size must be greater than 0".into(),
            ));
        }

        let mut output = vec![SparseEmbedding::default(); texts.len()];
        run_length_sorted(
            &self.tokenizer,
            texts.len(),
            batch_size,
            self.input_shape,
            |range| {
                let inputs: Vec<&str> = texts[range].iter().map(|text| text.as_ref()).collect();
                encode_unpadded(&self.tokenizer, inputs)
            },
            |rows, mut encoded| {
                let session_inputs = encoded.session_inputs(self.need_token_type_ids)?;

                let mut session = self.session.get();
                let outputs = session
                    .run(session_inputs)
                    .map_err(|e| Error::OrtSession(e.to_string()))?;

                let embeddings = match self.model {
                    SparseModel::SPLADEPPV1 => {
                        let logits = extract_output(&outputs, "last_hidden_state")?;
                        Self::post_process_splade(&logits, &encoded.attention_mask)?
                    }
                    SparseModel::BGEM3 => {
                        let output_key =
                            outputs
                                .keys()
                                .next()
                                .ok_or_else(|| Error::OutputKeyMissing {
                                    key: "<first output>".into(),
                                })?;
                        let hidden_states = extract_output(&outputs, output_key)?;
                        Self::post_process_bgem3(
                            &hidden_states,
                            &encoded.input_ids,
                            &encoded.attention_mask,
                        )?
                    }
                    SparseModel::OpenSearchNeuralSparseDocV3Gte => {
                        let logits = extract_output(&outputs, "logits")?;
                        Self::post_process_if_splade(
                            &logits,
                            &encoded.attention_mask,
                            &self.special_token_ids,
                        )?
                    }
                    SparseModel::Bm42 => {
                        let bm42 = self.bm42.as_ref().ok_or_else(|| {
                            Error::Other("BM42 was loaded without its stopwords".into())
                        })?;
                        Self::post_process_bm42(
                            bm42,
                            &outputs,
                            &encoded.input_ids,
                            &encoded.attention_mask,
                        )?
                    }
                    SparseModel::MiniCOILV1 => {
                        let minicoil = self.minicoil.as_ref().ok_or_else(|| {
                            Error::Other("miniCOIL was loaded without its vocabulary".into())
                        })?;
                        let hidden = extract_output(&outputs, "last_hidden_state")?;
                        Self::post_process_minicoil(
                            minicoil,
                            &hidden,
                            &encoded.input_ids,
                            &encoded.attention_mask,
                            query,
                        )?
                    }
                };
                for (&row, embedding) in rows.iter().zip(embeddings) {
                    output[row] = embedding;
                }
                Ok(())
            },
        )?;

        Ok(output)
    }

    /// Sparse query embeddings, for the models whose queries differ from their documents.
    ///
    /// The inference-free models, such as [`SparseModel::OpenSearchNeuralSparseDocV3Gte`], run
    /// no model and weigh each query token by its IDF. [`SparseModel::MiniCOILV1`] weighs each
    /// query word 1, where documents weigh their words like BM25.
    ///
    /// Accepts anything that can be referenced as a slice of elements implementing
    /// [`AsRef<str>`], such as `Vec<String>`, `Vec<&str>`, `&[String]`, or `&[&str]`.
    pub fn query_embed<S: AsRef<str> + Send + Sync>(
        &self,
        texts: impl AsRef<[S]>,
    ) -> Result<Vec<SparseEmbedding>> {
        if self.minicoil.is_some() {
            return self.run(texts.as_ref(), None, true);
        }
        if let Some(bm42) = &self.bm42 {
            return texts
                .as_ref()
                .iter()
                .map(|text| {
                    let encoding = self
                        .tokenizer
                        .encode(text.as_ref(), &EncodeOptions::default())
                        .wait()
                        .map_err(|e| {
                            Error::Tokenization(format!("Failed to encode the query: {e}"))
                        })?
                        .swap_remove(0);
                    let ids: Vec<i64> = encoding.ids().iter().map(|&id| i64::from(id)).collect();
                    bm42.embed_query(&ids)
                })
                .collect();
        }
        let token_id_to_idf = self.token_id_to_idf.as_ref().ok_or_else(|| {
            Error::InvalidArgument(format!(
                "{} has no IDF table and no separate query representation, use `embed` instead",
                self.model
            ))
        })?;

        texts
            .as_ref()
            .iter()
            .map(|text| {
                let encoding = self
                    .tokenizer
                    .encode(text.as_ref(), &EncodeOptions::default())
                    .wait()
                    .map_err(|e| Error::Tokenization(format!("Failed to encode the query: {e}")))?
                    .swap_remove(0);

                // Every unique token contributes its IDF weight exactly once, ordered by token id
                let mut token_ids: Vec<usize> = encoding
                    .ids()
                    .iter()
                    .map(|&id| id as usize)
                    .filter(|id| !self.special_token_ids.contains(id))
                    .collect();
                token_ids.sort_unstable();
                token_ids.dedup();

                let mut indices = Vec::with_capacity(token_ids.len());
                let mut values = Vec::with_capacity(token_ids.len());
                for token_id in token_ids {
                    if let Some(&idf) = token_id_to_idf.get(&token_id) {
                        indices.push(token_id);
                        values.push(idf);
                    }
                }

                Ok(SparseEmbedding { values, indices })
            })
            .collect()
    }

    /// The attention `[CLS]` pays to each token, averaged over the heads of the last layer.
    fn post_process_bm42(
        bm42: &Bm42,
        outputs: &SessionOutputs<'_>,
        input_ids: &Array2<i64>,
        attention_mask: &Array2<i64>,
    ) -> Result<Vec<SparseEmbedding>> {
        let key = super::bm42::OUTPUT_NAME;
        let (shape, data) = outputs
            .get(key)
            .ok_or_else(|| Error::OutputKeyMissing { key: key.into() })?
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::TensorExtraction(e.to_string()))?;
        let shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        let (batch, length) = input_ids.dim();
        let [b, heads, rows, columns] = shape[..] else {
            return Err(Error::InvalidShape(format!(
                "Output '{key}' must be rank-4 [batch, heads, sequence, sequence], got {shape:?}"
            )));
        };
        if b != batch || rows != length || columns != length {
            return Err(Error::InvalidShape(format!(
                "Output '{key}' of shape {shape:?} doesn't fit {batch} texts of {length} tokens"
            )));
        }
        let attention = ndarray::ArrayView4::from_shape((b, heads, rows, columns), data)
            .map_err(|e| Error::InvalidShape(e.to_string()))?;
        (0..batch)
            .map(|i| {
                let cls = attention
                    .slice(ndarray::s![i, .., 0, ..])
                    .mean_axis(ndarray::Axis(0));
                let weights: Vec<f32> = cls
                    .into_iter()
                    .flatten()
                    .zip(attention_mask.row(i))
                    .map(|(w, &mask)| w * mask as f32)
                    .collect();
                bm42.embed(&input_ids.row(i).to_vec(), &weights)
            })
            .collect()
    }

    fn post_process_minicoil(
        minicoil: &MiniCoil,
        hidden_states: &ArrayViewD<f32>,
        input_ids: &Array2<i64>,
        attention_mask: &Array2<i64>,
        query: bool,
    ) -> Result<Vec<SparseEmbedding>> {
        (0..input_ids.nrows())
            .map(|batch_idx| {
                let positions: Vec<usize> = (0..input_ids.ncols())
                    .filter(|&seq_idx| attention_mask[[batch_idx, seq_idx]] != 0)
                    .collect();
                let token_ids: Vec<i64> = positions
                    .iter()
                    .map(|&seq_idx| input_ids[[batch_idx, seq_idx]])
                    .collect();
                let hidden = positions
                    .iter()
                    .map(|&seq_idx| token_row(hidden_states, batch_idx, seq_idx))
                    .collect::<Result<Vec<_>>>()?;
                minicoil.embed(&token_ids, &hidden, query)
            })
            .collect()
    }

    /// SPLADE++: `log(1 + relu(logits))` max-pooled over the unmasked positions.
    fn post_process_splade(
        model_output: &ArrayViewD<f32>,
        attention_mask: &Array2<i64>,
    ) -> Result<Vec<SparseEmbedding>> {
        let batch_size = attention_mask.shape()[0];
        let seq_len = attention_mask.shape()[1];
        let vocab_size = model_output.shape()[2];

        (0..batch_size)
            .map(|batch_idx| {
                let mut pooled = vec![0.0f32; vocab_size];
                for seq_idx in 0..seq_len {
                    if attention_mask[[batch_idx, seq_idx]] == 0 {
                        continue;
                    }
                    let token_logits = token_row(model_output, batch_idx, seq_idx)?;
                    for (score, &logit) in pooled.iter_mut().zip(token_logits.iter()) {
                        *score = score.max(logit);
                    }
                }

                let mut values = Vec::new();
                let mut indices = Vec::new();
                for (idx, &score) in pooled.iter().enumerate() {
                    if score > 0.0 {
                        // `(1.0 + score).ln()` is 0 for a score below the f32 epsilon.
                        values.push(score.ln_1p());
                        indices.push(idx);
                    }
                }
                Ok(SparseEmbedding { values, indices })
            })
            .collect()
    }

    fn post_process_bgem3(
        hidden_states: &ArrayViewD<f32>,
        input_ids: &Array2<i64>,
        attention_mask: &Array2<i64>,
    ) -> Result<Vec<SparseEmbedding>> {
        // Special tokens to skip (XLM-RoBERTa: CLS=0, PAD=1, EOS=2, UNK=3)
        const SPECIAL_TOKENS: [i64; 4] = [0, 1, 2, 3];

        let sparse_weights = super::bgem3_weights::get_weights();
        let weights = ArrayView1::from(&sparse_weights.weight[..]);
        let bias = sparse_weights.bias;
        let batch_size = input_ids.shape()[0];
        let seq_len = input_ids.shape()[1];

        (0..batch_size)
            .map(|batch_idx| {
                let mut token_weights: HashMap<usize, f32> = HashMap::new();

                for seq_idx in 0..seq_len {
                    if attention_mask[[batch_idx, seq_idx]] == 0 {
                        continue;
                    }

                    let token_id = input_ids[[batch_idx, seq_idx]];
                    if SPECIAL_TOKENS.contains(&token_id) {
                        continue;
                    }

                    let hidden = token_row(hidden_states, batch_idx, seq_idx)?;
                    if hidden.len() != weights.len() {
                        return Err(Error::InvalidShape(format!(
                            "BGE-M3 hidden states must be {} wide, got shape {:?}",
                            weights.len(),
                            hidden_states.shape()
                        )));
                    }
                    let weight = (hidden.dot(&weights) + bias).max(0.0);

                    if weight > 0.0 {
                        token_weights
                            .entry(token_id as usize)
                            .and_modify(|w| *w = w.max(weight))
                            .or_insert(weight);
                    }
                }

                let mut indices: Vec<_> = token_weights.keys().copied().collect();
                indices.sort_unstable();
                let values: Vec<_> = indices.iter().map(|i| token_weights[i]).collect();

                Ok(SparseEmbedding { values, indices })
            })
            .collect()
    }

    /// Post-processing for the inference-free SPLADE document encoder.
    ///
    /// The token logits are max-pooled over the unmasked positions and squashed with a double
    /// log activation, `log(1 + log(1 + relu(x)))`, which the v3 models of the
    /// opensearch-neural-sparse family use to make document embeddings sparser than the single
    /// `log(1 + relu(x))` of SPLADE++.
    fn post_process_if_splade(
        logits: &ArrayViewD<f32>,
        attention_mask: &Array2<i64>,
        special_token_ids: &HashSet<usize>,
    ) -> Result<Vec<SparseEmbedding>> {
        let batch_size = attention_mask.shape()[0];
        let seq_len = attention_mask.shape()[1];
        let vocab_size = logits.shape()[2];

        (0..batch_size)
            .map(|batch_idx| {
                // Starting the accumulator at `0.0` encodes both the ReLU floor and the zero
                // contribution of the padded positions, which are skipped altogether.
                let mut pooled = vec![0.0f32; vocab_size];

                for seq_idx in 0..seq_len {
                    if attention_mask[[batch_idx, seq_idx]] == 0 {
                        continue;
                    }

                    let token_logits = token_row(logits, batch_idx, seq_idx)?;
                    for (score, &logit) in pooled.iter_mut().zip(token_logits.iter()) {
                        *score = score.max(logit);
                    }
                }

                let mut values: Vec<f32> = Vec::new();
                let mut indices: Vec<usize> = Vec::new();

                for (token_id, &score) in pooled.iter().enumerate() {
                    // Special tokens are dropped from the document side as well, otherwise they
                    // would match every query
                    if score <= 0.0 || special_token_ids.contains(&token_id) {
                        continue;
                    }
                    values.push(score.ln_1p().ln_1p());
                    indices.push(token_id);
                }

                Ok(SparseEmbedding { values, indices })
            })
            .collect()
    }
}

/// The row of `output` (`[batch, sequence, width]`) for one token.
fn token_row<'a>(
    output: &'a ArrayViewD<'_, f32>,
    batch_idx: usize,
    seq_idx: usize,
) -> Result<ArrayView1<'a, f32>> {
    let shape = output.shape();
    if batch_idx >= shape[0] || seq_idx >= shape[1] {
        return Err(Error::InvalidShape(format!(
            "Output of shape {shape:?} has no row for token {seq_idx} of text {batch_idx}"
        )));
    }
    Ok(output.slice(ndarray::s![batch_idx, seq_idx, ..]))
}

/// The sole output, or the one named `preferred_key`, as a rank-3 `[batch, sequence, vocab]` view.
fn extract_output<'a>(
    outputs: &'a SessionOutputs<'_>,
    preferred_key: &str,
) -> Result<ArrayViewD<'a, f32>> {
    let key = if outputs.len() == 1 {
        outputs
            .keys()
            .next()
            .ok_or_else(|| Error::OutputKeyMissing {
                key: "<only output>".into(),
            })?
    } else {
        preferred_key
    };
    let value = outputs.get(key).ok_or_else(|| Error::OutputKeyMissing {
        key: key.to_string(),
    })?;
    let (shape, data) = value
        .try_extract_tensor::<f32>()
        .map_err(|e| Error::TensorExtraction(e.to_string()))?;
    let shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
    if shape.len() != 3 {
        return Err(Error::InvalidShape(format!(
            "Output '{key}' must be rank-3 [batch, sequence, vocab], got shape {shape:?}"
        )));
    }
    let view = ArrayViewD::from_shape(shape.as_slice(), data)
        .map_err(|e| Error::InvalidShape(e.to_string()))?;
    Ok(view)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{arr2, Array3};

    #[test]
    fn splade_post_processing_max_pools_over_unmasked_tokens_only() {
        // batch=1, seq=3, vocab=4. The last position is padding and carries the largest logits
        let logits = Array3::from_shape_vec(
            (1, 3, 4),
            vec![
                1.0, -1.0, 0.0, 0.5, //
                0.5, 2.0, -3.0, 0.0, //
                9.0, 9.0, 9.0, 9.0,
            ],
        )
        .unwrap();
        let mask = arr2(&[[1i64, 1, 0]]);

        let out =
            SparseTextEmbedding::post_process_splade(&logits.view().into_dyn(), &mask).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].indices, vec![0, 1, 3]);
        let expected = [2.0f32.ln(), 3.0f32.ln(), 1.5f32.ln()];
        for (value, expected) in out[0].values.iter().zip(expected) {
            assert!((value - expected).abs() < 1e-6, "{value} != {expected}");
        }
    }

    #[test]
    fn a_small_positive_logit_keeps_a_positive_value() {
        // 1.0 + 5e-8 rounds to 1.0 in f32, whose logarithm is 0.
        let logits = Array3::from_elem((1, 1, 1), 5e-8f32);
        let logits = logits.view().into_dyn();
        let mask = arr2(&[[1i64]]);

        let splade = SparseTextEmbedding::post_process_splade(&logits, &mask).unwrap();
        let if_splade =
            SparseTextEmbedding::post_process_if_splade(&logits, &mask, &HashSet::new()).unwrap();
        for out in [splade, if_splade] {
            assert_eq!(out[0].indices, [0]);
            assert!(
                (out[0].values[0] - 5e-8).abs() < 1e-12,
                "{:?}",
                out[0].values
            );
        }
    }

    #[test]
    fn post_processing_errors_where_a_token_has_no_row() {
        let mask = arr2(&[[1i64, 1, 0], [1, 1, 1]]);
        let special = HashSet::new();
        let post_process = |logits: &Array3<f32>| {
            let logits = logits.view().into_dyn();
            (
                SparseTextEmbedding::post_process_splade(&logits, &mask),
                SparseTextEmbedding::post_process_if_splade(&logits, &mask, &special),
            )
        };

        let (splade, if_splade) = post_process(&Array3::ones((2, 3, 4)));
        assert_eq!(splade.unwrap().len(), 2);
        assert_eq!(if_splade.unwrap().len(), 2);
        // Rows and positions past the input are left unread, as before.
        let (splade, if_splade) = post_process(&Array3::ones((3, 5, 4)));
        assert_eq!(splade.unwrap().len(), 2);
        assert_eq!(if_splade.unwrap().len(), 2);

        for short in [Array3::ones((1, 3, 4)), Array3::ones((2, 2, 4))] {
            let (splade, if_splade) = post_process(&short);
            assert!(matches!(splade, Err(Error::InvalidShape(_))));
            assert!(matches!(if_splade, Err(Error::InvalidShape(_))));
        }
    }

    #[test]
    fn bgem3_post_processing_errors_on_missing_rows_and_wrong_width() {
        // <s>=0 and </s>=2 are special.
        let input_ids = arr2(&[[0i64, 9, 2]]);
        let mask = arr2(&[[1i64, 1, 1]]);
        let width = super::super::bgem3_weights::get_weights().weight.len();
        let post_process = |hidden: Array3<f32>| {
            SparseTextEmbedding::post_process_bgem3(&hidden.view().into_dyn(), &input_ids, &mask)
        };

        assert_eq!(post_process(Array3::zeros((1, 3, width))).unwrap().len(), 1);
        // The last token is special, so its missing row is never read.
        assert_eq!(post_process(Array3::zeros((1, 2, width))).unwrap().len(), 1);
        assert!(matches!(
            post_process(Array3::zeros((1, 1, width))),
            Err(Error::InvalidShape(_))
        ));
        assert!(matches!(
            post_process(Array3::zeros((1, 3, width + 1))),
            Err(Error::InvalidShape(_))
        ));
    }
}
