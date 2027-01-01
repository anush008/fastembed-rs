//! Static (Model2Vec) embeddings: the normalized sum of a vector per token, with no model to run.

use std::path::{Path, PathBuf};

use safetensors::{Dtype, SafeTensors};
use tokenizers::{EncodeOptions, Override, Tokenizer, TruncationParams};

use crate::common::{read_error, Embedding};

/// Tokens past this are dropped, as in Model2Vec.
const MAX_LENGTH: usize = 512;

/// A Model2Vec model from the Hugging Face Hub.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum StaticModel {
    /// minishlab/potion-base-8M, English, 256 dimensions.
    #[default]
    PotionBase8M,
    /// minishlab/potion-retrieval-32M, English, tuned for retrieval, 512 dimensions.
    PotionRetrieval32M,
    /// minishlab/potion-multilingual-128M, 101 languages, 256 dimensions.
    PotionMultilingual128M,
    /// Qdrant/constella-zero, English queries for documents embedded with
    /// `EmbeddingModel::StellaEN400MV5`, 1024 dimensions.
    ConstellaZero,
}

impl StaticModel {
    const ALL: [Self; 4] = [
        Self::PotionBase8M,
        Self::PotionRetrieval32M,
        Self::PotionMultilingual128M,
        Self::ConstellaZero,
    ];

    /// The Hugging Face repo of the model.
    pub fn model_code(&self) -> &'static str {
        match self {
            Self::PotionBase8M => "minishlab/potion-base-8M",
            Self::PotionRetrieval32M => "minishlab/potion-retrieval-32M",
            Self::PotionMultilingual128M => "minishlab/potion-multilingual-128M",
            Self::ConstellaZero => "Qdrant/constella-zero",
        }
    }

    pub fn dim(&self) -> usize {
        match self {
            Self::PotionRetrieval32M => 512,
            Self::PotionBase8M | Self::PotionMultilingual128M => 256,
            Self::ConstellaZero => 1024,
        }
    }

    pub fn list_supported_models() -> Vec<Self> {
        Self::ALL.to_vec()
    }
}

impl std::fmt::Display for StaticModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.model_code())
    }
}

impl std::str::FromStr for StaticModel {
    type Err = crate::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|model| model.model_code().eq_ignore_ascii_case(s))
            .ok_or_else(|| crate::Error::UnknownModel {
                kind: "static model",
                name: s.to_string(),
                expected: format!("a model code such as {}", Self::default()),
            })
    }
}

impl TryFrom<String> for StaticModel {
    type Error = crate::Error;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        value.parse()
    }
}

/// Options for [`StaticEmbedding`] downloaded from the Hugging Face Hub.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct StaticInitOptions {
    pub model: StaticModel,
    pub cache_dir: PathBuf,
    pub show_download_progress: bool,
}

impl Default for StaticInitOptions {
    fn default() -> Self {
        Self::new(StaticModel::default())
    }
}

impl StaticInitOptions {
    pub fn new(model: StaticModel) -> Self {
        Self {
            model,
            cache_dir: PathBuf::from(crate::get_cache_dir()),
            show_download_progress: true,
        }
    }

    pub fn with_cache_dir(mut self, cache_dir: PathBuf) -> Self {
        self.cache_dir = cache_dir;
        self
    }

    pub fn with_show_download_progress(mut self, show_download_progress: bool) -> Self {
        self.show_download_progress = show_download_progress;
        self
    }
}

/// Dense embeddings from a Model2Vec model: each text is the normalized sum of the vectors of
/// its tokens. There is no network to run, so embedding is about as fast as tokenizing, and it
/// needs neither ONNX Runtime nor candle.
///
/// ```no_run
/// # fn main() -> fastembed::Result<()> {
/// use fastembed::StaticEmbedding;
///
/// // A directory with `model.safetensors` and `tokenizer.json`.
/// let model = StaticEmbedding::from_dir("potion-base-8M")?;
/// let embeddings = model.embed(["Qdrant is a vector database written in Rust"])?;
/// assert_eq!(embeddings[0].len(), model.dim());
/// # Ok(())
/// # }
/// ```
pub struct StaticEmbedding {
    tokenizer: Tokenizer,
    /// `rows x dim`, row-major.
    embeddings: Vec<f32>,
    dim: usize,
    /// A scale per token id.
    weights: Option<Vec<f32>>,
    /// The row of each token id, where ids share rows.
    mapping: Option<Vec<usize>>,
    /// Unknown tokens carry no meaning here, so they are left out, as in Model2Vec.
    unk_id: Option<u32>,
    /// Constella Zero keeps special and unknown tokens, and weighs a token seen `c` times by
    /// `sqrt(c)` instead of `c`.
    sqrt_term_frequency: bool,
}

impl std::fmt::Debug for StaticEmbedding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StaticEmbedding")
            .field("dim", &self.dim)
            .finish_non_exhaustive()
    }
}

impl StaticEmbedding {
    /// Downloads the model from the Hugging Face Hub, or loads it from the cache.
    #[cfg(feature = "hf-hub")]
    pub fn try_new(options: StaticInitOptions) -> crate::Result<Self> {
        let repo = crate::common::pull_from_hf(
            options.model.model_code().to_string(),
            options.cache_dir,
            options.show_download_progress,
        )?;
        let get = |file: &str| {
            repo.get(file).map_err(|e| crate::Error::ModelRetrieval {
                file: file.to_string(),
                source: Box::new(e),
            })
        };
        Ok(
            Self::from_files(get("model.safetensors")?, get("tokenizer.json")?)?
                .for_model(options.model),
        )
    }

    /// Applies what a supported model needs beyond its files, for one loaded with
    /// [`from_dir`](Self::from_dir) or [`from_bytes`](Self::from_bytes). Only
    /// [`StaticModel::ConstellaZero`] needs anything.
    pub fn for_model(mut self, model: StaticModel) -> Self {
        if model == StaticModel::ConstellaZero {
            self.unk_id = None;
            self.sqrt_term_frequency = true;
        }
        self
    }

    /// Loads `model.safetensors` and `tokenizer.json` from a directory, such as a model saved by
    /// Model2Vec.
    pub fn from_dir(dir: impl AsRef<Path>) -> crate::Result<Self> {
        let dir = dir.as_ref();
        Self::from_files(dir.join("model.safetensors"), dir.join("tokenizer.json"))
    }

    fn from_files(model: PathBuf, tokenizer: PathBuf) -> crate::Result<Self> {
        let read = |path: &Path| std::fs::read(path).map_err(|e| read_error(path, e));
        Self::from_bytes(&read(&model)?, &read(&tokenizer)?)
    }

    /// Loads a model from the bytes of its `model.safetensors` and `tokenizer.json`.
    pub fn from_bytes(model: &[u8], tokenizer: &[u8]) -> crate::Result<Self> {
        let invalid = |file: &str, cause: &dyn std::fmt::Display| {
            crate::Error::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Could not read the static model's {file}: {cause}"),
            ))
        };

        let tensors =
            SafeTensors::deserialize(model).map_err(|e| invalid("model.safetensors", &e))?;
        let embeddings = tensors
            .tensor("embeddings")
            .map_err(|e| invalid("model.safetensors", &e))?;
        let [rows, dim] = embeddings.shape() else {
            return Err(invalid(
                "model.safetensors",
                &format!("`embeddings` has shape {:?}", embeddings.shape()),
            ));
        };
        let (rows, dim) = (*rows, *dim);
        let floats = |name: &str| -> crate::Result<Option<Vec<f32>>> {
            let Ok(tensor) = tensors.tensor(name) else {
                return Ok(None);
            };
            let data = tensor.data();
            let values = match tensor.dtype() {
                Dtype::F32 => data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect(),
                Dtype::F16 => data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| half::f16::from_le_bytes(*b).to_f32())
                    .collect(),
                Dtype::BF16 => data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| half::bf16::from_le_bytes(*b).to_f32())
                    .collect(),
                // An int8 table, which `weights` scales per token.
                Dtype::I8 => data.iter().map(|&b| f32::from(b.cast_signed())).collect(),
                dtype => {
                    return Err(invalid(
                        "model.safetensors",
                        &format!("`{name}` is {dtype}, expected F32, F16, BF16 or I8"),
                    ))
                }
            };
            Ok(Some(values))
        };
        let embeddings = floats("embeddings")?.unwrap_or_default();
        let weights = floats("weights")?;
        let mapping = match tensors.tensor("mapping") {
            Err(_) => None,
            Ok(tensor) => {
                let data = tensor.data();
                let ids: Vec<i64> = match tensor.dtype() {
                    Dtype::I64 => data
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|b| i64::from_le_bytes(*b))
                        .collect(),
                    Dtype::I32 => data
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| i64::from(i32::from_le_bytes(*b)))
                        .collect(),
                    dtype => {
                        return Err(invalid(
                            "model.safetensors",
                            &format!("`mapping` is {dtype}, expected I64 or I32"),
                        ))
                    }
                };
                let rows = ids
                    .into_iter()
                    .map(|row| usize::try_from(row).ok().filter(|&row| row < rows))
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| {
                        invalid("model.safetensors", &"`mapping` points past `embeddings`")
                    })?;
                Some(rows)
            }
        };

        let tokenizer_json: TokenizerJson =
            serde_json::from_slice(tokenizer).map_err(|e| invalid("tokenizer.json", &e))?;
        let tokenizer =
            tokenizers::from_bytes(tokenizer).map_err(|e| invalid("tokenizer.json", &e))?;
        let unk_id = match tokenizer_json.model.kind.as_deref() {
            Some("Unigram") => tokenizer_json.model.unk_id,
            _ => tokenizer_json
                .model
                .unk_token
                .and_then(|token| tokenizer.token_to_id(&token)),
        };

        // Ids past the table, which the tokenizer's added tokens or a vocabulary with gaps may
        // have, are refused here rather than at embed time.
        let ids = mapping.as_ref().map_or(rows, Vec::len);
        let ids = weights
            .as_ref()
            .map_or(ids, |weights| ids.min(weights.len()));
        if let Some(id) = tokenizer
            .get_vocab(true)
            .map(|(_, id)| id as usize)
            .find(|&id| id >= ids)
        {
            return Err(invalid(
                "model.safetensors",
                &format!("the tokenizer has id {id}, but there are vectors for {ids} ids"),
            ));
        }

        Ok(Self {
            tokenizer,
            embeddings,
            dim,
            weights,
            mapping,
            unk_id,
            sqrt_term_frequency: false,
        })
    }

    /// The length of each embedding.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// One unit-length vector per text, in order. A text with no known tokens, such as an empty
    /// one, gets a vector of zeros.
    pub fn embed<S: AsRef<str>>(&self, texts: impl AsRef<[S]>) -> crate::Result<Vec<Embedding>> {
        let texts: Vec<&str> = texts.as_ref().iter().map(AsRef::as_ref).collect();
        let mut options = EncodeOptions::default();
        options.add_special_tokens = self.sqrt_term_frequency;
        options.padding = Override::Off;
        let mut truncation = TruncationParams::default();
        truncation.max_length = MAX_LENGTH;
        options.truncation = Override::With(truncation);
        let encodings =
            self.tokenizer.encode(texts, &options).wait().map_err(|e| {
                crate::Error::Tokenization(format!("Failed to encode the texts: {e}"))
            })?;
        Ok(encodings
            .iter()
            .map(|encoding| self.pool(encoding.ids()))
            .collect())
    }

    fn pool(&self, ids: &[u32]) -> Embedding {
        let mut sum = vec![0.0f32; self.dim];
        let mut add = |id: u32, count: f32| {
            if Some(id) == self.unk_id {
                return;
            }
            let id = id as usize;
            let row = self.mapping.as_ref().map_or(id, |mapping| mapping[id]);
            let vector = &self.embeddings[row * self.dim..(row + 1) * self.dim];
            let scale = count * self.weights.as_ref().map_or(1.0, |weights| weights[id]);
            for (total, value) in sum.iter_mut().zip(vector) {
                *total += scale * value;
            }
        };
        if self.sqrt_term_frequency {
            let mut ids = ids.to_vec();
            ids.sort_unstable();
            for run in ids.chunk_by(|a, b| a == b) {
                add(run[0], (run.len() as f32).sqrt());
            }
        } else {
            ids.iter().for_each(|&id| add(id, 1.0));
        }
        let norm = sum.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            sum.iter_mut().for_each(|x| *x /= norm);
        }
        sum
    }
}

impl crate::Embed for StaticEmbedding {
    fn embed_batch(
        &mut self,
        texts: &[&str],
        batch_size: Option<usize>,
    ) -> crate::Result<Vec<Embedding>> {
        match batch_size {
            Some(0) => Err(crate::Error::InvalidArgument(
                "batch_size must be at least 1".into(),
            )),
            Some(n) => texts.chunks(n).try_fold(Vec::new(), |mut out, chunk| {
                out.extend(self.embed(chunk)?);
                Ok(out)
            }),
            None => self.embed(texts),
        }
    }
}

#[derive(serde::Deserialize)]
struct TokenizerJson {
    model: TokenizerModel,
}

#[derive(serde::Deserialize)]
struct TokenizerModel {
    #[serde(rename = "type")]
    kind: Option<String>,
    unk_id: Option<u32>,
    unk_token: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A safetensors file of `(name, dtype, shape, data)` tensors.
    fn safetensors(tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [data.len(), data.len() + bytes.len()],
                }),
            );
            data.extend_from_slice(bytes);
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(data);
        file
    }

    fn f32s(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    const TOKENIZER: &str = r#"{
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "a": 1, "b": 2}, "unk_token": "[UNK]"}
    }"#;

    #[test]
    fn sums_known_tokens_and_normalizes() {
        let embeddings = f32s(&[9.0, 9.0, 3.0, 0.0, 0.0, 4.0]);
        let file = safetensors(&[("embeddings", "F32", vec![3, 2], embeddings)]);
        let model = StaticEmbedding::from_bytes(&file, TOKENIZER.as_bytes()).unwrap();
        let out = model.embed(["a b zzz", "", "zzz"]).unwrap();
        assert_eq!(out[0], vec![0.6, 0.8]);
        assert_eq!(out[1], vec![0.0, 0.0]);
        assert_eq!(out[2], vec![0.0, 0.0]);

        let long = format!("{}b", "a ".repeat(MAX_LENGTH));
        assert_eq!(model.embed([long]).unwrap()[0], vec![1.0, 0.0]);
    }

    #[test]
    fn applies_weights_and_mapping() {
        let embeddings = f32s(&[1.0, 0.0, 0.0, 1.0]);
        let weights = f32s(&[1.0, 3.0, 4.0]);
        let mapping: Vec<u8> = [0i64, 0, 1].iter().flat_map(|v| v.to_le_bytes()).collect();
        let file = safetensors(&[
            ("embeddings", "F32", vec![2, 2], embeddings),
            ("weights", "F32", vec![3], weights),
            ("mapping", "I64", vec![3], mapping),
        ]);
        let model = StaticEmbedding::from_bytes(&file, TOKENIZER.as_bytes()).unwrap();
        assert_eq!(model.embed(["a b"]).unwrap()[0], vec![0.6, 0.8]);
    }

    #[test]
    fn sqrt_term_frequency_scales_an_int8_table() {
        let embeddings: Vec<u8> = [0i8, 0, 1, 0, 0, 1]
            .iter()
            .map(|v| v.cast_unsigned())
            .collect();
        let weights = f32s(&[1.0, 3.0, 2.0]);
        let file = safetensors(&[
            ("embeddings", "I8", vec![3, 2], embeddings),
            ("weights", "F32", vec![3], weights),
        ]);
        let mut model = StaticEmbedding::from_bytes(&file, TOKENIZER.as_bytes()).unwrap();
        model.sqrt_term_frequency = true;
        // "a" four times weighs sqrt(4) * 3 = 6, "b" once weighs 2, so the sum is (6, 2).
        let out = model.embed(["a a b a a"]).unwrap();
        let norm = 40f32.sqrt();
        assert_eq!(out[0], vec![6.0 / norm, 2.0 / norm]);
    }

    #[test]
    fn refuses_tables_smaller_than_the_vocabulary() {
        let file = safetensors(&[("embeddings", "F32", vec![2, 2], f32s(&[0.0; 4]))]);
        assert!(StaticEmbedding::from_bytes(&file, TOKENIZER.as_bytes()).is_err());

        let mapping: Vec<u8> = [0i64, 0, 5].iter().flat_map(|v| v.to_le_bytes()).collect();
        let file = safetensors(&[
            ("embeddings", "F32", vec![2, 2], f32s(&[0.0; 4])),
            ("mapping", "I64", vec![3], mapping),
        ]);
        assert!(StaticEmbedding::from_bytes(&file, TOKENIZER.as_bytes()).is_err());

        let gap = TOKENIZER.replace(r#""b": 2"#, r#""b": 99"#);
        let file = safetensors(&[("embeddings", "F32", vec![3, 2], f32s(&[0.0; 6]))]);
        assert!(StaticEmbedding::from_bytes(&file, gap.as_bytes()).is_err());
    }

    #[test]
    fn parses_model_codes() {
        for model in StaticModel::list_supported_models() {
            assert_eq!(model.to_string().parse::<StaticModel>().unwrap(), model);
        }
        assert!("minishlab/potion-base-2M".parse::<StaticModel>().is_err());
    }
}
