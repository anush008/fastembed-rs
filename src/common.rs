#[cfg(feature = "hf-hub")]
use hf_hub::api::sync::{ApiBuilder, ApiError, ApiRepo};
#[cfg(feature = "onnx")]
use ndarray::Array2;
#[cfg(feature = "onnx")]
use ort::{
    environment::Environment,
    ep::ExecutionProviderDispatch,
    session::{
        builder::{AutoDevicePolicy, GraphOptimizationLevel, SessionBuilder},
        Session, SessionInputValue,
    },
    value::Value,
};
#[cfg(feature = "onnx")]
use std::borrow::Cow;
#[cfg(feature = "hf-hub")]
use std::path::PathBuf;
#[cfg(feature = "onnx")]
use std::sync::{Mutex, PoisonError};
#[cfg(any(feature = "onnx", feature = "qwen3-text", feature = "nomic-v2-moe"))]
use tokenizers::Encoding;
#[cfg(feature = "onnx")]
use tokenizers::Inputs;
#[cfg(any(
    feature = "onnx",
    feature = "qwen3-text",
    feature = "nomic-v2-moe",
    feature = "bert-text",
    feature = "embeddinggemma-2"
))]
use tokenizers::PaddingParams;
#[cfg(any(
    feature = "onnx",
    feature = "qwen3-text",
    feature = "nomic-v2-moe",
    feature = "bert-text",
    feature = "embeddinggemma-2"
))]
use tokenizers::{EncodeOptions, Tokenizer, TruncationParams};
#[cfg(any(feature = "onnx", feature = "qwen3-text"))]
use tokenizers::{PaddingDirection, PaddingStrategy, Token};

const DEFAULT_CACHE_DIR: &str = ".fastembed_cache";

pub fn get_cache_dir() -> String {
    std::env::var("FASTEMBED_CACHE_DIR").unwrap_or(DEFAULT_CACHE_DIR.into())
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SparseEmbedding {
    pub indices: Vec<usize>,
    pub values: Vec<f32>,
}

/// Type alias for the embedding vector
pub type Embedding = Vec<f32>;

/// Error type returned by fastembed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("Failed to retrieve '{file}' from {repo}")]
    #[non_exhaustive]
    ModelRetrieval {
        /// The Hugging Face repo, such as `Qdrant/all-MiniLM-L6-v2-onnx`.
        repo: String,
        file: String,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    #[error("Invalid tokenizer configuration: {0}")]
    TokenizerConfig(String),

    #[error("Failed to tokenize input: {0}")]
    Tokenization(String),

    #[error("Tokenizer returned empty encodings for the batch")]
    EmptyTokenizations,

    #[cfg(feature = "onnx")]
    #[error("ONNX runtime error: {0}")]
    Ort(#[from] ort::Error),

    #[error("Failed to build ONNX session: {0}")]
    OrtBuilder(String),

    #[error("ONNX session error: {0}")]
    OrtSession(String),

    #[error("Output tensor '{key}' not found")]
    OutputKeyMissing { key: String },

    #[error("Failed to extract tensor: {0}")]
    TensorExtraction(String),

    #[error("Failed to decode image: {0}")]
    ImageDecode(String),

    #[error("Invalid preprocessor configuration: {0}")]
    PreprocessorConfig(String),

    #[error("Image transform error: {0}")]
    ImageTransform(String),

    #[error("Invalid tensor shape: {0}")]
    InvalidShape(String),

    #[error("Invalid argument: {0}")]
    InvalidArgument(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("an ONNX Runtime environment already exists in this process, pass it with `with_environment`")]
    EnvironmentRequired,

    #[cfg(any(
        feature = "qwen3-text",
        feature = "nomic-v2-moe",
        feature = "bert-text",
        feature = "embeddinggemma-2"
    ))]
    #[error("candle error: {0}")]
    Candle(#[from] candle_core::Error),

    #[error("unknown {kind} `{name}`, expected {expected}")]
    UnknownModel {
        kind: &'static str,
        name: String,
        expected: String,
    },

    #[error("{0}")]
    Other(String),
}

/// Type alias for `Result` returning the fastembed [`Error`] type.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(feature = "hf-hub")]
impl From<hf_hub::api::sync::ApiError> for Error {
    fn from(e: hf_hub::api::sync::ApiError) -> Self {
        Error::Other(format!("HuggingFace API error: {e}"))
    }
}

/// A failed read of `path`. The original error stays its source, with its OS error code.
#[derive(Debug, thiserror::Error)]
#[error("could not read {}: {source}", path.display())]
struct ReadError {
    path: std::path::PathBuf,
    source: std::io::Error,
}

pub(crate) fn read_error(path: &std::path::Path, source: std::io::Error) -> Error {
    let kind = source.kind();
    let path = path.to_owned();
    Error::Io(std::io::Error::new(kind, ReadError { path, source }))
}

// Tokenizer files for "bring your own" models
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizerFiles {
    pub tokenizer_file: Vec<u8>,
    pub config_file: Vec<u8>,
    pub special_tokens_map_file: Vec<u8>,
    pub tokenizer_config_file: Vec<u8>,
}

impl TokenizerFiles {
    /// Reads `tokenizer.json`, `config.json`, `special_tokens_map.json` and
    /// `tokenizer_config.json` from `dir`, such as a Hugging Face model repo or an
    /// `optimum-cli export onnx` output. `special_tokens_map.json` may be missing, as in repos
    /// saved by transformers 5.
    pub fn from_dir(dir: impl AsRef<std::path::Path>) -> Result<Self> {
        let read = |name: &str| {
            let path = dir.as_ref().join(name);
            std::fs::read(&path).map_err(|e| read_error(&path, e))
        };
        Ok(Self {
            tokenizer_file: read("tokenizer.json")?,
            config_file: read("config.json")?,
            special_tokens_map_file: match read("special_tokens_map.json") {
                Err(Error::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
                    b"{}".to_vec()
                }
                file => file?,
            },
            tokenizer_config_file: read("tokenizer_config.json")?,
        })
    }
}

/// Loading tokenizer files from the Hugging Face Hub is separate from the main
/// `load_tokenizer` function, which expects bytes from any source.
#[cfg(all(feature = "onnx", feature = "hf-hub"))]
pub fn load_tokenizer_hf_hub(model_repo: HubRepo, max_length: usize) -> Result<Tokenizer> {
    let tokenizer_path = model_repo.get("tokenizer.json")?;
    // Repos saved by transformers 5 have no special_tokens_map.json.
    let special_tokens_map_file =
        match model_repo.get_optional("special_tokens_map.json", &tokenizer_path)? {
            Some(path) => std::fs::read(path)?,
            None => b"{}".to_vec(),
        };
    let tokenizer_files: TokenizerFiles = TokenizerFiles {
        tokenizer_file: std::fs::read(tokenizer_path)?,
        config_file: std::fs::read(&model_repo.get("config.json")?)?,
        special_tokens_map_file,
        tokenizer_config_file: std::fs::read(&model_repo.get("tokenizer_config.json")?)?,
    };

    load_tokenizer(tokenizer_files, max_length)
}

/// The `model_max_length` of the repo's `tokenizer_config.json`, the most tokens the tokenizer
/// keeps.
#[cfg(all(feature = "onnx", feature = "hf-hub"))]
pub(crate) fn model_max_length(model_repo: &HubRepo) -> Result<usize> {
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(model_repo.get("tokenizer_config.json")?)?)
            .map_err(|e| Error::TokenizerConfig(format!("tokenizer_config.json: {e}")))?;
    config["model_max_length"]
        .as_f64()
        .map(|length| length as usize)
        .ok_or_else(|| {
            Error::TokenizerConfig(
                "tokenizer_config.json is missing a numeric `model_max_length` field".into(),
            )
        })
}

/// tokenizers subtracts the special-token count from `max_length` unchecked, so reject
/// smaller values.
#[cfg(any(
    feature = "onnx",
    feature = "qwen3-text",
    feature = "nomic-v2-moe",
    feature = "bert-text",
    feature = "embeddinggemma-2"
))]
pub(crate) fn truncation_to(tokenizer: &Tokenizer, max_length: usize) -> Result<TruncationParams> {
    check_special_tokens(tokenizer, max_length, false)?;
    Ok(truncation_at(max_length))
}

/// Truncation to `max_length`, unchecked: see [`truncation_to`].
#[cfg(any(
    feature = "onnx",
    feature = "qwen3-text",
    feature = "nomic-v2-moe",
    feature = "bert-text",
    feature = "embeddinggemma-2"
))]
pub(crate) fn truncation_at(max_length: usize) -> TruncationParams {
    // `TruncationParams` is non-exhaustive, so its fields are set one by one.
    let mut truncation = TruncationParams::default();
    truncation.max_length = max_length;
    truncation
}

#[cfg(any(
    feature = "onnx",
    feature = "qwen3-text",
    feature = "nomic-v2-moe",
    feature = "bert-text",
    feature = "embeddinggemma-2"
))]
fn check_special_tokens(tokenizer: &Tokenizer, max_length: usize, pair: bool) -> Result<()> {
    let post_processor = tokenizer.get_post_processor();
    let template = if pair {
        post_processor.pair()
    } else {
        post_processor.single()
    };
    let special_tokens = template.n_special();
    if max_length < special_tokens {
        let input = if pair { "pair" } else { "text" };
        return Err(Error::InvalidArgument(format!(
            "max_length is {max_length} and must be at least {special_tokens}, the number of special tokens the tokenizer adds to a {input}"
        )));
    }
    Ok(())
}

/// The pair-encoding counterpart of the check in `truncation_to`, for rerankers.
#[cfg(feature = "onnx")]
pub(crate) fn check_pair_truncation(tokenizer: &Tokenizer) -> Result<()> {
    match tokenizer.get_truncation() {
        Some(truncation) => check_special_tokens(tokenizer, truncation.max_length, true),
        None => Ok(()),
    }
}

/// Function can be called directly from the try_new_from_user_defined function (providing file bytes)
///
/// Or indirectly from the try_new function via load_tokenizer_hf_hub (converting HF files to bytes)
#[cfg(feature = "onnx")]
pub fn load_tokenizer(tokenizer_files: TokenizerFiles, max_length: usize) -> Result<Tokenizer> {
    let unreadable = |file: &str, cause: &dyn std::fmt::Display| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "Error building TokenizerFiles for UserDefinedEmbeddingModel. \
                 Could not read {file} file: {cause}"
            ),
        )
    };

    // Deserialize each tokenizer file
    let config: serde_json::Value = serde_json::from_slice(&tokenizer_files.config_file)
        .map_err(|e| unreadable("config.json", &e))?;
    let special_tokens_map: serde_json::Value =
        serde_json::from_slice(&tokenizer_files.special_tokens_map_file)
            .map_err(|e| unreadable("special_tokens_map.json", &e))?;
    let tokenizer_config: serde_json::Value =
        serde_json::from_slice(&tokenizer_files.tokenizer_config_file)
            .map_err(|e| unreadable("tokenizer_config.json", &e))?;
    // For BGEBaseSmall, model_max_length is set to 1000000000000000019884624838656.
    // This value fits in an f64.
    // Older repos without it have the model's own limit. RoBERTa's positions start after the
    // padding id.
    let positions = config["max_position_embeddings"].as_f64().map(|positions| {
        match config["model_type"].as_str() {
            Some("roberta" | "xlm-roberta" | "camembert") => {
                positions - (config["pad_token_id"].as_f64().unwrap_or(1.0) + 1.0)
            }
            _ => positions,
        }
    });
    let model_max_length = tokenizer_config["model_max_length"]
        .as_f64()
        .or(positions)
        .ok_or_else(|| {
            Error::TokenizerConfig(
                "tokenizer_config.json is missing a numeric `model_max_length` field".into(),
            )
        })? as f32;
    let max_length = max_length.min(model_max_length as usize);
    let pad_token_value = &tokenizer_config["pad_token"];
    let pad_token: String = pad_token_value
        .as_str()
        .or_else(|| pad_token_value["content"].as_str())
        .ok_or_else(|| {
            Error::TokenizerConfig(
                "tokenizer_config.json is missing a string `pad_token` field".into(),
            )
        })?
        .into();
    let pad_id = match config["pad_token_id"].as_u64() {
        Some(id) => id as u32,
        // Building a tokenizer is slow, so the file is built a second time only when config.json
        // does not name the pad id.
        None => tokenizers::from_bytes(&tokenizer_files.tokenizer_file)
            .map_err(|e| unreadable("tokenizer.json", &e))?
            .token_to_id(&pad_token)
            .unwrap_or(0),
    };

    // A loaded tokenizer is read-only, so the padding, truncation and special tokens are written
    // into tokenizer.json, and that file is loaded in their place.
    let mut tokenizer_json: serde_json::Value =
        serde_json::from_slice(&tokenizer_files.tokenizer_file)
            .map_err(|e| unreadable("tokenizer.json", &e))?;
    // Writing a key into any other JSON value panics.
    if !tokenizer_json.is_object() {
        return Err(unreadable("tokenizer.json", &"the file is not a JSON object").into());
    }
    tokenizer_json["padding"] = serde_json::json!({
        // TODO: the user should be able to choose the padding strategy
        "strategy": "BatchLongest",
        "direction": "Right",
        "pad_to_multiple_of": null,
        "pad_id": pad_id,
        "pad_type_id": 0,
        "pad_token": pad_token,
    });
    tokenizer_json["truncation"] = serde_json::json!({
        "max_length": max_length,
        "strategy": "LongestFirst",
        "direction": "Right",
        "stride": 0,
    });
    let mut added_tokens = tokenizer_json["added_tokens"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    if let serde_json::Value::Object(root_object) = special_tokens_map {
        for (_, value) in root_object.iter() {
            if value.is_string() {
                if let Some(content) = value.as_str() {
                    // tokenizer.json already has the flags to match a special token by.
                    add_special_token(
                        &mut added_tokens,
                        content,
                        [false, false, false, true],
                        false,
                    );
                }
            } else if value.is_object() {
                if let (
                    Some(content),
                    Some(single_word),
                    Some(lstrip),
                    Some(rstrip),
                    Some(normalized),
                ) = (
                    value["content"].as_str(),
                    value["single_word"].as_bool(),
                    value["lstrip"].as_bool(),
                    value["rstrip"].as_bool(),
                    value["normalized"].as_bool(),
                ) {
                    add_special_token(
                        &mut added_tokens,
                        content,
                        [single_word, lstrip, rstrip, normalized],
                        true,
                    );
                }
            }
        }
    }
    tokenizer_json["added_tokens"] = serde_json::Value::Array(added_tokens);

    let tokenizer_bytes =
        serde_json::to_vec(&tokenizer_json).map_err(|e| unreadable("tokenizer.json", &e))?;
    let tokenizer =
        tokenizers::from_bytes(tokenizer_bytes).map_err(|e| unreadable("tokenizer.json", &e))?;
    // The post-processor is the file's, so the check can follow the load.
    truncation_to(&tokenizer, max_length)?;
    Ok(tokenizer)
}

/// `EncodeOptions` with the given padding and truncation. The struct is non-exhaustive, so it
/// cannot be built with a struct expression.
#[cfg(any(
    feature = "onnx",
    feature = "qwen3-text",
    feature = "nomic-v2-moe",
    feature = "bert-text",
    feature = "embeddinggemma-2"
))]
pub(crate) fn encode_options(
    padding: tokenizers::Override<PaddingParams>,
    truncation: tokenizers::Override<TruncationParams>,
) -> EncodeOptions {
    let mut options = EncodeOptions::default();
    options.padding = padding;
    options.truncation = truncation;
    options
}

/// The attention mask of an encoding. tokenizers returns none for an encoding it did not pad, and
/// then every token is attended to.
#[cfg(any(feature = "onnx", feature = "qwen3-text", feature = "nomic-v2-moe"))]
pub(crate) fn attention_mask_of(encoding: &Encoding) -> std::borrow::Cow<'_, [u8]> {
    match encoding.attention_mask() {
        Some(mask) => std::borrow::Cow::Borrowed(mask),
        None => std::borrow::Cow::Owned(vec![1; encoding.len()]),
    }
}

/// Loads `tokenizer.json` bytes with `padding` and `truncation` in place of the file's own, and
/// `None` turns that setting off. A loaded tokenizer is read-only, so the settings go into the
/// file before it is loaded.
#[cfg(feature = "qwen3-text")]
pub(crate) fn tokenizer_with_config(
    tokenizer_file: &[u8],
    padding: Option<&PaddingParams>,
    truncation: Option<&TruncationParams>,
) -> Result<Tokenizer> {
    let mut json: serde_json::Value = serde_json::from_slice(tokenizer_file)
        .map_err(|e| Error::TokenizerConfig(format!("tokenizer.json is not JSON: {e}")))?;
    // Writing a key into any other JSON value panics.
    if !json.is_object() {
        return Err(Error::TokenizerConfig(
            "tokenizer.json is not a JSON object".into(),
        ));
    }
    json["padding"] = padding.map_or(serde_json::Value::Null, padding_json);
    json["truncation"] = truncation.map_or(serde_json::Value::Null, truncation_json);
    let bytes = serde_json::to_vec(&json).map_err(|e| Error::TokenizerConfig(e.to_string()))?;
    tokenizers::from_bytes(bytes).map_err(|e| Error::TokenizerConfig(e.to_string()))
}

/// The `padding` object of a tokenizer.json, for `tokenizers` to read back.
#[cfg(feature = "qwen3-text")]
fn padding_json(padding: &PaddingParams) -> serde_json::Value {
    let strategy = match padding.strategy {
        PaddingStrategy::Fixed(size) => serde_json::json!({ "Fixed": size }),
        _ => serde_json::json!("BatchLongest"),
    };
    let direction = match padding.direction {
        PaddingDirection::Left => "Left",
        PaddingDirection::Right => "Right",
    };
    serde_json::json!({
        "strategy": strategy,
        "direction": direction,
        "pad_to_multiple_of": padding.pad_to_multiple_of,
        "pad_id": padding.pad_id,
        "pad_type_id": padding.pad_type_id,
        "pad_token": padding.pad_token,
    })
}

/// The `truncation` object of a tokenizer.json, for `tokenizers` to read back.
#[cfg(feature = "qwen3-text")]
fn truncation_json(truncation: &TruncationParams) -> serde_json::Value {
    use tokenizers::{TruncationDirection, TruncationStrategy};

    let strategy = match truncation.strategy {
        TruncationStrategy::OnlyFirst => "OnlyFirst",
        TruncationStrategy::OnlySecond => "OnlySecond",
        _ => "LongestFirst",
    };
    let direction = match truncation.direction {
        TruncationDirection::Left => "Left",
        TruncationDirection::Right => "Right",
    };
    serde_json::json!({
        "max_length": truncation.max_length,
        "strategy": strategy,
        "direction": direction,
        "stride": truncation.stride,
    })
}

/// The length that `padding` pads a batch whose longest encoding is `longest` to. Encodings longer
/// than a fixed length are left as they are.
#[cfg(any(feature = "onnx", feature = "qwen3-text"))]
fn padded_length(padding: &PaddingParams, longest: usize) -> usize {
    let mut target = match padding.strategy {
        PaddingStrategy::Fixed(size) => size,
        _ => longest,
    };
    if let Some(multiple) = padding.pad_to_multiple_of {
        if multiple > 0 && target % multiple > 0 {
            target += multiple - target % multiple;
        }
    }
    target
}

/// Pads `encodings` to one length, as `tokenizers` pads a batch: to the longest encoding, or to
/// the fixed length of the strategy, and then up to a multiple of `pad_to_multiple_of`.
#[cfg(any(feature = "onnx", feature = "qwen3-text"))]
pub(crate) fn pad_batch(encodings: &mut [Encoding], padding: &PaddingParams) {
    let longest = encodings.iter().map(Encoding::len).max().unwrap_or(0);
    let target = padded_length(padding, longest);
    for encoding in encodings.iter_mut() {
        let len = encoding.len();
        if len >= target {
            continue;
        }
        let missing = target - len;
        let mut ids = encoding.ids().to_vec();
        let mut type_ids = encoding
            .type_ids()
            .map_or_else(|| vec![0; len], <[u8]>::to_vec);
        let mut mask = attention_mask_of(encoding).into_owned();
        match padding.direction {
            PaddingDirection::Left => {
                ids.splice(0..0, std::iter::repeat_n(padding.pad_id, missing));
                type_ids.splice(0..0, std::iter::repeat_n(padding.pad_type_id, missing));
                mask.splice(0..0, std::iter::repeat_n(0, missing));
            }
            PaddingDirection::Right => {
                ids.extend(std::iter::repeat_n(padding.pad_id, missing));
                type_ids.extend(std::iter::repeat_n(padding.pad_type_id, missing));
                mask.extend(std::iter::repeat_n(0, missing));
            }
        }
        *encoding = Encoding::new(
            ids.into_iter().map(Token::from).collect(),
            Some(type_ids),
            Some(mask),
        );
    }
}

/// Marks `content` as a special token in the `added_tokens` of a tokenizer.json. `flags` are
/// `single_word`, `lstrip`, `rstrip` and `normalized`. A token already special keeps its other
/// fields, and its flags unless `set_flags` asks for these.
#[cfg(feature = "onnx")]
fn add_special_token(
    added_tokens: &mut Vec<serde_json::Value>,
    content: &str,
    flags: [bool; 4],
    set_flags: bool,
) {
    const NAMES: [&str; 4] = ["single_word", "lstrip", "rstrip", "normalized"];
    if let Some(existing) = added_tokens
        .iter_mut()
        .find(|t| t["content"] == content && t["special"] == true)
    {
        if set_flags {
            for (name, flag) in NAMES.into_iter().zip(flags) {
                existing[name] = flag.into();
            }
        }
        return;
    }
    let mut token = serde_json::json!({
        // tokenizers reads the id but numbers the tokens itself: the model's id for a token it
        // has, and the next free one, in config order, for any other.
        "id": 0,
        "content": content,
        "special": true,
        "control": false,
    });
    for (name, flag) in NAMES.into_iter().zip(flags) {
        token[name] = flag.into();
    }
    match added_tokens.iter_mut().find(|t| t["content"] == content) {
        Some(existing) => *existing = token,
        None => added_tokens.push(token),
    }
}

/// Decodes an image and turns it upright as its EXIF orientation says.
#[cfg(any(feature = "image-models", feature = "qwen3-vl"))]
pub(crate) fn decode_upright<R: std::io::BufRead + std::io::Seek>(
    reader: image::ImageReader<R>,
) -> image::ImageResult<image::DynamicImage> {
    use image::ImageDecoder;
    let mut decoder = reader.into_decoder()?;
    // Phone cameras store photos sideways, with an EXIF tag that says how to turn them. Broken
    // metadata leaves the image as stored.
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    // A quarter turn can't be done in place, so it makes a second copy of the image.
    use image::metadata::Orientation::*;
    let copies = match orientation {
        Rotate90 | Rotate270 | Rotate90FlipH | Rotate270FlipH => 2,
        _ => 1,
    };
    // As in `ImageReader::decode`, the decoder gets what is left of the limits.
    let mut limits = image::Limits::default();
    limits.reserve(decoder.total_bytes().saturating_mul(copies))?;
    decoder.set_limits(limits)?;
    let mut image = image::DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    Ok(image)
}

/// [`decode_upright`], which goes by the file extension. When that fails, the file's content
/// names the format instead. The first error is the one returned.
#[cfg(any(feature = "image-models", feature = "qwen3-vl"))]
pub(crate) fn decode_image(
    path: &std::path::Path,
    reader: image::ImageReader<std::io::BufReader<std::fs::File>>,
) -> image::ImageResult<image::DynamicImage> {
    let by_extension = match decode_upright(reader) {
        Ok(image) => return Ok(image),
        Err(err) => err,
    };
    // A pipe cannot be read a second time, and opening it again blocks.
    if !path.is_file() {
        return Err(by_extension);
    }
    image::ImageReader::open(path)
        .and_then(|reader| reader.with_guessed_format())
        .ok()
        .and_then(|reader| decode_upright(reader).ok())
        .filter(|image| image.width() > 0 && image.height() > 0)
        .ok_or(by_extension)
}

#[cfg(feature = "onnx")]
pub fn normalize(v: &[f32]) -> Vec<f32> {
    let norm = (v.iter().map(|val| val * val).sum::<f32>()).sqrt();
    let epsilon = 1e-12;

    // We add the super-small epsilon to avoid dividing by zero
    v.iter().map(|&val| val / (norm + epsilon)).collect()
}

/// Pulls a model repo from HuggingFace.
/// HF_HOME decides the location of the cache folder
/// HF_ENDPOINT modifies the URL for the HuggingFace location.
/// HF_TOKEN authenticates the requests. Without it the token written by
/// `huggingface-cli login` is used when present.
#[cfg(feature = "hf-hub")]
pub fn pull_from_hf(
    model_name: String,
    default_cache_dir: PathBuf,
    show_download_progress: bool,
) -> Result<HubRepo> {
    pull_from_hf_revision(model_name, None, default_cache_dir, show_download_progress)
}

/// [`pull_from_hf`] at a branch, tag or commit of the repo, instead of `main`.
#[cfg(feature = "hf-hub")]
pub(crate) fn pull_from_hf_revision(
    model_name: String,
    revision: Option<String>,
    default_cache_dir: PathBuf,
    show_download_progress: bool,
) -> Result<HubRepo> {
    use std::env;

    let cache_dir = env::var("HF_HOME")
        .map(PathBuf::from)
        .unwrap_or(default_cache_dir);

    let endpoint = hf_endpoint(env::var("HF_ENDPOINT").ok());

    let token = env::var("HF_TOKEN")
        .ok()
        .map(|token| token.trim().to_string())
        .filter(|token| !token.is_empty())
        .or_else(default_hf_token);

    // `ApiBuilder::new` panics without a home dir.
    let cache = hf_hub::Cache::new(cache_dir);
    let api = ApiBuilder::from_cache(cache.clone())
        .with_endpoint(endpoint)
        .with_token(token)
        .with_progress(show_download_progress)
        // No retries here: hf-hub 0.5 returns an error when its last retry succeeds, and then
        // asks for bytes past the end of the finished partial file on every later try.
        // `retry_transient` tries again, and resumes from the partial file.
        .build()
        .map_err(|e| Error::Other(format!("Failed to initialize HuggingFace API: {e}")))?;

    let repo = match revision {
        // hf-hub keeps the commit of a revision at refs/<revision> in the cache.
        Some(revision)
            if revision.is_empty()
                || revision.starts_with('/')
                || revision.contains('\\')
                || revision.split('/').any(|part| part == "..") =>
        {
            return Err(Error::InvalidArgument(format!(
                "{revision:?} is not a revision of {model_name}"
            )));
        }
        Some(revision) => {
            hf_hub::Repo::with_revision(model_name.clone(), hf_hub::RepoType::Model, revision)
        }
        None => hf_hub::Repo::model(model_name.clone()),
    };
    Ok(HubRepo {
        cache: cache.repo(repo.clone()),
        repo: api.repo(repo),
        id: model_name,
    })
}

/// The files that an ONNX model keeps tensors in, by the `location` that the model gives them.
#[cfg(all(feature = "hf-hub", feature = "onnx"))]
pub(crate) fn external_data_locations(model: impl std::io::Read) -> std::io::Result<Vec<String>> {
    locations_in_chunks(model, 1 << 22)
}

#[cfg(all(feature = "hf-hub", feature = "onnx"))]
fn locations_in_chunks(mut model: impl std::io::Read, chunk: u64) -> std::io::Result<Vec<String>> {
    use std::io::Read;
    // A `StringStringEntryProto` with key "location", then the tag and length of its value.
    const KEY: &[u8] = b"\x0a\x08location\x12";
    // Kept from one chunk for the next, to find an entry that the chunks split.
    const OVERLAP: usize = 4096;
    let mut locations: Vec<String> = Vec::new();
    let mut window = Vec::new();
    loop {
        let read = model.by_ref().take(chunk).read_to_end(&mut window)?;
        for at in memchr::memmem::find_iter(&window, KEY) {
            let mut rest = &window[at + KEY.len()..];
            let mut len = 0usize;
            for shift in (0..35).step_by(7) {
                let Some((&byte, tail)) = rest.split_first() else {
                    break;
                };
                rest = tail;
                len |= usize::from(byte & 0x7f) << shift;
                if byte & 0x80 == 0 {
                    break;
                }
            }
            let Some(Ok(location)) = rest.get(..len).map(std::str::from_utf8) else {
                continue;
            };
            if !location.is_empty() && !locations.iter().any(|known| known == location) {
                locations.push(location.to_string());
            }
        }
        if read == 0 {
            return Ok(locations);
        }
        window.drain(..window.len().saturating_sub(OVERLAP));
    }
}

/// `model`, downloaded with `additional_files`, at a path that ONNX Runtime can load.
///
/// ONNX Runtime reads a model's external data from the directory of the model's real path, and
/// refuses data whose real path is elsewhere. huggingface_hub 1.x keeps each blob of a cache in a
/// shard directory of its own, so a model that it downloaded is apart from its data. Then the
/// model and the files beside it are hard linked into one directory, and the model's path there is
/// returned.
#[cfg(all(feature = "hf-hub", feature = "onnx"))]
pub(crate) fn onnx_model_file(
    repo: &HubRepo,
    model: &str,
    additional_files: &[String],
) -> Result<PathBuf> {
    let model = repo.file(model)?;
    let files = additional_files
        .iter()
        .map(|file| repo.file(file))
        .collect::<Result<Vec<_>>>()?;
    let data: Vec<PathBuf> = files.into_iter().filter(|f| is_external_data(f)).collect();
    colocate(model, &data)
}

/// Whether a file of a listed model's `additional_files` is named like external data: like
/// `model.onnx_data`, or with no extension at all.
#[cfg(all(feature = "hf-hub", feature = "onnx"))]
pub(crate) fn is_external_data(file: &std::path::Path) -> bool {
    let name = file.file_name().unwrap_or_default().to_string_lossy();
    name.contains(".onnx") || !name.contains('.')
}

/// The ONNX model of a Hub repo, `onnx/model.onnx` or `model.onnx`, with its external data
/// downloaded next to it. `cached` is a file of the repo that is in the cache already.
#[cfg(all(feature = "hf-hub", feature = "onnx"))]
pub(crate) fn hf_onnx_model(repo: &HubRepo, cached: &std::path::Path) -> Result<PathBuf> {
    let repo_id = repo.id.as_str();
    let optional = |file: &str| -> Result<Option<PathBuf>> {
        repo.get_optional(file, cached)
            .map_err(|e| Error::ModelRetrieval {
                repo: repo_id.to_string(),
                file: file.to_string(),
                source: Box::new(e),
            })
    };
    let mut model_file = None;
    for file in ["onnx/model.onnx", "model.onnx"] {
        if let Some(path) = optional(file)? {
            model_file = Some((file, path));
            break;
        }
    }
    let (model_name, model_path) = model_file.ok_or_else(|| {
        Error::InvalidArgument(format!(
            "{repo_id} has no onnx/model.onnx or model.onnx. Export it to ONNX and load it \
            with try_new_from_user_defined"
        ))
    })?;
    let graph = std::fs::File::open(&model_path)
        .and_then(external_data_locations)
        .map_err(|e| read_error(&model_path, e))?;
    let dir = model_name.rsplit_once('/').map_or("", |(dir, _)| dir);
    let mut data = Vec::new();
    for location in graph {
        let inside = std::path::Path::new(&location)
            .components()
            .all(|part| matches!(part, std::path::Component::Normal(_)));
        // Not a file of the repo, such as a `location` in the model's metadata.
        if !inside || location.contains('\\') {
            continue;
        }
        let file = if dir.is_empty() {
            location
        } else {
            format!("{dir}/{location}")
        };
        data.extend(optional(&file)?);
    }
    colocate(model_path, &data)
}

#[cfg(all(feature = "hf-hub", feature = "onnx"))]
pub(crate) fn colocate(model: PathBuf, files: &[PathBuf]) -> Result<PathBuf> {
    static COPIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let real_dir = |path: &std::path::Path| -> Result<PathBuf> {
        let real = std::fs::canonicalize(path).map_err(|e| read_error(path, e))?;
        Ok(real.parent().unwrap_or(&real).to_path_buf())
    };
    let dir = model.parent().unwrap_or(std::path::Path::new(""));
    let data: Vec<&PathBuf> = files
        .iter()
        .filter(|file| file.parent() == Some(dir))
        .collect();
    let model_dir = real_dir(&model)?;
    let mut apart = false;
    for file in &data {
        apart |= real_dir(file)? != model_dir;
    }
    if !apart {
        return Ok(model);
    }
    let linked = dir.join(".fastembed-onnx");
    std::fs::create_dir_all(&linked)?;
    for file in std::iter::once(&model).chain(data) {
        let Some(name) = file.file_name() else {
            continue;
        };
        let target = linked.join(name);
        if target.exists() {
            continue;
        }
        let real = std::fs::canonicalize(file).map_err(|e| read_error(file, e))?;
        if std::fs::hard_link(&real, &target).is_err() && !target.exists() {
            // Another file system, where a link can't go.
            let copy = COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let partial = linked.join(format!(
                ".{}.{}.{copy}",
                name.to_string_lossy(),
                std::process::id()
            ));
            let copied =
                std::fs::copy(&real, &partial).and_then(|_| std::fs::rename(&partial, &target));
            if let Err(e) = copied {
                let _ = std::fs::remove_file(&partial);
                return Err(e.into());
            }
        }
    }
    Ok(linked.join(model.file_name().unwrap_or_default()))
}

/// A model repository on the Hugging Face Hub.
#[cfg(feature = "hf-hub")]
pub struct HubRepo {
    repo: ApiRepo,
    cache: hf_hub::CacheRepo,
    id: String,
}

#[cfg(feature = "hf-hub")]
impl HubRepo {
    /// The path of `file` in the cache. The file is downloaded when it is not there.
    ///
    /// hf-hub returns an error for a file that another thread or process has been downloading
    /// for five seconds. This waits while that download writes to disk, and through a minute
    /// in which it writes nothing, and then finds the file in the cache. A request that is
    /// rate limited, fails on the server or loses its connection is tried again.
    pub fn get(&self, file: &str) -> std::result::Result<PathBuf, ApiError> {
        retry_transient(
            || {
                wait_for_download(
                    || self.repo.get(file),
                    || self.cache.get(file),
                    || std::thread::sleep(std::time::Duration::from_secs(1)),
                )
            },
            |seconds| std::thread::sleep(std::time::Duration::from_secs(seconds)),
        )
    }

    /// [`Self::get`], with an error that names the repo.
    pub(crate) fn file(&self, file: &str) -> Result<PathBuf> {
        self.get(file).map_err(|e| Error::ModelRetrieval {
            repo: self.id.clone(),
            file: file.to_string(),
            source: Box::new(e),
        })
    }

    /// `file`, or `None` when the repo has none. A file found missing is marked as such in
    /// the cache, as huggingface_hub does, and not asked for again. `cached` is a file of the
    /// repo that is in the cache already.
    #[cfg(feature = "onnx")]
    pub(crate) fn get_optional(
        &self,
        file: &str,
        cached: &std::path::Path,
    ) -> std::result::Result<Option<PathBuf>, ApiError> {
        if let Some(path) = self.cache.get(file) {
            return Ok(Some(path));
        }
        let marker = no_exist_marker(cached, file);
        if marker.as_ref().is_some_and(|marker| marker.exists()) {
            return Ok(None);
        }
        match self.get(file) {
            Ok(path) => Ok(Some(path)),
            Err(error) if is_not_found(&error) => {
                if let Some(marker) = marker {
                    // Without the mark, the next load asks again.
                    let _ = std::fs::create_dir_all(marker.parent().unwrap_or(&marker))
                        .and_then(|_| std::fs::File::create(&marker));
                }
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }
}

/// Where huggingface_hub marks `file` as missing from the commit of `cached`, a file at
/// `<repo>/snapshots/<commit>/` in the cache: `<repo>/.no_exist/<commit>/<file>`.
#[cfg(all(feature = "onnx", feature = "hf-hub"))]
fn no_exist_marker(cached: &std::path::Path, file: &str) -> Option<PathBuf> {
    let snapshot = cached.parent()?;
    let repo = snapshot.parent()?.parent()?;
    Some(
        repo.join(".no_exist")
            .join(snapshot.file_name()?)
            .join(file),
    )
}

#[cfg(all(feature = "onnx", feature = "hf-hub"))]
fn is_not_found(error: &ApiError) -> bool {
    matches!(error, ApiError::RequestError(error) if matches!(**error, ureq::Error::StatusCode(404)))
}

/// `fetch`, tried up to three more times, after 1, 2 and 4 seconds, while it fails in a way
/// that may pass: a status of 429 or 5xx, or a connection that fails, times out or is cut off
/// midway. The next try resumes from the partial file.
#[cfg(feature = "hf-hub")]
fn retry_transient<T>(
    mut fetch: impl FnMut() -> std::result::Result<T, ApiError>,
    mut pause: impl FnMut(u64),
) -> std::result::Result<T, ApiError> {
    use std::io::ErrorKind;
    let request = |error: &ureq::Error| {
        matches!(
            error,
            ureq::Error::StatusCode(429 | 500..=599)
                | ureq::Error::Io(_)
                | ureq::Error::Timeout(_)
                | ureq::Error::ConnectionFailed
        )
    };
    let transient = |error: &ApiError| match error {
        ApiError::RequestError(error) => request(error),
        // Reading the body, which TLS libraries report with many kinds. The kinds of a failed
        // write to the cache are not worth another try.
        ApiError::IoError(error) => match error.get_ref().and_then(|e| e.downcast_ref()) {
            Some(error) => request(error),
            None => !matches!(
                error.kind(),
                ErrorKind::StorageFull
                    | ErrorKind::QuotaExceeded
                    | ErrorKind::ReadOnlyFilesystem
                    | ErrorKind::PermissionDenied
                    | ErrorKind::FileTooLarge
            ),
        },
        _ => false,
    };
    for seconds in [1, 2, 4] {
        match fetch() {
            Err(error) if transient(&error) => pause(seconds),
            result => return result,
        }
    }
    fetch()
}

/// `fetch`, tried again when it fails on the lock of a download that writes to disk. `cached`
/// looks for the file in the cache. `pause` is the wait between two looks at the partial
/// file of that download: one second.
#[cfg(feature = "hf-hub")]
fn wait_for_download<T>(
    mut fetch: impl FnMut() -> std::result::Result<T, ApiError>,
    cached: impl Fn() -> Option<T>,
    mut pause: impl FnMut(),
) -> std::result::Result<T, ApiError> {
    // A download that writes nothing for this many pauses in a row is stalled. A network that
    // stops for a moment is not.
    const STALLED_AFTER_PAUSES: u32 = 60;

    let mut partial_size = None;
    loop {
        let lock = match fetch() {
            Err(ApiError::LockAcquisition(lock)) => lock,
            result => return result,
        };
        // Callers that start together pass the lock from one to the next. The file is in the
        // cache from the first of them on, also when the lock is held again.
        if let Some(file) = cached() {
            return Ok(file);
        }
        if !partial_file_changed(&lock, &mut partial_size) {
            return Err(ApiError::LockAcquisition(lock));
        }
        // A finished download renames its partial file. A stalled one may have died, and then
        // the next try takes its place.
        let mut idle = 0;
        while partial_size.is_some() && idle < STALLED_AFTER_PAUSES {
            pause();
            // A caller that came late may be downloading the file a second time.
            if let Some(file) = cached() {
                return Ok(file);
            }
            idle = match partial_file_changed(&lock, &mut partial_size) {
                true => 0,
                false => idle + 1,
            };
        }
    }
}

/// Whether the partial file of the download that holds `lock` changed since the last call.
/// `size` keeps its length between calls, and starts as `None`.
#[cfg(feature = "hf-hub")]
fn partial_file_changed(lock: &std::path::Path, size: &mut Option<u64>) -> bool {
    let current = std::fs::metadata(lock.with_extension("part"))
        .map(|file| file.len())
        .ok();
    std::mem::replace(size, current) != current
}

/// An empty `HF_ENDPOINT` has no host to download from, so it means the default one. An empty
/// `HF_HOME` or `FASTEMBED_CACHE_DIR` keeps meaning the working directory, where caches made
/// with it already are. A trailing slash would give `//` in every file URL.
#[cfg(feature = "hf-hub")]
fn hf_endpoint(value: Option<String>) -> String {
    value
        .map(|endpoint| endpoint.trim_end_matches('/').to_string())
        .filter(|endpoint| !endpoint.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_string())
}

/// Token written by `huggingface-cli login`: in `HF_HOME` when that is set and holds one, else
/// in the home dir. `Cache::default` panics without a home dir.
#[cfg(feature = "hf-hub")]
fn default_hf_token() -> Option<String> {
    let hf_home = std::env::var_os("HF_HOME").filter(|home| !home.is_empty());
    if let Some(token) = hf_home.and_then(|home| hf_home_token(home.as_ref())) {
        return Some(token);
    }
    let has_home = (std::env::var_os("HOME").is_some()
        || std::env::var_os("USERPROFILE").is_some())
        && std::env::home_dir().is_some();
    has_home.then(|| hf_hub::Cache::default().token()).flatten()
}

#[cfg(feature = "hf-hub")]
fn hf_home_token(hf_home: &std::path::Path) -> Option<String> {
    hf_hub::Cache::new(hf_home.join("hub")).token()
}

/// Safetensors files of a repo, resolving `model.safetensors.index.json` for sharded checkpoints.
#[cfg(all(
    feature = "hf-hub",
    any(
        feature = "qwen3-text",
        feature = "nomic-v2-moe",
        feature = "bert-text",
        feature = "embeddinggemma-2"
    )
))]
pub(crate) fn safetensors_weight_files(repo: &HubRepo) -> Result<Vec<PathBuf>> {
    const SINGLE_FILE: &str = "model.safetensors";
    const INDEX_FILE: &str = "model.safetensors.index.json";

    let single_file_error = match repo.get(SINGLE_FILE) {
        Ok(path) => return Ok(vec![path]),
        Err(err) => err,
    };
    // The repo has one of the two files, so the cause can be in either error.
    let index_path = repo
        .get(INDEX_FILE)
        .map_err(|index_error| Error::ModelRetrieval {
            repo: repo.id.clone(),
            file: format!("{SINGLE_FILE} or {INDEX_FILE}"),
            source: format!("{SINGLE_FILE}: {single_file_error}; {INDEX_FILE}: {index_error}")
                .into(),
        })?;
    let index: serde_json::Value = serde_json::from_slice(&std::fs::read(index_path)?)
        .map_err(|e| Error::Other(format!("Failed to parse {INDEX_FILE}: {e}")))?;

    shard_files(&index, INDEX_FILE)?
        .iter()
        .map(|file| repo.file(file))
        .collect()
}

/// `err` as text, with the cause that the `Display` of a failed download leaves out. The
/// candle loaders carry errors as text.
#[cfg(all(
    feature = "hf-hub",
    any(
        feature = "qwen3-text",
        feature = "nomic-v2-moe",
        feature = "bert-text",
        feature = "embeddinggemma-2"
    )
))]
pub(crate) fn error_with_cause(err: Error) -> String {
    match &err {
        Error::ModelRetrieval { source, .. } => format!("{err}: {source}"),
        _ => err.to_string(),
    }
}

/// Shard file names of a safetensors index, each one a path inside the repo.
#[cfg(all(
    feature = "hf-hub",
    any(
        feature = "qwen3-text",
        feature = "nomic-v2-moe",
        feature = "bert-text",
        feature = "embeddinggemma-2"
    )
))]
fn shard_files(index: &serde_json::Value, index_file: &str) -> Result<Vec<String>> {
    use std::path::{Component, Path};

    let mut shards: Vec<String> = index["weight_map"]
        .as_object()
        .ok_or_else(|| Error::Other(format!("{index_file} has no `weight_map` object")))?
        .values()
        .filter_map(|file| file.as_str().map(str::to_string))
        .collect();
    shards.sort_unstable();
    shards.dedup();

    let leaves_repo = |file: &&String| {
        Path::new(file).components().any(|part| {
            matches!(
                part,
                Component::Prefix(_) | Component::RootDir | Component::ParentDir
            )
        })
    };
    if let Some(file) = shards.iter().find(leaves_repo) {
        return Err(Error::Other(format!(
            "{index_file} names `{file}`, which is outside the repository"
        )));
    }
    Ok(shards)
}

/// One tokenized batch as `[batch, sequence]` tensors.
#[cfg(feature = "onnx")]
pub(crate) struct EncodedBatch {
    pub input_ids: Array2<i64>,
    pub attention_mask: Array2<i64>,
    pub token_type_ids: Array2<i64>,
}

#[cfg(feature = "onnx")]
impl EncodedBatch {
    /// ONNX session inputs. `token_type_ids` is moved out and attached only when the graph
    /// declares it, while `input_ids` and `attention_mask` stay available for post-processing.
    pub fn session_inputs(
        &mut self,
        need_token_type_ids: bool,
    ) -> Result<Vec<(Cow<'static, str>, SessionInputValue<'static>)>> {
        let mut inputs = ort::inputs![
            "input_ids" => Value::from_array(self.input_ids.clone())?,
            "attention_mask" => Value::from_array(self.attention_mask.clone())?,
        ];
        if need_token_type_ids {
            let token_type_ids = std::mem::take(&mut self.token_type_ids);
            inputs.push((
                "token_type_ids".into(),
                Value::from_array(token_type_ids)?.into(),
            ));
        }
        Ok(inputs)
    }
}

/// Token count of each text, untruncated and unpadded.
#[cfg(feature = "onnx")]
pub(crate) fn token_counts<S: AsRef<str>>(
    tokenizer: &Tokenizer,
    texts: &[S],
) -> Result<Vec<usize>> {
    let options = encode_options(tokenizers::Override::Off, tokenizers::Override::Off);
    let mut counts = Vec::with_capacity(texts.len());
    // Chunked so that only a chunk's untruncated encodings are held at once.
    for chunk in texts.chunks(256) {
        let inputs: Vec<&str> = chunk.iter().map(|text| text.as_ref()).collect();
        let encodings = tokenizer
            .encode(inputs, &options)
            .wait()
            .map_err(|e| Error::Tokenization(format!("Failed to encode the texts: {e}")))?;
        counts.extend(encodings.iter().map(Encoding::len));
    }
    Ok(counts)
}

/// Tokenize a batch into padded `[batch, sequence]` tensors.
#[cfg(all(feature = "onnx", test))]
pub(crate) fn encode_batch(
    tokenizer: &Tokenizer,
    inputs: impl Into<Inputs>,
) -> Result<EncodedBatch> {
    let encodings = tokenizer
        .encode(inputs, &EncodeOptions::default())
        .wait()
        .map_err(|e| Error::Tokenization(format!("Failed to encode the batch: {e}")))?;
    encodings_to_batch(&encodings)
}

/// Tokenize a batch without padding, each text truncated as the tokenizer is set to.
#[cfg(feature = "onnx")]
pub(crate) fn encode_unpadded(
    tokenizer: &Tokenizer,
    inputs: impl Into<Inputs>,
) -> Result<Vec<Encoding>> {
    let options = encode_options(
        tokenizers::Override::Off,
        tokenizers::Override::InheritConfig,
    );
    tokenizer
        .encode(inputs, &options)
        .wait()
        .map_err(|e| Error::Tokenization(format!("Failed to encode the batch: {e}")))
}

/// Pads encodings from [`encode_unpadded`] with the tokenizer's padding, as [`encode_batch`]
/// would have padded them together, into `[batch, sequence]` tensors. `fixed_length` pads to the
/// sequence length of a model that takes only one.
#[cfg(feature = "onnx")]
pub(crate) fn pad_to_batch(
    tokenizer: &Tokenizer,
    mut encodings: Vec<Encoding>,
    fixed_length: Option<usize>,
) -> Result<EncodedBatch> {
    if let Some(padding) = batch_padding(tokenizer, fixed_length) {
        pad_batch(&mut encodings, &padding);
    }
    if let Some(length) = fixed_length {
        // Padding leaves a longer text as it is.
        if let Some(encoding) = encodings.iter().find(|e| e.len() != length) {
            return Err(Error::InvalidShape(format!(
                "a text of {} tokens for a model that takes {length}: the tokenizer must \
                 truncate and pad texts to the model's fixed input length",
                encoding.len()
            )));
        }
    }
    encodings_to_batch(&encodings)
}

/// The tokenizer's padding, to exactly `fixed_length` tokens when the model takes only that many.
#[cfg(feature = "onnx")]
fn batch_padding(tokenizer: &Tokenizer, fixed_length: Option<usize>) -> Option<PaddingParams> {
    let mut padding = tokenizer.get_padding()?.clone();
    if let Some(length) = fixed_length {
        padding.strategy = PaddingStrategy::Fixed(length);
        // A multiple would pad past the fixed length.
        padding.pad_to_multiple_of = None;
    }
    Some(padding)
}

/// The dimensions of a model's `input_ids` that take only one size.
#[cfg(feature = "onnx")]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct InputShape {
    pub(crate) batch: Option<usize>,
    pub(crate) length: Option<usize>,
}

/// How many batches are sorted by length at a time, to bound the encodings held in memory.
#[cfg(feature = "onnx")]
const SORT_WINDOW_BATCHES: usize = 8;

/// Most padded tokens in one batch. Attention memory grows with the square of the text length, so
/// batches of long texts hold fewer than `batch_size` texts, which also runs faster on CPU.
#[cfg(feature = "onnx")]
const MAX_BATCH_TOKENS: usize = 2048;

/// Runs `len` texts in padded batches of at most `batch_size` texts and [`MAX_BATCH_TOKENS`]
/// padded tokens (a longer text runs alone), passing `run` the positions of
/// each batch's rows. `encode` tokenizes a range of the texts without padding. With right padding,
/// texts of similar token length share a batch, so one long text doesn't pad the short ones. Left
/// padding moves the first token, which CLS pooling reads, and without padding only texts of one
/// length can share a batch, so both keep the order.
#[cfg(feature = "onnx")]
pub(crate) fn run_length_sorted(
    tokenizer: &Tokenizer,
    len: usize,
    batch_size: usize,
    shape: InputShape,
    mut encode: impl FnMut(std::ops::Range<usize>) -> Result<Vec<Encoding>>,
    mut run: impl FnMut(&[usize], EncodedBatch) -> Result<()>,
) -> Result<()> {
    let fixed_length = shape.length;
    let padding = batch_padding(tokenizer, fixed_length);
    let sorted_by_length = padding
        .as_ref()
        .is_some_and(|padding| padding.direction == PaddingDirection::Right);
    let width = |length: usize| match &padding {
        Some(padding) => padded_length(padding, length).max(length),
        None => fixed_length.unwrap_or(0).max(length),
    };
    // A model with a fixed batch size takes only batches of that size.
    let max_tokens = match shape.batch {
        Some(_) => usize::MAX,
        None => MAX_BATCH_TOKENS,
    };
    let window = batch_size.saturating_mul(SORT_WINDOW_BATCHES);
    for start in (0..len).step_by(window) {
        let mut encodings: Vec<_> = encode(start..len.min(start + window))?
            .into_iter()
            .enumerate()
            .map(|(row, encoding)| (start + row, encoding))
            .collect();
        if sorted_by_length {
            encodings.sort_by_key(|(_, encoding)| encoding.len());
        }
        let lengths: Vec<usize> = encodings.iter().map(|(_, e)| width(e.len())).collect();
        let sizes = batch_sizes(&lengths, batch_size, max_tokens, sorted_by_length);
        let mut encodings = encodings.into_iter();
        for size in sizes {
            let (rows, batch): (Vec<usize>, Vec<_>) = encodings.by_ref().take(size).unzip();
            run(&rows, pad_to_batch(tokenizer, batch, fixed_length)?)?;
        }
    }
    Ok(())
}

/// The sizes of the batches that `widths`, the padded width of each text in order, are cut into:
/// at most `batch_size` texts and `max_tokens` padded tokens each, or a single text. With
/// `sorted`, a partial batch may go first, with the shortest texts, if that pads fewer tokens than
/// leaving it for the end and adds no batch. Unsorted texts are only split within each run of
/// `batch_size`, so no text is batched with texts it was not batched with before the cap.
#[cfg(feature = "onnx")]
fn batch_sizes(widths: &[usize], batch_size: usize, max_tokens: usize, sorted: bool) -> Vec<usize> {
    if !sorted {
        return widths
            .chunks(batch_size)
            .flat_map(|chunk| batch_sizes(chunk, batch_size, max_tokens, true))
            .collect();
    }
    let cut = |first: usize| {
        let (mut sizes, mut tokens, mut start, mut limit) = (Vec::new(), 0, 0, first);
        while start < widths.len() {
            let (mut end, mut widest) = (start + 1, widths[start]);
            while end < widths.len() && end - start < limit {
                let wider = widest.max(widths[end]);
                if (end - start + 1).saturating_mul(wider) > max_tokens {
                    break;
                }
                (end, widest) = (end + 1, wider);
            }
            sizes.push(end - start);
            tokens += (end - start) * widest;
            (start, limit) = (end, batch_size);
        }
        (sizes, tokens)
    };
    let (sizes, tokens) = cut(batch_size);
    let partial = widths.len() % batch_size;
    if partial > 0 {
        let (partial_sizes, partial_tokens) = cut(partial);
        if partial_sizes.len() <= sizes.len() && partial_tokens <= tokens {
            return partial_sizes;
        }
    }
    sizes
}

#[cfg(feature = "onnx")]
fn encodings_to_batch(encodings: &[Encoding]) -> Result<EncodedBatch> {
    let encoding_length = encodings.first().ok_or(Error::EmptyTokenizations)?.len();
    if let Some(encoding) = encodings.iter().find(|e| e.len() != encoding_length) {
        return Err(Error::InvalidShape(format!(
            "a batch holds texts of {encoding_length} and {} tokens",
            encoding.len()
        )));
    }
    let batch_size = encodings.len();
    let max_size = encoding_length * batch_size;

    let mut ids = Vec::with_capacity(max_size);
    let mut mask = Vec::with_capacity(max_size);
    let mut type_ids = Vec::with_capacity(max_size);
    for encoding in encodings {
        ids.extend(encoding.ids().iter().map(|&x| x as i64));
        // tokenizers returns no mask, or no type ids, for an encoding that has none to report:
        // every token is attended to, and every token has type 0.
        match encoding.attention_mask() {
            Some(m) => mask.extend(m.iter().map(|&x| x as i64)),
            None => mask.extend(std::iter::repeat_n(1, encoding.len())),
        }
        match encoding.type_ids() {
            Some(t) => type_ids.extend(t.iter().map(|&x| x as i64)),
            None => type_ids.extend(std::iter::repeat_n(0, encoding.len())),
        }
    }

    let shape = (batch_size, encoding_length);
    let to_array = |data: Vec<i64>| {
        Array2::from_shape_vec(shape, data).map_err(|e| Error::InvalidShape(e.to_string()))
    };
    Ok(EncodedBatch {
        input_ids: to_array(ids)?,
        attention_mask: to_array(mask)?,
        token_type_ids: to_array(type_ids)?,
    })
}

#[cfg(feature = "onnx")]
fn default_environment() -> Result<Environment> {
    static DEFAULT: Mutex<Option<Environment>> = Mutex::new(None);
    let mut default = DEFAULT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(environment) = default.as_ref() {
        return Ok(environment.clone());
    }
    #[cfg(not(feature = "ort-load-dynamic"))]
    let builder = ort::init();
    // `ort::init` panics when the library does not load. This is the path it looks at.
    #[cfg(feature = "ort-load-dynamic")]
    let builder = {
        use std::env::consts::{DLL_PREFIX, DLL_SUFFIX};
        let path = std::env::var("ORT_DYLIB_PATH")
            .ok()
            .filter(|path| !path.is_empty())
            .unwrap_or_else(|| format!("{DLL_PREFIX}onnxruntime{DLL_SUFFIX}"));
        ort::init_from(path).map_err(|e| Error::Other(format!("ONNX Runtime: {e}")))?
    };
    let environment = builder.build().map_err(|e| {
        if e.message().contains("only one environment") {
            Error::EnvironmentRequired
        } else {
            Error::Ort(e)
        }
    })?;
    *default = Some(environment.clone());
    Ok(environment)
}

/// The requested thread count, else the cores split between the sessions. ONNX Runtime picks
/// the count itself when the core count is unknown.
#[cfg(feature = "onnx")]
fn intra_threads_or(
    requested: Option<usize>,
    cores: std::io::Result<std::num::NonZeroUsize>,
    sessions: usize,
) -> Option<usize> {
    requested.or_else(|| {
        cores
            .ok()
            .map(|cores| (cores.get() / sessions.max(1)).max(1))
    })
}

/// Sessions of one model. An ORT session can't run from two threads at once, so each run
/// takes one out and puts it back when done.
#[cfg(feature = "onnx")]
pub(crate) struct SessionPool {
    idle: Mutex<Vec<Session>>,
    returned: std::sync::Condvar,
    input_names: Vec<String>,
}

#[cfg(feature = "onnx")]
impl SessionPool {
    pub(crate) fn build(
        sessions: usize,
        mut commit: impl FnMut() -> Result<Session>,
    ) -> Result<Self> {
        if sessions == 0 {
            return Err(Error::InvalidArgument(
                "sessions must be greater than 0".into(),
            ));
        }
        let sessions = (0..sessions)
            .map(|_| commit())
            .collect::<Result<Vec<_>>>()?;
        let input_names = sessions[0]
            .inputs()
            .iter()
            .map(|input| input.name().to_string())
            .collect();
        Ok(Self {
            idle: Mutex::new(sessions),
            returned: std::sync::Condvar::new(),
            input_names,
        })
    }

    pub(crate) fn input_names(&self) -> &[String] {
        &self.input_names
    }

    /// The batch size and sequence length that the model's `input_ids` fix, if any.
    pub(crate) fn input_shape(&self) -> InputShape {
        let session = self.get();
        let shape = session
            .inputs()
            .iter()
            .find(|input| input.name() == "input_ids")
            .and_then(|input| input.dtype().tensor_shape());
        let dim = |i: usize| shape.and_then(|shape| usize::try_from(*shape.get(i)?).ok());
        InputShape {
            batch: dim(0),
            length: dim(1),
        }
    }

    /// Waits for an idle session.
    pub(crate) fn get(&self) -> PooledSession<'_> {
        let mut idle = self.idle.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(session) = idle.pop() {
                return PooledSession {
                    pool: self,
                    session: Some(session),
                };
            }
            idle = self
                .returned
                .wait(idle)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

#[cfg(feature = "onnx")]
impl std::fmt::Debug for SessionPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionPool").finish_non_exhaustive()
    }
}

/// Goes back to the pool on drop, also on panic.
#[cfg(feature = "onnx")]
pub(crate) struct PooledSession<'p> {
    pool: &'p SessionPool,
    session: Option<Session>,
}

#[cfg(feature = "onnx")]
impl std::ops::Deref for PooledSession<'_> {
    type Target = Session;
    fn deref(&self) -> &Session {
        self.session.as_ref().expect("session is held until drop")
    }
}

#[cfg(feature = "onnx")]
impl std::ops::DerefMut for PooledSession<'_> {
    fn deref_mut(&mut self) -> &mut Session {
        self.session.as_mut().expect("session is held until drop")
    }
}

#[cfg(feature = "onnx")]
impl Drop for PooledSession<'_> {
    fn drop(&mut self) {
        if let Some(session) = self.session.take() {
            self.pool
                .idle
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(session);
            self.pool.returned.notify_one();
        }
    }
}

#[cfg(feature = "onnx")]
pub(crate) fn init_session_builder(
    environment: Option<Environment>,
    execution_providers: Vec<ExecutionProviderDispatch>,
    intra_threads: Option<usize>,
    session_config: Vec<(String, String)>,
    auto_device: Option<AutoDevicePolicy>,
    sessions: usize,
) -> Result<SessionBuilder> {
    let threads = intra_threads_or(
        intra_threads,
        std::thread::available_parallelism(),
        sessions,
    );

    #[cfg(feature = "directml")]
    let has_directml = execution_providers
        .iter()
        .any(|ep| ep.name() == <ort::ep::DirectML as ort::ep::ExecutionProvider>::NAME);
    #[cfg(not(feature = "directml"))]
    let has_directml = false;

    let builder_error = |err: ort::Error<SessionBuilder>| Error::OrtBuilder(err.to_string());

    let environment = match environment {
        Some(environment) => environment,
        None => default_environment()?,
    };

    // ort adds the environment's execution providers on every commit, and `SessionPool`
    // commits one builder once per session: add them here, once.
    let mut builder = ort::session::Session::builder(&environment)?
        .with_execution_providers(execution_providers)
        .map_err(builder_error)?
        .with_execution_providers(environment.execution_providers())
        .map_err(builder_error)?
        .with_no_environment_execution_providers()
        .map_err(builder_error)?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(builder_error)?;
    if let Some(threads) = threads {
        builder = builder.with_intra_threads(threads).map_err(builder_error)?;
    }
    // Idle threads spin briefly before they sleep, so one short text doesn't wait for them to
    // wake between operators. A `session_config` entry can turn it off.
    builder = builder
        .with_intra_op_spinning(true)
        .map_err(builder_error)?;

    for (key, value) in session_config {
        builder = builder
            .with_config_entry(&key, &value)
            .map_err(builder_error)?;
    }

    if let Some(policy) = auto_device {
        builder = builder.with_auto_device(policy).map_err(builder_error)?;
    }

    if has_directml {
        builder = builder
            .with_memory_pattern(false)
            .map_err(builder_error)?
            .with_parallel_execution(false)
            .map_err(builder_error)?;
    }

    Ok(builder)
}

#[cfg(all(test, any(feature = "image-models", feature = "qwen3-vl")))]
pub(crate) mod image_tests {
    use super::decode_image;
    use std::path::{Path, PathBuf};

    /// A directory of test files, removed when the test ends.
    pub(crate) struct Files(PathBuf);

    impl Files {
        pub(crate) fn new(test: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("fastembed-{test}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        pub(crate) fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
            let path = self.0.join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        }
    }

    impl Drop for Files {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    pub(crate) fn png() -> Vec<u8> {
        let mut bytes = Vec::new();
        image::DynamicImage::new_rgb8(3, 2)
            .write_to(
                &mut std::io::Cursor::new(&mut bytes),
                image::ImageFormat::Png,
            )
            .unwrap();
        bytes
    }

    fn decode(path: &Path) -> image::ImageResult<image::DynamicImage> {
        decode_image(path, image::ImageReader::open(path).unwrap())
    }

    fn extension_error(path: &Path) -> String {
        let reader = image::ImageReader::open(path).unwrap();
        reader.decode().unwrap_err().to_string()
    }

    /// A 32x16 JPEG, white on its left half and black on its right.
    fn jpeg_with_orientation(orientation: u8) -> Vec<u8> {
        use image::ImageEncoder;
        let exif = [
            b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0".as_slice(),
            &[orientation, 0, 0, 0, 0, 0, 0],
        ]
        .concat();
        let pixels =
            image::GrayImage::from_fn(32, 16, |x, _| image::Luma([if x < 16 { 255 } else { 0 }]));
        let mut bytes = Vec::new();
        let mut encoder = image::codecs::jpeg::JpegEncoder::new(&mut bytes);
        encoder.set_exif_metadata(exif).unwrap();
        encoder
            .write_image(&pixels, 32, 16, image::ExtendedColorType::L8)
            .unwrap();
        bytes
    }

    #[test]
    fn photos_are_turned_upright_by_their_exif_orientation() {
        // Where the white half ends up, as (column, row) in 16 px cells, and the size.
        let upright = [
            (1, (0, 0), (32, 16)),
            (2, (1, 0), (32, 16)),
            (3, (1, 0), (32, 16)),
            (4, (0, 0), (32, 16)),
            (5, (0, 0), (16, 32)),
            (6, (0, 0), (16, 32)),
            (7, (0, 1), (16, 32)),
            (8, (0, 1), (16, 32)),
        ];
        let files = Files::new("decode-exif");
        for (orientation, (column, row), size) in upright {
            let bytes = jpeg_with_orientation(orientation);
            let from_file = decode(&files.write("photo.jpg", &bytes)).unwrap();
            let reader = image::ImageReader::new(std::io::Cursor::new(&bytes));
            let from_bytes = super::decode_upright(reader.with_guessed_format().unwrap()).unwrap();
            for image in [from_file, from_bytes] {
                assert_eq!((image.width(), image.height()), size, "{orientation}");
                let image = image.into_luma8();
                let white = image.get_pixel(column * 16 + 8, row * 16 + 8)[0];
                let (x, y) = if size.0 > size.1 {
                    (1 - column, 0)
                } else {
                    (0, 1 - row)
                };
                let black = image.get_pixel(x * 16 + 8, y * 16 + 8)[0];
                assert!(white > 200 && black < 50, "{orientation}");
            }
        }
    }

    #[test]
    fn decode_image_reads_a_file_with_a_wrong_or_missing_extension() {
        let files = Files::new("decode-ok");
        for name in ["right.png", "wrong.jpg", "none"] {
            let image = decode(&files.write(name, &png())).unwrap();
            assert_eq!((image.width(), image.height()), (3, 2), "{name}");
        }
    }

    #[test]
    fn decode_image_keeps_the_extension_error_when_the_content_fails_too() {
        let files = Files::new("decode-err");
        for (name, bytes) in [
            ("garbage.png", &b"not an image"[..]),
            ("garbage", b"not an image"),
            ("empty.png", b""),
            ("png-magic.jpg", b"\x89PNG\r\n\x1a\nnot a png"),
            ("bmp-magic.png", b"BM but not a bitmap"),
            // Decodes by content, to an image that is five pixels tall and none wide.
            ("no-pixels.png", b"P6 0 5 255\n"),
        ] {
            let path = files.write(name, bytes);
            assert_eq!(
                decode(&path).unwrap_err().to_string(),
                extension_error(&path),
                "{name}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn decode_image_reads_a_pipe_or_directory_once() {
        let files = Files::new("decode-once");

        let dir = files.0.join("dir.png");
        std::fs::create_dir(&dir).unwrap();
        assert_eq!(decode(&dir).unwrap_err().to_string(), extension_error(&dir));

        let pipe = files.0.join("pipe.png");
        let made = std::process::Command::new("mkfifo")
            .arg(&pipe)
            .status()
            .unwrap();
        assert!(made.success());
        let writer = {
            let pipe = pipe.clone();
            std::thread::spawn(move || std::fs::write(pipe, b"not an image").unwrap())
        };
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || sender.send(decode(&pipe).is_err()));
        let failed = receiver.recv_timeout(std::time::Duration::from_secs(10));
        writer.join().unwrap();
        assert_eq!(failed, Ok(true), "the decode did not return its error");
    }
}

#[cfg(all(test, feature = "onnx"))]
pub(crate) mod tests {
    use super::*;
    use std::sync::Arc;

    #[cfg(all(feature = "hf-hub", feature = "onnx"))]
    #[test]
    fn listed_files_named_like_external_data_are_linked_beside_the_model() {
        for (name, data) in [
            ("model.onnx_data", true),
            ("Constant_7_attr__value", true),
            ("config.json", false),
            ("tokenizer.json", false),
        ] {
            assert_eq!(is_external_data(std::path::Path::new(name)), data, "{name}");
        }
    }

    #[cfg(all(feature = "hf-hub", feature = "onnx"))]
    #[test]
    fn the_external_data_of_a_model_is_every_location_it_names() {
        let entry = |key: &str, value: &str| {
            let mut bytes = vec![0x0a, key.len() as u8];
            bytes.extend(key.as_bytes());
            bytes.extend([0x12, value.len() as u8]);
            bytes.extend(value.as_bytes());
            bytes
        };
        let long = "w".repeat(200);
        let mut model = b"graph".to_vec();
        for (key, value) in [
            ("location", "model.onnx_data"),
            ("offset", "0"),
            ("location", "Constant_7_attr__value"),
            ("location", "model.onnx_data"),
        ] {
            model.extend(entry(key, value));
        }
        // A length of 200 takes two bytes.
        model.extend(b"\x0a\x08location\x12\xc8\x01");
        model.extend(long.as_bytes());
        let expected = ["model.onnx_data", "Constant_7_attr__value", long.as_str()];
        assert_eq!(external_data_locations(&model[..]).unwrap(), expected);
        // Chunks that split every entry.
        assert_eq!(locations_in_chunks(&model[..], 5).unwrap(), expected);
        assert!(external_data_locations(&b"graph"[..]).unwrap().is_empty());
        let cut = b"\x0a\x08location\x12\x09cut";
        assert!(external_data_locations(&cut[..]).unwrap().is_empty());
    }

    #[cfg(all(feature = "hf-hub", unix))]
    #[test]
    fn a_model_is_linked_beside_its_data_when_the_cache_keeps_them_apart() {
        use std::os::unix::fs::symlink;
        let root = std::env::temp_dir().join(format!("fastembed-colocate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (blobs, snapshot) = (root.join("blobs"), root.join("snapshot/onnx"));
        for dir in [blobs.join("aa"), blobs.join("bb"), snapshot.clone()] {
            std::fs::create_dir_all(dir).unwrap();
        }
        std::fs::write(blobs.join("aa/model"), b"graph").unwrap();
        std::fs::write(blobs.join("bb/data"), b"weights").unwrap();
        symlink(blobs.join("aa/model"), snapshot.join("model.onnx")).unwrap();
        symlink(blobs.join("bb/data"), snapshot.join("model.onnx_data")).unwrap();
        let (model, data) = (
            snapshot.join("model.onnx"),
            snapshot.join("model.onnx_data"),
        );

        // Data in the model's own shard is linked too.
        std::fs::write(blobs.join("aa/constant"), b"constant").unwrap();
        symlink(blobs.join("aa/constant"), snapshot.join("Constant_7")).unwrap();
        let files = [data.clone(), snapshot.join("Constant_7")];

        let linked = colocate(model.clone(), &files).unwrap();
        assert_eq!(linked, snapshot.join(".fastembed-onnx/model.onnx"));
        assert_eq!(std::fs::read(&linked).unwrap(), b"graph");
        let beside = |name| std::fs::read(linked.with_file_name(name)).unwrap();
        assert_eq!(beside("model.onnx_data"), b"weights");
        assert_eq!(beside("Constant_7"), b"constant");
        // A second load finds the links in place.
        assert_eq!(colocate(model.clone(), &files).unwrap(), linked);

        // Files whose real paths share a directory load as they are.
        std::fs::remove_file(&data).unwrap();
        std::fs::write(blobs.join("aa/data"), b"weights").unwrap();
        symlink(blobs.join("aa/data"), &data).unwrap();
        assert_eq!(colocate(model.clone(), &[data]).unwrap(), model);
        std::fs::remove_dir_all(&root).unwrap();
    }

    fn minimal_tokenizer_bytes() -> Vec<u8> {
        // Minimal valid tokenizer.json (word-level model with a tiny vocab).
        br#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "unk_token": "[UNK]",
                "vocab": {"[UNK]": 0, "[PAD]": 1, "hello": 2}
            }
        }"#
        .to_vec()
    }

    fn tokenizer_files(tokenizer_config: &str) -> TokenizerFiles {
        TokenizerFiles {
            tokenizer_file: minimal_tokenizer_bytes(),
            config_file: br#"{"pad_token_id": 0}"#.to_vec(),
            special_tokens_map_file: b"{}".to_vec(),
            tokenizer_config_file: tokenizer_config.as_bytes().to_vec(),
        }
    }

    #[cfg(feature = "hf-hub")]
    #[test]
    fn hf_endpoint_defaults_when_unset_or_empty() {
        assert_eq!(hf_endpoint(None), "https://huggingface.co");
        assert_eq!(hf_endpoint(Some(String::new())), "https://huggingface.co");
        assert_eq!(hf_endpoint(Some("/".into())), "https://huggingface.co");
        for endpoint in ["https://hf-mirror.example", "https://hf-mirror.example/"] {
            assert_eq!(
                hf_endpoint(Some(endpoint.into())),
                "https://hf-mirror.example"
            );
        }
    }

    #[cfg(feature = "hf-hub")]
    #[test]
    fn a_download_in_progress_shows_in_its_partial_file() {
        let blobs = std::env::temp_dir().join(format!("fastembed-blobs-{}", std::process::id()));
        std::fs::create_dir_all(&blobs).unwrap();
        let lock = blobs.join("0123abcd.lock");
        let partial = blobs.join("0123abcd.part");

        let mut size = None;
        // No download has a partial file, so the lock error is final.
        let none = partial_file_changed(&lock, &mut size);
        std::fs::write(&partial, [0; 3]).unwrap();
        let started = partial_file_changed(&lock, &mut size);
        let stalled = partial_file_changed(&lock, &mut size);
        std::fs::write(&partial, [0; 5]).unwrap();
        let grew = partial_file_changed(&lock, &mut size);
        // A finished download renames its partial file.
        std::fs::remove_file(&partial).unwrap();
        let finished = partial_file_changed(&lock, &mut size);
        let gone = partial_file_changed(&lock, &mut size);
        std::fs::remove_dir_all(&blobs).unwrap();

        assert_eq!(
            [none, started, stalled, grew, finished, gone],
            [false, true, false, true, true, false]
        );
    }

    #[cfg(feature = "hf-hub")]
    #[test]
    fn a_download_is_tried_again_only_when_it_may_pass() {
        let status = |code| ApiError::RequestError(Box::new(ureq::Error::StatusCode(code)));

        // Rate limited twice, then downloaded.
        let (mut tries, mut pauses) = (0, Vec::new());
        let result = retry_transient(
            || {
                tries += 1;
                match tries {
                    1..=2 => Err(status(429)),
                    _ => Ok("model.onnx"),
                }
            },
            |seconds| pauses.push(seconds),
        );
        assert_eq!(result.unwrap(), "model.onnx");
        assert_eq!(pauses, [1, 2]);

        // A server that keeps failing: four tries, then its error.
        let (mut tries, mut pauses) = (0, Vec::new());
        let result = retry_transient::<()>(
            || {
                tries += 1;
                Err(status(503))
            },
            |seconds| pauses.push(seconds),
        );
        assert!(matches!(result, Err(ApiError::RequestError(_))));
        assert_eq!((tries, pauses), (4, vec![1, 2, 4]));

        // A transfer cut off midway is tried again, and a full disk is not.
        let cases: [(fn() -> std::io::Error, usize); 4] = [
            (|| std::io::ErrorKind::UnexpectedEof.into(), 4),
            (
                || std::io::Error::other(ureq::Error::Timeout(ureq::Timeout::RecvBody)),
                4,
            ),
            (|| std::io::Error::other("unexpected eof while reading"), 4),
            (|| std::io::ErrorKind::StorageFull.into(), 1),
        ];
        for (error, expected) in cases {
            let mut tries = 0;
            let _ = retry_transient::<()>(
                || {
                    tries += 1;
                    Err(ApiError::IoError(error()))
                },
                |_| {},
            );
            assert_eq!(tries, expected);
        }

        // A missing file does not appear on a second try.
        let mut tries = 0;
        let result = retry_transient::<()>(
            || {
                tries += 1;
                Err(status(404))
            },
            |_| unreachable!(),
        );
        assert!(result.is_err());
        assert_eq!(tries, 1);
    }

    #[cfg(feature = "hf-hub")]
    #[test]
    fn a_load_waits_for_a_download_that_writes_to_disk() {
        let blobs = std::env::temp_dir().join(format!("fastembed-wait-{}", std::process::id()));
        std::fs::create_dir_all(&blobs).unwrap();
        let lock = blobs.join("0123abcd.lock");
        let partial = blobs.join("0123abcd.part");
        // The other download holds the lock for as long as its partial file is there.
        let fetch = || match partial.exists() {
            true => Err(ApiError::LockAcquisition(lock.clone())),
            false => Ok("model.onnx"),
        };
        let locked = || Err::<&str, _>(ApiError::LockAcquisition(lock.clone()));

        // No partial file: nothing shows a download, and the lock error is final.
        let (mut tries, mut pauses) = (0, 0);
        let result = wait_for_download(
            || {
                tries += 1;
                locked()
            },
            || None,
            || pauses += 1,
        );
        assert!(matches!(result, Err(ApiError::LockAcquisition(_))));
        assert_eq!((tries, pauses), (1, 0));

        // The lock is held, and an earlier download has put the file in the cache.
        let result = wait_for_download(locked, || Some("model.onnx"), || unreachable!());
        assert_eq!(result.unwrap(), "model.onnx");

        // A partial file that does not grow for 60 pauses: one more try, then the lock error.
        std::fs::write(&partial, [0; 3]).unwrap();
        let (mut tries, mut pauses) = (0, 0);
        let result = wait_for_download(
            || {
                tries += 1;
                fetch()
            },
            || None,
            || pauses += 1,
        );
        assert!(matches!(result, Err(ApiError::LockAcquisition(_))));
        assert_eq!((tries, pauses), (2, 60));

        // A download that grows, writes nothing for 59 pauses, grows again and is then
        // renamed: the next try succeeds.
        let (mut tries, mut pauses) = (0, 0);
        let result = wait_for_download(
            || {
                tries += 1;
                fetch()
            },
            || None,
            || {
                pauses += 1;
                match pauses {
                    1..=3 | 63 => std::fs::write(&partial, vec![0; 3 + pauses]).unwrap(),
                    4..=62 => {}
                    _ => std::fs::remove_file(&partial).unwrap(),
                }
            },
        );
        assert_eq!(result.unwrap(), "model.onnx");
        assert_eq!((tries, pauses), (2, 64));

        // A second download of the file keeps the lock and a partial file. The first one put
        // the file in the cache, and the load takes it from there.
        std::fs::write(&partial, [0; 3]).unwrap();
        let (mut tries, pauses) = (0, std::cell::Cell::new(0));
        let result = wait_for_download(
            || {
                tries += 1;
                fetch()
            },
            || (pauses.get() == 3).then_some("model.onnx"),
            || {
                pauses.set(pauses.get() + 1);
                std::fs::write(&partial, vec![0; 3 + pauses.get()]).unwrap();
            },
        );
        std::fs::remove_dir_all(&blobs).unwrap();
        assert_eq!(result.unwrap(), "model.onnx");
        assert_eq!((tries, pauses.get()), (1, 3));
    }

    #[cfg(feature = "hf-hub")]
    #[test]
    fn hf_home_token_reads_the_token_file_in_hf_home() {
        let hf_home =
            std::env::temp_dir().join(format!("fastembed-hf-home-{}", std::process::id()));
        std::fs::create_dir_all(&hf_home).unwrap();
        let without_file = hf_home_token(&hf_home);
        std::fs::write(hf_home.join("token"), " hf_token\n").unwrap();
        let with_file = hf_home_token(&hf_home);
        std::fs::remove_dir_all(&hf_home).unwrap();

        assert_eq!(without_file, None);
        assert_eq!(with_file.as_deref(), Some("hf_token"));
    }

    #[cfg(all(
        feature = "hf-hub",
        any(
            feature = "qwen3-text",
            feature = "nomic-v2-moe",
            feature = "bert-text"
        )
    ))]
    #[test]
    fn shard_files_lists_each_shard_once_and_stays_inside_the_repo() {
        let index = |files: &[&str]| {
            let weight_map: serde_json::Map<String, serde_json::Value> = files
                .iter()
                .enumerate()
                .map(|(i, file)| (format!("weight.{i}"), (*file).into()))
                .collect();
            serde_json::json!({ "weight_map": weight_map })
        };

        let shards = shard_files(
            &index(&[
                "model-2.safetensors",
                "model-1.safetensors",
                "model-2.safetensors",
            ]),
            "index",
        );
        assert_eq!(
            shards.unwrap(),
            ["model-1.safetensors", "model-2.safetensors"]
        );
        assert_eq!(
            shard_files(&index(&["shards/model-1.safetensors"]), "index").unwrap(),
            ["shards/model-1.safetensors"]
        );

        for file in ["/etc/hostname", "../model.safetensors", "shards/../../x"] {
            let err = shard_files(&index(&[file]), "index").unwrap_err();
            assert!(err.to_string().contains(file), "error was: {err}");
        }
        assert!(shard_files(&serde_json::json!({}), "index").is_err());
    }

    #[cfg(all(
        feature = "hf-hub",
        any(
            feature = "qwen3-text",
            feature = "nomic-v2-moe",
            feature = "bert-text"
        )
    ))]
    #[test]
    fn error_with_cause_adds_the_source_of_a_failed_download() {
        let failed = Error::ModelRetrieval {
            repo: "Qwen/Qwen3-Embedding-0.6B".into(),
            file: "model.safetensors".into(),
            source: "status code 401".into(),
        };
        assert_eq!(
            error_with_cause(failed),
            "Failed to retrieve 'model.safetensors' from Qwen/Qwen3-Embedding-0.6B: status code 401"
        );
        assert_eq!(error_with_cause(Error::Other("plain".into())), "plain");
        // This `Display` has its cause already.
        let io = Error::Io(std::io::Error::other("disk full"));
        assert_eq!(error_with_cause(io), "I/O error: disk full");
    }

    #[test]
    fn intra_threads_or_prefers_the_request_and_tolerates_an_unknown_core_count() {
        let cores = || Ok(std::num::NonZeroUsize::new(8).unwrap());
        let unknown = || Err(std::io::Error::other("unknown"));
        assert_eq!(intra_threads_or(Some(2), cores(), 1), Some(2));
        assert_eq!(intra_threads_or(None, cores(), 1), Some(8));
        assert_eq!(intra_threads_or(Some(2), unknown(), 1), Some(2));
        assert_eq!(intra_threads_or(None, unknown(), 1), None);
    }

    #[test]
    fn the_onnx_models_can_be_shared_between_threads() {
        fn shareable<T: Send + Sync>() {}
        shareable::<crate::TextEmbedding>();
        shareable::<crate::SparseTextEmbedding>();
        shareable::<crate::TextRerank>();
        shareable::<crate::Bgem3Embedding>();
        #[cfg(feature = "image-models")]
        shareable::<crate::ImageEmbedding>();
    }

    fn relu_session_pool(sessions: usize) -> SessionPool {
        let mut builder =
            init_session_builder(None, vec![], Some(1), vec![], None, sessions).unwrap();
        SessionPool::build(sessions, || {
            Ok(builder.commit_from_memory(&relu_model_bytes())?)
        })
        .unwrap()
    }

    #[test]
    fn a_session_pool_runs_as_many_calls_at_once_as_it_has_sessions() {
        let pool = relu_session_pool(2);
        assert_eq!(pool.input_names(), ["x"]);
        let first = pool.get();
        let second = pool.get();
        drop((first, second));

        // With one session, a second call waits until the first gives its session back.
        let pool = relu_session_pool(1);
        let held = pool.get();
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let _session = pool.get();
                sender.send(()).unwrap();
            });
            let wait = std::time::Duration::from_millis(100);
            assert!(receiver.recv_timeout(wait).is_err());
            drop(held);
            assert!(receiver
                .recv_timeout(std::time::Duration::from_secs(10))
                .is_ok());
        });
    }

    #[test]
    fn a_session_pool_gets_its_session_back_after_a_panic() {
        let pool = relu_session_pool(1);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _session = pool.get();
            panic!("run failed");
        }));
        assert!(panicked.is_err());
        drop(pool.get());
    }

    #[test]
    fn a_session_pool_needs_a_session() {
        let built = SessionPool::build(0, || unreachable!());
        assert!(matches!(built, Err(Error::InvalidArgument(_))));
    }

    #[test]
    fn intra_threads_or_splits_the_cores_between_sessions() {
        let cores = || Ok(std::num::NonZeroUsize::new(8).unwrap());
        assert_eq!(intra_threads_or(None, cores(), 4), Some(2));
        assert_eq!(intra_threads_or(None, cores(), 16), Some(1));
        assert_eq!(intra_threads_or(Some(8), cores(), 4), Some(8));
    }

    #[test]
    fn load_tokenizer_ok_with_complete_config() {
        let files = tokenizer_files(r#"{"model_max_length": 512, "pad_token": "[PAD]"}"#);
        assert!(load_tokenizer(files, 512).is_ok());
    }

    #[test]
    fn load_tokenizer_errors_on_missing_pad_token() {
        let files = tokenizer_files(r#"{"model_max_length": 512}"#);
        let err = load_tokenizer(files, 512).err().unwrap();
        assert!(
            err.to_string().contains("pad_token"),
            "error message was: {err}"
        );
    }

    #[test]
    fn load_tokenizer_errors_on_missing_model_max_length() {
        let files = tokenizer_files(r#"{"pad_token": "[PAD]"}"#);
        let err = load_tokenizer(files, 512).err().unwrap();
        assert!(
            err.to_string().contains("model_max_length"),
            "error message was: {err}"
        );
    }
    #[test]
    fn load_tokenizer_takes_the_position_limit_without_model_max_length() {
        let mut files = tokenizer_files(r#"{"pad_token": "[PAD]"}"#);
        files.config_file = br#"{"max_position_embeddings": 8}"#.to_vec();
        let tokenizer = load_tokenizer(files, 512).unwrap();
        assert_eq!(tokenizer.get_truncation().unwrap().max_length, 8);
        let mut files = tokenizer_files(r#"{"pad_token": "[PAD]"}"#);
        files.config_file =
            br#"{"max_position_embeddings": 8, "model_type": "camembert", "pad_token_id": 1}"#
                .to_vec();
        let tokenizer = load_tokenizer(files, 512).unwrap();
        assert_eq!(tokenizer.get_truncation().unwrap().max_length, 6);
    }

    #[test]
    fn load_tokenizer_accepts_added_token_object_as_pad_token() {
        let files = tokenizer_files(
            r#"{"model_max_length": 512, "pad_token": {"__type": "AddedToken", "content": "[PAD]", "lstrip": false}}"#,
        );
        let tokenizer = load_tokenizer(files, 512).unwrap();
        assert_eq!(tokenizer.get_padding().unwrap().pad_token, "[PAD]");
    }

    #[test]
    fn load_tokenizer_resolves_pad_id_from_vocab_when_config_lacks_it() {
        let mut files = tokenizer_files(r#"{"model_max_length": 512, "pad_token": "[PAD]"}"#);
        files.config_file = b"{}".to_vec();
        let tokenizer = load_tokenizer(files, 512).unwrap();
        assert_eq!(tokenizer.get_padding().unwrap().pad_id, 1);
    }

    #[test]
    fn load_tokenizer_names_the_cause_of_an_unreadable_file() {
        let mut files = tokenizer_files(r#"{"model_max_length": 512, "pad_token": "[PAD]"}"#);
        files.config_file = b"{".to_vec();
        let err = load_tokenizer(files, 512).err().unwrap();
        assert!(matches!(err, Error::Io(_)), "error was: {err}");
        assert!(
            err.to_string()
                .contains("Could not read config.json file: EOF while parsing"),
            "error message was: {err}"
        );
    }

    #[test]
    fn load_tokenizer_refuses_a_tokenizer_json_that_is_not_an_object() {
        for root in ["[]", "42", "\"text\"", "true", "null"] {
            let mut files = tokenizer_files(r#"{"model_max_length": 512, "pad_token": "[PAD]"}"#);
            files.tokenizer_file = root.as_bytes().to_vec();
            let err = load_tokenizer(files, 512).err().unwrap();
            assert!(matches!(err, Error::Io(_)), "{root}: error was: {err}");
            assert!(err.to_string().contains("tokenizer.json"), "{root}: {err}");
        }
    }

    #[test]
    fn load_tokenizer_keeps_the_flags_of_a_special_token_in_tokenizer_json() {
        let mut files = tokenizer_files(r#"{"model_max_length": 512, "pad_token": "[PAD]"}"#);
        let mut tokenizer: serde_json::Value =
            serde_json::from_slice(&files.tokenizer_file).unwrap();
        tokenizer["normalizer"] = serde_json::json!({"type": "Lowercase"});
        tokenizer["model"]["vocab"]["[SEP]"] = 3.into();
        tokenizer["added_tokens"] = serde_json::json!([{
            "id": 3,
            "content": "[SEP]",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }]);
        files.tokenizer_file = serde_json::to_vec(&tokenizer).unwrap();
        files.special_tokens_map_file =
            br#"{"sep_token": "[SEP]", "mask_token": "[MASK]"}"#.to_vec();

        let tokenizer = load_tokenizer(files, 512).unwrap();
        let ids = |text: &str| {
            tokenizer
                .encode(text, &EncodeOptions::default())
                .wait()
                .unwrap()[0]
                .ids()
                .to_vec()
        };
        assert_eq!(ids("hello [SEP]"), [2, 3]);
        // Only the exact string is the special token. The lower-case one is three unknown words.
        assert_eq!(ids("hello [sep]"), [2, 0, 0, 0]);
        // A token that tokenizer.json does not have is still added.
        assert_eq!(ids("hello [MASK]"), [2, 4]);
    }

    #[test]
    fn load_tokenizer_sets_the_flags_an_object_entry_gives_a_special_token() {
        let mut files = tokenizer_files(r#"{"model_max_length": 512, "pad_token": "[PAD]"}"#);
        let mut tokenizer: serde_json::Value =
            serde_json::from_slice(&files.tokenizer_file).unwrap();
        tokenizer["normalizer"] = serde_json::json!({"type": "Lowercase"});
        tokenizer["model"]["vocab"]["[MASK]"] = 3.into();
        tokenizer["added_tokens"] = serde_json::json!([{
            "id": 3,
            "content": "[MASK]",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }]);
        files.tokenizer_file = serde_json::to_vec(&tokenizer).unwrap();
        files.special_tokens_map_file = br#"{"mask_token": {"content": "[MASK]",
            "single_word": false, "lstrip": false, "rstrip": false, "normalized": true}}"#
            .to_vec();

        let tokenizer = load_tokenizer(files, 512).unwrap();
        let ids = |text: &str| {
            tokenizer
                .encode(text, &EncodeOptions::default())
                .wait()
                .unwrap()[0]
                .ids()
                .to_vec()
        };
        // `normalized` now comes from special_tokens_map.json, so the token matches the
        // lower-cased text too.
        assert_eq!(ids("hello [MASK]"), [2, 3]);
        assert_eq!(ids("hello [mask]"), [2, 3]);
    }

    #[test]
    fn tokenizer_files_from_dir_reads_each_file_and_names_a_missing_one() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("fastembed-tokenizer-{nanos}"));
        // `create_dir` fails if the path exists, so nothing planted there is written through.
        std::fs::create_dir(&dir).unwrap();
        let files = bert_tokenizer_files();
        std::fs::write(dir.join("tokenizer.json"), &files.tokenizer_file).unwrap();
        std::fs::write(dir.join("config.json"), &files.config_file).unwrap();
        std::fs::write(
            dir.join("special_tokens_map.json"),
            &files.special_tokens_map_file,
        )
        .unwrap();

        let error = TokenizerFiles::from_dir(&dir).unwrap_err();
        assert!(error.to_string().contains("tokenizer_config.json"));

        std::fs::write(
            dir.join("tokenizer_config.json"),
            &files.tokenizer_config_file,
        )
        .unwrap();
        assert_eq!(TokenizerFiles::from_dir(&dir).unwrap(), files);

        // transformers 5 saves no special_tokens_map.json.
        std::fs::remove_file(dir.join("special_tokens_map.json")).unwrap();
        assert_eq!(
            TokenizerFiles::from_dir(&dir)
                .unwrap()
                .special_tokens_map_file,
            b"{}"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(feature = "hf-hub")]
    #[test]
    fn a_missing_file_is_marked_where_huggingface_hub_marks_it() {
        let repo = std::path::Path::new("cache/models--org--name");
        assert_eq!(
            no_exist_marker(
                &repo.join("snapshots/abc123/tokenizer.json"),
                "special_tokens_map.json"
            ),
            Some(repo.join(".no_exist/abc123/special_tokens_map.json"))
        );
    }

    /// Batches of `texts` from [`run_length_sorted`]: the rows of each, and its width.
    fn sorted_batches(
        texts: &[String],
        batch_size: usize,
        shape: InputShape,
    ) -> Vec<(Vec<usize>, usize)> {
        let tokenizer = load_tokenizer(bert_tokenizer_files(), 512).unwrap();
        let mut batches = Vec::new();
        run_length_sorted(
            &tokenizer,
            texts.len(),
            batch_size,
            shape,
            |range| {
                let inputs: Vec<&str> = texts[range].iter().map(String::as_str).collect();
                encode_unpadded(&tokenizer, inputs)
            },
            |rows, batch| {
                // Each row holds its own text: [CLS], one id per word, [SEP], then padding.
                for (row, ids) in rows.iter().zip(batch.input_ids.rows()) {
                    let words = texts[*row].split(' ').count();
                    assert_eq!(ids.iter().filter(|&&id| id == 2).count(), words);
                }
                batches.push((rows.to_vec(), batch.input_ids.ncols()));
                Ok(())
            },
        )
        .unwrap();
        batches
    }

    #[test]
    fn run_length_sorted_runs_every_text_once_in_its_own_row() {
        // Three windows of 16 texts, the last one partial, of 1 to 5 words each.
        let texts: Vec<String> = (0..37)
            .map(|i| ["hello"; 5][..i % 5 + 1].join(" "))
            .collect();
        let batches = sorted_batches(&texts, 2, InputShape::default());
        let mut rows: Vec<usize> = batches.iter().flat_map(|(rows, _)| rows.clone()).collect();
        rows.sort();
        assert_eq!(rows, (0..37).collect::<Vec<_>>());
    }

    #[test]
    fn run_length_sorted_puts_a_partial_batch_where_it_pads_least() {
        let words = |counts: [usize; 5]| -> Vec<String> {
            counts.map(|count| ["hello"; 5][..count].join(" ")).to_vec()
        };
        // One short text runs alone, the long ones together.
        let batches = sorted_batches(&words([4, 1, 4, 4, 4]), 4, InputShape::default());
        assert_eq!(batches, [(vec![1], 3), (vec![0, 2, 3, 4], 6)]);
        // One long text runs alone, the short ones together.
        let batches = sorted_batches(&words([1, 1, 5, 1, 1]), 4, InputShape::default());
        assert_eq!(batches, [(vec![0, 1, 3, 4], 3), (vec![2], 7)]);
    }

    #[test]
    fn run_length_sorted_caps_padded_tokens_per_batch() {
        // 512 tokens each, so 4 texts fill a batch.
        let texts = vec![["hello"; 510].join(" "); 6];
        let sizes = |batch_size| -> Vec<usize> {
            let batches = sorted_batches(&texts, batch_size, InputShape::default());
            assert!(batches
                .iter()
                .all(|(rows, width)| rows.len() * width <= MAX_BATCH_TOKENS));
            batches.iter().map(|(rows, _)| rows.len()).collect()
        };
        assert_eq!(sizes(8), [4, 2]);
        // No partial first batch when the cap splits the batches anyway.
        assert_eq!(sizes(5), [4, 2]);
    }

    #[test]
    fn run_length_sorted_keeps_the_batch_size_of_a_fixed_batch_model() {
        let texts = vec![["hello"; 510].join(" "); 6];
        let shape = InputShape {
            batch: Some(6),
            length: None,
        };
        let batches = sorted_batches(&texts, 6, shape);
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].0.len(), 6);
    }

    #[test]
    fn batch_sizes_counts_rounded_widths() {
        // 4 * 65 + 100 tokens beat 3 + 4 * 100.
        assert_eq!(
            batch_sizes(&[3, 65, 65, 65, 100], 4, usize::MAX, true),
            [4, 1]
        );
        // Rounded up to 64: 64 + 4 * 128 tokens beat 4 * 128 + 128.
        assert_eq!(
            batch_sizes(&[64, 128, 128, 128, 128], 4, usize::MAX, true),
            [1, 4]
        );
    }

    #[test]
    fn batch_sizes_puts_a_partial_batch_first_when_the_cap_also_splits() {
        let widths = [3, 3, 3, 512, 512, 512, 512, 512, 512];
        assert_eq!(batch_sizes(&widths, 6, 2048, true), [3, 4, 2]);
        // Saving one padded token is not worth a third run.
        assert_eq!(
            batch_sizes(&[511, 512, 512, 512, 512, 512, 512], 6, 2048, true),
            [4, 3]
        );
    }

    #[test]
    fn batch_sizes_splits_unsorted_texts_only_within_their_batch() {
        let widths = [512, 512, 512, 512, 512, 3, 3, 3, 3, 3];
        assert_eq!(batch_sizes(&widths, 5, 2048, false), [4, 1, 5]);
    }

    #[test]
    fn run_length_sorted_pads_to_a_fixed_length() {
        let texts = ["hello".to_string(), "hello hello".to_string()];
        let shape = InputShape {
            batch: None,
            length: Some(8),
        };
        for (_, width) in sorted_batches(&texts, 1, shape) {
            assert_eq!(width, 8);
        }
    }

    /// Tokenizer files whose post-processor adds two special tokens to a text, three to a pair.
    pub(crate) fn bert_tokenizer_files() -> TokenizerFiles {
        let mut files = tokenizer_files(r#"{"model_max_length": 512, "pad_token": "[PAD]"}"#);
        let mut tokenizer: serde_json::Value =
            serde_json::from_slice(&files.tokenizer_file).unwrap();
        tokenizer["post_processor"] = serde_json::json!({
            "type": "BertProcessing",
            "sep": ["[PAD]", 1],
            "cls": ["[UNK]", 0]
        });
        files.tokenizer_file = serde_json::to_vec(&tokenizer).unwrap();
        files
    }

    #[test]
    fn load_tokenizer_refuses_a_max_length_below_the_special_tokens() {
        let files = bert_tokenizer_files();

        let err = load_tokenizer(files.clone(), 1).err().unwrap();
        assert!(matches!(err, Error::InvalidArgument(_)), "error was: {err}");

        let tokenizer = load_tokenizer(files.clone(), 2).unwrap();
        let encoding = tokenizer
            .encode("hello hello hello", &EncodeOptions::default())
            .wait()
            .unwrap();
        assert_eq!(encoding[0].ids(), [0, 1]);
        assert!(matches!(
            check_pair_truncation(&tokenizer),
            Err(Error::InvalidArgument(_))
        ));

        let tokenizer = load_tokenizer(files, 3).unwrap();
        assert!(check_pair_truncation(&tokenizer).is_ok());
        let encoding = tokenizer
            .encode(("hello hello", "hello"), &EncodeOptions::default())
            .wait()
            .unwrap();
        assert_eq!(encoding[0].ids(), [0, 1, 1]);
    }

    #[test]
    fn encode_batch_pads_to_longest_and_masks_padding() {
        let files = tokenizer_files(r#"{"model_max_length": 512, "pad_token": "[PAD]"}"#);
        let tokenizer = load_tokenizer(files, 512).unwrap();
        let batch = encode_batch(&tokenizer, vec!["hello", "hello hello"]).unwrap();
        assert_eq!(batch.input_ids.dim(), (2, 2));
        assert_eq!(batch.attention_mask.row(0).to_vec(), vec![1, 0]);
        assert_eq!(batch.attention_mask.row(1).to_vec(), vec![1, 1]);
        assert_eq!(batch.input_ids[[0, 1]], 0);
        assert_eq!(batch.input_ids.row(1).to_vec(), vec![2, 2]);
        assert!(encode_batch(&tokenizer, Vec::<&str>::new()).is_err());
    }

    #[test]
    fn pad_to_batch_matches_encode_batch() {
        let mut files = tokenizer_files(r#"{"model_max_length": 3, "pad_token": "[PAD]"}"#);
        files.config_file = b"{}".to_vec();
        let tokenizer = load_tokenizer(files, 3).unwrap();
        assert_eq!(tokenizer.get_padding().unwrap().pad_id, 1);
        let texts = vec!["hello", "hello hello hello hello", "hello hello"];
        let batched = encode_batch(&tokenizer, texts.clone()).unwrap();
        let padded = pad_to_batch(
            &tokenizer,
            encode_unpadded(&tokenizer, texts).unwrap(),
            None,
        )
        .unwrap();
        assert_eq!(padded.input_ids, batched.input_ids);
        assert_eq!(padded.attention_mask, batched.attention_mask);
        assert_eq!(padded.token_type_ids, batched.token_type_ids);
    }

    #[test]
    fn pad_to_batch_refuses_texts_longer_than_a_fixed_length() {
        let tokenizer = load_tokenizer(
            tokenizer_files(r#"{"model_max_length": 4, "pad_token": "[PAD]"}"#),
            4,
        )
        .unwrap();
        let encode = |texts| encode_unpadded(&tokenizer, texts).unwrap();
        assert_eq!(
            pad_to_batch(&tokenizer, encode(vec!["hello"]), Some(2))
                .unwrap()
                .input_ids
                .dim(),
            (1, 2)
        );
        for texts in [
            vec!["hello hello hello hello"],
            vec!["hello", "hello hello hello hello"],
        ] {
            assert!(matches!(
                pad_to_batch(&tokenizer, encode(texts), Some(2)),
                Err(Error::InvalidShape(_))
            ));
        }
    }

    #[test]
    fn init_session_builder_applies_config_entry() {
        let builder = init_session_builder(
            None,
            vec![],
            Some(1),
            vec![("session.disable_prepacking".into(), "1".into())],
            None,
            1,
        );
        assert!(builder.is_ok());

        // ONNX Runtime refuses an empty key, so an error shows that the entry reached it.
        let refused = init_session_builder(
            None,
            vec![],
            Some(1),
            vec![(String::new(), "1".into())],
            None,
            1,
        );
        assert!(matches!(refused, Err(Error::OrtBuilder(_))));
    }

    #[test]
    fn intra_op_spinning_is_on_unless_a_config_entry_turns_it_off() {
        use ort::AsPointer;

        let spinning = |config: Vec<(String, String)>| {
            let builder = init_session_builder(None, vec![], Some(1), config, None, 1).unwrap();
            let mut value = [0u8; 2];
            let mut len = value.len();
            // SAFETY: the builder is alive, the key is NUL-terminated and `len` is `value`'s size.
            let status = unsafe {
                (ort::api().GetSessionConfigEntry)(
                    builder.ptr(),
                    c"session.intra_op.allow_spinning".as_ptr(),
                    value.as_mut_ptr().cast(),
                    &mut len,
                )
            };
            assert!(status.0.is_null());
            value
        };
        assert_eq!(&spinning(vec![]), b"1\0");
        assert_eq!(
            &spinning(vec![("session.intra_op.allow_spinning".into(), "0".into())]),
            b"0\0"
        );
    }

    /// Encodes a protobuf field tag followed by a length-delimited payload.
    fn protobuf_bytes(field: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![(field << 3) | 2];
        let mut len = payload.len();
        while len >= 0x80 {
            out.push((len as u8 & 0x7f) | 0x80);
            len >>= 7;
        }
        out.push(len as u8);
        out.extend_from_slice(payload);
        out
    }

    const FLOAT: u8 = 1;
    const INT64: u8 = 7;

    /// A graph input or output: a tensor of `elem_type`, each dimension a size or `None` for
    /// any size.
    fn value_info(name: &str, elem_type: u8, dims: &[Option<u8>]) -> Vec<u8> {
        let dims: Vec<u8> = dims
            .iter()
            .flat_map(|dim| match dim {
                Some(size) => protobuf_bytes(1, &[0x08, *size]),
                None => protobuf_bytes(1, &protobuf_bytes(2, b"any")),
            })
            .collect();
        let tensor_type = protobuf_bytes(
            1,
            &[vec![0x08, elem_type], protobuf_bytes(2, &dims)].concat(),
        );
        [
            protobuf_bytes(1, name.as_bytes()),
            protobuf_bytes(2, &tensor_type),
        ]
        .concat()
    }

    /// An ONNX model of `graph`, with opset 17.
    fn model_bytes(graph: &[u8]) -> Vec<u8> {
        [
            vec![0x08, 0x08],
            protobuf_bytes(7, graph),
            protobuf_bytes(8, &[0x10, 0x11]),
        ]
        .concat()
    }

    /// A one-node ONNX model, `y = Relu(x)` over a float tensor of shape [1, 4].
    pub(crate) fn relu_model_bytes() -> Vec<u8> {
        let node = [
            protobuf_bytes(1, b"x"),
            protobuf_bytes(2, b"y"),
            protobuf_bytes(4, b"Relu"),
        ]
        .concat();
        let shape = [Some(1), Some(4)];
        model_bytes(
            &[
                protobuf_bytes(1, &node),
                protobuf_bytes(2, b"relu"),
                protobuf_bytes(11, &value_info("x", FLOAT, &shape)),
                protobuf_bytes(12, &value_info("y", FLOAT, &shape)),
            ]
            .concat(),
        )
    }

    /// An ONNX model that casts each text's token ids to float, optionally averaging the
    /// rows into one row. With `tokens`, it only takes rows of that many tokens.
    pub(crate) fn token_ids_model_bytes(tokens: Option<u8>, reduce_batch: bool) -> Vec<u8> {
        // The attribute `to = FLOAT`.
        let to_float = [
            protobuf_bytes(1, b"to"),
            vec![0x18, FLOAT, 0xa0, 0x01, 0x02],
        ]
        .concat();
        let node = [
            protobuf_bytes(1, b"input_ids"),
            protobuf_bytes(2, if reduce_batch { b"cast" } else { b"y" }),
            protobuf_bytes(4, b"Cast"),
            protobuf_bytes(5, &to_float),
        ]
        .concat();
        let mut nodes = protobuf_bytes(1, &node);
        if reduce_batch {
            // axes = [0] (INTS). ReduceMean keeps that dimension at size one.
            let axes = [
                protobuf_bytes(1, b"axes"),
                vec![0x40, 0x00, 0xa0, 0x01, 0x07],
            ]
            .concat();
            let reduce = [
                protobuf_bytes(1, b"cast"),
                protobuf_bytes(2, b"y"),
                protobuf_bytes(4, b"ReduceMean"),
                protobuf_bytes(5, &axes),
            ]
            .concat();
            nodes.extend(protobuf_bytes(1, &reduce));
        }
        let input_shape = [None, tokens];
        let output_shape = [reduce_batch.then_some(1), tokens];
        model_bytes(
            &[
                nodes,
                protobuf_bytes(2, b"token-ids"),
                protobuf_bytes(11, &value_info("input_ids", INT64, &input_shape)),
                protobuf_bytes(11, &value_info("attention_mask", INT64, &input_shape)),
                protobuf_bytes(12, &value_info("y", FLOAT, &output_shape)),
            ]
            .concat(),
        )
    }

    #[test]
    fn init_session_builder_applies_auto_device_policy() {
        let messages = Arc::new(Mutex::new(Vec::<String>::new()));
        let captured = Arc::clone(&messages);
        let logger: ort::logging::LoggerFunction = Arc::new(move |_, _, _, _, message: &str| {
            if message.contains("placed on") {
                captured
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(message.to_owned());
            }
        });
        init_session_builder(
            None,
            vec![],
            Some(1),
            vec![],
            Some(AutoDevicePolicy::PreferCPU),
            1,
        )
        .unwrap()
        .with_logger(logger)
        .unwrap()
        .with_log_level(ort::logging::LogLevel::Verbose)
        .unwrap()
        .commit_from_memory(&relu_model_bytes())
        .unwrap();

        // Without the policy, ort's default `MaxEfficiency` places the node on CoreML on macOS.
        let messages = messages.lock().unwrap_or_else(PoisonError::into_inner);
        assert!(!messages.is_empty(), "no node placement was logged");
        assert!(
            messages
                .iter()
                .all(|message| message.contains("[CPUExecutionProvider]")),
            "nodes were placed off the CPU: {messages:?}"
        );
    }

    #[test]
    fn init_session_builder_shares_one_default_environment() {
        let first = init_session_builder(None, vec![], Some(1), vec![], None, 1);
        let second = init_session_builder(None, vec![], Some(1), vec![], None, 1);
        assert!(first.is_ok() && second.is_ok());
    }
}
