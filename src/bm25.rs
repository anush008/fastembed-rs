//! BM25 term weights as sparse vectors, for hybrid search in Qdrant.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use regex::Regex;
use rust_stemmers::{Algorithm, Stemmer};

use crate::common::SparseEmbedding;

/// The language that BM25 stems words and drops stopwords for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Bm25Language {
    Arabic,
    Danish,
    Dutch,
    #[default]
    English,
    Finnish,
    French,
    German,
    Greek,
    Hungarian,
    Italian,
    Norwegian,
    Portuguese,
    Romanian,
    Russian,
    Spanish,
    Swedish,
    /// Stemmed, but has no stopword list.
    Tamil,
    Turkish,
}

impl Bm25Language {
    fn algorithm(self) -> Algorithm {
        match self {
            Self::Arabic => Algorithm::Arabic,
            Self::Danish => Algorithm::Danish,
            Self::Dutch => Algorithm::Dutch,
            Self::English => Algorithm::English,
            Self::Finnish => Algorithm::Finnish,
            Self::French => Algorithm::French,
            Self::German => Algorithm::German,
            Self::Greek => Algorithm::Greek,
            Self::Hungarian => Algorithm::Hungarian,
            Self::Italian => Algorithm::Italian,
            Self::Norwegian => Algorithm::Norwegian,
            Self::Portuguese => Algorithm::Portuguese,
            Self::Romanian => Algorithm::Romanian,
            Self::Russian => Algorithm::Russian,
            Self::Spanish => Algorithm::Spanish,
            Self::Swedish => Algorithm::Swedish,
            Self::Tamil => Algorithm::Tamil,
            Self::Turkish => Algorithm::Turkish,
        }
    }

    /// The stopword list in the Qdrant/bm25 repo.
    #[cfg_attr(not(feature = "hf-hub"), allow(dead_code))]
    fn stopwords_file(self) -> Option<&'static str> {
        Some(match self {
            Self::Arabic => "arabic.txt",
            Self::Danish => "danish.txt",
            Self::Dutch => "dutch.txt",
            Self::English => "english.txt",
            Self::Finnish => "finnish.txt",
            Self::French => "french.txt",
            Self::German => "german.txt",
            Self::Greek => "greek.txt",
            Self::Hungarian => "hungarian.txt",
            Self::Italian => "italian.txt",
            Self::Norwegian => "norwegian.txt",
            Self::Portuguese => "portuguese.txt",
            Self::Romanian => "romanian.txt",
            Self::Russian => "russian.txt",
            Self::Spanish => "spanish.txt",
            Self::Swedish => "swedish.txt",
            Self::Tamil => return None,
            Self::Turkish => "turkish.txt",
        })
    }
}

/// Options for [`Bm25`]. The defaults match Python fastembed's `Qdrant/bm25`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Bm25Options {
    pub language: Bm25Language,
    /// How fast more occurrences of a word stop adding to its weight.
    pub k: f32,
    /// How much a long document lowers the weight of its words.
    pub b: f32,
    /// The average number of words in a document of the corpus.
    pub avg_len: f32,
    /// Longer words are dropped.
    pub token_max_length: usize,
    /// Off, words are only lowercased and the language's stopwords are not dropped.
    pub stemming: bool,
    /// Used in place of the language's stopword list. An empty set drops none.
    pub stopwords: Option<HashSet<String>>,
    pub cache_dir: PathBuf,
    pub show_download_progress: bool,
}

impl Default for Bm25Options {
    fn default() -> Self {
        Self {
            language: Bm25Language::default(),
            k: 1.2,
            b: 0.75,
            avg_len: 256.0,
            token_max_length: 40,
            stemming: true,
            stopwords: None,
            cache_dir: PathBuf::from(crate::get_cache_dir()),
            show_download_progress: true,
        }
    }
}

impl Bm25Options {
    pub fn new(language: Bm25Language) -> Self {
        Self {
            language,
            ..Default::default()
        }
    }

    pub fn with_k(mut self, k: f32) -> Self {
        self.k = k;
        self
    }

    pub fn with_b(mut self, b: f32) -> Self {
        self.b = b;
        self
    }

    pub fn with_avg_len(mut self, avg_len: f32) -> Self {
        self.avg_len = avg_len;
        self
    }

    pub fn with_token_max_length(mut self, token_max_length: usize) -> Self {
        self.token_max_length = token_max_length;
        self
    }

    pub fn with_stemming(mut self, stemming: bool) -> Self {
        self.stemming = stemming;
        self
    }

    pub fn with_stopwords(mut self, stopwords: impl IntoIterator<Item = String>) -> Self {
        self.stopwords = Some(stopwords.into_iter().collect());
        self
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

/// BM25 term weights as sparse vectors. Index them in Qdrant with the `idf` modifier, which
/// adds the inverse document frequency. The token ids and weights match Python fastembed's
/// `Qdrant/bm25`, so vectors made by either work together.
///
/// ```
/// # fn main() -> fastembed::Result<()> {
/// use fastembed::{Bm25, Bm25Options};
///
/// // `Bm25::try_new` also drops the language's stopwords.
/// let bm25 = Bm25::new(Bm25Options::default())?;
/// let documents = bm25.embed(["Qdrant is a vector database written in Rust"]);
/// let query = bm25.query_embed(["vector database"]);
/// assert_eq!(query[0].indices.len(), 2);
/// # Ok(())
/// # }
/// ```
pub struct Bm25 {
    stemmer: Option<Stemmer>,
    stopwords: HashSet<String>,
    k: f64,
    b: f64,
    avg_len: f64,
    token_max_length: usize,
    word: Regex,
}

impl std::fmt::Debug for Bm25 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bm25").finish_non_exhaustive()
    }
}

impl Bm25 {
    /// Downloads the stopword list of the language from the Qdrant/bm25 repo, unless the
    /// options turn stemming off or give their own stopwords.
    #[cfg(feature = "hf-hub")]
    pub fn try_new(options: Bm25Options) -> crate::Result<Self> {
        let file = match options.language.stopwords_file() {
            Some(file) if options.stemming && options.stopwords.is_none() => file,
            _ => return Self::new(options),
        };
        let repo = crate::common::pull_from_hf(
            "Qdrant/bm25".to_string(),
            options.cache_dir.clone(),
            options.show_download_progress,
        )?;
        let path = repo.get(file).map_err(|e| crate::Error::ModelRetrieval {
            file: file.to_string(),
            source: Box::new(e),
        })?;
        let stopwords =
            std::fs::read_to_string(&path).map_err(|e| crate::common::read_error(&path, e))?;
        Self::new(options.with_stopwords(stopwords.lines().map(String::from)))
    }

    /// Downloads nothing: only the stopwords in `options` are dropped.
    pub fn new(options: Bm25Options) -> crate::Result<Self> {
        let Bm25Options { k, b, avg_len, .. } = options;
        if !(k.is_finite() && k >= 0.0 && (0.0..=1.0).contains(&b) && avg_len > 0.0) {
            return Err(crate::Error::InvalidArgument(format!(
                "BM25 needs k >= 0, b in [0, 1] and avg_len > 0, got k {k}, b {b}, avg_len {avg_len}"
            )));
        }
        Ok(Self {
            stemmer: options
                .stemming
                .then(|| Stemmer::create(options.language.algorithm())),
            stopwords: options
                .stopwords
                .unwrap_or_default()
                .into_iter()
                .map(|word| word.to_lowercase())
                .collect(),
            k: f64::from(options.k),
            b: f64::from(options.b),
            avg_len: f64::from(options.avg_len),
            token_max_length: options.token_max_length,
            // What Python's `\w` matches: letters, numbers and `_`.
            word: Regex::new(r"[\p{L}\p{N}_]+").expect("valid regex"),
        })
    }

    /// The BM25 weight of each word of each document.
    pub fn embed<S: AsRef<str>>(&self, documents: impl AsRef<[S]>) -> Vec<SparseEmbedding> {
        documents
            .as_ref()
            .iter()
            .map(|document| {
                let (counts, total) = self.counts(document.as_ref());
                let length_norm = self.k * (1.0 - self.b + self.b * total as f64 / self.avg_len);
                collect(counts.into_iter().map(|(token, count)| {
                    let count = count as f64;
                    (
                        token_id(&token),
                        (count * (self.k + 1.0) / (count + length_norm)) as f32,
                    )
                }))
            })
            .collect()
    }

    /// A weight of 1 for each word of each query. Qdrant's `idf` modifier weighs them.
    pub fn query_embed<S: AsRef<str>>(&self, queries: impl AsRef<[S]>) -> Vec<SparseEmbedding> {
        queries
            .as_ref()
            .iter()
            .map(|query| {
                let (counts, _) = self.counts(query.as_ref());
                collect(counts.iter().map(|(token, _)| (token_id(token), 1.0)))
            })
            .collect()
    }

    /// Each distinct word of `text` in order of first use, with its count, and the count of all
    /// words. Words are lowercased and stemmed, without stopwords and words that are too long.
    fn counts(&self, text: &str) -> (Vec<(String, usize)>, usize) {
        let text = text.to_lowercase();
        let mut counts: Vec<(String, usize)> = Vec::new();
        let mut position: HashMap<String, usize> = HashMap::new();
        let mut total = 0;
        let words = self
            .word
            .find_iter(&text)
            .map(|word| word.as_str())
            .filter(|word| word.chars().count() <= self.token_max_length)
            .filter(|word| !self.stopwords.contains(*word))
            .filter(|word| !is_connector_punctuation(word));
        for word in words {
            let token = match &self.stemmer {
                Some(stemmer) => stemmer.stem(word),
                None => Cow::Borrowed(word),
            };
            if token.is_empty() {
                continue;
            }
            total += 1;
            match position.get(token.as_ref()) {
                Some(&i) => counts[i].1 += 1,
                None => {
                    position.insert(token.to_string(), counts.len());
                    counts.push((token.into_owned(), 1));
                }
            }
        }
        (counts, total)
    }
}

/// A word that is one connector punctuation mark, such as `_`: the pattern takes it for a word,
/// and the Python model drops it as punctuation.
fn is_connector_punctuation(word: &str) -> bool {
    let mut chars = word.chars();
    matches!(
        (chars.next(), chars.next()),
        (
            Some('_' | '‿' | '⁀' | '⁔' | '︳' | '︴' | '﹍' | '﹎' | '﹏' | '＿'),
            None
        )
    )
}

/// A sparse vector from `(id, value)` pairs in order. A repeated id keeps its first place and
/// its last value.
fn collect(pairs: impl Iterator<Item = (usize, f32)>) -> SparseEmbedding {
    let mut position: HashMap<usize, usize> = HashMap::new();
    let mut embedding = SparseEmbedding {
        indices: Vec::new(),
        values: Vec::new(),
    };
    for (id, value) in pairs {
        match position.get(&id) {
            Some(&i) => embedding.values[i] = value,
            None => {
                position.insert(id, embedding.indices.len());
                embedding.indices.push(id);
                embedding.values.push(value);
            }
        }
    }
    embedding
}

/// The absolute value of the signed 32-bit MurmurHash3 of `token`, as Python's
/// `abs(mmh3.hash(token))`.
fn token_id(token: &str) -> usize {
    murmur3_32(token.as_bytes()).cast_signed().unsigned_abs() as usize
}

/// MurmurHash3 x86 32-bit, seed 0.
pub(crate) fn murmur3_32(data: &[u8]) -> u32 {
    const C1: u32 = 0xcc9e_2d51;
    const C2: u32 = 0x1b87_3593;
    let scramble = |k: u32| k.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);

    let mut hash = 0u32;
    let (blocks, tail) = data.as_chunks::<4>();
    for block in blocks {
        hash = (hash ^ scramble(u32::from_le_bytes(*block)))
            .rotate_left(13)
            .wrapping_mul(5)
            .wrapping_add(0xe654_6b64);
    }
    if !tail.is_empty() {
        let k = tail
            .iter()
            .rev()
            .fold(0u32, |k, &byte| (k << 8) | u32::from(byte));
        hash ^= scramble(k);
    }

    hash ^= data.len() as u32;
    hash ^= hash >> 16;
    hash = hash.wrapping_mul(0x85eb_ca6b);
    hash ^= hash >> 13;
    hash = hash.wrapping_mul(0xc2b2_ae35);
    hash ^ (hash >> 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_ids_match_python_mmh3() {
        // abs(mmh3.hash(token)) in Python
        assert_eq!(token_id("x"), 1050319643);
        assert_eq!(token_id("hello"), 613153351);
        assert_eq!(token_id("-2147483648"), 37542579);
        assert_eq!(token_id(""), 0);
    }

    #[test]
    fn weights_follow_the_bm25_formula() {
        let bm25 = Bm25::new(Bm25Options::default().with_stemming(false)).unwrap();
        let embedding = &bm25.embed(["a b a"])[0];
        // k = 1.2, b = 0.75, avg_len = 256, 3 words
        let norm = 1.2 * (1.0 - 0.75 + 0.75 * 3.0 / 256.0);
        assert_eq!(embedding.indices, [token_id("a"), token_id("b")]);
        assert!((embedding.values[0] - (2.0 * 2.2 / (2.0 + norm)) as f32).abs() < 1e-6);
        assert!((embedding.values[1] - (2.2 / (1.0 + norm)) as f32).abs() < 1e-6);

        let query = &bm25.query_embed(["a b a"])[0];
        assert_eq!(query.indices, [token_id("a"), token_id("b")]);
        assert_eq!(query.values, [1.0, 1.0]);
    }

    #[test]
    fn a_lone_underscore_is_punctuation() {
        let bm25 = Bm25::new(Bm25Options::default()).unwrap();
        assert_eq!(bm25.embed(["foo _ bar ＿"]), bm25.embed(["foo bar"]));
        assert_eq!(bm25.embed(["foo_bar __"])[0].indices.len(), 2);
    }

    #[test]
    fn settings_that_spoil_the_weights_are_refused() {
        for options in [
            Bm25Options::default().with_avg_len(0.0),
            Bm25Options::default().with_avg_len(f32::NAN),
            Bm25Options::default().with_k(-1.0),
            Bm25Options::default().with_b(1.5),
        ] {
            assert!(Bm25::new(options).is_err());
        }
    }

    #[test]
    fn stopwords_and_long_words_are_dropped_before_stemming() {
        let bm25 = Bm25::new(
            Bm25Options::default()
                .with_stopwords(["The".to_string()])
                .with_token_max_length(8),
        )
        .unwrap();
        let query = &bm25.query_embed(["The runners, running extraordinarily"])[0];
        assert_eq!(query.indices, [token_id("runner"), token_id("run")]);
    }
}
