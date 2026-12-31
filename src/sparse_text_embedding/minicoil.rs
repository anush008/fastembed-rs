//! miniCOIL: a 4-dimensional meaning vector per vocabulary word, weighted like BM25. Words
//! outside its vocabulary fall back to plain BM25 term ids.
// Only `SparseTextEmbedding::try_new` loads the model.
#![cfg_attr(not(feature = "hf-hub"), allow(dead_code))]

use std::collections::{BTreeMap, HashMap, HashSet};

use ndarray::ArrayView1;
use regex::Regex;
use rust_stemmers::{Algorithm, Stemmer};
use tokenizers::Tokenizer;

use crate::{Error, Result, SparseEmbedding};

pub(crate) const WEIGHTS_FILE: &str = "minicoil.triplet.model.npy";
pub(crate) const VOCAB_FILE: &str = "minicoil.triplet.model.vocab";
pub(crate) const STOPWORDS_FILE: &str = "stopwords.txt";

const K: f64 = 1.2;
const B: f64 = 0.75;
const AVG_LEN: f64 = 150.0;
const TOKEN_MAX_LENGTH: usize = 40;
/// Ids of words outside the vocabulary start this many multiples of `GAP` past the last
/// vocabulary id.
const GAP: usize = 32000;
const SPECIAL_TOKENS: [&str; 5] = ["[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"];

pub(crate) struct MiniCoil {
    /// Vocabulary id `i + 1` is `words[i]`; 0 is no word.
    words: Vec<String>,
    vocab: HashMap<String, usize>,
    stem_mapping: HashMap<String, String>,
    stopwords: HashSet<String>,
    /// `[vocabulary id, input_dim, output_dim]`.
    weights: Vec<f32>,
    input_dim: usize,
    output_dim: usize,
    /// The string of each tokenizer id.
    tokens: Vec<Option<String>>,
    stemmer: Stemmer,
    non_word: Regex,
    punctuation: Regex,
}

/// A word of a text: its vocabulary id (`None` outside the vocabulary), how often it occurs, and
/// its encoded meaning.
#[derive(Clone)]
struct Word {
    id: Option<usize>,
    count: usize,
    embedding: Vec<f32>,
}

impl MiniCoil {
    pub(crate) fn new(
        weights: &[u8],
        vocab: &[u8],
        stopwords: &str,
        tokenizer: &Tokenizer,
    ) -> Result<Self> {
        #[derive(serde::Deserialize)]
        struct Vocab {
            vocab: Vec<String>,
            stem_mapping: HashMap<String, String>,
        }
        let Vocab {
            vocab: words,
            stem_mapping,
        } = serde_json::from_slice(vocab)
            .map_err(|e| Error::Other(format!("Failed to parse {VOCAB_FILE}: {e}")))?;
        let (shape, weights) = read_npy_f32(weights)?;
        let [rows, input_dim, output_dim] = shape[..] else {
            return Err(Error::InvalidShape(format!(
                "{WEIGHTS_FILE} must be [words, input, output], got {shape:?}"
            )));
        };
        if rows <= words.len() {
            return Err(Error::InvalidShape(format!(
                "{WEIGHTS_FILE} has {rows} rows for {} words",
                words.len()
            )));
        }

        let mut tokens = vec![None; tokenizer.get_vocab_size(true)];
        for (token, id) in tokenizer.get_vocab(true) {
            if let Some(slot) = tokens.get_mut(id as usize) {
                *slot = Some(token);
            }
        }

        Ok(Self {
            vocab: words
                .iter()
                .enumerate()
                .map(|(i, word)| (word.clone(), i + 1))
                .collect(),
            words,
            stem_mapping,
            stopwords: stopwords.lines().map(String::from).collect(),
            weights,
            input_dim,
            output_dim,
            tokens,
            stemmer: Stemmer::create(Algorithm::English),
            non_word: Regex::new(r"[^\p{L}\p{N}_\s]").expect("valid regex"),
            punctuation: Regex::new(r"^\p{P}$").expect("valid regex"),
        })
    }

    /// The sparse vector of one text, from its token ids and the model's vector for each token.
    /// Documents weigh each word like BM25; queries weigh each word 1.
    pub(crate) fn embed(
        &self,
        token_ids: &[i64],
        hidden: &[ArrayView1<f32>],
        query: bool,
    ) -> Result<SparseEmbedding> {
        let words = self.words_of(token_ids, hidden)?;
        let words = self.clean(words);

        let shift = (((self.words.len() + 1) * self.output_dim) / GAP + 2) * GAP;
        let length: usize = words.iter().map(|(_, word)| word.count).sum();
        let mut vector = OrderedMap::default();
        for (text, word) in words.iter() {
            let tf = if query {
                1.0
            } else {
                let count = word.count as f64;
                count * (K + 1.0) / (count + K * (1.0 - B + B * length as f64 / AVG_LEN))
            };
            match word.id {
                Some(id) => {
                    let embedding: Vec<f64> =
                        word.embedding.iter().map(|&v| f64::from(v)).collect();
                    let norm = embedding.iter().map(|v| v * v).sum::<f64>().sqrt();
                    for (i, value) in embedding.iter().enumerate() {
                        let value = if norm < 1e-8 { *value } else { value / norm };
                        vector.insert(id * self.output_dim + i, value * tf);
                    }
                }
                None => {
                    let hash = i64::from(crate::bm25::murmur3_32(text.as_bytes()).cast_signed());
                    let id = shift + (hash.unsigned_abs() as usize) % (i32::MAX as usize - shift);
                    let value = if query {
                        tf
                    } else {
                        vector.get(&id).copied().unwrap_or(0.0) + tf
                    };
                    vector.insert(id, value);
                }
            }
        }

        let (indices, values) = vector
            .entries
            .into_iter()
            .map(|(id, value)| (id, value as f32))
            .unzip();
        Ok(SparseEmbedding { indices, values })
    }

    /// The words of a text: those in the vocabulary in id order, each with its encoded meaning,
    /// then the others in order of first use.
    fn words_of(
        &self,
        token_ids: &[i64],
        hidden: &[ArrayView1<f32>],
    ) -> Result<OrderedMap<String, Word>> {
        let tokens = token_ids
            .iter()
            .map(|&id| {
                usize::try_from(id)
                    .ok()
                    .and_then(|id| self.tokens.get(id)?.as_deref())
                    .ok_or_else(|| {
                        Error::Tokenization(format!("Token id {id} is not in the vocabulary"))
                    })
            })
            .collect::<Result<Vec<_>>>()?;

        // Each vocabulary id with the sum of its tokens' vectors and their number.
        let mut sums: BTreeMap<usize, (Vec<f32>, usize)> = BTreeMap::new();
        let mut counts: HashMap<usize, usize> = HashMap::new();
        let mut unknown: OrderedMap<String, usize> = OrderedMap::default();
        for (word, positions) in join_word_pieces(&tokens) {
            let id = self.vocab_id(&word);
            for &position in &positions {
                let row = hidden[position];
                if row.len() != self.input_dim {
                    return Err(Error::InvalidShape(format!(
                        "miniCOIL needs token vectors of width {}, got {}",
                        self.input_dim,
                        row.len()
                    )));
                }
                let (sum, n) = sums
                    .entry(id)
                    .or_insert_with(|| (vec![0.0; self.input_dim], 0));
                sum.iter_mut().zip(row).for_each(|(s, v)| *s += v);
                *n += 1;
            }
            if id == 0 {
                let count = unknown.get(&word).copied().unwrap_or(0) + 1;
                unknown.insert(word, count);
            } else {
                *counts.entry(id).or_default() += 1;
            }
        }

        let mut words = OrderedMap::default();
        for (&id, (sum, n)) in sums.iter().filter(|(&id, _)| id > 0) {
            let mean: Vec<f32> = sum.iter().map(|s| s / *n as f32).collect();
            let weights = &self.weights[id * self.input_dim * self.output_dim..]
                [..self.input_dim * self.output_dim];
            let embedding = (0..self.output_dim)
                .map(|o| {
                    mean.iter()
                        .enumerate()
                        .map(|(i, m)| m * weights[i * self.output_dim + o])
                        .sum::<f32>()
                        .tanh()
                })
                .collect();
            words.insert(
                self.words[id - 1].clone(),
                Word {
                    id: Some(id),
                    count: counts[&id],
                    embedding,
                },
            );
        }
        for (word, count) in unknown.entries {
            words.insert(
                word,
                Word {
                    id: None,
                    count,
                    embedding: Vec::new(),
                },
            );
        }
        Ok(words)
    }

    /// The vocabulary id of a word, by itself or by its stem, and 0 for a stopword or a word
    /// outside the vocabulary.
    fn vocab_id(&self, word: &str) -> usize {
        if self.stopwords.contains(word) {
            return 0;
        }
        if let Some(&id) = self.vocab.get(word) {
            return id;
        }
        let by_stem = |stem: &str| {
            self.stem_mapping
                .get(stem)
                .and_then(|word| self.vocab.get(word))
                .copied()
        };
        by_stem(word)
            .or_else(|| by_stem(&self.stemmer.stem(word)))
            .unwrap_or(0)
    }

    /// Words outside the vocabulary become BM25 terms: stemmed, without punctuation, special
    /// tokens, stopwords and words that are too long.
    fn clean(&self, words: OrderedMap<String, Word>) -> OrderedMap<String, Word> {
        let unwanted = |word: &str| {
            self.punctuation.is_match(word)
                || SPECIAL_TOKENS.contains(&word)
                || self.stopwords.contains(word)
        };
        let mut cleaned = OrderedMap::default();
        for (text, word) in words.entries {
            if word.id.is_some() {
                cleaned.insert(text, word);
                continue;
            }
            if unwanted(&text) {
                continue;
            }
            for part in self.non_word.replace_all(&text, " ").split_whitespace() {
                let stem = self.stemmer.stem(part);
                if stem.chars().count() > TOKEN_MAX_LENGTH || unwanted(&stem) {
                    continue;
                }
                match cleaned.get_mut(stem.as_ref()) {
                    Some(existing) => existing.count += word.count,
                    None => cleaned.insert(stem.into_owned(), word.clone()),
                }
            }
        }
        cleaned
    }
}

/// Word pieces joined into words, each with the positions of its pieces.
fn join_word_pieces(tokens: &[&str]) -> Vec<(String, Vec<usize>)> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut positions = Vec::new();
    for (position, token) in tokens.iter().enumerate() {
        match token.strip_prefix("##") {
            Some(piece) => word.push_str(piece),
            None => {
                if !word.is_empty() {
                    words.push((std::mem::take(&mut word), std::mem::take(&mut positions)));
                }
                word = token.to_string();
            }
        }
        positions.push(position);
    }
    if !word.is_empty() {
        words.push((word, positions));
    }
    words
}

/// A map that keeps the order of first insertion, as Python's dict does.
struct OrderedMap<K, V> {
    entries: Vec<(K, V)>,
    index: HashMap<K, usize>,
}

impl<K, V> Default for OrderedMap<K, V> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            index: HashMap::new(),
        }
    }
}

impl<K: std::hash::Hash + Eq + Clone, V> OrderedMap<K, V> {
    /// Replaces the value of a key in its place, or appends it.
    fn insert(&mut self, key: K, value: V) {
        match self.index.get(&key) {
            Some(&i) => self.entries[i].1 = value,
            None => {
                self.index.insert(key.clone(), self.entries.len());
                self.entries.push((key, value));
            }
        }
    }

    fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: std::borrow::Borrow<Q>,
        Q: std::hash::Hash + Eq + ?Sized,
    {
        self.index.get(key).map(|&i| &self.entries[i].1)
    }

    fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: std::borrow::Borrow<Q>,
        Q: std::hash::Hash + Eq + ?Sized,
    {
        self.index.get(key).map(|&i| &mut self.entries[i].1)
    }

    fn iter(&self) -> impl Iterator<Item = &(K, V)> {
        self.entries.iter()
    }
}

/// The shape and values of a little-endian float32 `.npy` array in C order.
fn read_npy_f32(bytes: &[u8]) -> Result<(Vec<usize>, Vec<f32>)> {
    let invalid = |cause: &str| Error::InvalidShape(format!("{WEIGHTS_FILE}: {cause}"));
    let rest = bytes
        .strip_prefix(b"\x93NUMPY")
        .ok_or_else(|| invalid("not an .npy file"))?;
    let (header_len, rest) = match rest {
        [1, _, a, b, rest @ ..] => (usize::from(u16::from_le_bytes([*a, *b])), rest),
        [2 | 3, _, a, b, c, d, rest @ ..] => (u32::from_le_bytes([*a, *b, *c, *d]) as usize, rest),
        _ => return Err(invalid("unknown .npy version")),
    };
    if rest.len() < header_len {
        return Err(invalid("the header is cut off"));
    }
    let (header, data) = rest.split_at(header_len);
    let header = std::str::from_utf8(header).map_err(|_| invalid("the header is not text"))?;
    if !header.contains("'descr': '<f4'") || !header.contains("'fortran_order': False") {
        return Err(invalid("expected little-endian float32 in C order"));
    }
    let shape = header
        .split_once("'shape': (")
        .and_then(|(_, shape)| shape.split_once(')'))
        .ok_or_else(|| invalid("the header has no shape"))?
        .0
        .split(',')
        .map(str::trim)
        .filter(|dim| !dim.is_empty())
        .map(|dim| {
            dim.parse::<usize>()
                .map_err(|_| invalid("the shape is not numeric"))
        })
        .collect::<Result<Vec<_>>>()?;
    let len: usize = shape.iter().product();
    if data.len() != len * 4 {
        return Err(invalid("the data does not match the shape"));
    }
    let values = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Ok((shape, values))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_pieces_join_into_words() {
        let words = join_word_pieces(&["[CLS]", "vector", "##ized", "search", "[SEP]"]);
        let words: Vec<_> = words.iter().map(|(w, p)| (w.as_str(), p.clone())).collect();
        assert_eq!(
            words,
            [
                ("[CLS]", vec![0]),
                ("vectorized", vec![1, 2]),
                ("search", vec![3]),
                ("[SEP]", vec![4]),
            ]
        );
    }

    #[test]
    fn npy_header_and_data_are_read() {
        let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 1), }";
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        bytes.extend((header.len() as u16).to_le_bytes());
        bytes.extend(header.as_bytes());
        bytes.extend([1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()));
        assert_eq!(read_npy_f32(&bytes).unwrap(), (vec![2, 1], vec![1.0, 2.0]));
        assert!(read_npy_f32(&bytes[..bytes.len() - 1]).is_err());
    }
}
