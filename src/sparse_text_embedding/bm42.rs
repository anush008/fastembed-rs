//! BM42: BM25 with each word weighted by the attention the `[CLS]` token pays to it, in place of
//! its count. Meant for a Qdrant sparse index with the IDF modifier.
// Only `SparseTextEmbedding::try_new` loads the model.
#![cfg_attr(not(feature = "hf-hub"), allow(dead_code))]

use std::collections::{HashMap, HashSet};

use rust_stemmers::{Algorithm, Stemmer};
use tokenizers::Tokenizer;

use crate::bm25::murmur3_32;
use crate::{Error, Result, SparseEmbedding};

pub(crate) const STOPWORDS_FILE: &str = "stopwords.txt";
pub(crate) const OUTPUT_NAME: &str = "attention_6";
/// How much a word's attention weight counts against its IDF. 0.5 is the value Qdrant tuned.
const ALPHA: f64 = 0.5;

pub(crate) struct Bm42 {
    /// The string of each tokenizer id, `None` for special tokens.
    tokens: Vec<Option<String>>,
    stopwords: HashSet<String>,
    stemmer: Stemmer,
}

impl Bm42 {
    pub(crate) fn new(stopwords: &str, tokenizer: &Tokenizer) -> Self {
        let special: HashSet<u32> = tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .filter(|(_, token)| token.special)
            .map(|(id, _)| id)
            .collect();
        let mut tokens = vec![None; tokenizer.get_vocab_size(true)];
        for (token, id) in tokenizer.get_vocab(true) {
            if !special.contains(&id) {
                tokens[id as usize] = Some(token);
            }
        }
        Self {
            tokens,
            stopwords: stopwords.lines().map(String::from).collect(),
            stemmer: Stemmer::create(Algorithm::English),
        }
    }

    /// A document's vector, from its token ids and the attention each token gets.
    pub(crate) fn embed(&self, token_ids: &[i64], attention: &[f32]) -> Result<SparseEmbedding> {
        let mut weights: Vec<(String, f64)> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        for (word, positions) in self.words(token_ids)? {
            let weight = positions
                .iter()
                .map(|&i| f64::from(attention[i]))
                .sum::<f64>();
            match index.get(&word) {
                Some(&i) => weights[i].1 = weights[i].1.max(weight),
                None => {
                    index.insert(word.clone(), weights.len());
                    weights.push((word, weight));
                }
            }
        }
        Ok(hashed(weights.into_iter().map(|(word, weight)| {
            (word, weight.ln_1p().powf(ALPHA) as f32)
        })))
    }

    /// A query's vector: each of its words weighs 1, and the model isn't run.
    pub(crate) fn embed_query(&self, token_ids: &[i64]) -> Result<SparseEmbedding> {
        Ok(hashed(
            self.words(token_ids)?
                .into_iter()
                .map(|(word, _)| (word, 1.0)),
        ))
    }

    /// The stemmed words of a text, each with the positions of its tokens, without special
    /// tokens, stopwords and punctuation.
    fn words(&self, token_ids: &[i64]) -> Result<Vec<(String, Vec<usize>)>> {
        let mut words: Vec<(String, Vec<usize>)> = Vec::new();
        for (position, &id) in token_ids.iter().enumerate() {
            let token = usize::try_from(id)
                .ok()
                .and_then(|id| self.tokens.get(id))
                .ok_or_else(|| {
                    Error::Tokenization(format!("Token id {id} is not in the vocabulary"))
                })?;
            let Some(token) = token else { continue };
            match (token.strip_prefix("##"), words.last_mut()) {
                (Some(piece), Some((word, positions))) => {
                    word.push_str(piece);
                    positions.push(position);
                }
                (Some(piece), None) => words.push((piece.to_string(), vec![position])),
                (None, _) => words.push((token.clone(), vec![position])),
            }
        }
        Ok(words
            .into_iter()
            .filter(|(word, _)| {
                !self.stopwords.contains(word)
                    && !(word.len() == 1 && word.as_bytes()[0].is_ascii_punctuation())
            })
            .map(|(word, positions)| (self.stemmer.stem(&word).into_owned(), positions))
            .collect())
    }
}

/// Words to indices by their MurmurHash3. A word that hashes to an index seen before takes the
/// earlier place, as Python's dict does.
fn hashed(words: impl Iterator<Item = (String, f32)>) -> SparseEmbedding {
    let mut embedding = SparseEmbedding::default();
    let mut index: HashMap<usize, usize> = HashMap::new();
    for (word, value) in words {
        let id = murmur3_32(word.as_bytes()).cast_signed().unsigned_abs() as usize;
        match index.get(&id) {
            Some(&i) => embedding.values[i] = value,
            None => {
                index.insert(id, embedding.indices.len());
                embedding.indices.push(id);
                embedding.values.push(value);
            }
        }
    }
    embedding
}
