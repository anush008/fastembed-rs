use tokenizers::Tokenizer;

use crate::{
    common::{InputShape, SessionPool},
    init::{HasMaxLength, InitOptionsWithLength},
    models::late_interaction::LateInteractionModel,
};

mod r#impl;

const DEFAULT_BATCH_SIZE: usize = 32;
const DEFAULT_MAX_LENGTH: usize = 512;

impl HasMaxLength for LateInteractionModel {
    const MAX_LENGTH: usize = DEFAULT_MAX_LENGTH;
}

/// Options for initializing a [`LateInteractionTextEmbedding`] model.
pub type LateInteractionInitOptions = InitOptionsWithLength<LateInteractionModel>;

/// A ColBERT model: one vector per token, compared with MaxSim, for multivector search.
pub struct LateInteractionTextEmbedding {
    pub tokenizer: Tokenizer,
    pub(crate) session: SessionPool,
    pub(crate) input_shape: InputShape,
    pub(crate) model: LateInteractionModel,
    pub(crate) mask_token_id: i64,
    pub(crate) pad_token_id: i64,
    /// Punctuation, left out of document vectors.
    pub(crate) skip_ids: Vec<i64>,
}
