use tokenizers::Tokenizer;

use crate::{
    common::SessionPool, init::InitOptions,
    models::late_interaction_multimodal::LateInteractionMultimodalModel,
};

mod r#impl;

/// Options for initializing a [`LateInteractionMultimodalEmbedding`] model.
pub type LateInteractionMultimodalInitOptions = InitOptions<LateInteractionMultimodalModel>;

/// Page images and text queries embedded into the same multivector space, for visual document
/// retrieval: each page image gets one vector per image token, each query one per text token,
/// and [`crate::similarity::max_sim`] scores a query against a page.
///
/// ```no_run
/// # fn main() -> fastembed::Result<()> {
/// use fastembed::{
///     similarity::max_sim, LateInteractionMultimodalEmbedding,
///     LateInteractionMultimodalInitOptions, LateInteractionMultimodalModel,
/// };
///
/// let model = LateInteractionMultimodalEmbedding::try_new(
///     LateInteractionMultimodalInitOptions::new(LateInteractionMultimodalModel::ColModernVBert),
/// )?;
/// let pages = model.embed_images(["invoice.png", "report-page-3.png"], None)?;
/// let query = &model.embed_text(["total amount due"], None)?[0];
/// let scores: Vec<f32> = pages.iter().map(|page| max_sim(query, page)).collect();
/// # Ok(())
/// # }
/// ```
pub struct LateInteractionMultimodalEmbedding {
    tokenizer: Tokenizer,
    session: SessionPool,
    model: LateInteractionMultimodalModel,
}
