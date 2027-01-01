use std::{collections::BTreeMap, io::Cursor, path::Path};

use image::{imageops::FilterType, DynamicImage, GenericImageView};
use ndarray::{s, Array2, Array5, ArrayView3};
use ort::value::Value;

use crate::{
    common::{decode_image, encode_unpadded, Error, Result},
    common::{init_session_builder, load_tokenizer_hf_hub, pull_from_hf},
    image_embedding::utils::default_resize,
    models::late_interaction_multimodal::{models_list, LateInteractionMultimodalModel},
    Embedding, ModelInfo,
};

use super::LateInteractionMultimodalEmbedding;
#[cfg(feature = "hf-hub")]
use super::LateInteractionMultimodalInitOptions;

/// The CHW pixels of one tile.
type Tile = Vec<f32>;
/// The rows and columns of tiles an image is split into.
type Grid = (usize, usize);

const DEFAULT_TEXT_BATCH_SIZE: usize = 32;
/// Each image is up to 17 tiles, so a batch grows quickly, and on a CPU a larger one is not
/// faster.
const DEFAULT_IMAGE_BATCH_SIZE: usize = 2;

/// The settings of Qdrant/colmodernvbert's processor: an image is resized so its longest edge is
/// `LONGEST_EDGE`, split into `TILE` x `TILE` tiles plus the whole image at that size, and each
/// tile takes `IMAGE_SEQ_LEN` tokens.
const LONGEST_EDGE: u32 = 2048;
const TILE: u32 = 512;
const IMAGE_SEQ_LEN: usize = 64;
const MAX_LENGTH: usize = 8192;

/// colpali-engine appends this token ten times to each query.
const QUERY_AUGMENTATION: &str = "<end_of_utterance>";

impl LateInteractionMultimodalEmbedding {
    /// Downloads the model, if it is not in the cache, and loads it.
    pub fn try_new(options: LateInteractionMultimodalInitOptions) -> Result<Self> {
        let LateInteractionMultimodalInitOptions {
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
        let model_info = Self::get_model_info(&model_name);
        let model_path =
            model_repo
                .get(&model_info.model_file)
                .map_err(|e| Error::ModelRetrieval {
                    file: model_info.model_file.clone(),
                    source: Box::new(e),
                })?;

        let mut session_builder = init_session_builder(
            environment,
            execution_providers,
            intra_threads,
            session_config,
            auto_device,
            sessions,
        )?;
        let session = crate::common::SessionPool::build(sessions, || {
            Ok(session_builder.commit_from_file(&model_path)?)
        })?;
        let tokenizer = load_tokenizer_hf_hub(model_repo, MAX_LENGTH)?;

        Ok(Self {
            tokenizer,
            session,
            model: model_name,
        })
    }

    pub fn list_supported_models() -> Vec<ModelInfo<LateInteractionMultimodalModel>> {
        models_list()
    }

    pub fn get_model_info(
        model: &LateInteractionMultimodalModel,
    ) -> ModelInfo<LateInteractionMultimodalModel> {
        models_list()
            .into_iter()
            .find(|m| &m.model == model)
            .expect("Model not found in supported models list. This is a bug - please report it.")
    }

    pub fn model(&self) -> &LateInteractionMultimodalModel {
        &self.model
    }

    /// One vector per token of each query.
    ///
    /// `batch_size` defaults to 32.
    pub fn embed_text<S: AsRef<str>>(
        &self,
        queries: impl AsRef<[S]>,
        batch_size: Option<usize>,
    ) -> Result<Vec<Vec<Embedding>>> {
        let batch_size = check_batch_size(batch_size, DEFAULT_TEXT_BATCH_SIZE)?;
        let augmented: Vec<String> = queries
            .as_ref()
            .iter()
            .map(|query| query.as_ref().to_owned() + &QUERY_AUGMENTATION.repeat(10))
            .collect();
        let encodings = encode_unpadded(
            &self.tokenizer,
            augmented.iter().map(String::as_str).collect::<Vec<_>>(),
        )?;

        // Queries of the same length run together, so none is padded.
        let mut by_length: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (row, encoding) in encodings.iter().enumerate() {
            by_length.entry(encoding.len()).or_default().push(row);
        }
        // One blank tile for the whole batch: the model skips blank tiles.
        let blank = Array5::<f32>::zeros((1, 1, 3, TILE as usize, TILE as usize));
        let mut output = vec![Vec::new(); encodings.len()];
        for (length, rows) in by_length {
            for rows in rows.chunks(batch_size) {
                let mut input_ids = Array2::<i64>::zeros((rows.len(), length));
                for (i, &row) in rows.iter().enumerate() {
                    for (j, &id) in encodings[row].ids().iter().enumerate() {
                        input_ids[[i, j]] = i64::from(id);
                    }
                }
                let vectors = self.run(input_ids, blank.clone())?;
                for (&row, vectors) in rows.iter().zip(vectors) {
                    output[row] = vectors;
                }
            }
        }
        Ok(output)
    }

    /// One vector per image token of each image file.
    ///
    /// `batch_size` defaults to 2.
    pub fn embed_images<P: AsRef<Path>>(
        &self,
        paths: impl AsRef<[P]>,
        batch_size: Option<usize>,
    ) -> Result<Vec<Vec<Embedding>>> {
        self.embed_with(paths.as_ref(), batch_size, |path| {
            let path = path.as_ref();
            let reader = image::ImageReader::open(path)
                .map_err(|err| crate::common::read_error(path, err))?;
            decode_image(path, reader)
                .map_err(|err| Error::ImageDecode(format!("{}: {err}", path.display())))
        })
    }

    /// One vector per image token of each encoded image, such as the bytes of a PNG file.
    ///
    /// `batch_size` defaults to 2.
    pub fn embed_image_bytes(
        &self,
        images: &[&[u8]],
        batch_size: Option<usize>,
    ) -> Result<Vec<Vec<Embedding>>> {
        self.embed_with(images, batch_size, |bytes| {
            crate::common::decode_upright(
                image::ImageReader::new(Cursor::new(bytes)).with_guessed_format()?,
            )
            .map_err(|err| Error::ImageDecode(err.to_string()))
        })
    }

    /// One vector per image token of each decoded image, such as a rendered PDF page.
    ///
    /// `batch_size` defaults to 2.
    pub fn embed_decoded_images(
        &self,
        images: &[DynamicImage],
        batch_size: Option<usize>,
    ) -> Result<Vec<Vec<Embedding>>> {
        self.embed_with(images, batch_size, |image| Ok(image.clone()))
    }

    /// Images split into the same grid of tiles run together, so none is padded.
    fn embed_with<T>(
        &self,
        images: &[T],
        batch_size: Option<usize>,
        decode: impl Fn(&T) -> Result<DynamicImage>,
    ) -> Result<Vec<Vec<Embedding>>> {
        let batch_size = check_batch_size(batch_size, DEFAULT_IMAGE_BATCH_SIZE)?;
        let mut output = vec![Vec::new(); images.len()];
        let mut pending: BTreeMap<Grid, Vec<(usize, Vec<Tile>)>> = BTreeMap::new();
        for (row, image) in images.iter().enumerate() {
            let (grid, tiles) = split_into_tiles(&decode(image)?)?;
            let group = pending.entry(grid).or_default();
            group.push((row, tiles));
            if group.len() == batch_size {
                let group = std::mem::take(group);
                self.embed_tiles(grid, group, &mut output)?;
            }
        }
        for (grid, group) in pending {
            if !group.is_empty() {
                self.embed_tiles(grid, group, &mut output)?;
            }
        }
        Ok(output)
    }

    fn embed_tiles(
        &self,
        (rows, cols): Grid,
        group: Vec<(usize, Vec<Tile>)>,
        output: &mut [Vec<Embedding>],
    ) -> Result<()> {
        let prompt = image_prompt(rows, cols);
        let ids = encode_unpadded(&self.tokenizer, vec![prompt.as_str()])?;
        let ids: Vec<i64> = ids[0].ids().iter().map(|&id| i64::from(id)).collect();
        let input_ids = Array2::from_shape_fn((group.len(), ids.len()), |(_, j)| ids[j]);

        let tiles = group[0].1.len();
        let side = TILE as usize;
        let mut pixel_values = Array5::<f32>::zeros((group.len(), tiles, 3, side, side));
        for (i, (_, image_tiles)) in group.iter().enumerate() {
            for (j, tile) in image_tiles.iter().enumerate() {
                pixel_values
                    .slice_mut(s![i, j, .., .., ..])
                    .as_slice_mut()
                    .expect("a freshly allocated array is contiguous")
                    .copy_from_slice(tile);
            }
        }
        for ((row, _), vectors) in group.iter().zip(self.run(input_ids, pixel_values)?) {
            output[*row] = vectors;
        }
        Ok(())
    }

    /// Runs one batch of equal-length rows, and returns the vectors of each row.
    fn run(
        &self,
        input_ids: Array2<i64>,
        pixel_values: Array5<f32>,
    ) -> Result<Vec<Vec<Embedding>>> {
        let (rows, tokens) = input_ids.dim();
        let attention_mask = Array2::<i64>::ones((rows, tokens));
        let value = |e: ort::Error| Error::OrtSession(e.to_string());
        let inputs = ort::inputs![
            "input_ids" => Value::from_array(input_ids).map_err(value)?,
            "attention_mask" => Value::from_array(attention_mask).map_err(value)?,
            "pixel_values" => Value::from_array(pixel_values).map_err(value)?,
        ];
        let mut session = self.session.get();
        let outputs = session
            .run(inputs)
            .map_err(|e| Error::OrtSession(e.to_string()))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::TensorExtraction(e.to_string()))?;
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
        Ok(view
            .outer_iter()
            .map(|row| row.outer_iter().map(|vector| vector.to_vec()).collect())
            .collect())
    }
}

fn check_batch_size(batch_size: Option<usize>, default: usize) -> Result<usize> {
    match batch_size.unwrap_or(default) {
        0 => Err(Error::InvalidArgument(
            "batch_size must be greater than 0".into(),
        )),
        batch_size => Ok(batch_size),
    }
}

/// The Idefics3 processing of colmodernvbert: the longest edge resized to 2048 px, both edges
/// then resized up to multiples of 512 px and cut into a grid of 512 px tiles, followed by the
/// whole image at 512 x 512. Returns the grid and the normalized CHW pixels of each tile.
fn split_into_tiles(image: &DynamicImage) -> Result<(Grid, Vec<Tile>)> {
    let resize = |image: DynamicImage, width: u32, height: u32| {
        default_resize(image, width, height, FilterType::Lanczos3)
    };
    let image = DynamicImage::ImageRgb8(image.to_rgb8());

    let (width, height) = image.dimensions();
    if width == 0 || height == 0 {
        return Err(Error::ImageTransform(format!(
            "A {width}x{height} image has no pixels"
        )));
    }
    let aspect = f64::from(width) / f64::from(height);
    let (width, height) = if width >= height {
        (LONGEST_EDGE, (f64::from(LONGEST_EDGE) / aspect) as u32)
    } else {
        ((f64::from(LONGEST_EDGE) * aspect) as u32, LONGEST_EDGE)
    };
    let even = |edge: u32| (edge + edge % 2).max(1);
    let image = resize(image, even(width), even(height))?;

    let (width, height) = image.dimensions();
    let aspect = f64::from(width) / f64::from(height);
    let up = |edge: u32| edge.div_ceil(TILE) * TILE;
    let (width, height) = if width >= height {
        let width = up(width);
        (width, up((f64::from(width) / aspect) as u32))
    } else {
        let height = up(height);
        (up((f64::from(height) * aspect) as u32), height)
    };
    let image = resize(image, width, height)?;

    let (rows, cols) = (height / TILE, width / TILE);
    let mut tiles = Vec::with_capacity((rows * cols + 1) as usize);
    for row in 0..rows {
        for col in 0..cols {
            tiles.push(pixels(&image.crop_imm(col * TILE, row * TILE, TILE, TILE)));
        }
    }
    tiles.push(pixels(&resize(image, TILE, TILE)?));
    Ok(((rows as usize, cols as usize), tiles))
}

/// CHW pixels scaled to [-1, 1].
fn pixels(image: &DynamicImage) -> Tile {
    let image = image.to_rgb8();
    let plane = (image.width() * image.height()) as usize;
    let mut out = vec![0.0; 3 * plane];
    for (i, pixel) in image.pixels().enumerate() {
        for (c, &value) in pixel.0.iter().enumerate() {
            out[c * plane + i] = (f32::from(value) * (1.0 / 255.0) - 0.5) / 0.5;
        }
    }
    out
}

/// The text around the image tokens, as the Idefics3 processor builds it.
fn image_prompt(rows: usize, cols: usize) -> String {
    let image_tokens = "<image>".repeat(IMAGE_SEQ_LEN);
    let mut prompt = String::from("<|begin_of_text|>User:");
    for row in 1..=rows {
        for col in 1..=cols {
            prompt.push_str(&format!(
                "<fake_token_around_image><row_{row}_col_{col}>{image_tokens}"
            ));
        }
        prompt.push('\n');
    }
    prompt.push_str(&format!(
        "\n<fake_token_around_image><global-img>{image_tokens}<fake_token_around_image>"
    ));
    prompt.push_str("Describe the image.<end_of_utterance>\nAssistant:");
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_are_split_into_512_px_tiles_after_the_long_edge_is_2048_px() {
        for ((width, height), grid) in [
            ((400, 306), (4, 4)),
            ((100, 400), (4, 1)),
            ((3000, 700), (1, 4)),
            ((20, 20), (4, 4)),
        ] {
            let image = DynamicImage::new_rgb8(width, height);
            let (actual, tiles) = split_into_tiles(&image).unwrap();
            assert_eq!(actual, grid, "{width}x{height}");
            assert_eq!(tiles.len(), grid.0 * grid.1 + 1);
            assert!(tiles.iter().all(|tile| tile.len() == 3 * 512 * 512));
            assert!(tiles[0].iter().all(|&value| value == -1.0));
        }
        assert!(split_into_tiles(&DynamicImage::new_rgb8(0, 5)).is_err());
    }
}
