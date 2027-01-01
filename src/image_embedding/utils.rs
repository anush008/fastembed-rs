use crate::common::{Error, Result};
use image::{imageops::FilterType, DynamicImage, GenericImageView, ImageBuffer, Pixel};
use ndarray::{Array, Array3};
use std::ops::{Div, Sub};
#[cfg(feature = "hf-hub")]
use std::{fs::read_to_string, path::Path};

pub enum TransformData {
    Image(DynamicImage),
    NdArray(Array3<f32>),
}

impl TransformData {
    pub fn image(self) -> Result<DynamicImage> {
        match self {
            TransformData::Image(img) => Ok(img),
            _ => Err(Error::ImageTransform("TransformData convert error".into())),
        }
    }

    pub fn array(self) -> Result<Array3<f32>> {
        match self {
            TransformData::NdArray(array) => Ok(array),
            _ => Err(Error::ImageTransform("TransformData convert error".into())),
        }
    }
}

pub(crate) type ResizeFn =
    dyn Fn(DynamicImage, u32, u32, FilterType) -> Result<DynamicImage> + Send + Sync;

/// The `image` decoders allow 512 MiB for one decoded image, and each buffer of a resize keeps
/// that limit. An image that is a few pixels wide and thousands of pixels tall resizes to
/// gigabytes.
const MAX_RESIZE_BUFFER_BYTES: u64 = 512 * 1024 * 1024;

pub(crate) fn default_resize(
    image: DynamicImage,
    width: u32,
    height: u32,
    filter: FilterType,
) -> Result<DynamicImage> {
    // `resize_exact` allocates an RGBA f32 image of the source width and the new height, and
    // then the result.
    let bytes = |width: u32, height: u32, per_pixel: u64| {
        u64::from(width)
            .saturating_mul(u64::from(height))
            .saturating_mul(per_pixel)
    };
    let buffers = [
        bytes(image.width(), height, 16),
        bytes(width, height, u64::from(image.color().bytes_per_pixel())),
    ];
    if buffers.iter().any(|&size| size > MAX_RESIZE_BUFFER_BYTES) {
        return Err(Error::ImageTransform(format!(
            "The resize of a {}x{} image to {width}x{height} needs a buffer above 512 MiB",
            image.width(),
            image.height()
        )));
    }
    Ok(image.resize_exact(width, height, filter))
}

/// Like Pillow's `reducing_gap`: an image at least four times the target size is first shrunk by
/// averaging blocks of pixels, so the filter runs on a smaller image that is still at least twice
/// the target. On a phone photo this cuts the resize time by a factor of ten.
fn reduce_then_resize(
    image: DynamicImage,
    width: u32,
    height: u32,
    filter: FilterType,
) -> Result<DynamicImage> {
    let factor = (image.width() / width.max(1).saturating_mul(2))
        .min(image.height() / height.max(1).saturating_mul(2));
    let reduced = (factor >= 2 && filter != FilterType::Nearest)
        .then(|| reduce(&image, factor))
        .flatten();
    default_resize(reduced.unwrap_or(image), width, height, filter)
}

/// Averages each `factor` x `factor` block into one pixel. The pixels left over, fewer than
/// `factor` on each axis, are cropped evenly from both sides. Returns `None` for images that
/// aren't 8 bits per channel.
fn reduce(image: &DynamicImage, factor: u32) -> Option<DynamicImage> {
    fn blocks<P: Pixel<Subpixel = u8>>(
        image: &ImageBuffer<P, Vec<u8>>,
        factor: u32,
    ) -> Option<ImageBuffer<P, Vec<u8>>> {
        let channels = usize::from(P::CHANNEL_COUNT);
        let (width, height) = (image.width() / factor, image.height() / factor);
        let (left, top) = (image.width() % factor / 2, image.height() % factor / 2);
        let factor = factor as usize;
        let row_len = image.width() as usize * channels;
        let count = (factor * factor) as u64;
        let mut out = Vec::with_capacity(width as usize * height as usize * channels);
        let mut sums = vec![0u64; width as usize * channels];
        let rows = &image.as_raw()[top as usize * row_len..];
        for rows in rows.chunks_exact(row_len * factor).take(height as usize) {
            sums.fill(0);
            for row in rows.chunks_exact(row_len) {
                let row = &row[left as usize * channels..];
                for (sum, block) in sums
                    .chunks_exact_mut(channels)
                    .zip(row.chunks_exact(factor * channels))
                {
                    for pixel in block.chunks_exact(channels) {
                        for (sum, &value) in sum.iter_mut().zip(pixel) {
                            *sum += u64::from(value);
                        }
                    }
                }
            }
            out.extend(sums.iter().map(|&sum| ((sum + count / 2) / count) as u8));
        }
        ImageBuffer::from_raw(width, height, out)
    }
    Some(match image {
        DynamicImage::ImageRgb8(image) => blocks(image, factor)?.into(),
        DynamicImage::ImageRgba8(image) => blocks(image, factor)?.into(),
        DynamicImage::ImageLuma8(image) => blocks(image, factor)?.into(),
        DynamicImage::ImageLumaA8(image) => blocks(image, factor)?.into(),
        _ => return None,
    })
}

pub trait Transform: Send + Sync {
    fn transform(&self, data: TransformData) -> Result<TransformData> {
        self.transform_with_resize(data, &reduce_then_resize)
    }

    fn transform_with_resize(
        &self,
        data: TransformData,
        resize: &ResizeFn,
    ) -> Result<TransformData>;
}

struct ConvertToRGB;

impl Transform for ConvertToRGB {
    fn transform_with_resize(&self, data: TransformData, _: &ResizeFn) -> Result<TransformData> {
        let image = data.image()?;
        let image = image.into_rgb8().into();
        Ok(TransformData::Image(image))
    }
}

/// Jina CLIP's padding: an edge longer than `size` is center cropped, with the offset rounded half
/// to even as torchvision does, and the image is pasted at the top left of a `size` square of
/// `fill`.
struct PadToSquare {
    size: u32,
    fill: u8,
}

impl Transform for PadToSquare {
    fn transform_with_resize(&self, data: TransformData, _: &ResizeFn) -> Result<TransformData> {
        let image = data.image()?.into_rgb8();
        let (width, height) = image.dimensions();
        let offset = |edge: u32| match edge > self.size {
            true => (f64::from(edge - self.size) / 2.0).round_ties_even() as u32,
            false => 0,
        };
        let crop = image::imageops::crop_imm(
            &image,
            offset(width),
            offset(height),
            width.min(self.size),
            height.min(self.size),
        )
        .to_image();
        let mut square =
            image::RgbImage::from_pixel(self.size, self.size, image::Rgb([self.fill; 3]));
        image::imageops::replace(&mut square, &crop, 0, 0);
        Ok(TransformData::Image(square.into()))
    }
}

/// The `size` entry of a `preprocessor_config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeSize {
    ShortestEdge(u32),
    Exact { width: u32, height: u32 },
}

pub struct Resize {
    pub size: ResizeSize,
    pub resample: FilterType,
}

impl Resize {
    fn target_dimensions(&self, width: u32, height: u32) -> (u32, u32) {
        match self.size {
            ResizeSize::Exact { width, height } => (width, height),
            ResizeSize::ShortestEdge(edge) => {
                let (short, long) = if width <= height {
                    (width, height)
                } else {
                    (height, width)
                };
                if short == edge {
                    return (width, height);
                }
                let scaled_long = ((edge as f64 * long as f64) / short as f64) as u32;
                if width <= height {
                    (edge, scaled_long.max(1))
                } else {
                    (scaled_long.max(1), edge)
                }
            }
        }
    }
}

impl Transform for Resize {
    fn transform_with_resize(
        &self,
        data: TransformData,
        resize: &ResizeFn,
    ) -> Result<TransformData> {
        let image = data.image()?;
        let (width, height) = image.dimensions();
        let (new_width, new_height) = self.target_dimensions(width, height);
        if (new_width, new_height) == (width, height) {
            return Ok(TransformData::Image(image));
        }
        let image = resize(image, new_width, new_height, self.resample)?;
        Ok(TransformData::Image(image))
    }
}

pub struct CenterCrop {
    pub size: (u32, u32),
}

impl Transform for CenterCrop {
    fn transform_with_resize(&self, data: TransformData, _: &ResizeFn) -> Result<TransformData> {
        let mut image = data.image()?;
        let (mut origin_width, mut origin_height) = image.dimensions();
        let (crop_width, crop_height) = self.size;
        if origin_width >= crop_width && origin_height >= crop_height {
            // cropped area is within image boundaries
            let x = (origin_width - crop_width) / 2;
            let y = (origin_height - crop_height) / 2;
            let image = image.crop_imm(x, y, crop_width, crop_height);
            Ok(TransformData::Image(image))
        } else {
            if origin_width > crop_width || origin_height > crop_height {
                let (new_width, new_height) =
                    (origin_width.min(crop_width), origin_height.min(crop_height));
                let (x, y) = if origin_width > crop_width {
                    ((origin_width - crop_width) / 2, 0)
                } else {
                    (0, (origin_height - crop_height) / 2)
                };
                image = image.crop_imm(x, y, new_width, new_height);
                (origin_width, origin_height) = image.dimensions();
            }
            let mut pixels_array =
                Array3::zeros((3usize, crop_height as usize, crop_width as usize));
            // transformers puts `ceil(padding / 2)` before the image.
            let offset_x = (crop_width - origin_width).div_ceil(2);
            let offset_y = (crop_height - origin_height).div_ceil(2);
            // HWC -> CHW
            for (x, y, pixel) in image.to_rgb8().enumerate_pixels() {
                pixels_array[[0, (y + offset_y) as usize, (x + offset_x) as usize]] =
                    pixel[0] as f32;
                pixels_array[[1, (y + offset_y) as usize, (x + offset_x) as usize]] =
                    pixel[1] as f32;
                pixels_array[[2, (y + offset_y) as usize, (x + offset_x) as usize]] =
                    pixel[2] as f32;
            }
            Ok(TransformData::NdArray(pixels_array))
        }
    }
}

struct PILToNDarray;

impl Transform for PILToNDarray {
    fn transform_with_resize(&self, data: TransformData, _: &ResizeFn) -> Result<TransformData> {
        match data {
            TransformData::Image(image) => {
                let image = image.to_rgb8();
                let (width, height) = image.dimensions();
                // HWC -> CHW
                let mut pixels_array = Array3::zeros((3usize, height as usize, width as usize));
                for (x, y, pixel) in image.enumerate_pixels() {
                    pixels_array[[0, y as usize, x as usize]] = pixel[0] as f32;
                    pixels_array[[1, y as usize, x as usize]] = pixel[1] as f32;
                    pixels_array[[2, y as usize, x as usize]] = pixel[2] as f32;
                }
                Ok(TransformData::NdArray(pixels_array))
            }
            ndarray => Ok(ndarray),
        }
    }
}

pub struct Rescale {
    pub scale: f32,
}

impl Transform for Rescale {
    fn transform_with_resize(&self, data: TransformData, _: &ResizeFn) -> Result<TransformData> {
        let array = data.array()?;
        let array = array * self.scale;
        Ok(TransformData::NdArray(array))
    }
}

pub struct Normalize {
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

impl Transform for Normalize {
    fn transform_with_resize(&self, data: TransformData, _: &ResizeFn) -> Result<TransformData> {
        let array = data.array()?;
        let mean = Array::from_vec(self.mean.clone())
            .into_shape_with_order((3, 1, 1))
            .map_err(|e| Error::InvalidShape(format!("Failed to reshape mean array: {e}")))?;
        let std = Array::from_vec(self.std.clone())
            .into_shape_with_order((3, 1, 1))
            .map_err(|e| Error::InvalidShape(format!("Failed to reshape std array: {e}")))?;

        let shape = array.shape().to_vec();
        match shape.as_slice() {
            [c, h, w] => {
                let mean_broadcast = mean.broadcast((*c, *h, *w)).ok_or_else(|| {
                    Error::InvalidShape(format!(
                        "Failed to broadcast mean array to shape {:?}",
                        (*c, *h, *w)
                    ))
                })?;
                let std_broadcast = std.broadcast((*c, *h, *w)).ok_or_else(|| {
                    Error::InvalidShape(format!(
                        "Failed to broadcast std array to shape {:?}",
                        (*c, *h, *w)
                    ))
                })?;
                let array_normalized = array.sub(mean_broadcast).div(std_broadcast);
                Ok(TransformData::NdArray(array_normalized))
            }
            _ => Err(Error::ImageTransform(
                "Transformer convert error. Normalize operator got error shape.".into(),
            )),
        }
    }
}

pub struct Compose {
    transforms: Vec<Box<dyn Transform>>,
}

impl Compose {
    fn new(transforms: Vec<Box<dyn Transform>>) -> Self {
        Self { transforms }
    }

    #[cfg(feature = "hf-hub")]
    pub fn from_file<P: AsRef<Path>>(file: P) -> Result<Self> {
        let content = read_to_string(file)?;
        let config = serde_json::from_str(&content)
            .map_err(|e| Error::PreprocessorConfig(format!("Invalid preprocessor JSON: {e}")))?;
        load_preprocessor(config)
    }

    pub fn from_bytes<P: AsRef<[u8]>>(bytes: P) -> Result<Compose> {
        let config = serde_json::from_slice(bytes.as_ref())
            .map_err(|e| Error::PreprocessorConfig(format!("Invalid preprocessor JSON: {e}")))?;
        load_preprocessor(config)
    }

    pub(crate) fn preprocess_image(&self, image: DynamicImage) -> Result<Array3<f32>> {
        self.transform(TransformData::Image(image))?.array()
    }

    pub(crate) fn preprocess_image_with_resize(
        &self,
        image: DynamicImage,
        resize: &ResizeFn,
    ) -> Result<Array3<f32>> {
        self.transform_with_resize(TransformData::Image(image), resize)?
            .array()
    }
}

impl Transform for Compose {
    fn transform_with_resize(
        &self,
        mut image: TransformData,
        resize: &ResizeFn,
    ) -> Result<TransformData> {
        for transform in &self.transforms {
            image = transform.transform_with_resize(image, resize)?;
        }
        Ok(image)
    }
}

fn load_preprocessor(config: serde_json::Value) -> Result<Compose> {
    let mut transformers: Vec<Box<dyn Transform>> = vec![];
    transformers.push(Box::new(ConvertToRGB));

    let mode = config["image_processor_type"]
        .as_str()
        .unwrap_or("CLIPImageProcessor");
    match mode {
        "CLIPImageProcessor"
        | "CLIPFeatureExtractor"
        | "BitImageProcessor"
        | "SiglipImageProcessor" => {
            if config["do_resize"].as_bool().unwrap_or(false) {
                transformers.push(Box::new(Resize {
                    size: parse_resize_size(&config["size"])?,
                    resample: parse_resample(&config["resample"]),
                }));
            }

            if config["do_center_crop"].as_bool().unwrap_or(false) {
                transformers.push(Box::new(CenterCrop {
                    size: parse_crop_size(&config["crop_size"])?,
                }));
            }
        }
        "ConvNextImageProcessor" | "ConvNextFeatureExtractor" => {
            let shortest_edge = config["size"]["shortest_edge"].as_u64().ok_or_else(|| {
                Error::PreprocessorConfig(
                    "Size dictionary must contain 'shortest_edge' key.".into(),
                )
            })? as u32;
            let crop_pct = config["crop_pct"].as_f64().unwrap_or(0.875);
            if shortest_edge < 384 {
                let resize_shortest_edge = shortest_edge as f64 / crop_pct;
                transformers.push(Box::new(Resize {
                    size: ResizeSize::ShortestEdge(resize_shortest_edge as u32),
                    resample: parse_resample(&config["resample"]),
                }));
                transformers.push(Box::new(CenterCrop {
                    size: (shortest_edge, shortest_edge),
                }))
            } else {
                transformers.push(Box::new(Resize {
                    size: ResizeSize::Exact {
                        width: shortest_edge,
                        height: shortest_edge,
                    },
                    resample: parse_resample(&config["resample"]),
                }));
            }
        }
        "JinaCLIPImageProcessor" => {
            let size = config["size"].as_u64().ok_or_else(|| {
                Error::PreprocessorConfig("size must be a number of pixels".into())
            })? as u32;
            let resample = match config["interpolation"].as_str() {
                Some("nearest") => FilterType::Nearest,
                Some("bilinear") => FilterType::Triangle,
                Some("lanczos") => FilterType::Lanczos3,
                _ => FilterType::CatmullRom,
            };
            transformers.push(Box::new(Resize {
                size: ResizeSize::ShortestEdge(size),
                resample,
            }));
            let fill = config["fill_color"].as_u64().unwrap_or(0).min(255) as u8;
            transformers.push(Box::new(PadToSquare { size, fill }));
        }
        mode => {
            return Err(Error::PreprocessorConfig(format!(
                "Preprocessor {mode} is not supported"
            )));
        }
    }

    transformers.push(Box::new(PILToNDarray));

    if config["do_rescale"].as_bool().unwrap_or(true) {
        let rescale_factor = config["rescale_factor"].as_f64().unwrap_or(1.0f64 / 255.0);
        transformers.push(Box::new(Rescale {
            scale: rescale_factor as f32,
        }));
    }

    // Jina CLIP names them `mean` and `std`, and has no `do_normalize`.
    let keys = match config["do_normalize"].as_bool() {
        Some(true) => Some(("image_mean", "image_std")),
        None if config["mean"].is_array() => Some(("mean", "std")),
        _ => None,
    };
    if let Some((mean_key, std_key)) = keys {
        let floats = |key: &str| {
            config[key]
                .as_array()
                .ok_or_else(|| Error::PreprocessorConfig(format!("{key} must be contained")))?
                .iter()
                .map(|value| {
                    value
                        .as_f64()
                        .map(|num| num as f32)
                        .ok_or_else(|| Error::PreprocessorConfig(format!("{key} must be float")))
                })
                .collect::<Result<Vec<f32>>>()
        };
        transformers.push(Box::new(Normalize {
            mean: floats(mean_key)?,
            std: floats(std_key)?,
        }));
    }

    Ok(Compose::new(transformers))
}

/// The filter that `resample` names by its number in PIL. Bicubic stands in for an absent
/// number, and for a PIL filter that the image crate does not have.
fn parse_resample(resample: &serde_json::Value) -> FilterType {
    match resample.as_u64() {
        Some(0) => FilterType::Nearest,
        Some(1) => FilterType::Lanczos3,
        Some(2) => FilterType::Triangle,
        _ => FilterType::CatmullRom,
    }
}

fn parse_resize_size(size: &serde_json::Value) -> Result<ResizeSize> {
    if let Some(shortest_edge) = size["shortest_edge"].as_u64() {
        return Ok(ResizeSize::ShortestEdge(shortest_edge as u32));
    }
    match (size["width"].as_u64(), size["height"].as_u64()) {
        (Some(width), Some(height)) => Ok(ResizeSize::Exact {
            width: width as u32,
            height: height as u32,
        }),
        _ => Err(Error::PreprocessorConfig(
            "Size must contain either 'shortest_edge' or 'height' and 'width'.".into(),
        )),
    }
}

/// `crop_size` as `(width, height)`.
fn parse_crop_size(crop_size: &serde_json::Value) -> Result<(u32, u32)> {
    if let Some(size) = crop_size.as_u64() {
        return Ok((size as u32, size as u32));
    }
    if crop_size.is_object() {
        let height = crop_size["height"].as_u64().ok_or_else(|| {
            Error::PreprocessorConfig("crop_size height must be contained".into())
        })?;
        let width = crop_size["width"]
            .as_u64()
            .ok_or_else(|| Error::PreprocessorConfig("crop_size width must be contained".into()))?;
        return Ok((width as u32, height as u32));
    }
    Err(Error::PreprocessorConfig(format!(
        "Invalid crop size: {crop_size:?}"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbImage;

    #[test]
    fn reduce_averages_blocks_and_crops_the_rest_evenly() {
        let image = image::GrayImage::from_fn(8, 7, |x, y| image::Luma([(10 * x + 20 * y) as u8]));
        let reduced = reduce(&image.into(), 3).unwrap().into_luma8();
        assert_eq!(reduced.dimensions(), (2, 2));
        // Column 0, column 7 and row 6 are cropped. The top-left block is x 1..=3, y 0..=2.
        assert_eq!(reduced.into_raw(), [40, 70, 100, 130]);
    }

    #[test]
    fn only_images_at_least_four_times_the_target_are_reduced_first() {
        let pattern = |size| {
            DynamicImage::from(image::GrayImage::from_fn(size, size, |x, y| {
                image::Luma([((x * 37 + y * 91) % 256) as u8])
            }))
        };
        let filter = FilterType::CatmullRom;
        let direct = |image| default_resize(image, 10, 10, filter).unwrap();
        let below = pattern(39);
        assert_eq!(
            reduce_then_resize(below.clone(), 10, 10, filter).unwrap(),
            direct(below)
        );
        let at = pattern(40);
        let reduced = direct(reduce(&at, 2).unwrap());
        assert_eq!(
            reduce_then_resize(at.clone(), 10, 10, filter).unwrap(),
            reduced
        );
        assert_ne!(reduced, direct(at));
        assert!(reduce(&DynamicImage::new_rgb32f(4, 4), 2).is_none());
        // Nearest keeps source pixels, so it is never averaged; a zero side doesn't divide.
        let stripes = image::GrayImage::from_fn(40, 40, |x, _| image::Luma([255 * (x % 2) as u8]));
        let out = reduce_then_resize(stripes.into(), 4, 4, FilterType::Nearest).unwrap();
        assert!(out.into_luma8().iter().all(|&v| v == 0 || v == 255));
        assert!(
            reduce_then_resize(DynamicImage::new_rgb8(40, 40), 0, 4, FilterType::Triangle).is_ok()
        );
    }

    fn image(width: u32, height: u32) -> TransformData {
        TransformData::Image(DynamicImage::ImageRgb8(RgbImage::from_pixel(
            width,
            height,
            image::Rgb([255, 0, 0]),
        )))
    }

    #[test]
    fn pad_to_square_crops_long_edges_and_pads_short_ones() {
        let pad = PadToSquare { size: 4, fill: 7 };
        // Crop offsets of 2.5 and 3.5 round half to even, as torchvision's CenterCrop does.
        for (width, offset) in [(9, 2), (11, 4)] {
            let mut wide = RgbImage::new(width, 2);
            for (x, _, pixel) in wide.enumerate_pixels_mut() {
                *pixel = image::Rgb([x as u8; 3]);
            }
            let out = pad
                .transform(TransformData::Image(wide.into()))
                .unwrap()
                .image()
                .unwrap()
                .into_rgb8();
            assert_eq!(out.dimensions(), (4, 4));
            assert_eq!(out.get_pixel(0, 0).0, [offset; 3]);
            assert_eq!(out.get_pixel(3, 1).0, [offset + 3; 3]);
            // The image sits at the top left, and the rest is filled.
            assert_eq!(out.get_pixel(0, 2).0, [7; 3]);
        }
    }

    #[test]
    fn shortest_edge_resize_preserves_aspect_ratio() {
        let resize = Resize {
            size: ResizeSize::ShortestEdge(224),
            resample: FilterType::Nearest,
        };
        let out = resize.transform(image(400, 200)).unwrap().image().unwrap();
        assert_eq!(out.dimensions(), (448, 224));
        let out = resize.transform(image(200, 400)).unwrap().image().unwrap();
        assert_eq!(out.dimensions(), (224, 448));
    }

    #[test]
    fn exact_resize_keeps_width_and_height_apart() {
        let resize = Resize {
            size: ResizeSize::Exact {
                width: 320,
                height: 240,
            },
            resample: FilterType::Nearest,
        };
        let out = resize.transform(image(100, 100)).unwrap().image().unwrap();
        assert_eq!(out.dimensions(), (320, 240));
    }

    #[test]
    fn center_crop_pads_smaller_non_square_images_as_chw() {
        let crop = CenterCrop { size: (224, 100) };
        let out = crop.transform(image(50, 40)).unwrap().array().unwrap();
        assert_eq!(out.dim(), (3, 100, 224));
        assert_eq!(out[[0, 50, 112]], 255.0);
        assert_eq!(out[[0, 0, 0]], 0.0);
    }

    #[test]
    fn center_crop_puts_the_odd_pixel_of_padding_before_the_image() {
        let crop = CenterCrop { size: (224, 100) };
        let out = crop.transform(image(51, 41)).unwrap().array().unwrap();
        // 173 columns and 59 rows of padding: 87 and 30 before the image, 86 and 29 after.
        assert_eq!(out[[0, 30, 87]], 255.0);
        assert_eq!(out[[0, 70, 137]], 255.0);
        assert_eq!(out[[0, 29, 87]], 0.0);
        assert_eq!(out[[0, 30, 86]], 0.0);
        assert_eq!(out[[0, 71, 137]], 0.0);
        assert_eq!(out[[0, 70, 138]], 0.0);
    }

    #[test]
    fn a_resize_with_a_buffer_above_the_limit_is_an_error() {
        let above_the_limit = |resize: Resize, image: TransformData| {
            let err = resize.transform(image).err().unwrap().to_string();
            assert!(err.contains("above 512 MiB"), "error was: {err}");
        };
        let shortest_edge = || Resize {
            size: ResizeSize::ShortestEdge(224),
            resample: FilterType::Nearest,
        };
        // The result has 224 x 22,400,000 pixels of three bytes.
        above_the_limit(shortest_edge(), image(1, 100_000));
        // The first pass keeps the source width: 40,000 x 1,000 pixels of 16 bytes.
        let exact = |width: u32, height: u32| Resize {
            size: ResizeSize::Exact { width, height },
            resample: FilterType::Nearest,
        };
        above_the_limit(exact(1, 1000), image(40_000, 1));
        above_the_limit(exact(u32::MAX, u32::MAX), image(1, 1));

        let out = shortest_edge()
            .transform(image(1, 30))
            .unwrap()
            .image()
            .unwrap();
        assert_eq!(out.dimensions(), (224, 6720));
    }

    #[test]
    fn deprecated_and_current_processor_names_build_the_same_pipeline() {
        let output = |processor: &str, extra: serde_json::Value| {
            let mut config = serde_json::json!({
                "image_processor_type": processor,
                "do_resize": true,
                "size": {"shortest_edge": 224},
                "do_rescale": false
            });
            config
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let compose = load_preprocessor(config).unwrap();
            compose.transform(image(640, 480)).unwrap().array().unwrap()
        };

        let crop = serde_json::json!({"do_center_crop": true, "crop_size": 224});
        assert_eq!(
            output("CLIPFeatureExtractor", crop.clone()),
            output("CLIPImageProcessor", crop)
        );
        let none = serde_json::json!({});
        assert_eq!(
            output("ConvNextImageProcessor", none.clone()),
            output("ConvNextFeatureExtractor", none)
        );
    }

    #[test]
    fn clip_config_builds_shortest_edge_pipeline() {
        let config = serde_json::json!({
            "image_processor_type": "CLIPImageProcessor",
            "do_resize": true,
            "size": {"shortest_edge": 224},
            "do_center_crop": true,
            "crop_size": 224,
            "do_rescale": true,
            "do_normalize": true,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5]
        });
        let compose = load_preprocessor(config).unwrap();
        let out = compose.transform(image(640, 480)).unwrap().array().unwrap();
        assert_eq!(out.dim(), (3, 224, 224));
        assert!((out[[0, 100, 100]] - 1.0).abs() < 1e-6);
        assert!((out[[1, 100, 100]] + 1.0).abs() < 1e-6);
    }
}
