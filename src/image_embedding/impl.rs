#[cfg(feature = "hf-hub")]
use crate::common::HubRepo;
use image::DynamicImage;
use ndarray::{Array3, ArrayView3};
use ort::value::Value;
#[cfg(feature = "hf-hub")]
use std::path::PathBuf;
use std::{io::Cursor, path::Path};

use crate::{
    common::{decode_image, init_session_builder, normalize, Error, Result, SessionPool},
    models::image_embedding::models_list,
    Embedding, ImageEmbeddingModel, ModelInfo,
};

#[cfg(feature = "hf-hub")]
use super::ImageInitOptions;
use super::{
    init::{ImageInitOptionsUserDefined, UserDefinedImageEmbeddingModel},
    utils::Compose,
    ImageEmbedding, ImagePreprocessor, DEFAULT_BATCH_SIZE,
};

/// A decoded image can be hundreds of MB, so only a few are decoded at once.
const MAX_DECODE_THREADS: usize = 4;

impl ImageEmbedding {
    /// Try to create a new ImageEmbedding instance
    ///
    /// Uses the highest level of Graph optimization
    ///
    /// By default, uses the number of available CPU cores for intra-op threads, or
    /// ONNX Runtime's default if that count is unavailable. Set `options.intra_threads`
    /// to override it.
    #[cfg(feature = "hf-hub")]
    pub fn try_new(options: ImageInitOptions) -> Result<Self> {
        let ImageInitOptions {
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

        let model_repo = ImageEmbedding::retrieve_model(
            model_name.clone(),
            cache_dir.clone(),
            show_download_progress,
        )?;

        let preprocessor_file =
            model_repo
                .get("preprocessor_config.json")
                .map_err(|e| Error::ModelRetrieval {
                    file: "preprocessor_config.json".into(),
                    source: Box::new(e),
                })?;
        let preprocessor = ImagePreprocessor::new(Compose::from_file(preprocessor_file)?);

        let model_info = ImageEmbedding::get_model_info(&model_name);
        let model_file_name = model_info.model_file;
        let model_file_reference =
            model_repo
                .get(&model_file_name)
                .map_err(|e| Error::ModelRetrieval {
                    file: model_file_name.clone(),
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
        let session = SessionPool::build(sessions, || {
            Ok(session_builder.commit_from_file(&model_file_reference)?)
        })?;

        let mut model = Self::new(preprocessor, session);
        if let Some(crate::OutputKey::ByName(name)) = model_info.output_key {
            model.output_name = Some(name);
        }
        Ok(model)
    }

    /// Create an ImageEmbedding instance from model files provided by the user.
    ///
    /// This can be used for 'bring your own' embedding models
    pub fn try_new_from_user_defined(
        model: UserDefinedImageEmbeddingModel,
        options: ImageInitOptionsUserDefined,
    ) -> Result<Self> {
        let ImageInitOptionsUserDefined {
            environment,
            execution_providers,
            intra_threads,
            session_config,
            auto_device,
            sessions,
        } = options;

        let preprocessor = ImagePreprocessor::new(Compose::from_bytes(model.preprocessor_file)?);

        let mut session_builder = init_session_builder(
            environment,
            execution_providers,
            intra_threads,
            session_config,
            auto_device,
            sessions,
        )?;
        let session = SessionPool::build(sessions, || {
            Ok(session_builder.commit_from_memory(&model.onnx_file)?)
        })?;

        Ok(Self::new(preprocessor, session))
    }

    /// Private method to return an instance
    fn new(preprocessor: ImagePreprocessor, session: SessionPool) -> Self {
        Self {
            preprocessor,
            session,
            output_name: None,
        }
    }

    /// Return the ImageEmbedding model's directory from cache or remote retrieval
    #[cfg(feature = "hf-hub")]
    fn retrieve_model(
        model: ImageEmbeddingModel,
        cache_dir: PathBuf,
        show_download_progress: bool,
    ) -> Result<HubRepo> {
        use crate::common::pull_from_hf;

        pull_from_hf(model.to_string(), cache_dir, show_download_progress)
    }

    /// Retrieve a list of supported models
    pub fn list_supported_models() -> Vec<ModelInfo<ImageEmbeddingModel>> {
        models_list()
    }

    /// Get ModelInfo from ImageEmbeddingModel
    pub fn get_model_info(model: &ImageEmbeddingModel) -> ModelInfo<ImageEmbeddingModel> {
        ImageEmbedding::list_supported_models()
            .into_iter()
            .find(|m| &m.model == model)
            .expect("Model not found in supported models list. This is a bug - please report it.")
    }

    /// Return a cloneable CPU preprocessor configured for this image model.
    ///
    /// Use it to preprocess images on worker threads, then pass the resulting arrays to
    /// [`Self::embed_preprocessed`].
    pub fn preprocessor(&self) -> ImagePreprocessor {
        self.preprocessor.clone()
    }

    /// Method to generate image embeddings for a Vec of image bytes
    pub fn embed_bytes(
        &self,
        images: &[&[u8]],
        batch_size: Option<usize>,
    ) -> Result<Vec<Embedding>> {
        let batch_size = batch_size.unwrap_or(DEFAULT_BATCH_SIZE);
        if batch_size == 0 {
            return Err(Error::InvalidArgument(
                "batch_size must be greater than 0".into(),
            ));
        }

        let output = images
            .chunks(batch_size)
            .map(|batch| {
                let inputs = self.preprocess_batch(batch.to_vec(), |img| {
                    crate::common::decode_upright(
                        image::ImageReader::new(Cursor::new(img)).with_guessed_format()?,
                    )
                    .map_err(|err| Error::ImageDecode(err.to_string()))
                })?;

                self.embed_preprocessed(inputs)
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect();

        Ok(output)
    }

    /// Method to generate image embeddings for a collection of image paths.
    ///
    /// Accepts anything that can be referenced as a slice of elements implementing
    /// [`AsRef<Path>`], such as `Vec<String>`, `Vec<PathBuf>`, `&[&str]`, or `&[&Path]`.
    pub fn embed<S: AsRef<Path> + Send + Sync>(
        &self,
        images: impl AsRef<[S]>,
        batch_size: Option<usize>,
    ) -> Result<Vec<Embedding>> {
        let images = images.as_ref();
        // Determine the batch size, default if not specified
        let batch_size = batch_size.unwrap_or(DEFAULT_BATCH_SIZE);
        if batch_size == 0 {
            return Err(Error::InvalidArgument(
                "batch_size must be greater than 0".into(),
            ));
        }

        let output = images
            .chunks(batch_size)
            .map(|batch| {
                let inputs = self.preprocess_batch(batch.iter().collect(), |img| {
                    let path = img.as_ref();
                    let reader = image::ImageReader::open(path)
                        .map_err(|err| crate::common::read_error(path, err))?;
                    decode_image(path, reader)
                        .map_err(|err| Error::ImageDecode(format!("{}: {err}", path.display())))
                })?;

                self.embed_preprocessed(inputs)
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect();

        Ok(output)
    }

    /// Decodes and preprocesses the images of one batch on up to [`MAX_DECODE_THREADS`] threads.
    fn preprocess_batch<T: Send>(
        &self,
        batch: Vec<T>,
        decode: impl Fn(T) -> Result<DynamicImage> + Sync,
    ) -> Result<Vec<Array3<f32>>> {
        let threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(MAX_DECODE_THREADS);
        preprocess_in_parallel(threads, batch, decode, |image| {
            self.preprocessor.preprocess(image)
        })
    }

    /// Method to generate image embeddings for decoded images, in batches like
    /// [`Self::embed`].
    pub fn embed_images(
        &self,
        images: Vec<DynamicImage>,
        batch_size: Option<usize>,
    ) -> Result<Vec<Embedding>> {
        let batch_size = batch_size.unwrap_or(DEFAULT_BATCH_SIZE);
        if batch_size == 0 {
            return Err(Error::InvalidArgument(
                "batch_size must be greater than 0".into(),
            ));
        }

        in_batches(images, batch_size, |batch| {
            self.embed_preprocessed(self.preprocess_batch(batch, Ok)?)
        })
    }

    /// Embed images already prepared by this model's [`ImagePreprocessor`].
    ///
    /// This separates CPU image preprocessing from ONNX Runtime inference, allowing
    /// callers to prepare later batches while the accelerator processes the current batch.
    pub fn embed_preprocessed(&self, inputs: Vec<Array3<f32>>) -> Result<Vec<Embedding>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        // Extract the batch size
        let inputs_view: Vec<ArrayView3<f32>> = inputs.iter().map(|img| img.view()).collect();
        let pixel_values_array = ndarray::stack(ndarray::Axis(0), &inputs_view)
            .map_err(|e| Error::InvalidShape(e.to_string()))?;

        let input_name = self.session.input_names()[0].clone();
        let session_inputs = ort::inputs![
            input_name => Value::from_array(pixel_values_array)
                .map_err(|e| Error::OrtSession(e.to_string()))?,
        ];

        let mut session = self.session.get();
        let outputs = session
            .run(session_inputs)
            .map_err(|e| Error::OrtSession(e.to_string()))?;

        // Try to get the only output key
        // If multiple, then default to few known keys `image_embeds` and `last_hidden_state`
        let last_hidden_state_key = match (self.output_name, outputs.len()) {
            (Some(name), _) => vec![name],
            (None, 1) => vec![outputs
                .keys()
                .next()
                .ok_or_else(|| Error::OutputKeyMissing {
                    key: "<only output>".into(),
                })?],
            (None, _) => vec!["image_embeds", "last_hidden_state"],
        };

        // Extract tensor and handle different dimensionalities
        let (shape, data) = last_hidden_state_key
            .iter()
            .find_map(|&key| {
                outputs
                    .get(key)
                    .and_then(|v| v.try_extract_tensor::<f32>().ok())
            })
            .ok_or_else(|| {
                Error::TensorExtraction("Could not extract tensor from any known output key".into())
            })?;
        let shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        let output_array = ndarray::ArrayViewD::from_shape(shape.as_slice(), data)
            .map_err(|e| Error::InvalidShape(e.to_string()))?;

        let embeddings = match output_array.ndim() {
            3 => {
                // For 3D output [batch_size, sequence_length, hidden_size]
                // Take only the first token, sequence_length[0] (CLS token), embedding
                // and return [batch_size, hidden_size]
                (0..output_array.shape()[0])
                    .map(|batch_idx| {
                        let cls_embedding = output_array
                            .slice(ndarray::s![batch_idx, 0, ..])
                            .to_owned()
                            .to_vec();
                        normalize(&cls_embedding)
                    })
                    .collect()
            }
            2 => {
                // For 2D output [batch_size, hidden_size]
                output_array
                    .outer_iter()
                    .map(|row| {
                        row.as_slice()
                            .ok_or_else(|| {
                                Error::Other("Failed to convert array row to slice".into())
                            })
                            .map(normalize)
                    })
                    .collect::<Result<Vec<_>>>()?
            }
            _ => {
                return Err(Error::InvalidShape(format!(
                    "Unexpected output tensor shape: {:?}",
                    output_array.shape()
                )))
            }
        };

        Ok(embeddings)
    }
}

/// `embed` run on `items` in batches of at most `batch_size`, the outputs joined in order.
fn in_batches<T, O>(
    items: Vec<T>,
    batch_size: usize,
    mut embed: impl FnMut(Vec<T>) -> Result<Vec<O>>,
) -> Result<Vec<O>> {
    let mut output = Vec::with_capacity(items.len());
    let mut items = items.into_iter();
    loop {
        let batch: Vec<T> = items.by_ref().take(batch_size).collect();
        if batch.is_empty() {
            return Ok(output);
        }
        output.extend(embed(batch)?);
    }
}

/// Decodes and preprocesses `items` in order, split into contiguous groups across `threads`
/// threads. Each thread holds one decoded image at a time. The first decode error in `items` is
/// returned, else the first preprocessing error, as one thread working through them in order
/// would: a thread stops at a decode error, or once a decode error comes before its next item, and
/// after a preprocessing error items further on are only decoded.
fn preprocess_in_parallel<T: Send, I, O: Send>(
    threads: usize,
    items: Vec<T>,
    decode: impl Fn(T) -> Result<I> + Sync,
    preprocess: impl Fn(I) -> Result<O> + Sync,
) -> Result<Vec<O>> {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Group<O> {
        outputs: Vec<O>,
        decode_error: Option<Error>,
        preprocess_error: Option<Error>,
    }

    let first_decode_error = AtomicUsize::new(usize::MAX);
    let first_preprocess_error = AtomicUsize::new(usize::MAX);
    let run = |start: usize, group: Vec<T>| {
        let mut done = Group {
            outputs: Vec::with_capacity(group.len()),
            decode_error: None,
            preprocess_error: None,
        };
        for (index, item) in (start..).zip(group) {
            if first_decode_error.load(Ordering::Relaxed) < index {
                break;
            }
            let image = match decode(item) {
                Ok(image) => image,
                Err(error) => {
                    first_decode_error.fetch_min(index, Ordering::Relaxed);
                    done.decode_error = Some(error);
                    break;
                }
            };
            if first_preprocess_error.load(Ordering::Relaxed) < index {
                continue;
            }
            match preprocess(image) {
                Ok(output) => done.outputs.push(output),
                Err(error) => {
                    first_preprocess_error.fetch_min(index, Ordering::Relaxed);
                    done.preprocess_error = Some(error);
                }
            }
        }
        done
    };

    let len = items.len();
    let group_size = len.div_ceil(threads.max(1)).max(1);
    let groups: Vec<Group<O>> = if group_size >= len {
        vec![run(0, items)]
    } else {
        let mut items = items.into_iter();
        let run = &run;
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..)
                .step_by(group_size)
                .map_while(|start| {
                    let group: Vec<T> = items.by_ref().take(group_size).collect();
                    (!group.is_empty()).then(|| scope.spawn(move || run(start, group)))
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                })
                .collect()
        })
    };

    // Groups are in item order, so the first error of each kind is in the first group that has one.
    let mut preprocess_error = None;
    let mut outputs = Vec::with_capacity(len);
    for group in groups {
        if let Some(error) = group.decode_error {
            return Err(error);
        }
        if preprocess_error.is_none() {
            preprocess_error = group.preprocess_error;
        }
        outputs.extend(group.outputs);
    }
    match preprocess_error {
        Some(error) => Err(error),
        None => Ok(outputs),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `preprocess_in_parallel` over 0..n: items in `bad_decode` fail to decode and items in
    /// `bad_preprocess` fail to preprocess, each error naming its item.
    fn parallel(
        threads: usize,
        n: usize,
        bad_decode: &[usize],
        bad_preprocess: &[usize],
    ) -> String {
        let items: Vec<usize> = (0..n).collect();
        let result = preprocess_in_parallel(
            threads,
            items,
            |item| match bad_decode.contains(&item) {
                true => Err(Error::ImageDecode(item.to_string())),
                false => Ok(item),
            },
            |item| match bad_preprocess.contains(&item) {
                true => Err(Error::Other(item.to_string())),
                false => Ok(item * 10),
            },
        );
        format!("{result:?}")
    }

    #[test]
    fn preprocess_in_parallel_matches_one_thread() {
        let cases: [(&[usize], &[usize]); 6] = [
            (&[], &[]),
            (&[8], &[]),
            (&[], &[2, 9]),
            (&[3, 8], &[1, 6]),
            (&[9], &[0]),
            (&[0, 10], &[5]),
        ];
        for (bad_decode, bad_preprocess) in cases {
            let one = parallel(1, 11, bad_decode, bad_preprocess);
            for threads in 2..=5 {
                assert_eq!(
                    parallel(threads, 11, bad_decode, bad_preprocess),
                    one,
                    "{threads} threads, decode errors {bad_decode:?}, preprocess errors {bad_preprocess:?}"
                );
            }
        }
        assert_eq!(parallel(3, 4, &[], &[]), "Ok([0, 10, 20, 30])");
        assert_eq!(
            parallel(3, 11, &[8], &[1]),
            parallel(1, 1, &[0], &[]).replace('0', "8")
        );
        assert_eq!(parallel(4, 0, &[], &[]), "Ok([])");
    }

    #[test]
    fn preprocess_in_parallel_stops_after_a_decode_error() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let decoded = AtomicUsize::new(0);
        let items: Vec<usize> = (0..100).collect();
        let result = preprocess_in_parallel(
            1,
            items,
            |item| {
                decoded.fetch_add(1, Ordering::Relaxed);
                match item {
                    0 => Err(Error::ImageDecode("bad".into())),
                    _ => Ok(item),
                }
            },
            Ok,
        );
        assert!(result.is_err());
        assert_eq!(decoded.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn in_batches_runs_full_batches_then_the_rest() {
        let mut sizes = Vec::new();
        let output = in_batches((0..5).collect(), 2, |batch| {
            sizes.push(batch.len());
            Ok(batch)
        });
        assert_eq!(output.unwrap(), [0, 1, 2, 3, 4]);
        assert_eq!(sizes, [2, 2, 1]);
    }

    #[test]
    fn an_empty_batch_embeds_to_nothing() {
        let model = UserDefinedImageEmbeddingModel::new(
            crate::common::tests::relu_model_bytes(),
            br#"{"do_resize": false}"#.to_vec(),
        );
        let model = ImageEmbedding::try_new_from_user_defined(model, Default::default()).unwrap();
        assert!(model.embed_preprocessed(Vec::new()).unwrap().is_empty());
        assert!(model.embed_images(Vec::new(), None).unwrap().is_empty());
    }

    #[test]
    fn embed_reads_an_image_whose_extension_names_another_format() {
        use crate::common::image_tests::{png, Files};

        let model = UserDefinedImageEmbeddingModel::new(
            crate::common::tests::relu_model_bytes(),
            br#"{"do_resize": false}"#.to_vec(),
        );
        let model = ImageEmbedding::try_new_from_user_defined(model, Default::default()).unwrap();
        let files = Files::new("embed");
        let png_as_jpg = files.write("image.jpg", &png());
        let garbage = files.write("garbage.jpg", b"not an image");

        // The test model takes no image, so a decoded image fails later, in the session.
        assert!(matches!(
            model.embed([&png_as_jpg], None),
            Err(Error::OrtSession(_))
        ));
        // Both errors name the file, to find it among the others.
        let error = model.embed([&garbage], None).unwrap_err();
        assert!(matches!(error, Error::ImageDecode(_)));
        assert!(error.to_string().contains(&garbage.display().to_string()));
        let missing = garbage.with_file_name("missing.jpg");
        let error = model.embed([&missing], None).unwrap_err();
        assert!(error.to_string().contains(&missing.display().to_string()));
        // The OS error code is still there, in the source of the error.
        let Error::Io(io) = error else {
            panic!("{error:?}")
        };
        assert_eq!(io.kind(), std::io::ErrorKind::NotFound);
        let source = std::error::Error::source(&io).unwrap();
        let os_error = source.downcast_ref::<std::io::Error>().unwrap();
        assert!(os_error.raw_os_error().is_some());
    }

    #[test]
    fn a_decode_error_comes_before_a_preprocessing_error_of_an_earlier_image() {
        use crate::common::image_tests::{png, Files};

        // One mean for three channels: every image fails to preprocess.
        let config =
            br#"{"do_resize": false, "do_normalize": true, "image_mean": [0.5], "image_std": [0.5]}"#;
        let model = UserDefinedImageEmbeddingModel::new(
            crate::common::tests::relu_model_bytes(),
            config.to_vec(),
        );
        let model = ImageEmbedding::try_new_from_user_defined(model, Default::default()).unwrap();
        let files = Files::new("precedence");
        let valid = files.write("valid.png", &png());
        let garbage = files.write("garbage.png", b"not an image");

        assert!(matches!(
            model.embed([&valid], None),
            Err(Error::InvalidShape(_))
        ));
        for images in [[&valid, &garbage], [&garbage, &valid]] {
            assert!(matches!(
                model.embed(images, None),
                Err(Error::ImageDecode(_))
            ));
        }
        let (valid_bytes, garbage_bytes) = (png(), b"not an image".to_vec());
        assert!(matches!(
            model.embed_bytes(&[&valid_bytes, &garbage_bytes], None),
            Err(Error::ImageDecode(_))
        ));
        // In separate batches the first batch fails before the second is decoded.
        assert!(matches!(
            model.embed([&valid, &garbage], Some(1)),
            Err(Error::InvalidShape(_))
        ));
    }
}
