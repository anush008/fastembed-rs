#![cfg(all(feature = "onnx", feature = "hf-hub"))]
#![allow(clippy::excessive_precision)]

use std::path::Path;
use std::{
    fs,
    sync::{Mutex, OnceLock},
};

use hf_hub::Repo;
use ort::environment::Environment;

use fastembed::{
    get_cache_dir, Embedding, EmbeddingModel, HfModel, InitOptionsUserDefined, OnnxSource, Pooling,
    QuantizationMode, RerankInitOptions, RerankInitOptionsUserDefined, RerankerModel,
    RerankerModelInfo, SparseInitOptions, SparseModel, SparseTextEmbedding, TextEmbedding,
    TextInitOptions, TextRerank, TokenizerFiles, UserDefinedEmbeddingModel,
    UserDefinedRerankingModel,
};

fn environment() -> Environment {
    static ENVIRONMENT: OnceLock<Environment> = OnceLock::new();
    ENVIRONMENT
        .get_or_init(|| ort::init().build().unwrap())
        .clone()
}

/// The directory that the library downloads models to.
fn model_cache_dir() -> String {
    std::env::var("HF_HOME").unwrap_or_else(|_| get_cache_dir())
}

/// `test_rerank` deletes each model after use. A test that reads the files of one of those
/// models from the cache holds this lock for that time.
static RERANKER_FILES: Mutex<()> = Mutex::new(());

/// A small epsilon value for floating point comparisons.
const EPS: f32 = 2e-2;

/// int4 kernels give different sums on different CPUs.
const EPS_Q4: f32 = 1e-1;

/// Dynamic int8 models give sums up to ~0.04 apart on different ONNX Runtime versions and CPUs.
const EPS_DYNAMIC: f32 = 6e-2;

/// `FASTEMBED_TEST_SHARD=<index>/<count>` runs every `count`-th model, starting at `index`.
fn in_shard(position: usize) -> bool {
    match std::env::var("FASTEMBED_TEST_SHARD") {
        Ok(shard) if !shard.is_empty() => {
            let (index, count) = shard.split_once('/').expect("<index>/<count>");
            position % count.parse::<usize>().unwrap() == index.parse::<usize>().unwrap()
        }
        _ => true,
    }
}

/// Precalculated embeddings for the supported models using #99
/// (4f09b6842ce1fcfaf6362678afcad9a176e05304).
///
/// These are the sum of all embedding values for each document. While not
/// perfect, they should be good enough to verify that the embeddings are being
/// generated correctly.
///
/// If you have just inserted a new `EmbeddingModel` variant, please update the
/// expected embeddings.
///
/// # Returns
///
/// If the embeddings are correct, this function returns `Ok(())`. If there are
/// any mismatches, it returns `Err(Vec<usize>)` with the indices of the
/// mismatched embeddings.
#[allow(unreachable_patterns)]
fn verify_embeddings(model: &EmbeddingModel, embeddings: &[Embedding]) -> Result<(), Vec<usize>> {
    let expected = match model {
        EmbeddingModel::AllMiniLML12V2 => [-0.12147753, 0.30144796, -0.06882502, -0.6303331],
        EmbeddingModel::AllMiniLML12V2Q => [-0.07808663, 0.27919534, -0.0770612, -0.75660324],
        EmbeddingModel::AllMiniLML6V2 => [0.59605527, 0.36542925, -0.16450031, -0.40903988],
        EmbeddingModel::AllMiniLML6V2Q => [0.5677276, 0.40180072, -0.15454668, -0.4672576],
        EmbeddingModel::AllMpnetBaseV2 => [-0.21253541, -0.050802127, 0.14072442, -0.2908188],
        EmbeddingModel::BGEBaseENV15 => [-0.51290065, -0.4844747, -0.53036124, -0.5337459],
        EmbeddingModel::BGEBaseENV15Q => [-0.5130697, -0.48461288, -0.53067875, -0.5337806],
        EmbeddingModel::BGELargeENV15 => [-0.19347441, -0.28394595, -0.1549195, -0.22201893],
        EmbeddingModel::BGELargeENV15Q => [-0.19366685, -0.2842059, -0.15471499, -0.22216901],
        EmbeddingModel::BGESmallENV15 => [0.09881669, 0.15151203, 0.12057499, 0.13641948],
        EmbeddingModel::BGESmallENV15Q => [0.09881936, 0.15154803, 0.12057378, 0.13639033],
        EmbeddingModel::BGESmallZHV15 => [-1.1194772, -1.0928253, -1.0325904, -1.0050416],
        EmbeddingModel::BGELargeZHV15 => [-0.62066114, -0.76666945, -0.7013123, -0.86202735],
        EmbeddingModel::BGEM3 => [-0.7138151, -0.69116485, -0.7932898, -0.6727733],
        EmbeddingModel::GTEBaseENV15 => [-1.6900877, -1.7148916, -1.7333382, -1.5121834],
        EmbeddingModel::GTEBaseENV15Q => [-1.7032102, -1.7076654, -1.729326, -1.5317788],
        EmbeddingModel::GTELargeENV15 => [-1.6457459, -1.6582386, -1.6809471, -1.6070237],
        EmbeddingModel::GTELargeENV15Q => [-1.6044945, -1.6469251, -1.6828246, -1.6265479],
        EmbeddingModel::GTEMultilingualBase => [1.1716756, 0.837934, 0.8642375, 0.9018419],
        EmbeddingModel::SnowflakeArcticEmbedLV2 => [0.23277554, 0.1640096, 0.13080326, 0.3065315],
        EmbeddingModel::SnowflakeArcticEmbedMV2 => [0.112171635, 0.018210467, 0.119533464, -0.048702244],
        EmbeddingModel::MsMarcoDistilbertBaseTasB => [-0.8183936, -0.80221057, -0.8231117, -0.84859914],
        EmbeddingModel::E5SmallV2 => [-0.17514533, -0.2037789, -0.12336739, -0.1240416],
        EmbeddingModel::E5BaseV2 => [-0.0350565, 0.02082229, 0.04337064, 0.0038485415],
        EmbeddingModel::E5LargeV2 => [0.6174441, 0.6052128, 0.59395826, 0.6083524],
        EmbeddingModel::MultilingualE5LargeInstruct => [-0.44292343, -0.42578256, -0.3181453, -0.44362524],
        EmbeddingModel::GTESmall => [0.08124089, 0.10019818, 0.11495183, 0.10321391],
        EmbeddingModel::UAELargeV1 => [-0.18502635, -0.2718965, -0.14360695, -0.20286945],
        EmbeddingModel::ParaphraseMiniLML3V2 => [-0.09349655, -0.25669152, 0.01114507, -0.047926925],
        EmbeddingModel::ParaphraseMiniLML6V2 => [0.210427, 0.52748257, -0.034676615, 0.22772732],
        EmbeddingModel::ParaphraseMpnetBaseV2 => [0.5244478, 0.5121188, 0.54355377, 0.42380545],
        EmbeddingModel::MultiQAMiniLML6CosV1 => [-0.07724476, -0.116568215, 0.09647627, -0.5785506],
        EmbeddingModel::AllDistilrobertaV1 => [0.123531625, 0.023945015, 0.4068812, -0.17120647],
        EmbeddingModel::AllRobertaLargeV1 => [0.39044672, 0.40840757, 0.16128208, 0.48335633],
        EmbeddingModel::ModernBertEmbedLarge => [ 0.24799639, 0.32174295, 0.17255782, 0.32919246],
        EmbeddingModel::MultilingualE5Base => [-0.057211064, -0.14287914, -0.071678676, -0.17549144],
        EmbeddingModel::MultilingualE5Large => [-0.7473163, -0.76040405, -0.7537941, -0.72920954],
        EmbeddingModel::MultilingualE5Small => [-0.2640718, -0.13929011, -0.08091972, -0.12388548],
        EmbeddingModel::MxbaiEmbedLargeV1 => [-0.2032495, -0.29803938, -0.15803768, -0.23155808],
        EmbeddingModel::MxbaiEmbedLargeV1Q => [-0.1811538, -0.2884392, -0.1636593, -0.21548103],
        EmbeddingModel::NomicEmbedTextV1 => [0.13788113, 0.10750078, 0.050809078, 0.09284662],
        EmbeddingModel::NomicEmbedTextV15 => [0.1932303, 0.13795732, 0.14700879, 0.14940643],
        EmbeddingModel::NomicEmbedTextV15Q => [0.20999804, 0.17161125, 0.15987156, 0.19436662],
        EmbeddingModel::ParaphraseMLMiniLML12V2 => [-0.07795018, -0.059113946, -0.043668486, -0.1880083],
        EmbeddingModel::ParaphraseMLMiniLML12V2Q => [-0.07749095, -0.058981877, -0.043487836, -0.18775631],
        EmbeddingModel::ParaphraseMLMpnetBaseV2 => [0.39132136, 0.49490625, 0.65497226, 0.34237382],
        EmbeddingModel::ClipVitB32 => [0.7057363, 1.3549932, 0.46823958, 0.52351093],
        EmbeddingModel::JinaEmbeddingsV2BaseCode => [-0.31383067, -0.3758629, -0.24878195, -0.35373706],
        EmbeddingModel::JinaEmbeddingsV2BaseEN => [-0.055866606, -0.033922599, 0.012131551, -0.0132129812],
        EmbeddingModel::JinaEmbeddingsV2SmallEN => [-0.26568675, -0.41881987, -0.13513947, -0.176],
        EmbeddingModel::JinaEmbeddingsV2BaseDE => [-0.11743775, -0.05380666, 0.14262676, -0.018502325],
        EmbeddingModel::JinaEmbeddingsV2BaseZH => [0.28522745, 0.028813869, 0.10038128, 0.054412156],
        EmbeddingModel::JinaEmbeddingsV2BaseES => [-0.035728566, 0.03637606, -0.12105468, 0.056747854],
        EmbeddingModel::GTEBase => [-0.54333007, -0.5054822, -0.54328674, -0.5441855],
        EmbeddingModel::JinaClipV1 => [-0.15245074, -0.080113083, 0.13717957, 0.13357925],
        EmbeddingModel::SigLIP2Base => [-0.30184928, -0.067394972, 0.070575, -0.044266582],
        EmbeddingModel::GTELarge => [-0.016410351, -0.029715568, -0.044965386, -0.01726681],
        EmbeddingModel::PaprEmbedCode06B => [-1.5380062, 0.49421227, -0.1792953, 0.83425534],
        EmbeddingModel::PaprEmbedCode06BQ => [-1.5726374, 0.49479848, -0.19838, 0.839658],
        EmbeddingModel::StellaEN400MV5 => [0.18188396, 1.8607149, 0.27558333, 1.1469557],
        EmbeddingModel::ConstellaNano => [0.29568774, 0.99908406, 0.38534522, 1.485545],
        EmbeddingModel::Qwen3Embedding06B => [-1.2187818, 0.6845927, 0.14049351, 1.0022812],
        EmbeddingModel::Qwen3Embedding06BQ => [-1.2751932, 0.66348624, 0.128407, 1.0159171],
        EmbeddingModel::JinaEmbeddingsV3 => [0.15385063, 0.061721846, -0.046996087, 0.38966995],
        EmbeddingModel::PolarisEmbedBaseENV1 => [0.27282667, 0.36460423, 0.16453272, 0.22879821],
        EmbeddingModel::PolarisEmbedBaseENV1Q => [0.26899722, 0.36605260, 0.17229915, 0.22778070],
        EmbeddingModel::GraniteEmbeddingSmallENR2 => [0.12142798, 0.13805112, 0.14054132, 0.14296916],
        EmbeddingModel::EmbeddingGemma300M => [0.22703816, 0.6947083, 0.07579082, 1.6958784],
        EmbeddingModel::EmbeddingGemma300MQ4 => [0.3110208, 0.6683019, 0.38347214, 1.787025],
        EmbeddingModel::EmbeddingGemma300MQ => [0.11791767, 0.34993136, -0.018153993, 1.4971508],
        EmbeddingModel::SnowflakeArcticEmbedXS => [0.4418098, 0.46424747, 0.37932625, 0.44663674],
        EmbeddingModel::SnowflakeArcticEmbedXSQ => [0.45034444, 0.46853474, 0.38483432, 0.44833523],
        EmbeddingModel::SnowflakeArcticEmbedS => [-0.64302516, -0.63146704, -0.57860875, -0.5829098],
        EmbeddingModel::SnowflakeArcticEmbedSQ => [-0.63687235, -0.6296427, -0.6070188, -0.57358015],
        EmbeddingModel::SnowflakeArcticEmbedM => [-0.16999032, -0.109130904, -0.016444799, -0.108033374],
        EmbeddingModel::SnowflakeArcticEmbedMQ => [-0.15008105, -0.11513549, 0.00008662231, -0.08609233],
        EmbeddingModel::SnowflakeArcticEmbedMLong => [0.20396729, 0.18245143, 0.13489585, 0.15486401],
        EmbeddingModel::SnowflakeArcticEmbedMLongQ => [0.20531628, 0.18564843, 0.14221531, 0.16035447],
        EmbeddingModel::SnowflakeArcticEmbedL => [0.4049112, 0.42825335, 0.46401042, 0.4064963],
        EmbeddingModel::SnowflakeArcticEmbedLQ => [0.40164998, 0.4278314, 0.4612437, 0.40060186],
        _ => panic!("Model {model} not found. If you have just inserted this `EmbeddingModel` variant, please update the expected embeddings."),
    };

    let eps = match (model, TextEmbedding::get_quantization_mode(model)) {
        (EmbeddingModel::EmbeddingGemma300MQ4, _) => EPS_Q4,
        (_, QuantizationMode::Dynamic) => EPS_DYNAMIC,
        _ => EPS,
    };

    let mismatched_indices = embeddings
        .iter()
        .map(|embedding| embedding.iter().sum::<f32>())
        .zip(expected.iter())
        .enumerate()
        .filter_map(|(i, (sum, &expected))| {
            if (sum - expected).abs() > eps {
                eprintln!(
                    "Mismatched embeddings for model {model:?} at index {i}: {sum} != {expected} (expected)",
                    model = model,
                    i = i,
                    sum = sum,
                    expected = expected
                );
                Some(i)
            } else {
                None
            }
        })
        .collect::<Vec<_>>();

    if mismatched_indices.is_empty() {
        Ok(())
    } else {
        Err(mismatched_indices)
    }
}

macro_rules! create_embeddings_test {
    (
        name: $name:ident,
        batch_size: $batch_size:expr,
    ) => {
        #[test]
        fn $name() {
            let mut supported_models = TextEmbedding::list_supported_models();
            // Sorted by name, so a shard keeps its models when the table order changes.
            supported_models.sort_by_key(|m| m.model.to_string());
            supported_models
                .iter()
                .enumerate()
                .filter(|(position, _)| in_shard(*position))
                .for_each(|(_, supported_model)| {
                    let model: TextEmbedding = TextEmbedding::try_new(
                        TextInitOptions::new(supported_model.model.clone()).with_environment(environment())
                    )
                    .unwrap();

                    let documents = vec![
                        "Hello, World!",
                        "This is an example passage.",
                        "fastembed-rs is licensed under Apache-2.0",
                        "Some other short text here blah blah blah",
                    ];

                    // Generate embeddings with the default batch size, 256
                    let batch_size = $batch_size;
                    let embeddings = model.embed(documents.clone(), batch_size);

                    {
                        let embeddings = embeddings.unwrap_or_else(
                            |exc| panic!("Expected embeddings for {model} to be generated successfully: {exc}", model=supported_model.model, exc=exc),
                        );
                        assert_eq!(embeddings.len(), documents.len());

                        for embedding in &embeddings {
                            assert_eq!(embedding.len(), supported_model.dim);
                        }

                        match verify_embeddings(&supported_model.model, &embeddings) {
                            Ok(_) => {}
                            Err(mismatched_indices) => {
                                panic!(
                                    "Mismatched embeddings for model {model}: {sentences:?}",
                                    model = supported_model.model,
                                    sentences = &mismatched_indices
                                        .iter()
                                        .map(|&i| documents[i])
                                        .collect::<Vec<_>>()
                                );
                            }
                        }
                    }
                });
        }

    };
}

create_embeddings_test!(
    name: test_batch_size_default,
    batch_size: None,
);

#[test]
fn test_sparse_embeddings() {
    SparseTextEmbedding::list_supported_models()
        .iter()
        // The inference-free models produce far denser documents and miniCOIL has negative
        // values, and they and BM42 have a query path of their own. The `if_splade`, `minicoil`
        // and `bm42` suites cover them.
        .filter(|supported_model| {
            supported_model.model != SparseModel::MiniCOILV1
                && supported_model.model != SparseModel::Bm42
                && supported_model
                    .additional_files
                    .iter()
                    .all(|f| f != "idf.json")
        })
        .for_each(|supported_model| {
            let model: SparseTextEmbedding = SparseTextEmbedding::try_new(
                SparseInitOptions::new(supported_model.model.clone())
                    .with_environment(environment()),
            )
            .unwrap();

            let documents = vec![
                "Hello, World!",
                "This is an example passage.",
                "fastembed-rs is licensed under Apache-2.0",
                "Some other short text here blah blah blah",
            ];

            // Generate embeddings with the default batch size, 256
            let embeddings = model.embed(documents.clone(), None).unwrap();

            assert_eq!(embeddings.len(), documents.len());
            embeddings.into_iter().for_each(|embedding| {
                assert!(embedding.values.iter().all(|&v| v > 0.0));
                assert!(embedding.indices.len() < 100);
                assert_eq!(embedding.indices.len(), embedding.values.len());
            });

            // Symmetric models have no separate query representation
            assert!(model.query_embed(documents).is_err());

            // Clear the model cache to avoid running out of space on GitHub Actions.
            if std::env::var("CI").is_ok() {
                clean_cache(supported_model.model_code.clone())
            }
        });
}

/// A model that runs a Dense layer after pooling gives the vectors of sentence-transformers
/// 6.3.0.
#[test]
fn a_model_with_a_dense_layer_embeds_as_sentence_transformers() {
    let model = TextEmbedding::from_hf(
        HfModel::new("sentence-transformers/distiluse-base-multilingual-cased-v2")
            .with_revision("bfe45d0732ca50787611c0fe107ba278c7f3f889"),
        InitOptionsUserDefined::new().with_environment(environment()),
    )
    .unwrap();
    let texts = [
        "what is a vector database?",
        "Qdrant ist eine Vektordatenbank.",
    ];
    let expected = [
        [0.010297, -0.069636, 0.033295, 0.006681],
        [-0.011765, -0.033473, -0.008411, 0.012227],
    ];
    for (embedding, expected) in model.embed(texts, None).unwrap().iter().zip(expected) {
        assert_eq!(embedding.len(), 512);
        for (actual, expected) in embedding.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-4, "{actual} != {expected}");
        }
    }
}

/// A repo loaded by id gets the pooling and query prompt of its sentence-transformers config,
/// the same as the listed model of that repo.
#[test]
fn a_model_loaded_by_its_hub_id_embeds_as_the_listed_model() {
    let listed = TextEmbedding::try_new(
        TextInitOptions::new(EmbeddingModel::SnowflakeArcticEmbedXS)
            .with_environment(environment()),
    )
    .unwrap();
    let by_id = TextEmbedding::from_hf(
        HfModel::new("Snowflake/snowflake-arctic-embed-xs")
            .with_revision("d8c86521100d3556476a063fc2342036d45c106f"),
        InitOptionsUserDefined::new().with_environment(environment()),
    )
    .unwrap();
    let texts = [
        "what is a vector database?",
        "Vectors are stored in an index.",
    ];
    for (a, b) in [
        (
            listed.embed(texts, None).unwrap(),
            by_id.embed(texts, None).unwrap(),
        ),
        (
            listed.query_embed(texts, None).unwrap(),
            by_id.query_embed(texts, None).unwrap(),
        ),
    ] {
        for (a, b) in a.iter().zip(&b) {
            let cosine: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            assert!(cosine > 0.9999, "cosine {cosine}");
        }
    }
}

#[test]
fn test_user_defined_embedding_model() {
    // Constitute the model in order to ensure it's downloaded and cached
    let test_model_info = TextEmbedding::get_model_info(&EmbeddingModel::AllMiniLML6V2).unwrap();

    TextEmbedding::try_new(
        TextInitOptions::new(test_model_info.model.clone()).with_environment(environment()),
    )
    .unwrap();

    // Get the directory of the model
    let model_name = test_model_info.model_code.replace('/', "--");
    let model_dir = Path::new(&model_cache_dir()).join(format!("models--{}", model_name));

    // Find the "snapshots" sub-directory
    let snapshots_dir = model_dir.join("snapshots");

    // Get the first sub-directory in snapshots
    let model_files_dir = snapshots_dir
        .read_dir()
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();

    // Find the onnx file - it will be any file ending with .onnx
    let onnx_file = std::fs::read(
        model_files_dir
            .read_dir()
            .unwrap()
            .find(|entry| {
                entry
                    .as_ref()
                    .unwrap()
                    .path()
                    .extension()
                    .unwrap()
                    .to_str()
                    .unwrap()
                    == "onnx"
            })
            .unwrap()
            .unwrap()
            .path(),
    )
    .expect("Could not read onnx file");

    // Load the tokenizer files
    let tokenizer_files =
        TokenizerFiles::from_dir(&model_files_dir).expect("Could not read tokenizer files");
    // Create a UserDefinedEmbeddingModel
    let user_defined_model =
        UserDefinedEmbeddingModel::new(onnx_file, tokenizer_files).with_pooling(Pooling::Mean);

    // Try creating a TextEmbedding instance from the user-defined model
    let user_defined_text_embedding = TextEmbedding::try_new_from_user_defined(
        user_defined_model,
        InitOptionsUserDefined::default().with_environment(environment()),
    )
    .unwrap();

    let documents = vec![
        "Hello, World!",
        "This is an example passage.",
        "fastembed-rs is licensed under Apache-2.0",
        "Some other short text here blah blah blah",
    ];

    // Generate embeddings over documents
    let embeddings = user_defined_text_embedding
        .embed(documents.clone(), None)
        .unwrap();
    assert_eq!(embeddings.len(), documents.len());
    for embedding in embeddings {
        assert_eq!(embedding.len(), test_model_info.dim);
    }
}

#[test]
fn test_dynamic_quantization_splits_texts_into_batches() {
    let model = TextEmbedding::try_new(
        TextInitOptions::new(EmbeddingModel::AllMiniLML6V2Q).with_environment(environment()),
    )
    .unwrap();
    assert_eq!(
        TextEmbedding::get_quantization_mode(&EmbeddingModel::AllMiniLML6V2Q),
        QuantizationMode::Dynamic
    );

    let no_texts: Vec<&str> = Vec::new();
    assert!(model.embed(&no_texts, None).unwrap().is_empty());
    assert!(model.embed(&no_texts, Some(8)).unwrap().is_empty());
    assert!(model.embed(&no_texts, Some(0)).is_err());

    let texts = vec!["hello", "hello world"];
    assert_eq!(model.embed(&texts, Some(1)).unwrap().len(), 2);
    assert_eq!(model.embed(&texts, Some(2)).unwrap().len(), 2);
    assert_eq!(model.embed(&texts, None).unwrap().len(), 2);
}

#[test]
fn test_rerank() {
    let test_one_model = |supported_model: &RerankerModelInfo| {
        println!("supported_model: {:?}", supported_model);

        let result = TextRerank::try_new(
            RerankInitOptions::new(supported_model.model.clone()).with_environment(environment()),
        )
        .unwrap();

        let documents = vec![
            "hi",
            "The giant panda, sometimes called a panda bear or simply panda, is a bear species endemic to China.",
            "panda is an animal",
            "i dont know",
            "kind of mammal",
        ];

        let results = result
            .rerank("what is panda?", documents.clone(), true, None)
            .unwrap();

        assert_eq!(
            results.len(),
            documents.len(),
            "rerank model {:?} failed",
            supported_model
        );

        let option_a = "panda is an animal";
        let option_b = "The giant panda, sometimes called a panda bear or simply panda, is a bear species endemic to China.";

        assert!(
            results[0].document.as_ref().unwrap() == option_a
                || results[0].document.as_ref().unwrap() == option_b
        );
        assert!(
            results[1].document.as_ref().unwrap() == option_a
                || results[1].document.as_ref().unwrap() == option_b
        );
        assert_ne!(
            results[0].document, results[1].document,
            "The top two results should be different"
        );

        // Clear the model cache to avoid running out of space on GitHub Actions.
        if std::env::var("CI").is_ok() {
            let _files = RERANKER_FILES
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            clean_cache(supported_model.model_code.clone())
        }
    };
    TextRerank::list_supported_models()
        .iter()
        .for_each(test_one_model);
}

/// A cross-encoder loaded by its Hub id gives the logits of sentence-transformers 6.3.0's
/// `CrossEncoder`.
#[test]
fn a_reranker_loaded_by_its_hub_id_scores_as_sentence_transformers() {
    let model = TextRerank::from_hf(
        HfModel::new("cross-encoder/ms-marco-MiniLM-L6-v2")
            .with_revision("233902d25c440f23af6f7d6e94d2946bac0bee0a"),
        RerankInitOptionsUserDefined::new().with_environment(environment()),
    )
    .unwrap();
    let documents = [
        "hi",
        "The giant panda, sometimes called a panda bear or simply panda, is a bear species endemic to China.",
        "panda is an animal",
        "i dont know",
    ];
    let expected = [-9.859949, 8.255178, 8.619917, -9.680031];
    for result in model
        .rerank("what is panda?", documents, false, None)
        .unwrap()
    {
        let expected = expected[result.index];
        assert!(
            (result.score - expected).abs() < 1e-3,
            "{} != {expected}",
            result.score
        );
    }
    // `Rerank` gives the same scores in the order of the documents.
    let scores = fastembed::Rerank::rerank_scores(&model, "what is panda?", &documents).unwrap();
    assert_eq!(scores.len(), documents.len());
    for (score, expected) in scores.iter().zip(expected) {
        assert!((score - expected).abs() < 1e-3, "{score} != {expected}");
    }
    assert!(TextRerank::from_hf(
        HfModel::new("cross-encoder/ms-marco-MiniLM-L6-v2").with_pooling(Pooling::Cls),
        RerankInitOptionsUserDefined::new(),
    )
    .is_err());
}

#[ignore]
#[test]
fn test_user_defined_reranking_large_model() {
    // Setup model to download from Hugging Face
    let cache = hf_hub::Cache::new(std::path::PathBuf::from(&fastembed::get_cache_dir()));
    let api = hf_hub::api::sync::ApiBuilder::from_cache(cache)
        .with_progress(true)
        .build()
        .expect("Failed to build API from cache");
    let model_repo = api.model("rozgo/bge-reranker-v2-m3".to_string());

    // Download the onnx model file
    let onnx_file = model_repo.download("model.onnx").unwrap();
    // Onnx model exceeds the limit of 2GB for a file, so we need to download the data file separately
    let _onnx_data_file = model_repo.get("model.onnx.data").unwrap();

    // OnnxSource::File is used to load the onnx file using onnx session builder commit_from_file
    let onnx_source = OnnxSource::File(onnx_file);

    // Load the tokenizer files
    let tokenizer_files: TokenizerFiles = TokenizerFiles {
        tokenizer_file: std::fs::read(model_repo.get("tokenizer.json").unwrap()).unwrap(),
        config_file: std::fs::read(model_repo.get("config.json").unwrap()).unwrap(),
        special_tokens_map_file: std::fs::read(model_repo.get("special_tokens_map.json").unwrap())
            .unwrap(),

        tokenizer_config_file: std::fs::read(model_repo.get("tokenizer_config.json").unwrap())
            .unwrap(),
    };

    let model = UserDefinedRerankingModel::new(onnx_source, tokenizer_files);

    let user_defined_reranker = TextRerank::try_new_from_user_defined(
        model,
        RerankInitOptionsUserDefined::default().with_environment(environment()),
    )
    .unwrap();

    let documents = vec![
        "Hello, World!",
        "This is an example passage.",
        "fastembed-rs is licensed under Apache-2.0",
        "Some other short text here blah blah blah",
    ];

    let results = user_defined_reranker
        .rerank("Ciao, Earth!", documents.clone(), false, None)
        .unwrap();

    assert_eq!(results.len(), documents.len());
    assert_eq!(results.first().unwrap().index, 0);
}

#[test]
fn test_user_defined_reranking_model() {
    let _files = RERANKER_FILES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    // Constitute the model in order to ensure it's downloaded and cached
    let test_model_info: fastembed::RerankerModelInfo =
        TextRerank::get_model_info(&RerankerModel::JINARerankerV1TurboEn);

    TextRerank::try_new(
        RerankInitOptions::new(test_model_info.model.clone()).with_environment(environment()),
    )
    .unwrap();

    // The tokenizer adds two special tokens to a text and four to a query and document pair.
    let too_short = TextRerank::try_new(
        RerankInitOptions::new(test_model_info.model)
            .with_max_length(3)
            .with_environment(environment()),
    );
    assert!(matches!(
        too_short,
        Err(fastembed::Error::InvalidArgument(_))
    ));

    // Get the directory of the model
    let model_name = test_model_info.model_code.replace('/', "--");
    let model_dir = Path::new(&model_cache_dir()).join(format!("models--{}", model_name));

    // Find the "snapshots" sub-directory
    let snapshots_dir = model_dir.join("snapshots");

    // Get the first sub-directory in snapshots
    let model_files_dir = snapshots_dir
        .read_dir()
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();

    // Find the onnx file - it will be any file in ./onnx ending with .onnx
    let onnx_file = std::fs::read(
        model_files_dir
            .join("onnx")
            .read_dir()
            .unwrap()
            .find(|entry| {
                entry
                    .as_ref()
                    .unwrap()
                    .path()
                    .extension()
                    .unwrap()
                    .to_str()
                    .unwrap()
                    == "onnx"
            })
            .unwrap()
            .unwrap()
            .path(),
    )
    .expect("Could not read onnx file");

    // Load the tokenizer files
    let tokenizer_files =
        TokenizerFiles::from_dir(&model_files_dir).expect("Could not read tokenizer files");
    // Create a UserDefinedEmbeddingModel
    let user_defined_model = UserDefinedRerankingModel::new(onnx_file, tokenizer_files);

    // Try creating a TextEmbedding instance from the user-defined model
    let user_defined_reranker = TextRerank::try_new_from_user_defined(
        user_defined_model,
        RerankInitOptionsUserDefined::default().with_environment(environment()),
    )
    .unwrap();

    let documents = vec![
        "Hello, World!",
        "This is an example passage.",
        "fastembed-rs is licensed under Apache-2.0",
        "Some other short text here blah blah blah",
    ];

    // Generate embeddings over documents
    let results = user_defined_reranker
        .rerank("Ciao, Earth!", documents.clone(), false, None)
        .unwrap();

    assert_eq!(results.len(), documents.len());
    assert_eq!(results.first().unwrap().index, 0);
}

fn clean_cache(model_code: String) {
    let repo = Repo::model(model_code);
    let cache_dir = format!("{}/{}", get_cache_dir(), repo.folder_name());
    fs::remove_dir_all(cache_dir).ok();
}

// This is item "test-environment-aeghhgwpe-pro02a" of the [Aguana corpus](http://argumentation.bplaced.net/arguana/data)
fn get_sample_text() -> String {
    let t = include_str!("assets/sample_text.txt");
    t.to_string()
}

#[test]
fn test_batch_size_does_not_change_output() {
    let model = TextEmbedding::try_new(
        TextInitOptions::new(EmbeddingModel::AllMiniLML6V2)
            .with_environment(environment())
            .with_max_length(384),
    )
    .expect("Create model successfully");

    let sentences = vec![
        "Books are no more threatened by Kindle than stairs by elevators.",
        "You are who you are when nobody's watching.",
        "An original idea. That can't be too hard. The library must be full of them.",
        "Gaia visited her daughter Mnemosyne, who was busy being unpronounceable.",
        "You can never be overdressed or overeducated.",
        "I don't want to go to heaven. None of my friends are there.",
        "I never travel without my diary. One should always have something sensational to read in the train.",
        "I can resist anything except temptation.",
        "It is absurd to divide people into good and bad. People are either charming or tedious."
    ];

    let single_batch = model
        .embed(sentences.clone(), None)
        .expect("create successfully");
    let small_batch = model
        .embed(sentences, Some(3))
        .expect("create successfully");

    assert_eq!(single_batch.len(), small_batch.len());
    for (a, b) in single_batch.into_iter().zip(small_batch) {
        assert!(a == b, "Expect each sentence embedding are equal.");
    }
}

#[test]
fn test_bgesmallen1point5_match_python_counterpart() {
    let model = TextEmbedding::try_new(
        TextInitOptions::new(EmbeddingModel::BGESmallENV15)
            .with_environment(environment())
            .with_max_length(384),
    )
    .expect("Create model successfully");

    let text = get_sample_text();

    // baseline is generated in python using Xenova/bge-small-en-v1.5.onnx
    // Tokenize with python SentenceTransformer("BAAI/bge-small-en-v1.5") default tokenizer
    // with (text, padding="max_length",max_length=384,truncation=True, return_tensors="np").
    // Normalized and pooled with SentenceTransformer("BAAI/bge-small-en-v1.5") default pooling settings.
    // We only take 10 items to keep the test file small.
    let baseline: Vec<f32> = vec![
        4.208_193_7e-2,
        -2.748_133_2e-2,
        6.742_810_5e-2,
        2.282_790_5e-2,
        4.257_192e-2,
        -4.163_983_5e-2,
        6.814_807_4e-6,
        -9.643_933e-3,
        -3.475_583e-3,
        6.606_272e-2,
    ];

    let embeddings = model.embed(vec![text], None).expect("create successfully");
    let tolerance: f32 = 1e-3;
    for (expected, actual) in embeddings[0]
        .clone()
        .into_iter()
        .take(baseline.len())
        .zip(baseline)
    {
        assert!((expected - actual).abs() < tolerance);
    }
}

#[test]
fn test_allminilml6v2_match_python_counterpart() {
    let model = TextEmbedding::try_new(
        TextInitOptions::new(EmbeddingModel::AllMiniLML6V2)
            .with_environment(environment())
            .with_max_length(256),
    )
    .expect("Create model successfully");

    let text = get_sample_text();

    // baseline is generated in python using Qdrant/all-MiniLM-L6-v2-onnx and its tokenizer.json,
    // truncated to 256 tokens, mean pooled and normalized.
    // We only take 10 items to keep the test file small.
    let baseline: Vec<f32> = vec![
        2.613_225_4e-2,
        4.206_721_9e-2,
        5.250_316_5e-2,
        7.876_656_2e-2,
        4.569_453e-2,
        2.103_071_7e-3,
        -2.805_861_8e-2,
        -2.223_155_3e-2,
        2.083_954e-3,
        2.926_192e-2,
    ];

    let embeddings = model.embed(vec![text], None).expect("create successfully");
    let tolerance: f32 = 1e-6;
    for (expected, actual) in embeddings[0]
        .clone()
        .into_iter()
        .take(baseline.len())
        .zip(baseline)
    {
        assert!((expected - actual).abs() < tolerance);
    }
}

// Ref: https://github.com/Anush008/fastembed-rs/issues/171#issue-3209484009
#[test]
fn clip_vit_b32_deterministic_across_calls() {
    let q = "red car";
    let fe = TextEmbedding::try_new(
        TextInitOptions::new(EmbeddingModel::ClipVitB32).with_environment(environment()),
    )
    .unwrap();
    let first = fe.embed(vec![q], None).unwrap()[0].clone();
    for i in 1..100 {
        let vecs = fe.embed(vec![q], None).unwrap();
        assert_eq!(vecs[0], first, "Embedding changed after {i} iterations");
    }
}

#[test]
fn test_output_dim_matches_python_counterparts() {
    let texts = ["search_query: What is TSNE?", "Hello, world!"];
    // nomic: the ONNX model in Python with the model card's layer_norm, truncate, normalize.
    // mxbai: SentenceTransformer(truncate_dim=512, normalize_embeddings=True).
    let cases = [
        (
            EmbeddingModel::NomicEmbedTextV15,
            256,
            [
                [
                    -0.007484, 0.093989, -0.311044, -0.080156, 0.064759, 0.010779,
                ],
                [
                    0.025728, -0.001521, -0.260426, -0.021143, -0.029463, 0.10001,
                ],
            ],
        ),
        (
            EmbeddingModel::MxbaiEmbedLargeV1,
            512,
            [
                [
                    -0.024704, 0.050446, -0.022217, 0.070862, -0.045898, -0.00753,
                ],
                [0.025528, 0.065918, 0.000761, -0.013145, -0.067017, 0.012444],
            ],
        ),
        (
            EmbeddingModel::PolarisEmbedBaseENV1,
            256,
            [
                [
                    -0.042749, -0.030103, -0.113204, -0.026865, -0.016668, 0.086207,
                ],
                [0.024176, -0.017404, 0.025719, 0.051391, 0.006918, 0.034425],
            ],
        ),
        (
            EmbeddingModel::SnowflakeArcticEmbedMV2,
            256,
            [
                [
                    -0.00044, -0.072196, -0.118806, -0.063606, 0.071905, -0.138195,
                ],
                [0.00016, 0.052964, -0.115492, -0.03152, -0.015712, -0.034097],
            ],
        ),
        (
            EmbeddingModel::SnowflakeArcticEmbedLV2,
            256,
            [
                [0.01946, 0.120273, -0.107285, -0.07082, -0.083138, -0.013997],
                [
                    0.026022, 0.043554, -0.075756, -0.061434, -0.031835, 0.022971,
                ],
            ],
        ),
        (
            EmbeddingModel::GTEMultilingualBase,
            128,
            [
                [
                    -0.170577, 0.055031, -0.065785, 0.084393, 0.046649, -0.113119,
                ],
                [
                    -0.133059, 0.036832, 0.002528, 0.073073, -0.082740, -0.028285,
                ],
            ],
        ),
    ];
    for (model_name, dim, expected) in cases {
        let model = TextEmbedding::try_new(
            TextInitOptions::new(model_name.clone()).with_environment(environment()),
        )
        .unwrap()
        .with_output_dim(dim)
        .unwrap();
        assert_eq!(model.output_dim(), Some(dim));
        let embeddings = model.embed(texts, None).unwrap();
        for (embedding, expected) in embeddings.iter().zip(expected) {
            assert_eq!(embedding.len(), dim, "{model_name:?}");
            for (actual, expected) in embedding.iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 2e-3,
                    "{model_name:?}: {actual} != {expected}"
                );
            }
        }
    }

    let model = || {
        TextEmbedding::try_new(
            TextInitOptions::new(EmbeddingModel::NomicEmbedTextV15).with_environment(environment()),
        )
        .unwrap()
    };
    assert!(model().with_output_dim(32).is_err());
    assert!(model().with_output_dim(769).is_err());
}

/// The bilingual Jina models on text in their own language. Expected values from Python
/// fastembed 0.10.1: the sum and first three values of each vector.
#[test]
fn test_bilingual_jina_models_on_their_language() {
    let cases = [
        (
            EmbeddingModel::JinaEmbeddingsV2BaseDE,
            "Die Katze schläft auf dem Sofa, während draußen der Regen fällt.",
            0.046881914,
            [-0.0477175, 0.0082016, 0.0614964],
        ),
        (
            EmbeddingModel::JinaEmbeddingsV2BaseZH,
            "今天天气很好，我们去公园散步吧。",
            0.18971837,
            [-0.0563796, 0.0197108, 0.0165634],
        ),
        (
            EmbeddingModel::JinaEmbeddingsV2BaseES,
            "El niño comió una manzana mientras leía un libro en el jardín.",
            -0.00550133,
            [0.0009096, 0.0216297, 0.0386285],
        ),
    ];
    for (model, text, sum, head) in cases {
        let embedding = TextEmbedding::try_new(
            TextInitOptions::new(model.clone()).with_environment(environment()),
        )
        .unwrap();
        let vector = embedding.embed([text], None).unwrap().remove(0);
        assert!((vector.iter().sum::<f32>() - sum).abs() < 1e-4, "{model:?}");
        for (value, expected) in vector.iter().zip(head) {
            assert!((value - expected).abs() < 1e-5, "{model:?}");
        }
        if std::env::var("CI").is_ok() {
            clean_cache(
                TextEmbedding::get_model_info(&model)
                    .unwrap()
                    .model_code
                    .clone(),
            )
        }
    }
}

/// jina-embeddings-v3 runs a different adapter for each task. Expected values from Python
/// fastembed 0.10.1, with `task_id` 4 for text-matching.
#[test]
fn jina_embeddings_v3_tasks_match_python() {
    let model = TextEmbedding::try_new(
        TextInitOptions::new(EmbeddingModel::JinaEmbeddingsV3).with_environment(environment()),
    )
    .unwrap();
    let texts = ["How is the weather today?", "Wie ist das Wetter heute?"];
    let check = |embeddings: Vec<Embedding>, dim: usize, expected: &[[f32; 4]]| {
        assert_eq!(embeddings.len(), texts.len());
        assert!(embeddings.iter().all(|embedding| embedding.len() == dim));
        for (embedding, expected) in embeddings.iter().zip(expected) {
            for (actual, expected) in embedding.iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-4, "{actual} != {expected}");
            }
        }
    };

    // `embed` and `passage_embed` run retrieval.passage.
    let passage = [
        [-0.059001, -0.025972, 0.072014, -0.023796],
        [-0.083487, 0.022155, 0.065466, -0.032617],
    ];
    check(model.embed(texts, None).unwrap(), 1024, &passage);
    check(model.passage_embed(texts, None).unwrap(), 1024, &passage);
    check(
        model.query_embed(texts, None).unwrap(),
        1024,
        &[
            [-0.027317, 0.006099, -0.003779, 0.001976],
            [-0.027077, 0.051056, 0.007531, -0.004978],
        ],
    );

    let model = model.with_task("text-matching").unwrap();
    check(
        model.embed(texts, None).unwrap(),
        1024,
        &[
            [0.000729, -0.063374, -0.005191, -0.034119],
            [-0.006409, -0.035817, -0.002424, -0.034937],
        ],
    );
    // The retrieval tasks stay with their methods.
    check(model.passage_embed(texts, None).unwrap(), 1024, &passage);

    let short = model
        .with_task("retrieval.passage")
        .unwrap()
        .with_output_dim(64)
        .unwrap();
    let embeddings = short.embed(texts, None).unwrap();
    check(
        embeddings,
        64,
        &[[-0.142706, -0.062818, 0.174179, -0.057556]],
    );
}
