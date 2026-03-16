use burn::{
    data::{
        dataloader::batcher::Batcher,
        dataset::{Dataset, HuggingfaceDatasetLoader, SqliteDataset},
    },
    prelude::*,
};

pub const NUM_FEATURES: usize = 11;

/// Pre-computed min values for all 11 physicochemical features,
/// covering both red and white Vinho Verde wines.
const FEATURES_MIN: [f32; NUM_FEATURES] = [
    3.8,   // fixed acidity
    0.08,  // volatile acidity
    0.0,   // citric acid
    0.6,   // residual sugar
    0.009, // chlorides
    1.0,   // free sulfur dioxide
    6.0,   // total sulfur dioxide
    0.987, // density
    2.72,  // pH
    0.22,  // sulphates
    8.0,   // alcohol
];

/// Pre-computed max values for all 11 physicochemical features,
/// covering both red and white Vinho Verde wines.
const FEATURES_MAX: [f32; NUM_FEATURES] = [
    15.9,  // fixed acidity
    1.58,  // volatile acidity
    1.66,  // citric acid
    65.8,  // residual sugar
    0.611, // chlorides
    289.0, // free sulfur dioxide
    440.0, // total sulfur dioxide
    1.039, // density
    4.01,  // pH
    2.0,   // sulphates
    14.9,  // alcohol
];

/// A single wine sample from the UCI Wine Quality dataset.
///
/// The dataset covers Portuguese "Vinho Verde" wines in two varieties:
/// red (1 599 samples) and white (4 898 samples).
///
/// Source: P. Cortez et al., "Modeling wine preferences by data mining from
/// physicochemical properties", DSS 47(4), 2009.
/// HuggingFace: `codesignal/wine-quality`
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct WineQualityItem {
    /// Tartaric acid concentration (g/dm³)
    #[serde(rename = "fixed acidity")]
    pub fixed_acidity: f32,

    /// Acetic acid concentration — high values give a vinegar taste (g/dm³)
    #[serde(rename = "volatile acidity")]
    pub volatile_acidity: f32,

    /// Citric acid concentration — contributes freshness (g/dm³)
    #[serde(rename = "citric acid")]
    pub citric_acid: f32,

    /// Residual sugar after fermentation (g/dm³)
    #[serde(rename = "residual sugar")]
    pub residual_sugar: f32,

    /// Sodium chloride concentration (g/dm³)
    #[serde(rename = "chlorides")]
    pub chlorides: f32,

    /// SO₂ not bound to other molecules; protects against microbial growth (mg/dm³)
    #[serde(rename = "free sulfur dioxide")]
    pub free_sulfur_dioxide: f32,

    /// Total SO₂ = free + bound forms (mg/dm³)
    #[serde(rename = "total sulfur dioxide")]
    pub total_sulfur_dioxide: f32,

    /// Mass per unit volume (g/cm³)
    #[serde(rename = "density")]
    pub density: f32,

    /// Acidity on a logarithmic scale
    #[serde(rename = "pH")]
    pub ph: f32,

    /// Potassium sulphate concentration — contributes to taste (g/dm³)
    #[serde(rename = "sulphates")]
    pub sulphates: f32,

    /// Percentage of alcohol by volume
    #[serde(rename = "alcohol")]
    pub alcohol: f32,

    /// Sensory quality score assigned by wine experts (integer 3–9).
    /// This is the regression target.
    #[serde(rename = "quality")]
    pub quality: f32,
}

/// Wine Quality dataset with an offset-based window into an underlying split.
///
/// `codesignal/wine-quality` exposes two HuggingFace splits:
/// - `"red"`   — 1 599 samples of red Vinho Verde
/// - `"white"` — 4 898 samples of white Vinho Verde
///
/// We use these as follows:
/// - **train**      → all 1 599 red-wine samples
/// - **validation** → first 2 449 white-wine samples
/// - **test**       → remaining 2 449 white-wine samples
///
/// Training on red wine and evaluating on white wine intentionally introduces
/// a mild distributional shift, making the anomaly detection task richer:
/// white wines whose quality is unexpectedly extreme for their chemistry
/// surface as genuine out-of-distribution anomalies.
pub struct WineQualityDataset {
    dataset: SqliteDataset<WineQualityItem>,
    offset: usize,
    length: usize,
}

impl Dataset<WineQualityItem> for WineQualityDataset {
    fn get(&self, index: usize) -> Option<WineQualityItem> {
        if index >= self.length {
            return None;
        }
        self.dataset.get(self.offset + index)
    }

    fn len(&self) -> usize {
        self.length
    }
}

impl WineQualityDataset {
    /// All 1 599 red-wine samples — used to learn the chemistry-to-quality mapping.
    pub fn train() -> Self {
        Self::from_split("red", 0, 1599)
    }

    /// First 2 449 white-wine samples — validation during training.
    pub fn validation() -> Self {
        Self::from_split("white", 0, 2449)
    }

    /// Remaining 2 449 white-wine samples — held-out set for anomaly detection.
    pub fn test() -> Self {
        Self::from_split("white", 2449, 2449)
    }

    fn from_split(hf_split: &str, offset: usize, length: usize) -> Self {
        let dataset: SqliteDataset<WineQualityItem> =
            HuggingfaceDatasetLoader::new("codesignal/wine-quality")
                .dataset(hf_split)
                .unwrap();
        Self {
            dataset,
            offset,
            length,
        }
    }
}

/// Min-max normaliser for wine physicochemical features.
#[derive(Clone, Debug)]
pub struct Normalizer<B: Backend> {
    pub min: Tensor<B, 2>,
    pub max: Tensor<B, 2>,
}

impl<B: Backend> Normalizer<B> {
    pub fn new(device: &B::Device, min: &[f32], max: &[f32]) -> Self {
        let min = Tensor::<B, 1>::from_floats(min, device).unsqueeze();
        let max = Tensor::<B, 1>::from_floats(max, device).unsqueeze();
        Self { min, max }
    }

    /// Scales each feature to [0, 1] using the pre-computed dataset-wide min/max.
    pub fn normalize(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
        (input - self.min.clone()) / (self.max.clone() - self.min.clone())
    }

    pub fn to_device(&self, device: &B::Device) -> Self {
        Self {
            min: self.min.clone().to_device(device),
            max: self.max.clone().to_device(device),
        }
    }
}

#[derive(Clone, Debug)]
pub struct WineQualityBatcher<B: Backend> {
    normalizer: Normalizer<B>,
}

/// A single mini-batch of wine samples.
#[derive(Clone, Debug)]
pub struct WineQualityBatch<B: Backend> {
    /// Normalised feature matrix: `[batch, NUM_FEATURES]`
    pub inputs: Tensor<B, 2>,
    /// Expert quality scores:    `[batch]`
    pub targets: Tensor<B, 1>,
}

impl<B: Backend> WineQualityBatcher<B> {
    pub fn new(device: B::Device) -> Self {
        Self {
            normalizer: Normalizer::new(&device, &FEATURES_MIN, &FEATURES_MAX),
        }
    }
}

impl<B: Backend> Batcher<B, WineQualityItem, WineQualityBatch<B>> for WineQualityBatcher<B> {
    fn batch(&self, items: Vec<WineQualityItem>, device: &B::Device) -> WineQualityBatch<B> {
        let mut inputs: Vec<Tensor<B, 2>> = Vec::new();

        for item in items.iter() {
            let input_tensor = Tensor::<B, 1>::from_floats(
                [
                    item.fixed_acidity,
                    item.volatile_acidity,
                    item.citric_acid,
                    item.residual_sugar,
                    item.chlorides,
                    item.free_sulfur_dioxide,
                    item.total_sulfur_dioxide,
                    item.density,
                    item.ph,
                    item.sulphates,
                    item.alcohol,
                ],
                device,
            );
            inputs.push(input_tensor.unsqueeze());
        }

        let inputs = Tensor::cat(inputs, 0);
        let inputs = self.normalizer.to_device(device).normalize(inputs);

        let targets = items
            .iter()
            .map(|item| Tensor::<B, 1>::from_floats([item.quality], device))
            .collect();
        let targets = Tensor::cat(targets, 0);

        WineQualityBatch { inputs, targets }
    }
}
