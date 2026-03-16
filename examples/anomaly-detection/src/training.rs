use crate::dataset::{WineQualityBatcher, WineQualityDataset};
use crate::model::RegressionModelConfig;
use burn::optim::AdamConfig;
use burn::optim::decay::WeightDecayConfig;
use burn::train::{Learner, SupervisedTraining};
use burn::{
    data::{dataloader::DataLoaderBuilder, dataset::Dataset},
    prelude::*,
    record::{CompactRecorder, NoStdTrainingRecorder},
    tensor::backend::AutodiffBackend,
    train::metric::LossMetric,
};

#[derive(Config, Debug)]
pub struct ExpConfig {
    /// Number of training epochs.
    /// 50 is sufficient — valid loss on the white-wine split typically
    /// plateaus well before epoch 50 when dropout and weight decay are active.
    #[config(default = 50)]
    pub num_epochs: usize,

    #[config(default = 2)]
    pub num_workers: usize,

    #[config(default = 1337)]
    pub seed: u64,

    pub optimizer: AdamConfig,

    /// Smaller batches (64 vs 256) give ~25 gradient updates per epoch on the
    /// 1 599-sample red-wine training set, versus ~6 with the old default.
    /// This substantially improves convergence on the small dataset.
    #[config(default = 64)]
    pub batch_size: usize,
}

fn create_artifact_dir(artifact_dir: &str) {
    // Remove existing artifacts before to get an accurate learner summary
    std::fs::remove_dir_all(artifact_dir).ok();
    std::fs::create_dir_all(artifact_dir).ok();
}

pub fn run<B: AutodiffBackend>(artifact_dir: &str, device: B::Device) {
    create_artifact_dir(artifact_dir);

    // Config
    // Weight decay (L2 penalty 1e-4) combats the overfitting observed when
    // training on only 1 599 red-wine samples.  Paired with dropout in the
    // model, this keeps the valid loss tracking the train loss closely.
    let optimizer = AdamConfig::new().with_weight_decay(Some(WeightDecayConfig::new(1e-4)));

    let config = ExpConfig::new(optimizer);
    let model = RegressionModelConfig::new().init(&device);
    B::seed(&device, config.seed);

    // Define train/valid datasets and dataloaders
    // Train  → all 1 599 red-wine samples
    // Valid  → first 2 449 white-wine samples
    let train_dataset = WineQualityDataset::train();
    let valid_dataset = WineQualityDataset::validation();

    println!("Train Dataset Size: {} (red wine)", train_dataset.len());
    println!("Valid Dataset Size: {} (white wine)", valid_dataset.len());

    let batcher_train = WineQualityBatcher::<B>::new(device.clone());
    let batcher_valid = WineQualityBatcher::<B::InnerBackend>::new(device.clone());

    let dataloader_train = DataLoaderBuilder::new(batcher_train)
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(train_dataset);

    let dataloader_valid = DataLoaderBuilder::new(batcher_valid)
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(valid_dataset);

    // Model
    // Learning rate reduced from 1e-3 to 5e-4 to match the smaller batch size
    // and avoid overshooting the loss minimum on the small training set.
    let training = SupervisedTraining::new(artifact_dir, dataloader_train, dataloader_valid)
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(CompactRecorder::new())
        .num_epochs(config.num_epochs)
        .summary();

    let result = training.launch(Learner::new(model, config.optimizer.init(), 5e-4));

    config
        .save(format!("{artifact_dir}/config.json").as_str())
        .unwrap();

    result
        .model
        .save_file(
            format!("{artifact_dir}/model"),
            &NoStdTrainingRecorder::new(),
        )
        .expect("Failed to save trained model");
}
