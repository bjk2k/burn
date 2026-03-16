use crate::dataset::{NUM_FEATURES, WineQualityBatch};
use burn::{
    nn::{
        Dropout, DropoutConfig, Linear, LinearConfig, Relu,
        loss::{PinballLossConfig, Reduction::Mean},
    },
    prelude::*,
    tensor::{activation::softplus, backend::AutodiffBackend},
    train::{InferenceStep, RegressionOutput, TrainOutput, TrainStep},
};

#[derive(Module, Debug)]
pub struct RegressionModel<B: Backend> {
    input_layer: Linear<B>,
    hidden_layer: Linear<B>,
    output_layer: Linear<B>,
    activation: Relu,
    dropout: Dropout,
}

#[derive(Config, Debug)]
pub struct RegressionModelConfig {
    #[config(default = 128)]
    pub hidden_size: usize,

    /// Dropout probability applied after each hidden activation.
    /// Regularises the model against overfitting on the small red-wine
    /// training set (1 599 samples).
    #[config(default = 0.3)]
    pub dropout: f64,
}

impl RegressionModelConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> RegressionModel<B> {
        let input_layer = LinearConfig::new(NUM_FEATURES, self.hidden_size)
            .with_bias(true)
            .init(device);
        let hidden_layer = LinearConfig::new(self.hidden_size, self.hidden_size)
            .with_bias(true)
            .init(device);
        // Two output neurons:
        //   neuron 0 → raw q_low  (unconstrained)
        //   neuron 1 → raw gap    (transformed via softplus to guarantee q_high > q_low)
        let output_layer = LinearConfig::new(self.hidden_size, 2)
            .with_bias(true)
            .init(device);

        RegressionModel {
            input_layer,
            hidden_layer,
            output_layer,
            activation: Relu::new(),
            dropout: DropoutConfig::new(self.dropout).init(),
        }
    }
}

/// Quantile confidence levels for the anomaly detection interval.
///
/// The model simultaneously predicts the 5th and 95th percentile of the
/// wine quality score distribution conditioned on chemistry features.
/// At inference time, samples whose true quality falls outside `[q_05, q_95]`
/// are flagged as anomalous — no anomaly labels are used at any point.
const CONFIDENCE_VALUES: &[f64] = &[0.05, 0.95];

impl<B: Backend> RegressionModel<B> {
    /// Returns the two quantile predictions `[q_05, q_95]` for every sample.
    ///
    /// Quantile crossing is prevented by parameterising the output as
    ///   q_low  = raw_output[:, 0]
    ///   q_high = q_low + softplus(raw_output[:, 1])
    /// so q_high is always strictly greater than q_low.
    ///
    /// # Shapes
    /// - input:  `[batch, NUM_FEATURES]`
    /// - output: `[batch, 2]`  — `[:, 0]` = q_05, `[:, 1]` = q_95
    pub fn forward(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
        let x = self.input_layer.forward(input);
        let x = self.activation.forward(x);
        let x = self.dropout.forward(x);
        let x = self.hidden_layer.forward(x);
        let x = self.activation.forward(x);
        let x = self.dropout.forward(x);
        let raw = self.output_layer.forward(x);

        // Prevent quantile crossing: enforce q_high > q_low via a softplus gap.
        let q_low = raw.clone().narrow(1, 0, 1);
        let gap = softplus(raw.narrow(1, 1, 1), 1.0);
        let q_high = q_low.clone().add(gap);

        Tensor::cat(vec![q_low, q_high], 1)
    }

    pub fn forward_step(&self, item: WineQualityBatch<B>) -> RegressionOutput<B> {
        // output:  [batch, 2]  — two quantile predictions per sample
        // targets: [batch, 1]  — single quality score per sample.
        //
        // PinballLoss accepts targets with last dimension 1 and broadcasts
        // it across all Q quantile predictions automatically.  This is
        // precisely the unsupervised anomaly-detection setup: one ground-truth
        // observation evaluated against every predicted quantile boundary.
        let targets: Tensor<B, 2> = item.targets.unsqueeze_dim(1);
        let output: Tensor<B, 2> = self.forward(item.inputs);

        let loss = PinballLossConfig::new(CONFIDENCE_VALUES.to_vec())
            .init()
            .forward(output.clone(), targets.clone(), Mean);

        RegressionOutput {
            loss,
            output,
            targets,
        }
    }
}

impl<B: AutodiffBackend> TrainStep for RegressionModel<B> {
    type Input = WineQualityBatch<B>;
    type Output = RegressionOutput<B>;

    fn step(&self, item: WineQualityBatch<B>) -> TrainOutput<RegressionOutput<B>> {
        let item = self.forward_step(item);

        TrainOutput::new(self, item.loss.backward(), item)
    }
}

impl<B: Backend> InferenceStep for RegressionModel<B> {
    type Input = WineQualityBatch<B>;
    type Output = RegressionOutput<B>;

    fn step(&self, item: WineQualityBatch<B>) -> RegressionOutput<B> {
        self.forward_step(item)
    }
}
