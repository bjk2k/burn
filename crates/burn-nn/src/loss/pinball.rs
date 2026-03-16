use super::Reduction;
use burn::config::Config;
use burn::module::Module;
use burn::module::{Content, DisplaySettings, ModuleDisplay};
use burn::tensor::{Tensor, TensorData, activation::relu, backend::Backend};
use burn_core as burn;

/// Configuration for the [Pinball Loss](PinballLoss) module.
///
/// # Example
///
/// ```ignore
/// let loss = PinballLossConfig::new(vec![0.1, 0.5, 0.9]).init();
/// ```
#[derive(Config, Debug)]
pub struct PinballLossConfig {
    /// Quantile confidence levels. Each value must be strictly in `(0, 1)` and
    /// the slice must be strictly ascending (duplicates are rejected).
    /// Typical choices: `[0.5]` for median regression, `[0.05, 0.95]` for a
    /// 90 % prediction interval.
    pub quantiles: Vec<f64>,
}

impl PinballLossConfig {
    /// Validates the configuration and returns a [PinballLoss] module.
    ///
    /// # Panics
    ///
    /// - `quantiles` is empty.
    /// - Any value is outside the open interval `(0, 1)`.
    /// - Values are not strictly ascending (including duplicates).
    pub fn init(&self) -> PinballLoss {
        self.assertions();
        PinballLoss {
            quantiles: self.quantiles.clone(),
        }
    }

    fn assertions(&self) {
        assert!(
            !self.quantiles.is_empty(),
            "Non-empty set of quantile confidence values needed."
        );
        for &q in &self.quantiles {
            assert!(q > 0.0 && q < 1.0, "Quantiles must be between 0.0 and 1.0.");
        }
        for i in 1..self.quantiles.len() {
            assert!(
                self.quantiles[i - 1] < self.quantiles[i],
                "Quantiles must be monotonous."
            );
        }
    }
}

/// Pinball loss (quantile loss) for quantile regression.
///
/// Applies an asymmetric penalty for each configured quantile level `q`:
/// under-predictions are penalised by `q`, over-predictions by `1 − q`.
/// Training a model against this loss simultaneously learns all requested
/// conditional quantiles in a single forward pass.
///
/// ```text
/// L(ŷ, y, q) = q · relu(y − ŷ) + (1 − q) · relu(ŷ − y)
/// ```
///
/// At `q = 0.5` the loss is equivalent to MAE (up to a factor of 0.5).
///
/// ## Shape contract
///
/// The last dimension of `predictions` must equal the number of configured
/// quantiles `Q`. `targets` may have last dimension `Q` (standard) or `1`,
/// in which case the single observed value is broadcast across all `Q`
/// quantile predictions. The broadcast form is the natural shape for
/// unsupervised anomaly detection, where one ground-truth observation is
/// scored against every predicted quantile boundary simultaneously.
///
/// See: <https://en.wikipedia.org/wiki/Quantile_regression#Quantile_loss_function>
#[derive(Module, Clone, Debug)]
#[module(custom_display)]
pub struct PinballLoss {
    /// Quantile confidence levels. Each value must be strictly in `(0, 1)` and
    /// the slice must be strictly ascending (duplicates are rejected).
    /// Typical choices: `[0.5]` for median regression, `[0.05, 0.95]` for a
    /// 90 % prediction interval.
    pub quantiles: Vec<f64>,
}

impl ModuleDisplay for PinballLoss {
    fn custom_settings(&self) -> Option<DisplaySettings> {
        DisplaySettings::new()
            .with_new_line_after_attribute(false)
            .optional()
    }

    fn custom_content(&self, content: Content) -> Option<Content> {
        content.add("quantiles", &self.quantiles).optional()
    }
}

impl PinballLoss {
    /// Computes the pinball loss and reduces it to a scalar.
    ///
    /// `Reduction::Mean` (or `Auto`) averages over all elements and quantiles;
    /// `Reduction::Sum` returns their sum.
    ///
    /// # Panics
    ///
    /// See [`Self::forward_no_reduction`] for shape requirements.
    pub fn forward<const D: usize, B: Backend>(
        &self,
        predictions: Tensor<B, D>,
        targets: Tensor<B, D>,
        reduction: Reduction,
    ) -> Tensor<B, 1> {
        let loss = self.forward_no_reduction(predictions, targets);
        match reduction {
            Reduction::Mean | Reduction::Auto => loss.mean(),
            Reduction::Sum => loss.sum(),
            other => panic!("{other:?} reduction is not supported"),
        }
    }

    /// Computes the per-element pinball loss, returning a tensor of the same
    /// shape as `predictions`.
    ///
    /// - `predictions`: `[...dims, Q]` — one predicted value per quantile
    /// - `targets`:     `[...dims, Q]` or `[...dims, 1]` — last dim `1` broadcasts
    /// - output:        `[...dims, Q]`
    ///
    /// # Panics
    ///
    /// - Leading dimensions of `predictions` and `targets` differ.
    /// - Last dim of `predictions` ≠ `Q`, unless `Q == 1` (single-quantile broadcast).
    /// - Last dim of `targets` is neither `Q` nor `1`.
    pub fn forward_no_reduction<const D: usize, B: Backend>(
        &self,
        predictions: Tensor<B, D>,
        targets: Tensor<B, D>,
    ) -> Tensor<B, D> {
        assert!(D >= 1, "PinballLoss requires at least one dimension.");
        self.assertions(&predictions, &targets);

        let num_quantiles = self.quantiles.len();
        let device = predictions.device();

        let error = targets.sub(predictions);

        let mut quantile_shape = [1; D];
        quantile_shape[D - 1] = num_quantiles;
        let quantiles =
            Tensor::<B, 1>::from_data(TensorData::from(self.quantiles.as_slice()), &device)
                .reshape(quantile_shape);

        // Pinball loss:
        // q * relu(error) + (1 - q) * relu(-error)
        let positive = relu(error.clone()).mul(quantiles.clone());
        let negative = relu(error.neg()).mul(quantiles.neg().add_scalar(1.0));
        positive.add(negative)
    }

    /// Computes the element-wise pinball loss then takes the mean over `dims`.
    ///
    /// Useful for obtaining per-sample losses whilst preserving the batch
    /// dimension (e.g. reduce over the time and quantile axes of a sequence).
    /// Dimensions may be supplied in any order; they are sorted internally.
    pub fn forward_reduce_dimensions<const D: usize, B: Backend>(
        &self,
        predictions: Tensor<B, D>,
        targets: Tensor<B, D>,
        dims: &[usize],
    ) -> Tensor<B, D> {
        let loss = self.forward_no_reduction(predictions, targets);
        let mut sorted_dims = dims.to_vec();
        sorted_dims.sort();
        loss.mean_dims(sorted_dims.as_slice())
    }

    fn assertions<const D: usize, B: Backend>(
        &self,
        predictions: &Tensor<B, D>,
        targets: &Tensor<B, D>,
    ) {
        let predictions_dims = predictions.dims();
        let targets_dims = targets.dims();

        // All dimensions except the last must match exactly.
        assert!(
            predictions_dims[..D - 1] == targets_dims[..D - 1],
            "Shape of targets ({targets_dims:?}) must match shape of predictions \
             ({predictions_dims:?}) in all but the last (quantile) dimension."
        );

        let num_quantiles = self.quantiles.len();
        let pred_last = predictions_dims[D - 1];
        assert!(
            pred_last == num_quantiles || num_quantiles == 1,
            "Last dimension of predictions ({pred_last}) must equal the number of \
             configured quantiles ({num_quantiles})."
        );

        let tgt_last = targets_dims[D - 1];
        assert!(
            tgt_last == pred_last || tgt_last == 1,
            "Last dimension of targets ({tgt_last}) must either match the last dimension \
             of predictions ({pred_last}) or be 1 for broadcasting."
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TestBackend;
    use burn::tensor::TensorData;
    use burn::tensor::{Tolerance, ops::FloatElem};

    type FT = FloatElem<TestBackend>;
    type TestTensor<const D: usize> = burn::tensor::Tensor<TestBackend, D>;

    // --- Config ---

    #[test]
    fn test_pinball_config_round_trips() {
        let loss = PinballLossConfig::new(vec![0.1, 0.5, 0.9]).init();
        assert_eq!(loss.quantiles, vec![0.1, 0.5, 0.9]);
    }

    #[test]
    #[should_panic(expected = "Non-empty set of quantile confidence values needed.")]
    fn test_pinball_config_empty_panics() {
        PinballLossConfig::new(vec![]).init();
    }

    #[test]
    #[should_panic(expected = "Quantiles must be between 0.0 and 1.0.")]
    fn test_pinball_config_out_of_range_panics() {
        PinballLossConfig::new(vec![0.0]).init();
    }

    #[test]
    #[should_panic(expected = "Quantiles must be monotonous.")]
    fn test_pinball_config_non_monotonic_panics() {
        PinballLossConfig::new(vec![0.9, 0.1]).init();
    }

    // --- Element-wise loss ---

    #[test]
    fn test_pinball_under_prediction() {
        // q=0.5, error=+2 → loss = 0.5 * 2 = 1
        let device = Default::default();
        let loss = PinballLossConfig::new(vec![0.5]).init();
        let predictions = TestTensor::<1>::from_data(TensorData::from([0.0_f32]), &device);
        let targets = TestTensor::<1>::from_data(TensorData::from([2.0_f32]), &device);
        loss.forward_no_reduction(predictions, targets)
            .into_data()
            .assert_eq(&TensorData::from([1.0_f32]), false);
    }

    #[test]
    fn test_pinball_over_prediction() {
        // q=0.5, error=-2 → loss = 0.5 * 2 = 1
        let device = Default::default();
        let loss = PinballLossConfig::new(vec![0.5]).init();
        let predictions = TestTensor::<1>::from_data(TensorData::from([2.0_f32]), &device);
        let targets = TestTensor::<1>::from_data(TensorData::from([0.0_f32]), &device);
        loss.forward_no_reduction(predictions, targets)
            .into_data()
            .assert_eq(&TensorData::from([1.0_f32]), false);
    }

    #[test]
    fn test_pinball_asymmetry() {
        // q=0.1: under-prediction → 0.1*2=0.2, over-prediction → 0.9*2=1.8
        let device = Default::default();
        let loss = PinballLossConfig::new(vec![0.1]).init();
        let predictions = TestTensor::<1>::from_data(TensorData::from([0.0_f32, 4.0_f32]), &device);
        let targets = TestTensor::<1>::from_data(TensorData::from([2.0_f32, 2.0_f32]), &device);
        loss.forward_no_reduction(predictions, targets)
            .into_data()
            .assert_approx_eq::<FT>(&TensorData::from([0.2_f32, 1.8_f32]), Tolerance::default());
    }

    #[test]
    fn test_pinball_zero_error() {
        let device = Default::default();
        let loss = PinballLossConfig::new(vec![0.1, 0.5, 0.9]).init();
        let t = TestTensor::<2>::from_data(
            TensorData::from([[1.0_f32, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            &device,
        );
        loss.forward_no_reduction(t.clone(), t)
            .into_data()
            .assert_eq(
                &TensorData::from([[0.0_f32, 0.0, 0.0], [0.0, 0.0, 0.0]]),
                false,
            );
    }

    #[test]
    fn test_pinball_multiple_quantiles_batch() {
        let device = Default::default();
        let loss = PinballLossConfig::new(vec![0.1, 0.5, 0.9]).init();
        let predictions = TestTensor::<2>::from_data(
            TensorData::from([[1.0_f32, 1.0, 1.0], [3.0, 3.0, 3.0]]),
            &device,
        );
        let targets = TestTensor::<2>::from_data(
            TensorData::from([[2.0_f32, 2.0, 2.0], [2.0, 2.0, 2.0]]),
            &device,
        );
        loss.forward_no_reduction(predictions, targets)
            .into_data()
            .assert_approx_eq::<FT>(
                &TensorData::from([[0.1_f32, 0.5, 0.9], [0.9, 0.5, 0.1]]),
                Tolerance::default(),
            );
    }

    // --- Reduction ---

    #[test]
    fn test_pinball_reduction_mean() {
        let device = Default::default();
        let loss = PinballLossConfig::new(vec![0.5]).init();
        let predictions = TestTensor::<1>::from_data(TensorData::from([0.0_f32, 0.0]), &device);
        let targets = TestTensor::<1>::from_data(TensorData::from([2.0_f32, 4.0]), &device);
        loss.forward(predictions, targets, Reduction::Mean)
            .into_data()
            .assert_approx_eq::<FT>(&TensorData::from([1.5_f32]), Tolerance::default());
    }

    #[test]
    fn test_pinball_reduction_sum() {
        let device = Default::default();
        let loss = PinballLossConfig::new(vec![0.5]).init();
        let predictions = TestTensor::<1>::from_data(TensorData::from([0.0_f32, 0.0]), &device);
        let targets = TestTensor::<1>::from_data(TensorData::from([2.0_f32, 4.0]), &device);
        loss.forward(predictions, targets, Reduction::Sum)
            .into_data()
            .assert_approx_eq::<FT>(&TensorData::from([3.0_f32]), Tolerance::default());
    }

    // --- forward_reduce_dimensions ---

    #[test]
    fn test_pinball_reduce_dims() {
        let device = Default::default();
        let loss = PinballLossConfig::new(vec![0.5]).init();
        let predictions =
            TestTensor::<2>::from_data(TensorData::from([[0.0_f32, 0.0], [1.0, 1.0]]), &device);
        let targets =
            TestTensor::<2>::from_data(TensorData::from([[2.0_f32, 4.0], [2.0, 4.0]]), &device);
        loss.forward_reduce_dimensions(predictions, targets, &[1])
            .into_data()
            .assert_approx_eq::<FT>(&TensorData::from([[1.5_f32], [1.0]]), Tolerance::default());
    }

    #[test]
    fn test_pinball_reduce_dims_unsorted_order() {
        let device = Default::default();
        let loss = PinballLossConfig::new(vec![0.5]).init();
        let predictions = TestTensor::<3>::from_data(
            TensorData::from([[[0.0_f32, 1.0], [2.0, 3.0]], [[4.0, 5.0], [6.0, 7.0]]]),
            &device,
        );
        let targets = TestTensor::<3>::zeros([2, 2, 2], &device);
        let sorted = loss.forward_reduce_dimensions(predictions.clone(), targets.clone(), &[1, 2]);
        let unsorted = loss.forward_reduce_dimensions(predictions, targets, &[2, 1]);
        sorted.into_data().assert_eq(&unsorted.into_data(), false);
    }

    // --- Broadcast targets ---

    #[test]
    fn test_pinball_broadcast_targets() {
        // targets [2,1] broadcast against predictions [2,3]
        let device = Default::default();
        let loss = PinballLossConfig::new(vec![0.1, 0.5, 0.9]).init();
        let predictions = TestTensor::<2>::from_data(
            TensorData::from([[1.0_f32, 1.0, 1.0], [3.0, 3.0, 3.0]]),
            &device,
        );
        let targets = TestTensor::<2>::from_data(TensorData::from([[2.0_f32], [2.0]]), &device);
        loss.forward_no_reduction(predictions, targets)
            .into_data()
            .assert_approx_eq::<FT>(
                &TensorData::from([[0.1_f32, 0.5, 0.9], [0.9, 0.5, 0.1]]),
                Tolerance::default(),
            );
    }

    #[test]
    #[should_panic(expected = "Last dimension of targets")]
    fn test_pinball_broadcast_targets_mismatch_panics() {
        let device = Default::default();
        let loss = PinballLossConfig::new(vec![0.1, 0.5, 0.9]).init();
        let predictions = TestTensor::<2>::from_data(
            TensorData::from([[1.0_f32, 1.0, 1.0], [3.0, 3.0, 3.0]]),
            &device,
        );
        let targets =
            TestTensor::<2>::from_data(TensorData::from([[1.0_f32, 2.0], [3.0, 4.0]]), &device);
        let _ = loss.forward_no_reduction(predictions, targets);
    }

    // --- Shape assertion panics ---

    #[test]
    #[should_panic(expected = "Shape of targets")]
    fn test_shape_mismatch_panics() {
        let device = Default::default();
        let loss = PinballLossConfig::new(vec![0.1, 0.5, 0.9]).init();
        let predictions = TestTensor::<2>::from_data(
            TensorData::from([[1.0_f32, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            &device,
        );
        let targets = TestTensor::<2>::from_data(
            TensorData::from([[1.0_f32, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]),
            &device,
        );
        let _ = loss.forward_no_reduction(predictions, targets);
    }

    #[test]
    #[should_panic(expected = "Last dimension of predictions")]
    fn test_last_dim_mismatch_panics() {
        let device = Default::default();
        let loss = PinballLossConfig::new(vec![0.1, 0.5, 0.9]).init();
        let predictions =
            TestTensor::<2>::from_data(TensorData::from([[1.0_f32, 2.0], [3.0, 4.0]]), &device);
        let targets =
            TestTensor::<2>::from_data(TensorData::from([[1.0_f32, 2.0], [3.0, 4.0]]), &device);
        let _ = loss.forward_no_reduction(predictions, targets);
    }

    // --- Autodiff ---

    #[cfg(feature = "std")]
    #[test]
    fn test_pinball_gradients() {
        // q=0.9, under-prediction: ∂L/∂ŷ = -q = -0.9
        // q=0.9, over-prediction:  ∂L/∂ŷ = 1-q = 0.1
        type T = burn::tensor::Tensor<crate::TestAutodiffBackend, 1>;
        let device = Default::default();
        let loss = PinballLossConfig::new(vec![0.9]).init();

        let under = T::from_data(TensorData::from([0.0_f32]), &device).require_grad();
        let target = T::from_data(TensorData::from([2.0_f32]), &device);
        let grads = loss.forward_no_reduction(under.clone(), target).backward();
        under
            .grad(&grads)
            .unwrap()
            .to_data()
            .assert_approx_eq::<FT>(&TensorData::from([-0.9_f32]), Tolerance::default());

        let over = T::from_data(TensorData::from([2.0_f32]), &device).require_grad();
        let target = T::from_data(TensorData::from([0.0_f32]), &device);
        let grads = loss.forward_no_reduction(over.clone(), target).backward();
        over.grad(&grads)
            .unwrap()
            .to_data()
            .assert_approx_eq::<FT>(&TensorData::from([0.1_f32]), Tolerance::default());
    }

    // --- Display ---

    #[test]
    fn display() {
        let loss = PinballLossConfig::new(vec![0.1, 0.5, 0.9]).init();
        let s = alloc::format!("{loss}");
        assert!(s.contains("PinballLoss"));
        assert!(s.contains("quantiles"));
    }
}
