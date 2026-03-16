use burn::{
    data::{dataloader::batcher::Batcher, dataset::Dataset},
    module::Module,
    record::{NoStdTrainingRecorder, Recorder},
    tensor::backend::Backend,
};
use rgb::RGB8;
use textplots::{Chart, ColorPlot, Shape};

use crate::{
    dataset::{WineQualityBatcher, WineQualityDataset, WineQualityItem},
    model::{RegressionModelConfig, RegressionModelRecord},
};

/// A single sample's anomaly assessment.
struct AnomalyResult {
    actual: f32,
    q_low: f32,
    q_high: f32,
    score: f32,
}

impl AnomalyResult {
    fn is_anomaly(&self) -> bool {
        self.score > 0.0
    }
}

/// Runs unsupervised anomaly detection on the white-wine test split of the
/// UCI Wine Quality dataset using a pre-trained quantile regression model.
///
/// The model was trained exclusively on **red** wine to predict the \[5th, 95th\]
/// percentile of the expert quality score conditioned on physicochemical features.
/// At inference time, a white-wine sample is declared anomalous when its true
/// quality score falls **outside** that predicted interval.  The anomaly score
/// is the distance by which the true value overshoots either bound; normal
/// samples score zero.
///
/// Anomalies here represent wines whose sensory quality is unexpectedly extreme
/// given their chemistry — potential mislabelling, batch defects, or genuinely
/// exceptional bottles that defy the learned norm.
///
/// # Panics
///
/// Panics if the trained model artefact cannot be loaded from `artifact_dir`.
pub fn detect_anomalies<B: Backend>(artifact_dir: &str, device: B::Device) {
    // ------------------------------------------------------------------
    // Load model
    // ------------------------------------------------------------------
    let record: RegressionModelRecord<B> = NoStdTrainingRecorder::new()
        .load(format!("{artifact_dir}/model").into(), &device)
        .expect("Trained model artefact not found; please run training first.");

    let model = RegressionModelConfig::new()
        .init(&device)
        .load_record(record);

    // ------------------------------------------------------------------
    // Prepare data — held-out white-wine test split (2 449 samples)
    // ------------------------------------------------------------------
    let dataset = WineQualityDataset::test();
    let items: Vec<WineQualityItem> = dataset.iter().collect();

    let batcher = WineQualityBatcher::new(device.clone());
    let batch = batcher.batch(items.clone(), &device);

    // predicted: [n, 2]  — columns are [q_05, q_95]
    // targets:  [n]      — expert quality scores (3–9)
    let predicted = model.forward(batch.inputs);
    let targets = batch.targets;

    let predicted_data = predicted.into_data();
    let targets_data = targets.into_data();

    let pred_vals: Vec<f32> = predicted_data.iter::<f32>().collect();
    let tgt_vals: Vec<f32> = targets_data.iter::<f32>().collect();

    let n = tgt_vals.len();

    // ------------------------------------------------------------------
    // Score each sample
    // ------------------------------------------------------------------
    let results: Vec<AnomalyResult> = (0..n)
        .map(|i| {
            let q_low = pred_vals[i * 2];
            let q_high = pred_vals[i * 2 + 1];
            let actual = tgt_vals[i];

            // Distance outside the interval; zero when inside.
            let score = if actual < q_low {
                q_low - actual
            } else if actual > q_high {
                actual - q_high
            } else {
                0.0
            };

            AnomalyResult {
                actual,
                q_low,
                q_high,
                score,
            }
        })
        .collect();

    // ------------------------------------------------------------------
    // Aggregate statistics
    // ------------------------------------------------------------------
    let n_anomalies = results.iter().filter(|r| r.is_anomaly()).count();
    let n_below = results.iter().filter(|r| r.actual < r.q_low).count();
    let n_above = results.iter().filter(|r| r.actual > r.q_high).count();

    let coverage = (n - n_anomalies) as f32 / n as f32 * 100.0;

    let mean_interval_width: f32 =
        results.iter().map(|r| r.q_high - r.q_low).sum::<f32>() / n as f32;

    let max_score = results
        .iter()
        .map(|r| r.score)
        .fold(f32::NEG_INFINITY, f32::max);

    // ------------------------------------------------------------------
    // Report
    // ------------------------------------------------------------------
    println!();
    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║   Unsupervised Anomaly Detection — Wine Quality (Vinho Verde) ║");
    println!("╚══════════════════════════════════════════════════════════════╝");
    println!();
    println!("  Model trained on : red wine  (1 599 samples)");
    println!("  Evaluated on     : white wine test split ({n} samples)");
    println!("  Interval         : [q_05, q_95] of expert quality score (3–9)");
    println!();
    println!("  ┌─ Coverage ──────────────────────────────────────────────────");
    println!(
        "  │  Within interval : {:>5} / {n}  ({:.1} %)",
        n - n_anomalies,
        coverage
    );
    println!(
        "  │  Outside interval: {:>5} / {n}  ({:.1} %)",
        n_anomalies,
        100.0 - coverage
    );
    println!(
        "  │    Score < q_05  : {:>5} / {n}  ({:.1} %) — quality unexpectedly low",
        n_below,
        n_below as f32 / n as f32 * 100.0
    );
    println!(
        "  │    Score > q_95  : {:>5} / {n}  ({:.1} %) — quality unexpectedly high",
        n_above,
        n_above as f32 / n as f32 * 100.0
    );
    println!("  └─────────────────────────────────────────────────────────────");
    println!();
    println!(
        "  Mean interval width    : {:.3} quality points",
        mean_interval_width
    );
    println!("  Maximum anomaly score  : {:.3} quality points", max_score);
    println!();

    // Top-5 anomalies by score
    let mut ranked: Vec<&AnomalyResult> = results.iter().filter(|r| r.is_anomaly()).collect();
    ranked.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());

    println!("  Top anomalies (highest score first):");
    println!(
        "  {:<8}  {:<8}  {:<8}  {:<8}",
        "actual", "q_05", "q_95", "score"
    );
    println!("  {}", "─".repeat(40));
    for r in ranked.iter().take(5) {
        println!(
            "  {:<8.2}  {:<8.3}  {:<8.3}  {:<8.3}",
            r.actual, r.q_low, r.q_high, r.score
        );
    }
    println!();

    // ------------------------------------------------------------------
    // Chart: signed deviation from interval boundary vs. actual quality score
    //
    //   Normal samples  (green): y = −margin_inside  (negative; deeper = safer)
    //   Anomalous samples (red): y = +anomaly_score  (positive)
    //   The zero line is the interval boundary.
    // ------------------------------------------------------------------
    let max_margin = results
        .iter()
        .filter(|r| !r.is_anomaly())
        .map(|r| (r.actual - r.q_low).min(r.q_high - r.actual))
        .fold(0.0_f32, f32::max);

    println!("  Signed deviation from interval boundary vs. actual quality score (3–9):");
    println!("  Green (y < 0) = within interval, margin shown as depth below zero");
    println!("  Red   (y > 0) = outside interval, anomaly score above zero");
    println!();

    let normal_pts: Vec<(f32, f32)> = results
        .iter()
        .filter(|r| !r.is_anomaly())
        .map(|r| {
            let margin = (r.actual - r.q_low).min(r.q_high - r.actual);
            (r.actual, -margin)
        })
        .collect();

    let anomaly_pts: Vec<(f32, f32)> = results
        .iter()
        .filter(|r| r.is_anomaly())
        .map(|r| (r.actual, r.score))
        .collect();

    Chart::new_with_y_range(
        120,
        60,
        2.5,
        9.5,
        -(max_margin + 0.2),
        max_score.max(0.5) + 0.2,
    )
    .linecolorplot(
        &Shape::Points(normal_pts.as_slice()),
        RGB8 {
            r: 80,
            g: 200,
            b: 80,
        },
    )
    .linecolorplot(
        &Shape::Points(anomaly_pts.as_slice()),
        RGB8 {
            r: 255,
            g: 80,
            b: 80,
        },
    )
    .display();

    // ------------------------------------------------------------------
    // Chart: predicted interval width vs. actual quality score
    // Shows how confident the model is across the quality range.
    // ------------------------------------------------------------------
    println!();
    println!("  Predicted interval width [q_95 − q_05] vs. actual quality score:");
    println!("  Narrow intervals = confident prediction;  Wide = high uncertainty");
    println!();

    let width_pts: Vec<(f32, f32)> = results
        .iter()
        .map(|r| (r.actual, r.q_high - r.q_low))
        .collect();

    let max_width = width_pts
        .iter()
        .map(|&(_, w)| w)
        .fold(f32::NEG_INFINITY, f32::max);

    Chart::new_with_y_range(120, 40, 2.5, 9.5, 0.0, max_width + 0.2)
        .linecolorplot(
            &Shape::Points(width_pts.as_slice()),
            RGB8 {
                r: 120,
                g: 180,
                b: 255,
            },
        )
        .display();
}
