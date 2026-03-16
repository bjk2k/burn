# Anomaly Detection via Quantile Regression

This example demonstrates **unsupervised anomaly detection** using quantile regression with the
[Burn](https://github.com/tracel-ai/burn) deep-learning framework. No anomaly labels are required
at any point — the model learns what "normal" looks like and flags deviations automatically.

## What you will learn

- How to implement a custom dataset for tabular quantile regression, using the
  [UCI Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality) sourced from
  the [HuggingFace Hub](https://huggingface.co/datasets/codesignal/wine-quality).
- How to build a data pipeline from a raw HuggingFace dataset to a batched `DataLoader` with
  min-max feature normalisation and offset-based train / validation / test splits.
- How to define a simple MLP model for quantile regression using Burn modules.
- How to use the `PinballLoss` with broadcast targets (`[batch, 1]` targets against
  `[batch, Q]` predictions) — the natural shape for unsupervised anomaly detection.
- How to interpret a trained quantile interval `[q_05, q_95]` as a normality envelope and
  score test samples by their distance outside that envelope.

## Dataset

The [UCI Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality) (Cortez et
al., 2009) covers Portuguese "Vinho Verde" wines in two varieties:

| Split      | HuggingFace split | Samples | Role                          |
|------------|-------------------|---------|-------------------------------|
| Train      | `red`             | 1 599   | Learn red-wine quality norms  |
| Validation | `white` (first ½) | 2 449   | Monitor training loss         |
| Test       | `white` (last ½)  | 2 449   | Unsupervised anomaly detection|

**Features (11):** fixed acidity, volatile acidity, citric acid, residual sugar, chlorides,
free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol.

**Target:** expert sensory quality score (integer 3–9).

## How anomaly detection works

```text
1. Train the model on red wine to predict [q_05, q_95] of quality given chemistry.
2. At inference, feed white-wine samples through the same model.
3. A sample is ANOMALOUS if its true quality score falls outside [q_05, q_95].
4. Anomaly score = distance outside the interval (zero for normal samples).
```

The mild distributional shift between red and white wine chemistry makes the task genuinely
challenging: wines whose quality is unexpectedly extreme for their chemistry surface as anomalies.
These could represent mislabelled bottles, batch defects, or genuinely exceptional specimens.

> **Note**
> This example uses the HuggingFace [`datasets`](https://huggingface.co/docs/datasets/index)
> library to download the dataset. Make sure you have
> [Python](https://www.python.org/downloads/) installed on your computer.

## Running the example

```bash
git clone https://github.com/tracel-ai/burn.git
cd burn
# Use the --release flag to speed up training considerably.
echo "Using ndarray backend"
cargo run --example anomaly_detection --release --features ndarray
cargo run --example anomaly_detection --release --features ndarray-blas-openblas
cargo run --example anomaly_detection --release --features ndarray-blas-netlib
echo "Using tch backend"
export TORCH_CUDA_VERSION=cu128
cargo run --example anomaly_detection --release --features tch-gpu
cargo run --example anomaly_detection --release --features tch-cpu
echo "Using wgpu backend"
cargo run --example anomaly_detection --release --features wgpu
```

## Expected output

After training, the inference step prints a coverage report and two ASCII charts:

```
╔══════════════════════════════════════════════════════════════╗
║   Unsupervised Anomaly Detection — Wine Quality (Vinho Verde) ║
╚══════════════════════════════════════════════════════════════╝

  Model trained on : red wine  (1 599 samples)
  Evaluated on     : white wine test split (2449 samples)
  Interval         : [q_05, q_95] of expert quality score (3–9)

  ┌─ Coverage ──────────────────────────────────────────────────
  │  Within interval :  XXXX / 2449  (XX.X %)
  │  Outside interval:  XXXX / 2449  (XX.X %)
  │    Score < q_05  :   XXX / 2449  (XX.X %) — quality unexpectedly low
  │    Score > q_95  :   XXX / 2449  (XX.X %) — quality unexpectedly high
  └─────────────────────────────────────────────────────────────

  Anomaly score vs. actual quality score (3–9):
  [scatter plot — green = normal, red = anomalous]

  Predicted interval width [q_95 − q_05] vs. actual quality score:
  [scatter plot — narrow = confident, wide = uncertain]
```

## References

- P. Cortez, A. Cerdeira, F. Almeida, T. Matos, J. Reis, *"Modeling wine preferences by data
  mining from physicochemical properties"*, Decision Support Systems 47(4), 2009.
- R. Koenker & G. Bassett Jr., *"Regression Quantiles"*, Econometrica 46(1), 1978.
- HuggingFace dataset: [`codesignal/wine-quality`](https://huggingface.co/datasets/codesignal/wine-quality)