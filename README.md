# Day-Ahead Electricity Price Forecasting with LSTM

An end-to-end deep learning and MLOps project for forecasting hourly electricity prices in Denmark's two bidding zones, DK_1 and DK_2.

## 1. Project Overview

Electricity prices vary throughout the day due to changes in demand,
renewable generation, and market conditions. Accurate electricity
price forecasts can support energy trading, battery storage scheduling,
and power system operation.

The objective is to predict 24 hourly electricity prices for the
following UTC day using historical electricity prices.

The project covers two Danish electricity markets:

- DK_1: Western Denmark
- DK_2: Eastern Denmark

Separate LSTM models are trained for each market and compared against
a previous-week price baseline.

This project extends the previous classical machine learning
implementation by introducing neural network training, ONNX export,
and MLflow model serving.

## 2. Dataset

- Source: Open Power System Data (OPSD)
- Release: 2020-10-06
- Frequency: Hourly
- Original observations: 50,401
- Period: December 2014 to September 2020
- Target unit: EUR/MWh

Public dataset:

https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv

Target columns:

- DK_1_price_day_ahead
- DK_2_price_day_ahead

The dataset is versioned using DVC. Missing or invalid sequences
are excluded, while valid negative electricity prices are retained.

## 3. Deep Learning Approach

### Baseline

The baseline predicts each hourly electricity price using the price
observed at the same hour seven days earlier.

### LSTM Model

The LSTM processes historical hourly electricity prices and predicts
the next day's 24 hourly prices.

| Parameter                  | Value            |
| -------------------------- | ---------------- |
| Historical sequence length | 168 hours        |
| Input features             | 1                |
| LSTM hidden size           | 64               |
| LSTM layers                | 1                |
| Forecast horizon           | 24 hours         |
| Trainable parameters       | 18,712 per model |
| Batch size                 | 32               |
| Learning rate              | 0.001            |
| Optimizer                  | Adam             |
| Loss function              | MSE              |
| Maximum epochs             | 50               |
| Early stopping patience    | 10               |
| Random seed                | 42               |

Model architecture:

    Historical prices (168 x 1)
                |
           LSTM (64)
                |
          Linear (24)
                |
       24 hourly forecasts

Training is implemented using PyTorch Lightning.
Model selection is based on validation loss.

### Data Splitting and Normalization

The sequences are split chronologically.

| Dataset    | Sequences per market | Period                   |
| ---------- | -------------------: | ------------------------ |
| Training   |                 1430 | 2015-01-09 to 2019-01-09 |
| Validation |                  306 | 2019-01-10 to 2019-11-19 |
| Testing    |                  307 | 2019-11-20 to 2020-09-29 |

Normalization parameters are fitted exclusively on the training inputs
and applied to validation and test data.

The forecast is issued at 12:00 UTC on the preceding day.
Only historical input timestamps before the issuance time are used.

The test set is reserved for final evaluation.

## 4. Project Structure

    danish-electricity-price-forecasting-lstm/
    ├── .dvc/
    ├── .github/workflows/
    ├── configs/
    │   ├── config.yaml
    │   ├── data/opsd.yaml
    │   ├── model/lstm.yaml
    │   └── preprocessing/lstm.yaml
    ├── data/raw/
    ├── outputs/lstm/
    ├── plots/
    ├── src/danish_electricity_price_forecasting/
    │   ├── commands.py
    │   ├── data.py
    │   ├── dataloaders.py
    │   ├── export_onnx.py
    │   ├── lstm_evaluate.py
    │   ├── lstm_pipeline.py
    │   ├── lstm_train.py
    │   ├── model.py
    │   ├── plots.py
    │   ├── predict.py
    │   ├── sequences.py
    │   ├── serving.py
    │   └── tracking.py
    ├── tests/
    ├── .pre-commit-config.yaml
    ├── pyproject.toml
    ├── README.md
    └── uv.lock

Generated datasets, model binaries, logs, and plots are excluded
from Git.

## 5. Technology Stack

| Component                 | Technology                 |
| ------------------------- | -------------------------- |
| Programming language      | Python 3.12                |
| Package management        | uv                         |
| Data processing           | pandas, NumPy              |
| Deep learning             | PyTorch, PyTorch Lightning |
| Configuration             | Hydra                      |
| Data and model versioning | DVC                        |
| Experiment tracking       | MLflow                     |
| Evaluation                | scikit-learn               |
| Visualization             | Matplotlib                 |
| Model export              | ONNX                       |
| Model inference           | ONNX Runtime               |
| Model serving             | MLflow                     |
| Code quality              | Ruff, pre-commit, Prettier |
| Automated testing         | pytest                     |
| Continuous integration    | GitHub Actions             |

## 6. Setup

Prerequisites: Git and uv.

Clone the repository:

```bash
git clone https://github.com/mudassarullah1990/danish-electricity-price-forecasting-lstm.git
cd danish-electricity-price-forecasting-lstm
```

Install Python and locked dependencies:

```bash
uv python install 3.12
uv sync --locked --dev
uv run pre-commit install
```

Verify the environment:

```bash
uv lock --check
uv run pytest -q
```

### Data and Model Retrieval

Two separate local DVC remotes are configured:

| Remote        | Location            | Purpose        |
| ------------- | ------------------- | -------------- |
| data_storage  | .dvc/storage/data   | Raw dataset    |
| model_storage | .dvc/storage/models | Trained models |

Both training and inference automatically attempt DVC data retrieval
when the dataset is missing.

If retrieval fails, the dataset is downloaded from the public OPSD
source configured in configs/data/opsd.yaml.

A fresh GitHub clone does not include the local DVC storage contents.
Users without access to these artifacts should run training to
recreate the models.

## 7. Train

Start the MLflow tracking server in a separate terminal:

```bash
uv run mlflow server --host 127.0.0.1 --port 8080
```

Keep the server running and execute training from the project root
in another terminal:

```bash
uv run danish-electricity-price-forecasting train
```

The training pipeline:

1. Loads the Hydra configuration.
2. Retrieves and processes the OPSD dataset.
3. Creates chronological training, validation, and test sequences.
4. Normalizes data using training statistics.
5. Trains separate LSTM models for both markets.
6. Selects the best checkpoints using validation loss.
7. Evaluates the models against the previous-week baseline.
8. Saves checkpoints, scalers, predictions, metrics, and plots.
9. Records experiment results in MLflow.

Configuration overrides are supported through Hydra.

Example CPU training:

```bash
uv run danish-electricity-price-forecasting train model.accelerator=cpu
```

Example short training run:

```bash
uv run danish-electricity-price-forecasting train \
  'markets=[DK_1]' model.max_epochs=2 \
  model.output_dir=outputs/lstm_smoke
```

The full training pipeline was validated on Apple Silicon using MPS.

## 8. Experiment Tracking

MLflow dashboard:

http://127.0.0.1:8080

Experiment name: danish-electricity-price-forecasting

The training runs record:

- Model and preprocessing hyperparameters
- Training and validation loss per epoch
- Best validation loss
- Test MAE and RMSE
- Baseline MAE and RMSE
- Git commit identifier
- Training history CSV
- Evaluation plots

Three plots are generated for each market:

- loss_curve.png
- forecast_comparison.png
- error_distribution.png

Plots are saved locally under plots/DK_1 and plots/DK_2
and uploaded to MLflow.

## 9. Final Test Results

Each market is evaluated on 307 held-out forecast days,
corresponding to 7,368 hourly predictions.

All errors are in EUR/MWh. Lower values are better.

| Metric           |    DK_1 |    DK_2 |
| ---------------- | ------: | ------: |
| Baseline MAE     | 10.3922 | 10.3052 |
| LSTM MAE         |  9.8897 | 10.0972 |
| Baseline RMSE    | 14.5709 | 14.8403 |
| LSTM RMSE        | 13.3218 | 13.4527 |
| MAE improvement  |   4.84% |   2.02% |
| RMSE improvement |   8.57% |   9.35% |

The LSTM outperformed the previous-week baseline on both markets.

Training loss decreased by approximately 41% for both models.

Detailed results are saved in:

    outputs/lstm/results/test_metrics.csv

These results were obtained using the default training configuration.
Results may vary across hardware and software environments.

## 10. Infer

For REST API inference, see [MLflow Model Serving](#12-mlflow-model-serving).

Generate a historical 24-hour electricity price forecast:

```bash
uv run danish-electricity-price-forecasting infer 2020-09-29
```

The inference pipeline loads the trained checkpoints and scalers
and automatically attempts to retrieve missing DVC artifacts.

The output contains 24 UTC timestamps and predicted prices for
both Danish markets.

Output file:

    outputs/lstm/predictions/day_ahead_forecast_2020-09-29.csv

Training must be completed first if pretrained models are unavailable.

## 11. ONNX Export

Export the trained models:

```bash
uv run danish-electricity-price-forecasting export-onnx
```

The ONNX models are saved in:

    outputs/lstm/models/DK_1/model.onnx
    outputs/lstm/models/DK_2/model.onnx

The exported models use ONNX opset 17.

- Input shape: (1, 168, 1)
- Output shape: (1, 24)
- Input and output values are normalized.
- The fitted scalers convert between normalized and actual prices.

ONNX Runtime predictions were compared against PyTorch using
historical data for the held-out forecast date 2020-09-29.

| Market | Maximum absolute difference (EUR/MWh) |
| ------ | ------------------------------------: |
| DK_1   |                            0.00000343 |
| DK_2   |                            0.00000374 |

Both models passed numerical equivalence checks.

## 12. MLflow Model Serving

The MLflow serving wrapper combines normalization, ONNX inference,
and inverse normalization.

The REST API accepts 168 historical hourly prices in EUR/MWh
and returns 24 forecast prices in EUR/MWh.

### Package Models

With the tracking server running, execute:

```bash
uv run danish-electricity-price-forecasting package-models
```

The command prints a model URI for each market.

### Start Serving

Replace the model URI below with the URI printed for DK_1:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:8080

uv run mlflow models serve \
  -m "models:/REPLACE_WITH_MODEL_ID" \
  --host 127.0.0.1 \
  --port 5001 \
  --env-manager local
```

The DK_2 model can be served in a separate terminal using its own
model URI and port 5002.

Verify availability:

```bash
curl -i http://127.0.0.1:5001/ping
```

### REST API Prediction

Run the following example in another terminal:

```bash
uv run python - <<'PY'
import json
from urllib.request import Request, urlopen

payload = {
    "dataframe_split": {
        "columns": [f"price_{i:03d}" for i in range(168)],
        "data": [[30.0] * 168],
    }
}

request = Request(
    "http://127.0.0.1:5001/invocations",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)

with urlopen(request, timeout=60) as response:
    print(response.status)
    print(response.read().decode("utf-8"))
PY
```

This example uses synthetic historical prices to demonstrate
the API interface.

Both market servers were also tested using actual historical
electricity prices. Both returned HTTP 200 and 24 finite
forecast prices matching PyTorch within numerical tolerance.

## 13. DVC Artifact Storage

After training and ONNX export, the local DVC storage can be updated:

```bash
mkdir -p .dvc/storage/data .dvc/storage/models

uv run dvc add data/raw/time_series_60min_singleindex.csv
uv run dvc push -r data_storage \
  data/raw/time_series_60min_singleindex.csv.dvc

uv run dvc add outputs/lstm/models
uv run dvc push -r model_storage outputs/lstm/models.dvc
```

The model directory contains three artifacts per market:

- best.ckpt
- scaler.npz
- model.onnx

Only DVC metadata files are committed to Git.

## 14. Testing and Code Quality

Run automated tests:

```bash
uv run pytest -q
```

Run all pre-commit checks:

```bash
uv run pre-commit run --all-files
```

Run Ruff checks:

```bash
uv run ruff check src tests
uv run ruff format --check src tests
```

GitHub Actions is configured to run automated tests and
pre-commit checks on pushes and pull requests targeting main.

## 15. Limitations

- The dataset contains historical electricity prices ending in 2020.
- The project does not retrieve live electricity market prices.
- The forecasting horizon uses 24 UTC hours rather than local
  daylight-saving market delivery periods.
- Operational price availability assumptions require verification
  before real-world deployment.
- The model uses historical prices only, without weather,
  demand, or renewable generation forecasts.
- Local DVC storage is not distributed through GitHub.
- MLflow serving is demonstrated locally, not as a production service.
- Only trusted serialized MLflow model packages should be loaded.

## 16. Conclusion

This project demonstrates an end-to-end neural network forecasting
and MLOps workflow using PyTorch Lightning, Hydra, DVC, MLflow,
ONNX, automated testing, and REST API model serving.

The LSTM achieved lower MAE and RMSE than the previous-week
baseline in both Danish electricity markets.

The trained models can be exported to ONNX and served through
MLflow for reproducible historical electricity price forecasting.

## Author

Mudassar Ullah

MSc Artificial Intelligence — MIPT
