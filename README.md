# Fintech Transaction Risk & Fraud Detection Engine

## Overview

This portfolio project uses the synthetic PaySim mobile-money dataset to study transaction fraud scoring. It prepares leakage-aware features, compares two machine-learning models, and serves the selected LightGBM model through a local FastAPI service.

## Key Features

- Chunked exploratory data analysis for PaySim transactions.
- Historical sender and receiver features based on earlier hourly steps.
- Chronological train, validation, and test splits.
- Logistic Regression baseline and LightGBM model.
- Input-validated prediction engine and FastAPI endpoints.
- Unit tests and opt-in smoke tests using local PaySim artifacts.

## Tech Stack

Python, Pandas, NumPy, scikit-learn, LightGBM, FastAPI, Pydantic, Joblib, Uvicorn, SQLite, Matplotlib, and Python `unittest`.

## How It Works

1. EDA summarizes the original CSV in chunks.
2. Feature engineering builds amount, transaction-type, and strictly prior-step history features. Transactions in the same hour share the same earlier-history snapshot.
3. Whole hourly steps are split chronologically: train 1–323, validation 324–377, and test 378–743.
4. Both models are trained on a reproducible training-only sample. LightGBM is selected by validation Average Precision. Each model's threshold is chosen using validation F2.
5. The API accepts a transaction and six supplied historical features, then returns a model score and threshold comparison.

## Model Results

| Model | Validation AP | Validation precision | Validation recall | Validation F2 | Test AP | Test precision | Test recall | Test F2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.0086 | 0.0133 | 0.3143 | 0.0568 | 0.1676 | 0.1769 | 0.2948 | 0.2601 |
| LightGBM | 0.1877 | 0.7077 | 0.1643 | 0.1941 | 0.4142 | 0.9573 | 0.1843 | 0.2198 |

LightGBM ranks better by validation Average Precision. At its selected threshold (`0.982083611869644`), it makes fewer false alerts but misses more fraud than a higher-recall operating point would. Test fraud prevalence is higher than validation prevalence, so test results should not be read as a direct improvement or as real-world performance. Test metrics use each model's validation-selected threshold.

Average Precision summarizes how well a model ranks fraud across score cutoffs. Precision is the share of flagged transactions that are fraud; recall is the share of fraud cases detected. F2 gives recall more weight than precision.

## Project Structure

```text
app/                         FastAPI application and Pydantic schemas
src/                         EDA, features, preparation, training, prediction
tests/                       Unit tests and opt-in real-data smoke tests
data/raw/                    Local original PaySim CSV (not included)
data/processed/              Local generated feature and split files (ignored)
models/lightgbm_v2.joblib    Local selected model (ignored)
reports/model_evaluation_v2.json  Local model report and threshold (ignored)
requirements.txt             Pinned Python package versions
README.md                    Project overview and run instructions
context.md                   Engineering reference
```

## Setup and Run

Use Python 3.12 in Windows PowerShell. From the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Run the API with an existing artifact pair.** This requires `models/lightgbm_v2.joblib` and `reports/model_evaluation_v2.json`. The API does not need the original dataset or prepared CSV files at runtime. These artifacts are ignored by Git, so a fresh clone needs a trusted compatible pair or a locally reproduced pipeline before the API can start.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Reproduce the data and models.** This path requires the original PaySim CSV, available from the [PaySim dataset page](https://www.kaggle.com/datasets/ealaxi/paysim1). Place it at `data/raw/PS_20174392719_1491204439457_log.csv`, then run these commands in order:

```powershell
.\.venv\Scripts\python.exe src/eda.py
.\.venv\Scripts\python.exe src/historical_features.py
.\.venv\Scripts\python.exe src/prepare_training_data.py
.\.venv\Scripts\python.exe src/train.py
```

The full data and training steps process millions of rows. They are not needed just to run an API backed by an existing model/report pair. Existing processed outputs and model/report artifacts are protected from accidental overwrite; training supports `--overwrite` only when replacement is intentional.

Run the ordinary tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The two real-data smoke tests are opt-in and need the local model/report and prepared test split. They check integration on a small sample; they are not performance evaluations.

## API Usage

- `GET /health` reports whether the prediction engine loaded. It returns HTTP 503 if unavailable.
- `POST /predict` validates the transaction and returns `score`, `threshold`, and `threshold_exceeded`.
- `GET /docs` opens FastAPI's interactive API documentation.

Example `POST /predict` body:

```json
{
  "amount": 30.0,
  "step": 324,
  "type": "TRANSFER",
  "sender_previous_tx_count": 1,
  "receiver_previous_tx_count": 2,
  "sender_previous_avg_amount": 10.0,
  "amount_vs_sender_previous_avg": 3.0,
  "sender_history_available": 1,
  "receiver_history_available": 1
}
```

The six history values above illustrate the request shape. They must come from an appropriate earlier-step history snapshot; the API does not calculate them. Extra fields, including `isFraud`, are rejected. A successful response contains a score from 0 to 1, the saved threshold, and whether the score meets that threshold. Invalid requests return HTTP 422; an unavailable engine returns HTTP 503.

## Important Notes

- PaySim is synthetic. Its patterns do not establish performance on real payments or customer populations.
- The model output is an **uncalibrated model score**, not a calibrated real-world fraud probability.
- The API relies on the caller to supply six valid historical features. It does not maintain transaction history.
- This is a local portfolio demonstration, not a production financial service. The saved test results are not a production-performance claim.
