# Fintech Transaction Risk & Fraud Detection Engine

## 1. Overview

This project demonstrates an end-to-end machine-learning workflow for identifying transactions that may be fraudulent. It uses PaySim, a synthetic mobile-money dataset, to engineer features, compare models, evaluate them on chronological data, and serve a score through FastAPI.

It demonstrates data exploration, leakage-aware feature engineering, imbalanced classification, time-based evaluation, model packaging, API validation, automated tests, and deployment preparation.

**Stack:** Python 3.12.10, Pandas, NumPy, scikit-learn, LightGBM, FastAPI, Pydantic, Joblib, Uvicorn, SQLite, and unittest.

## 2. Problem and solution

Fraud is rare compared with legitimate activity. A model can appear accurate by predicting every transaction is legitimate while detecting no fraud. This project focuses on how well models rank fraud cases and how precision and recall change at a chosen score threshold.

The pipeline creates transaction and historical behavior features, trains a Logistic Regression baseline and a LightGBM model, and evaluates both on later time periods. The selected LightGBM model is available through an API. Its output is an uncalibrated model score, not a real-world fraud probability.

## 3. System architecture

```mermaid
flowchart LR
    A[PaySim CSV] --> B[Chunked EDA]
    A --> C[Basic features]
    A --> D[Earlier-step history features]
    C --> E[Chronological split]
    D --> E
    E --> F[Logistic Regression and LightGBM]
    F --> G[Validation and test evaluation]
    F --> H[Saved v2 models]
    G --> I[Evaluation report and threshold]
    H --> J[PredictionEngine]
    I --> J
    K[Transaction and caller-supplied history] --> L[FastAPI]
    L --> J
    J --> M[Score and threshold comparison]
```

- **EDA** summarizes the source data in chunks and saves tables and charts under reports.
- **Feature engineering** builds eight basic features and six historical features.
- **Training and evaluation** use chronological splits and save the v2 model pair and evaluation report.
- **PredictionEngine** validates inputs, derives amount and transaction-type features, and loads the saved LightGBM model and threshold.
- **FastAPI** exposes health and prediction endpoints. It does not maintain transaction history.

## 4. Dataset

PaySim is a **synthetic** mobile-money dataset. It contains simulated transactions and fraud labels; it does not represent actual bank customers or real payment traffic.

| Dataset fact | Value |
|---|---:|
| Transactions | 6,362,620 |
| Fraud transactions | 8,213 |
| Fraud prevalence | 0.1291% |

This is a severe class imbalance: fewer than 2 transactions in every 1,000 are labeled fraud. Simulator fraud patterns may not match those in real financial systems.

The original CSV is not included in the repository. Obtain it from the [PaySim dataset page](https://www.kaggle.com/datasets/ealaxi/paysim1) and follow the local data preparation commands below to reproduce row-level files.

## 5. Feature engineering

The model receives exactly 14 predictors.

**Eight basic features**

- Transaction amount.
- Natural-log amount, calculated as log(1 + amount).
- Hourly step.
- Five one-hot transaction-type columns: CASH_IN, CASH_OUT, DEBIT, PAYMENT, and TRANSFER.

**Six historical features**

- Sender's earlier transaction count.
- Receiver's earlier transaction count.
- Sender's earlier average transaction amount.
- Current amount divided by the sender's earlier average amount.
- Sender history available indicator.
- Receiver history available indicator.

The target, raw sender and receiver IDs, balance columns, row_id, and isFlaggedFraud are excluded from model predictors. IDs support history calculations but are not model inputs. The target is kept separately from the feature matrix.

Historical features use transactions from strictly earlier hourly steps. All transactions in the same step use the same prior-history snapshot; history is updated after the complete step is processed. The implementation uses chunked processing and temporary SQLite state so it can carry history across chunk boundaries without loading the entire source as one DataFrame.

For a new API request, the caller supplies all six historical feature values. The API does not query a history store or calculate these values.

## 6. Training methodology

The split uses whole hourly steps in chronological order:

| Split | Steps | Rows | Fraud cases | Fraud prevalence |
|---|---:|---:|---:|---:|
| Train | 1-323 | 4,463,587 | 3,643 | 0.0816% |
| Validation | 324-377 | 943,289 | 560 | 0.0594% |
| Test | 378-743 | 955,744 | 4,010 | 0.4196% |

Only training negatives are downsampled. The training run retained 5% of training negatives and all training fraud cases, producing 226,714 sampled rows. Validation and test retain their original class distributions.

Logistic Regression provides a simple baseline. LightGBM is a tree-based model used as the main comparison. Logistic Regression uses balanced class weights. LightGBM uses a positive-class weight based on the sampled training distribution and early stopping on validation Average Precision.

LightGBM was selected by validation Average Precision. Each model's score threshold was selected on validation data by maximizing F2, which gives recall more weight than precision. Test data was not used to select a model or threshold. LightGBM's saved best iteration is 107.

## 7. Model evaluation

Average Precision summarizes how well a model ranks fraud across thresholds. Precision is the share of flagged transactions that are fraud. Recall is the share of fraud cases detected. F2 combines precision and recall while weighting recall more heavily.

Accuracy is not a useful primary metric for this dataset: predicting every transaction as non-fraud would still be about 99.87% accurate overall, while detecting none of the 8,213 fraud cases.

| Model | Split | Average Precision | Precision | Recall | F2 | False positives | Fraud missed | Threshold |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Validation | 0.00862 | 0.01327 | 0.31429 | 0.05676 | 13,087 | 384 | 0.8759233 |
| LightGBM | Validation | 0.18772 | 0.70769 | 0.16429 | 0.19409 | 38 | 468 | 0.9820836 |
| Logistic Regression | Test | 0.16760 | 0.17692 | 0.29476 | 0.26011 | 5,499 | 2,828 | 0.8759233 |
| LightGBM | Test | 0.41421 | 0.95725 | 0.18429 | 0.21978 | 33 | 3,271 | 0.9820836 |

On validation, LightGBM has much higher precision and far fewer false positives than the baseline, but it detects only 92 of 560 fraud cases and misses 468. On test, it detects 739 of 4,010 and misses 3,271. Its selected threshold is conservative and has low recall.

Fraud prevalence rises from 0.0594% in validation to 0.4196% in test, and the test period covers later steps. This temporal distribution shift affects interpretation. The higher test Average Precision and precision do not establish that performance will improve on future or real-world transactions. They describe this later synthetic period only.

## 8. API documentation

The FastAPI app is exposed as app.main:app. During application startup, its lifespan loads the existing PredictionEngine once. The engine loads the committed LightGBM model and evaluation report, verifies their feature schema, and reads the saved threshold.

### Run locally

Use Python 3.12.10. In Windows PowerShell, check the installed version and create an environment:

    py -3.12 --version
    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

The committed model and report are included in the repository, so the API does not require the original dataset or prepared CSV files at runtime.

### Endpoints

- **GET /health** reports whether the prediction engine initialized. It returns HTTP 503 if the engine is unavailable.
- **POST /predict** accepts one transaction and returns a score, the saved threshold, and whether the score meets that threshold.
- **GET /docs** opens interactive API documentation at http://127.0.0.1:8000/docs.

Example POST /predict request:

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

| Request field | Meaning |
|---|---|
| amount | Non-negative transaction amount. |
| step | Whole-number hourly step from 1 through 743. |
| type | One of CASH_IN, CASH_OUT, DEBIT, PAYMENT, or TRANSFER. |
| sender_previous_tx_count | Sender transactions from strictly earlier steps. |
| receiver_previous_tx_count | Receiver transactions from strictly earlier steps. |
| sender_previous_avg_amount | Sender's average amount across strictly earlier steps; zero when there is no sender history. |
| amount_vs_sender_previous_avg | Amount divided by the sender's earlier average, or zero when that average is zero. |
| sender_history_available | 0 or 1, and must agree with the sender transaction count. |
| receiver_history_available | 0 or 1, and must agree with the receiver transaction count. |

The history values in this example are illustrative and internally consistent. They are not calculated from actual transaction history. In a real integration, the caller must supply valid values from an appropriate earlier-step history snapshot.

A response from the saved model for this example is:

    {
      "score": 0.007710557272857132,
      "threshold": 0.982083611869644,
      "threshold_exceeded": false
    }

The score is uncalibrated and must not be interpreted as a calibrated real-world fraud probability. Requests with invalid or extra fields return HTTP 422. If the prediction engine is unavailable, the API returns HTTP 503. Unexpected prediction errors return a generic HTTP 500 response.

### Public API pages

After the latest application changes have been deployed, use the [project homepage](https://fintech-transaction-risk-engine.onrender.com/), [Swagger UI](https://fintech-transaction-risk-engine.onrender.com/docs), [ReDoc reference](https://fintech-transaction-risk-engine.onrender.com/redoc), and [developer integration guide](https://fintech-transaction-risk-engine.onrender.com/guide). These pages are served by the same FastAPI application.

## 9. Deployment on Render

The repository includes a Python version pin in .python-version and a runtime-only dependency list in requirements-render.txt. The separate runtime list leaves development and analysis packages in requirements.txt.

For a Render Python Web Service, use:

**Build command**

    pip install -r requirements-render.txt

**Start command**

    uvicorn app.main:app --host 0.0.0.0 --port $PORT

Render provides PORT to the web service. No other application environment variables are required by this API.

The GitHub Actions workflow at .github/workflows/render-readiness.yml is configured to use Ubuntu and Python 3.12.10, install runtime and test-only dependencies, run pip check and the ordinary suite, then start the API and check its health and prediction endpoint. The workflow has not yet been verified by a successful GitHub Actions run. The API is deployed on Render; the homepage and guide links above reflect this source update and require it to be deployed before those new pages are available.

## 10. Repository structure

    app/
      main.py                         FastAPI app and lifecycle setup
      schemas.py                     Request and response validation
    src/
      eda.py                          Chunked dataset summaries and charts
      features.py                     Eight basic model features
      historical_features.py         Six earlier-step history features
      prepare_training_data.py       Chronological dataset preparation
      train.py                        Model fitting and evaluation
      predict.py                      Saved-model prediction engine
      validation_window_analysis.py  Fixed-threshold validation window analysis
    tests/
      test_api.py                     API validation tests with a fake engine
      test_predict.py                 Prediction engine unit tests
      test_historical_features.py    History and leakage tests
      test_real_paysim_inference.py  Opt-in real-data engine smoke test
      test_real_paysim_api_integration.py  Opt-in real-data API smoke test
    models/
      lightgbm_v2.joblib              Committed selected LightGBM model
      logistic_regression_v2.joblib   Committed comparison model
    reports/
      model_evaluation_v2.json        Committed metrics and selected threshold
      EDA summary tables and charts  Committed aggregate results
    data/
      raw/                            Original dataset; not committed
      processed/                      Row-level prepared files; not committed
      processed/split_summary.json   Committed aggregate split metadata
    .github/workflows/
      render-readiness.yml           Ubuntu deployment-readiness workflow
    .python-version                   Python version pin
    requirements.txt                 Full development dependencies
    requirements-render.txt          API runtime dependencies

The active v2 model pair, v2 evaluation report, aggregate EDA outputs, and split summary are tracked in Git. Raw PaySim data and row-level processed CSVs are excluded. Older model and evaluation artifacts remain local and are not the active inference pair. The private engineering context file is also excluded.

## 11. Testing and reproducibility

Run the ordinary suite on Windows:

    .\.venv\Scripts\python.exe -m unittest discover -s tests -v

The latest local ordinary run on Windows reported 58 passed, 2 skipped, and 0 failed. The skips are the opt-in real-data tests, which require local prepared test files and environment flags.

To run the real PaySim inference smoke test:

    $env:RUN_REAL_PAYSIM_SMOKE = "1"
    .\.venv\Scripts\python.exe -m unittest discover -s tests -p test_real_paysim_inference.py -v
    Remove-Item Env:RUN_REAL_PAYSIM_SMOKE

To run the real PaySim API integration test:

    $env:RUN_REAL_PAYSIM_API_SMOKE = "1"
    .\.venv\Scripts\python.exe -m unittest discover -s tests -p test_real_paysim_api_integration.py -v
    Remove-Item Env:RUN_REAL_PAYSIM_API_SMOKE

Both opt-in tests use the saved model and locally prepared test split. They sample a small number of held-out transactions and are smoke tests, not performance evaluations. The API integration smoke test was run locally on Windows with 5 fraud and 5 non-fraud examples, 10 successful predictions, and 0 errors. A Linux Actions result is still pending; a temporary isolated installation could not be completed because package-index access was blocked in that environment.

Reproducible training uses a random seed of 42 and a 5% sample of training negatives. To rebuild EDA, historical features, prepared splits, and models, first place the original PaySim CSV at data/raw/PS_20174392719_1491204439457_log.csv, then run:

    .\.venv\Scripts\python.exe src/eda.py
    .\.venv\Scripts\python.exe src/historical_features.py
    .\.venv\Scripts\python.exe src/prepare_training_data.py
    .\.venv\Scripts\python.exe src/train.py

These commands process millions of rows. They are not needed to run the API when the committed v2 model and report are present. Existing artifact overwrite protections should be followed.

## 12. Limitations and future improvements

- **Synthetic data:** PaySim results do not establish performance on real payment traffic or customer populations.
- **Uncalibrated score:** Negative sampling and class weighting affect score interpretation. No probability calibration has been performed.
- **Low recall:** At the selected LightGBM threshold, many fraud cases are missed. Thresholds were selected on validation data and should not be changed using test results.
- **Temporal shift:** Fraud prevalence differs between validation and test periods. The existing two-window validation analysis is useful for inspection, but it does not prove stability across new periods or datasets.
- **External history requirement:** The API does not own a transaction stream or historical state store. A real integration would need an upstream component to calculate the six features using strictly earlier transactions and consistent same-step snapshots.
- **Public API controls:** The API has no authentication, rate limiting, or explicit request-size limit. It is not intended for unrestricted or sensitive production traffic.
- **Deployment verification:** The GitHub Actions workflow has not yet completed a successful Ubuntu run. The homepage and guide in this source update still need a new Render deploy before they are available at the public links above.

Useful future work includes evaluating calibration on representative data, assessing performance across additional chronological periods, and designing a separate history service and public API protections before production-oriented use.

## 13. Conclusion

This project demonstrates a complete fraud-scoring workflow: explore synthetic transaction data, engineer leakage-aware features, evaluate models chronologically, package a selected model, validate requests, and expose predictions through FastAPI. It is a portfolio demonstration with clear limits, not a production banking fraud detection system.
