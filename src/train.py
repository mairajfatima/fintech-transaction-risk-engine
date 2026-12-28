"""Train and evaluate a Logistic Regression and LightGBM fraud baseline."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if __package__:
    from .prepare_training_data import (
        BASIC_FEATURE_COLUMNS,
        DEFAULT_CHUNK_SIZE,
        MODEL_FEATURE_COLUMNS,
        SPLIT_FILENAMES,
        validate_prepared_splits,
    )
else:  # Support ``python src/train.py`` from the project root.
    from prepare_training_data import (
        BASIC_FEATURE_COLUMNS,
        DEFAULT_CHUNK_SIZE,
        MODEL_FEATURE_COLUMNS,
        SPLIT_FILENAMES,
        validate_prepared_splits,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "model_evaluation_v2.json"
RANDOM_SEED = 42
NEGATIVE_SAMPLE_FRACTION = 0.05
TRAINING_CHUNK_SIZE = 100_000
LOGISTIC_MODEL_NAME = "logistic_regression_v2.joblib"
LIGHTGBM_MODEL_NAME = "lightgbm_v2.joblib"
VALIDATION_CANDIDATE_THRESHOLDS = (0.25, 0.50, 0.75, 0.90, 0.95, 0.98, 0.99)

TYPE_FEATURES = tuple(column for column in BASIC_FEATURE_COLUMNS if column.startswith("type_"))
NUMERIC_FEATURES = tuple(column for column in MODEL_FEATURE_COLUMNS if column not in TYPE_FEATURES)


def choose_f2_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Choose the probability threshold with the best validation F2 score."""
    y_true = np.asarray(y_true, dtype="int8")
    probabilities = np.asarray(probabilities, dtype="float64")
    if y_true.ndim != 1 or probabilities.ndim != 1 or len(y_true) != len(probabilities):
        raise ValueError("Target and probability arrays must be one-dimensional and aligned.")
    if len(y_true) == 0 or not np.isin(y_true, (0, 1)).all():
        raise ValueError("Threshold selection requires non-empty binary target labels.")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Predicted probabilities must be finite values between zero and one.")

    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if thresholds.size == 0:
        return 0.5
    precision = precision[:-1]
    recall = recall[:-1]
    denominator = 4 * precision + recall
    f2_scores = np.divide(
        5 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best_index = int(np.argmax(f2_scores))
    return float(thresholds[best_index])


def evaluate_at_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Report threshold-free AP and thresholded fraud metrics and support."""
    y_true = np.asarray(y_true, dtype="int8")
    probabilities = np.asarray(probabilities, dtype="float64")
    if len(y_true) != len(probabilities):
        raise ValueError("Target and probability arrays must have matching lengths.")
    predicted = (probabilities >= threshold).astype("int8")
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    return {
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f2_score": float(fbeta_score(y_true, predicted, beta=2, zero_division=0)),
        "confusion_matrix_labels_0_1": matrix.tolist(),
        "non_fraud_support": int(np.count_nonzero(y_true == 0)),
        "fraud_support": int(np.count_nonzero(y_true == 1)),
        "fraud_detected": int(matrix[1, 1]),
        "fraud_missed": int(matrix[1, 0]),
        "false_positives": int(matrix[0, 1]),
        "threshold": float(threshold),
    }


def threshold_tradeoffs(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    candidate_thresholds: tuple[float, ...] = VALIDATION_CANDIDATE_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Summarize validation precision/recall/F2 trade-offs at fixed cutoffs."""
    y_true = np.asarray(y_true, dtype="int8")
    probabilities = np.asarray(probabilities, dtype="float64")
    if len(y_true) != len(probabilities) or len(y_true) == 0:
        raise ValueError("Threshold trade-offs require non-empty aligned arrays.")
    if not np.isin(y_true, (0, 1)).all():
        raise ValueError("Threshold trade-offs require binary target labels.")

    rows: list[dict[str, Any]] = []
    fraud_support = int(np.count_nonzero(y_true == 1))
    for threshold in candidate_thresholds:
        predicted_fraud = probabilities >= threshold
        true_positive = int(np.count_nonzero(predicted_fraud & (y_true == 1)))
        false_positive = int(np.count_nonzero(predicted_fraud & (y_true == 0)))
        false_negative = fraud_support - true_positive
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / fraud_support if fraud_support else 0.0
        denominator = 4 * precision + recall
        f2_score = 5 * precision * recall / denominator if denominator else 0.0
        rows.append(
            {
                "threshold": float(threshold),
                "precision": precision,
                "recall": recall,
                "f2_score": f2_score,
                "fraud_detected": true_positive,
                "fraud_missed": false_negative,
                "false_positives": false_positive,
            }
        )
    return rows


def _read_training_sample(
    processed_dir: Path,
    negative_fraction: float = NEGATIVE_SAMPLE_FRACTION,
    seed: int = RANDOM_SEED,
    chunk_size: int = TRAINING_CHUNK_SIZE,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, int]]:
    """Keep every training fraud row and sample negatives reproducibly by chunk."""
    if not (0 < negative_fraction <= 1):
        raise ValueError("negative_fraction must be greater than zero and at most one.")
    x_path = processed_dir / SPLIT_FILENAMES["train"][0]
    y_path = processed_dir / SPLIT_FILENAMES["train"][1]
    x_reader = pd.read_csv(x_path, chunksize=chunk_size)
    y_reader = pd.read_csv(y_path, chunksize=chunk_size)
    random_generator = np.random.default_rng(seed)
    sampled_features: list[np.ndarray] = []
    sampled_targets: list[np.ndarray] = []
    seen_rows = 0
    selected_negatives = 0
    selected_frauds = 0
    try:
        while True:
            x_chunk = next(x_reader, None)
            y_chunk = next(y_reader, None)
            if x_chunk is None and y_chunk is None:
                break
            if x_chunk is None or y_chunk is None or len(x_chunk) != len(y_chunk):
                raise ValueError("Training feature and target chunks are not aligned.")
            if tuple(x_chunk.columns) != MODEL_FEATURE_COLUMNS:
                raise ValueError("Training feature schema changed before model fitting.")
            labels = y_chunk["isFraud"].to_numpy(dtype="int8")
            keep = (labels == 1) | ((labels == 0) & (random_generator.random(len(labels)) < negative_fraction))
            if keep.any():
                sampled_features.append(x_chunk.loc[keep].to_numpy(dtype="float32", copy=True))
                sampled_targets.append(labels[keep].copy())
                selected_frauds += int(np.count_nonzero(labels[keep] == 1))
                selected_negatives += int(np.count_nonzero(labels[keep] == 0))
            seen_rows += len(x_chunk)
    finally:
        x_reader.close()
        y_reader.close()

    if not sampled_features:
        raise ValueError("The training sample is empty.")
    y_sample = np.concatenate(sampled_targets)
    if not np.any(y_sample == 0) or not np.any(y_sample == 1):
        raise ValueError("The sampled training data must contain both target classes.")
    X_sample = pd.DataFrame(np.concatenate(sampled_features), columns=MODEL_FEATURE_COLUMNS)
    return X_sample, y_sample, {
        "training_rows_seen": seen_rows,
        "sample_rows": int(len(y_sample)),
        "sample_fraud": selected_frauds,
        "sample_non_fraud": selected_negatives,
        "negative_sampling_fraction": negative_fraction,
        "random_seed": seed,
        "chunk_size": chunk_size,
    }


def _read_full_evaluation_split(processed_dir: Path, split: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Load one validation/test split as float32 model input, not both at once."""
    x_name, y_name = SPLIT_FILENAMES[split]
    X = pd.read_csv(processed_dir / x_name, dtype={column: "float32" for column in MODEL_FEATURE_COLUMNS})
    y_frame = pd.read_csv(processed_dir / y_name, dtype={"isFraud": "int8"})
    if tuple(X.columns) != MODEL_FEATURE_COLUMNS or len(X) != len(y_frame):
        raise ValueError(f"The {split} feature and target files are not aligned.")
    if not np.isfinite(X.to_numpy(dtype="float32")).all():
        raise ValueError(f"The {split} features contain non-finite values.")
    return X, y_frame["isFraud"].to_numpy(dtype="int8")


def _build_logistic_pipeline() -> Pipeline:
    """Scale numeric columns while passing fixed one-hot columns through."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), list(NUMERIC_FEATURES)),
            ("transaction_type", "passthrough", list(TYPE_FEATURES)),
        ],
        remainder="drop",
    )
    classifier = LogisticRegression(
        class_weight="balanced",
        solver="lbfgs",
        max_iter=500,
        C=1.0,
        random_state=RANDOM_SEED,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def _feature_importance(model: Any, model_kind: str) -> list[dict[str, Any]]:
    """Return global model-based importance, clearly labeled by method."""
    if model_kind == "lightgbm":
        values = model.booster_.feature_importance(importance_type="gain")
        names = model.booster_.feature_name()
        method = "LightGBM gain importance (global, not causal)"
    else:
        preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["classifier"]
        names = preprocessor.get_feature_names_out()
        values = classifier.coef_[0]
        method = (
            "Signed Logistic Regression coefficients (numeric features standardized; "
            "transaction-type one-hot features not standardized; ranked by absolute "
            "coefficient magnitude; global associations, not causal effects)"
        )
    ranked = sorted(zip(names, values, strict=True), key=lambda item: abs(float(item[1])), reverse=True)
    return [
        {"feature": str(name), "importance": float(value), "method": method}
        for name, value in ranked
    ]


def train_models(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    model_dir: Path = DEFAULT_MODEL_DIR,
    report_path: Path = DEFAULT_REPORT,
    overwrite_existing: bool = False,
) -> dict[str, Any]:
    """Validate prepared splits, train two baselines, and evaluate on holdout."""
    processed_dir = Path(processed_dir)
    model_dir = Path(model_dir)
    report_path = Path(report_path)
    split_summary = validate_prepared_splits(processed_dir)
    if split_summary["total_rows"] != 6_362_620:
        raise ValueError(
            f"Prepared data contains {split_summary['total_rows']} rows; expected 6,362,620."
        )
    if split_summary["splits"]["validation"]["fraud"] == 0 or split_summary["splits"]["test"]["fraud"] == 0:
        raise ValueError("Validation and test must both contain fraud before training.")

    artifact_paths = [
        model_dir / LOGISTIC_MODEL_NAME,
        model_dir / LIGHTGBM_MODEL_NAME,
        report_path,
    ]
    existing = [path for path in artifact_paths if path.exists()]
    if existing and not overwrite_existing:
        raise FileExistsError("Refusing to overwrite: " + ", ".join(str(path) for path in existing))
    model_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    X_train, y_train, sample_summary = _read_training_sample(processed_dir)
    X_validation, y_validation = _read_full_evaluation_split(processed_dir, "validation")

    logistic_pipeline = _build_logistic_pipeline()
    logistic_pipeline.fit(X_train, y_train)
    logistic_validation_probabilities = logistic_pipeline.predict_proba(X_validation)[:, 1]
    logistic_threshold = choose_f2_threshold(y_validation, logistic_validation_probabilities)
    logistic_validation_metrics = evaluate_at_threshold(
        y_validation,
        logistic_validation_probabilities,
        logistic_threshold,
    )
    logistic_validation_metrics["best_iteration"] = None
    logistic_threshold_tradeoffs = threshold_tradeoffs(y_validation, logistic_validation_probabilities)
    del logistic_validation_probabilities

    sample_fraud = int(np.count_nonzero(y_train == 1))
    sample_non_fraud = int(np.count_nonzero(y_train == 0))
    lightgbm_model = lgb.LGBMClassifier(
        objective="binary",
        metric="average_precision",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=30,
        colsample_bytree=0.9,
        subsample=0.9,
        subsample_freq=1,
        reg_lambda=1.0,
        scale_pos_weight=sample_non_fraud / sample_fraud,
        random_state=RANDOM_SEED,
        n_jobs=2,
        verbosity=-1,
    )
    lightgbm_model.fit(
        X_train,
        y_train,
        eval_set=[(X_validation, y_validation)],
        eval_metric="average_precision",
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=50,
                first_metric_only=True,
                verbose=False,
            )
        ],
    )
    lightgbm_validation_probabilities = lightgbm_model.predict_proba(
        X_validation,
        num_iteration=lightgbm_model.best_iteration_,
    )[:, 1]
    lightgbm_threshold = choose_f2_threshold(y_validation, lightgbm_validation_probabilities)
    lightgbm_validation_metrics = evaluate_at_threshold(
        y_validation,
        lightgbm_validation_probabilities,
        lightgbm_threshold,
    )
    lightgbm_validation_metrics["best_iteration"] = int(lightgbm_model.best_iteration_ or 0)
    lightgbm_threshold_tradeoffs = threshold_tradeoffs(y_validation, lightgbm_validation_probabilities)
    del lightgbm_validation_probabilities
    del X_validation, y_validation

    validation_ap = {
        "logistic_regression": logistic_validation_metrics["average_precision"],
        "lightgbm": lightgbm_validation_metrics["average_precision"],
    }
    selected_model_name = max(validation_ap, key=validation_ap.get)
    selected_threshold = (
        logistic_threshold if selected_model_name == "logistic_regression" else lightgbm_threshold
    )

    X_test, y_test = _read_full_evaluation_split(processed_dir, "test")
    logistic_test_probabilities = logistic_pipeline.predict_proba(X_test)[:, 1]
    logistic_test_metrics = evaluate_at_threshold(y_test, logistic_test_probabilities, logistic_threshold)
    logistic_test_metrics["best_iteration"] = None
    del logistic_test_probabilities
    lightgbm_test_probabilities = lightgbm_model.predict_proba(
        X_test,
        num_iteration=lightgbm_model.best_iteration_,
    )[:, 1]
    lightgbm_test_metrics = evaluate_at_threshold(y_test, lightgbm_test_probabilities, lightgbm_threshold)
    lightgbm_test_metrics["best_iteration"] = int(lightgbm_model.best_iteration_ or 0)
    del lightgbm_test_probabilities
    del X_test, y_test, X_train, y_train

    importance = {
        "logistic_regression": _feature_importance(logistic_pipeline, "logistic_regression"),
        "lightgbm": _feature_importance(lightgbm_model, "lightgbm"),
    }
    report: dict[str, Any] = {
        "dataset": "PaySim synthetic mobile-money transactions",
        "target": "isFraud",
        "features": list(MODEL_FEATURE_COLUMNS),
        "excluded_predictors": [
            "isFraud (target)",
            "isFlaggedFraud",
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
            "nameOrig",
            "nameDest",
            "row_id",
        ],
        "split_summary": split_summary,
        "training_sample": sample_summary,
        "model_parameters": {
            "logistic_regression": {
                "class_weight": "balanced",
                "solver": "lbfgs",
                "max_iter": 500,
                "C": 1.0,
                "random_state": RANDOM_SEED,
            },
            "lightgbm": {
                "objective": "binary",
                "metric": "average_precision",
                "n_estimators": 500,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "min_child_samples": 30,
                "scale_pos_weight": sample_non_fraud / sample_fraud,
                "early_stopping_rounds": 50,
                "early_stopping_metric": "average_precision",
                "early_stopping_first_metric_only": True,
                "best_iteration": int(lightgbm_model.best_iteration_ or 0),
                "random_state": RANDOM_SEED,
                "n_jobs": 2,
            },
        },
        "threshold_method": "For each model, select the validation threshold that maximizes F2; F2 weights recall more than precision. Test data is not used to choose thresholds.",
        "selected_model_by_validation_average_precision": selected_model_name,
        "selected_model_threshold": selected_threshold,
        "validation_metrics": {
            "logistic_regression": logistic_validation_metrics,
            "lightgbm": lightgbm_validation_metrics,
        },
        "validation_threshold_tradeoffs": {
            "candidate_thresholds": list(VALIDATION_CANDIDATE_THRESHOLDS),
            "logistic_regression": logistic_threshold_tradeoffs,
            "lightgbm": lightgbm_threshold_tradeoffs,
        },
        "test_metrics_at_validation_threshold": {
            "logistic_regression": logistic_test_metrics,
            "lightgbm": lightgbm_test_metrics,
        },
        "global_feature_importance": importance,
        "explainability_note": "These are global model-based importances, not causal or per-transaction explanations. SHAP was not run because the environment has limited available memory and these baselines already provide global importance measures.",
        "artifacts": {
            "logistic_regression": str(model_dir / LOGISTIC_MODEL_NAME),
            "lightgbm": str(model_dir / LIGHTGBM_MODEL_NAME),
            "evaluation_report": str(report_path),
        },
    }

    # Write through sibling temporary files so incomplete artifacts are not
    # presented as finished model/report outputs.
    with tempfile.TemporaryDirectory(prefix="model_artifacts_", dir=model_dir) as temp_directory:
        temp_dir = Path(temp_directory)
        logistic_temp = temp_dir / LOGISTIC_MODEL_NAME
        lightgbm_temp = temp_dir / LIGHTGBM_MODEL_NAME
        report_temp = temp_dir / report_path.name
        joblib.dump(logistic_pipeline, logistic_temp)
        joblib.dump(lightgbm_model, lightgbm_temp)
        report_temp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if report_path.parent != model_dir:
            # Stage the report beside its destination before the final rename.
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", prefix="model_evaluation_", suffix=".tmp",
                dir=report_path.parent, delete=False,
            ) as temporary_report:
                temporary_report.write(json.dumps(report, indent=2))
                report_sidecar = Path(temporary_report.name)
            report_temp_to_publish = report_sidecar
        else:
            report_temp_to_publish = report_temp
        # Paths were checked before training; publish the three completed artifacts.
        logistic_temp.replace(model_dir / LOGISTIC_MODEL_NAME)
        lightgbm_temp.replace(model_dir / LIGHTGBM_MODEL_NAME)
        report_temp_to_publish.replace(report_path)

    return report


def main() -> None:
    """Validate, train and report using the default project paths."""
    import argparse

    parser = argparse.ArgumentParser(description="Train PaySim baseline models.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace model/report artifacts from an earlier run after confirmation by the caller.",
    )
    args = parser.parse_args()
    report = train_models(overwrite_existing=args.overwrite)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
