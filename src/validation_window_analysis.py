"""Read-only fixed-threshold analysis of chronological validation windows."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

if __package__:
    from .predict import (
        EXPECTED_FEATURE_COLUMNS,
        PROJECT_ROOT,
        PredictionEngine,
    )
else:  # Support ``python src/validation_window_analysis.py`` from the project root.
    from predict import EXPECTED_FEATURE_COLUMNS, PROJECT_ROOT, PredictionEngine


FIXED_THRESHOLD = 0.982083611869644
WINDOW_BOUNDS: dict[str, tuple[int, int]] = {
    "steps_324_350": (324, 350),
    "steps_351_377": (351, 377),
}
DEFAULT_CHUNK_SIZE = 100_000
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SCORE_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)


def assign_validation_windows(steps: np.ndarray) -> dict[str, np.ndarray]:
    """Return non-overlapping masks for every validation step 324 through 377."""
    step_values = np.asarray(steps)
    if step_values.ndim != 1:
        raise ValueError("steps must be a one-dimensional array.")
    if not np.isfinite(step_values).all() or not np.equal(step_values, np.floor(step_values)).all():
        raise ValueError("validation steps must be finite whole numbers.")

    membership = np.zeros(len(step_values), dtype="uint8")
    masks: dict[str, np.ndarray] = {}
    for window_name, (first_step, last_step) in WINDOW_BOUNDS.items():
        mask = (step_values >= first_step) & (step_values <= last_step)
        masks[window_name] = mask
        membership += mask.astype("uint8")
    if np.any(membership != 1):
        raise ValueError("Every validation row must belong to exactly one configured window.")
    return masks


def calculate_window_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float = FIXED_THRESHOLD,
) -> dict[str, Any]:
    """Calculate ranking, threshold, confusion, and score-distribution metrics."""
    raw_labels = np.asarray(labels)
    scores = np.asarray(scores, dtype="float64")
    if raw_labels.ndim != 1 or scores.ndim != 1 or len(raw_labels) != len(scores):
        raise ValueError("labels and scores must be one-dimensional and aligned.")
    if not np.isfinite(raw_labels).all() or not np.isin(raw_labels, (0, 1)).all():
        raise ValueError("labels must contain only 0 and 1.")
    labels = raw_labels.astype("int8", copy=False)
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("scores must be finite values between zero and one.")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("threshold must be a finite number between zero and one.")
    if not math.isfinite(float(threshold)) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be a finite number between zero and one.")
    if float(threshold) != FIXED_THRESHOLD:
        raise ValueError("Temporal analysis must use the existing fixed validation threshold.")

    total = len(labels)
    fraud = int(np.count_nonzero(labels == 1))
    non_fraud = total - fraud
    predicted_fraud = scores >= threshold
    true_positive = int(np.count_nonzero(predicted_fraud & (labels == 1)))
    false_positive = int(np.count_nonzero(predicted_fraud & (labels == 0)))
    false_negative = fraud - true_positive
    true_negative = non_fraud - false_positive

    precision_denominator = true_positive + false_positive
    precision = true_positive / precision_denominator if precision_denominator else 0.0
    recall = true_positive / fraud if fraud else 0.0
    f2_denominator = 4 * precision + recall
    f2 = 5 * precision * recall / f2_denominator if f2_denominator else 0.0
    average_precision = (
        float(average_precision_score(labels, scores)) if fraud else None
    )

    if total:
        quantiles = np.quantile(scores, SCORE_QUANTILES)
        score_summary = {
            "minimum": float(scores.min()),
            "maximum": float(scores.max()),
            "mean": float(scores.mean()),
            "median": float(np.median(scores)),
            "quantiles": {
                f"p{int(quantile * 100)}": float(value)
                for quantile, value in zip(SCORE_QUANTILES, quantiles, strict=True)
            },
        }
    else:
        score_summary = {
            "minimum": None,
            "maximum": None,
            "mean": None,
            "median": None,
            "quantiles": {f"p{int(q * 100)}": None for q in SCORE_QUANTILES},
        }

    return {
        "total_transactions": total,
        "fraud_count": fraud,
        "non_fraud_count": non_fraud,
        "fraud_prevalence": fraud / total if total else None,
        "average_precision": average_precision,
        "precision": precision,
        "recall": recall,
        "f2_score": f2,
        "threshold": float(threshold),
        "confusion_matrix_labels_0_1": [
            [true_negative, false_positive],
            [false_negative, true_positive],
        ],
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "fraud_detected": true_positive,
        "fraud_missed": false_negative,
        "score_distribution": score_summary,
    }


def analyze_validation_files(
    features_path: Path,
    labels_path: Path,
    prediction_engine: PredictionEngine,
    expected_rows: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, dict[str, Any]]:
    """Score validation feature chunks and summarize the two fixed windows."""
    features_path = Path(features_path)
    labels_path = Path(labels_path)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if expected_rows < 0:
        raise ValueError("expected_rows must be non-negative.")
    if prediction_engine.threshold != FIXED_THRESHOLD:
        raise ValueError("The loaded PredictionEngine threshold does not match the required fixed threshold.")

    feature_header = pd.read_csv(features_path, nrows=0).columns.tolist()
    label_header = pd.read_csv(labels_path, nrows=0).columns.tolist()
    if feature_header != list(EXPECTED_FEATURE_COLUMNS):
        raise ValueError("Validation feature columns do not match the expected 14-feature schema.")
    if label_header != ["isFraud"]:
        raise ValueError("Validation target file must contain only isFraud.")

    feature_reader = pd.read_csv(
        features_path,
        dtype={column: "float32" for column in EXPECTED_FEATURE_COLUMNS},
        chunksize=chunk_size,
    )
    label_reader = pd.read_csv(
        labels_path,
        dtype={"isFraud": "float32"},
        chunksize=chunk_size,
    )
    labels_by_window: dict[str, list[np.ndarray]] = {name: [] for name in WINDOW_BOUNDS}
    scores_by_window: dict[str, list[np.ndarray]] = {name: [] for name in WINDOW_BOUNDS}
    rows_seen = 0

    feature_chunks = iter(feature_reader)
    label_chunks = iter(label_reader)
    try:
        while True:
            feature_chunk = next(feature_chunks, None)
            label_chunk = next(label_chunks, None)
            if feature_chunk is None and label_chunk is None:
                break
            if feature_chunk is None or label_chunk is None:
                raise ValueError("Validation feature and target files have different row counts.")
            if len(feature_chunk) != len(label_chunk):
                raise ValueError("Validation feature and target chunks are not aligned.")
            feature_values = feature_chunk.to_numpy(dtype="float32")
            if not np.isfinite(feature_values).all():
                raise ValueError("Validation features contain missing or non-finite values.")
            raw_labels = label_chunk["isFraud"].to_numpy(dtype="float32")
            if not np.isfinite(raw_labels).all() or not np.isin(raw_labels, (0, 1)).all():
                raise ValueError("Validation labels must contain only 0 and 1.")
            labels = raw_labels.astype("int8", copy=False)

            steps = feature_chunk["step"].to_numpy(dtype="float64")
            masks = assign_validation_windows(steps)
            scores = np.asarray(
                prediction_engine.model.predict_proba(
                    feature_chunk,
                    num_iteration=prediction_engine.best_iteration,
                ),
                dtype="float64",
            )
            if scores.shape != (len(feature_chunk), 2):
                raise ValueError("The saved model returned an invalid score matrix.")
            fraud_scores = scores[:, 1]
            if not np.isfinite(fraud_scores).all() or (fraud_scores < 0).any() or (fraud_scores > 1).any():
                raise ValueError("The saved model returned a non-finite or out-of-range score.")

            for window_name, mask in masks.items():
                if mask.any():
                    labels_by_window[window_name].append(labels[mask].copy())
                    scores_by_window[window_name].append(fraud_scores[mask].copy())
            rows_seen += len(feature_chunk)
    finally:
        feature_reader.close()
        label_reader.close()

    if rows_seen != expected_rows:
        raise ValueError(f"Read {rows_seen} validation rows; expected {expected_rows}.")

    results: dict[str, dict[str, Any]] = {}
    for window_name in WINDOW_BOUNDS:
        window_labels = (
            np.concatenate(labels_by_window[window_name])
            if labels_by_window[window_name]
            else np.array([], dtype="int8")
        )
        window_scores = (
            np.concatenate(scores_by_window[window_name])
            if scores_by_window[window_name]
            else np.array([], dtype="float64")
        )
        results[window_name] = calculate_window_metrics(
            window_labels,
            window_scores,
            prediction_engine.threshold,
        )
    return results


def run_validation_window_analysis(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, dict[str, Any]]:
    """Load the saved model/report and analyze only the prepared validation split."""
    prediction_engine = PredictionEngine()
    report = json.loads(prediction_engine.report_path.read_text(encoding="utf-8"))
    validation_summary = report["split_summary"]["splits"]["validation"]
    if (
        validation_summary["first_step"] != 324
        or validation_summary["last_step"] != 377
    ):
        raise ValueError("The evaluation report does not describe validation steps 324 through 377.")

    processed_dir = Path(processed_dir)
    return analyze_validation_files(
        processed_dir / "validation_X.csv",
        processed_dir / "validation_y.csv",
        prediction_engine,
        expected_rows=int(validation_summary["rows"]),
        chunk_size=chunk_size,
    )


def print_comparison(results: Mapping[str, Mapping[str, Any]]) -> None:
    """Print a readable comparison without writing a report file."""
    print(f"Validation temporal windows - fixed threshold {FIXED_THRESHOLD:.15f}")
    for name, metrics in results.items():
        first_step, last_step = WINDOW_BOUNDS[name]
        prevalence = metrics["fraud_prevalence"]
        average_precision = metrics["average_precision"]
        scores = metrics["score_distribution"]
        print(f"\n{name}: steps {first_step}-{last_step}")
        print(
            f"  Transactions: {metrics['total_transactions']:,}  |  "
            f"Fraud: {metrics['fraud_count']:,}  |  "
            f"Non-fraud: {metrics['non_fraud_count']:,}"
        )
        print(
            "  Fraud prevalence: "
            + (f"{prevalence:.4%}" if prevalence is not None else "N/A")
        )
        print(
            "  Average Precision: "
            + (f"{average_precision:.6f}" if average_precision is not None else "N/A (no fraud labels)")
        )
        print(
            f"  Precision: {metrics['precision']:.6f}  |  "
            f"Recall: {metrics['recall']:.6f}  |  F2: {metrics['f2_score']:.6f}"
        )
        print(f"  Confusion matrix [[TN, FP], [FN, TP]]: {metrics['confusion_matrix_labels_0_1']}")
        print(
            f"  Fraud detected: {metrics['fraud_detected']:,}  |  "
            f"Fraud missed: {metrics['fraud_missed']:,}"
        )
        if metrics["total_transactions"]:
            quantiles = scores["quantiles"]
            print(
                f"  Score min/max/mean/median: {scores['minimum']:.6f} / "
                f"{scores['maximum']:.6f} / {scores['mean']:.6f} / {scores['median']:.6f}"
            )
            print(
                "  Score quantiles p10/p25/p75/p90/p95/p99: "
                + "/".join(
                    f"{quantiles[name]:.6f}"
                    for name in ("p10", "p25", "p75", "p90", "p95", "p99")
                )
            )
        else:
            print("  Score distribution: N/A (empty window)")


def main() -> None:
    """Run the read-only comparison and print it to the console."""
    import argparse

    parser = argparse.ArgumentParser(description="Analyze fixed-threshold validation time windows.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--chunksize", type=int, default=DEFAULT_CHUNK_SIZE)
    args = parser.parse_args()
    print_comparison(run_validation_window_analysis(args.processed_dir, args.chunksize))


if __name__ == "__main__":
    main()
