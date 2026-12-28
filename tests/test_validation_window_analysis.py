"""Unit tests for fixed-threshold temporal validation analysis."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.predict import EXPECTED_FEATURE_COLUMNS
from src.validation_window_analysis import (
    FIXED_THRESHOLD,
    analyze_validation_files,
    assign_validation_windows,
    calculate_window_metrics,
)


class FakeModel:
    """Return a known score based on amount and record inputs and iterations."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], int, list[float]]] = []

    def predict_proba(self, features: pd.DataFrame, num_iteration: int) -> np.ndarray:
        amounts = features["amount"].to_numpy(dtype="float64")
        scores = np.where(amounts >= 30, 0.99, 0.1)
        self.calls.append((tuple(features.columns), num_iteration, amounts.tolist()))
        return np.column_stack((1 - scores, scores))


class ValidationWindowAnalysisTests(unittest.TestCase):
    """Check windows, chunk alignment, fixed-threshold metrics, and edge cases."""

    def test_window_boundaries_are_inclusive_without_gaps_or_overlap(self) -> None:
        steps = np.array([324, 350, 351, 377], dtype="int16")
        masks = assign_validation_windows(steps)

        self.assertEqual(masks["steps_324_350"].tolist(), [True, True, False, False])
        self.assertEqual(masks["steps_351_377"].tolist(), [False, False, True, True])
        membership = masks["steps_324_350"].astype("int8") + masks["steps_351_377"].astype("int8")
        self.assertEqual(membership.tolist(), [1, 1, 1, 1])

    def test_rejects_steps_outside_configured_validation_windows(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly one"):
            assign_validation_windows(np.array([323, 324]))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            assign_validation_windows(np.array([377, 378]))

    def test_calculates_confusion_metrics_at_the_fixed_threshold(self) -> None:
        labels = np.array([1, 0, 1, 0], dtype="int8")
        scores = np.array([0.99, 0.99, 0.20, 0.10], dtype="float64")

        metrics = calculate_window_metrics(labels, scores)

        self.assertEqual(metrics["threshold"], FIXED_THRESHOLD)
        self.assertEqual(metrics["confusion_matrix_labels_0_1"], [[1, 1], [1, 1]])
        self.assertEqual(metrics["true_positive"], 1)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["true_negative"], 1)
        self.assertEqual(metrics["false_negative"], 1)
        self.assertEqual(metrics["fraud_detected"], 1)
        self.assertEqual(metrics["fraud_missed"], 1)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f2_score"], 0.5)
        self.assertAlmostEqual(metrics["average_precision"], 7 / 12)

    def test_rejects_any_threshold_other_than_the_saved_threshold(self) -> None:
        with self.assertRaisesRegex(ValueError, "existing fixed validation threshold"):
            calculate_window_metrics(np.array([0, 1]), np.array([0.2, 0.9]), threshold=0.5)

    def test_rejects_non_binary_target_values_without_integer_coercion(self) -> None:
        with self.assertRaisesRegex(ValueError, "only 0 and 1"):
            calculate_window_metrics(np.array([0.0, 1.5]), np.array([0.2, 0.9]))

    def test_empty_and_zero_fraud_windows_are_handled(self) -> None:
        empty = calculate_window_metrics(np.array([], dtype="int8"), np.array([], dtype="float64"))
        no_fraud = calculate_window_metrics(
            np.array([0, 0], dtype="int8"),
            np.array([0.1, 0.2], dtype="float64"),
        )

        self.assertEqual(empty["total_transactions"], 0)
        self.assertIsNone(empty["fraud_prevalence"])
        self.assertIsNone(empty["average_precision"])
        self.assertIsNone(empty["score_distribution"]["median"])
        self.assertEqual(no_fraud["fraud_count"], 0)
        self.assertEqual(no_fraud["fraud_prevalence"], 0)
        self.assertIsNone(no_fraud["average_precision"])
        self.assertEqual(no_fraud["recall"], 0)
        self.assertEqual(no_fraud["fraud_missed"], 0)

    def test_calculates_score_quantiles(self) -> None:
        metrics = calculate_window_metrics(
            np.array([0, 1, 0, 1], dtype="int8"),
            np.array([0.1, 0.2, 0.8, 0.99]),
        )
        scores = metrics["score_distribution"]

        self.assertEqual(scores["minimum"], 0.1)
        self.assertEqual(scores["maximum"], 0.99)
        self.assertAlmostEqual(scores["mean"], 0.5225)
        self.assertAlmostEqual(scores["median"], 0.5)
        self.assertAlmostEqual(scores["quantiles"]["p25"], 0.175)
        self.assertAlmostEqual(scores["quantiles"]["p75"], 0.8475)

    def test_chunked_files_keep_feature_and_label_alignment_and_use_no_tuner(self) -> None:
        with tempfile.TemporaryDirectory(prefix="window_analysis_test_") as directory:
            root = Path(directory)
            features_path = root / "validation_X.csv"
            labels_path = root / "validation_y.csv"
            rows = []
            for step, amount in ((324, 30), (350, 10), (351, 40), (377, 20)):
                row = {column: 0.0 for column in EXPECTED_FEATURE_COLUMNS}
                row["amount"] = float(amount)
                row["step"] = float(step)
                rows.append(row)
            pd.DataFrame(rows, columns=EXPECTED_FEATURE_COLUMNS).to_csv(features_path, index=False)
            pd.DataFrame({"isFraud": [1, 0, 1, 0]}).to_csv(labels_path, index=False)

            model = FakeModel()
            engine = SimpleNamespace(
                threshold=FIXED_THRESHOLD,
                best_iteration=107,
                model=model,
            )
            with patch("src.train.choose_f2_threshold") as threshold_selector:
                results = analyze_validation_files(
                    features_path,
                    labels_path,
                    prediction_engine=engine,
                    expected_rows=4,
                    chunk_size=2,
                )

        threshold_selector.assert_not_called()
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(model.calls[0][0], EXPECTED_FEATURE_COLUMNS)
        self.assertEqual(model.calls[0][1], 107)
        self.assertEqual(model.calls[0][2], [30.0, 10.0])
        self.assertEqual(model.calls[1][2], [40.0, 20.0])
        self.assertEqual(results["steps_324_350"]["fraud_count"], 1)
        self.assertEqual(results["steps_351_377"]["fraud_count"], 1)
        self.assertEqual(results["steps_324_350"]["true_positive"], 1)
        self.assertEqual(results["steps_351_377"]["true_positive"], 1)

    def test_rejects_misaligned_chunks_and_unexpected_row_count(self) -> None:
        with tempfile.TemporaryDirectory(prefix="window_alignment_test_") as directory:
            root = Path(directory)
            features_path = root / "validation_X.csv"
            labels_path = root / "validation_y.csv"
            row = {column: 0.0 for column in EXPECTED_FEATURE_COLUMNS}
            row["step"] = 324
            pd.DataFrame([row, row], columns=EXPECTED_FEATURE_COLUMNS).to_csv(features_path, index=False)
            pd.DataFrame({"isFraud": [0]}).to_csv(labels_path, index=False)
            engine = SimpleNamespace(threshold=FIXED_THRESHOLD, best_iteration=1, model=FakeModel())

            with self.assertRaisesRegex(ValueError, "different row counts"):
                analyze_validation_files(features_path, labels_path, engine, expected_rows=2, chunk_size=1)

            pd.DataFrame({"isFraud": [0, 1]}).to_csv(labels_path, index=False)
            with self.assertRaisesRegex(ValueError, "expected 3"):
                analyze_validation_files(features_path, labels_path, engine, expected_rows=3, chunk_size=1)


if __name__ == "__main__":
    unittest.main()
