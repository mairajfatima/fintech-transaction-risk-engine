"""Tests for chronological split planning and prepared X/y alignment."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.prepare_training_data import (
    FORBIDDEN_FEATURE_COLUMNS,
    MODEL_FEATURE_COLUMNS,
    SPLIT_FILENAMES,
    choose_split_boundaries,
    prepare_training_data,
    validate_prepared_splits,
)


class TrainingDataPreparationTests(unittest.TestCase):
    """Check split boundaries, alignment, and feature exclusions."""

    def test_boundaries_are_whole_step_chronological(self) -> None:
        boundaries = choose_split_boundaries({step: 10 for step in range(1, 11)})
        self.assertLess(boundaries.train_last_step, boundaries.validation_last_step)
        self.assertLess(boundaries.validation_last_step, boundaries.test_last_step)
        self.assertEqual(boundaries.train_last_step, 7)

    def test_prepare_keeps_features_and_target_separate_and_aligned(self) -> None:
        with tempfile.TemporaryDirectory(prefix="prepare_test_") as directory:
            root = Path(directory)
            original = root / "original.csv"
            historical = root / "historical.csv"
            output_dir = root / "processed"

            original_rows = []
            historical_rows = []
            for step in range(1, 11):
                for label in (0, 1):
                    original_rows.append(
                        {
                            "step": step,
                            "type": "TRANSFER" if label else "PAYMENT",
                            "amount": float(step * 10 + label),
                            "isFraud": label,
                            "isFlaggedFraud": label,
                            "oldbalanceOrg": 99.0,
                            "newbalanceOrig": 1.0,
                            "oldbalanceDest": 0.0,
                            "newbalanceDest": 100.0,
                            "nameOrig": f"sender-{step}-{label}",
                            "nameDest": f"receiver-{step}-{label}",
                        }
                    )
                    historical_rows.append(
                        {
                            "row_id": len(historical_rows),
                            "sender_previous_tx_count": 0,
                            "receiver_previous_tx_count": 0,
                            "sender_previous_avg_amount": 0.0,
                            "amount_vs_sender_previous_avg": 0.0,
                            "sender_history_available": 0,
                            "receiver_history_available": 0,
                        }
                    )
            pd.DataFrame(original_rows).to_csv(original, index=False)
            pd.DataFrame(historical_rows).to_csv(historical, index=False)

            summary = prepare_training_data(original, historical, output_dir, chunk_size=3)
            validated = validate_prepared_splits(output_dir, chunk_size=4)
            self.assertEqual(summary["total_rows"], len(original_rows))
            self.assertEqual(validated["total_rows"], len(original_rows))

            split_ranges = []
            for split, (x_name, y_name) in SPLIT_FILENAMES.items():
                X = pd.read_csv(output_dir / x_name)
                y = pd.read_csv(output_dir / y_name)
                self.assertEqual(tuple(X.columns), MODEL_FEATURE_COLUMNS)
                self.assertFalse(FORBIDDEN_FEATURE_COLUMNS.intersection(X.columns))
                self.assertEqual(y.columns.tolist(), ["isFraud"])
                self.assertEqual(len(X), len(y))
                self.assertEqual(X["step"].min(), summary["splits"][split]["first_step"])
                self.assertEqual(X["step"].max(), summary["splits"][split]["last_step"])
                split_ranges.append((int(X["step"].min()), int(X["step"].max())))
            self.assertLess(split_ranges[0][1], split_ranges[1][0])
            self.assertLess(split_ranges[1][1], split_ranges[2][0])

            # Both classes remain aligned in each split; step and label pattern
            # are intentionally simple and known from the synthetic source.
            for split, (_, y_name) in SPLIT_FILENAMES.items():
                labels = pd.read_csv(output_dir / y_name)["isFraud"]
                self.assertEqual(set(labels.unique()), {0, 1}, split)

    def test_misaligned_historical_row_id_stops_preparation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="prepare_misaligned_test_") as directory:
            root = Path(directory)
            original = root / "original.csv"
            historical = root / "historical.csv"
            output_dir = root / "processed"
            rows = [
                {"step": step, "type": "PAYMENT", "amount": 1.0, "isFraud": 1}
                for step in range(1, 7)
            ]
            pd.DataFrame(rows).to_csv(original, index=False)
            history = pd.DataFrame(
                {
                    "row_id": [10, 11, 12, 13, 14, 15],
                    "sender_previous_tx_count": [0] * 6,
                    "receiver_previous_tx_count": [0] * 6,
                    "sender_previous_avg_amount": [0.0] * 6,
                    "amount_vs_sender_previous_avg": [0.0] * 6,
                    "sender_history_available": [0] * 6,
                    "receiver_history_available": [0] * 6,
                }
            )
            history.to_csv(historical, index=False)

            with self.assertRaisesRegex(ValueError, "row_id alignment failed"):
                prepare_training_data(original, historical, output_dir, chunk_size=2)
            self.assertFalse((output_dir / "train_X.csv").exists())


if __name__ == "__main__":
    unittest.main()
