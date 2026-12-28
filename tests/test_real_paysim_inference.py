"""Opt-in smoke test using prepared real PaySim test-split transactions.

Set ``RUN_REAL_PAYSIM_SMOKE=1`` to run this test. Ordinary unit-test discovery
skips it because it depends on local model and prepared-data artifacts.
"""

from __future__ import annotations

import json
import math
import os
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features import TRANSACTION_TYPES
from src.predict import (
    DEFAULT_MODEL_PATH,
    DEFAULT_REPORT_PATH,
    EXPECTED_FEATURE_COLUMNS,
    REQUIRED_INPUT_COLUMNS,
    PredictionEngine,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "test_X.csv"
TEST_LABELS_PATH = PROJECT_ROOT / "data" / "processed" / "test_y.csv"
SAMPLES_PER_CLASS = 5
READ_CHUNK_SIZE = 25_000
RUN_SMOKE_TEST = os.environ.get("RUN_REAL_PAYSIM_SMOKE") == "1"


def _select_deterministic_rows() -> list[tuple[pd.Series, int]]:
    """Select the first five held-out rows of each class in source order."""
    selected: dict[int, list[tuple[pd.Series, int]]] = {0: [], 1: []}
    feature_reader = pd.read_csv(TEST_FEATURES_PATH, chunksize=READ_CHUNK_SIZE)
    label_reader = pd.read_csv(TEST_LABELS_PATH, chunksize=READ_CHUNK_SIZE)
    try:
        for feature_chunk, label_chunk in zip(feature_reader, label_reader, strict=True):
            if tuple(feature_chunk.columns) != EXPECTED_FEATURE_COLUMNS:
                raise AssertionError("Prepared test feature columns do not match the model schema.")
            if label_chunk.columns.tolist() != ["isFraud"]:
                raise AssertionError("Prepared test labels must contain only isFraud.")
            if len(feature_chunk) != len(label_chunk):
                raise AssertionError("Prepared test feature and label chunks are misaligned.")

            labels = label_chunk["isFraud"].to_numpy(dtype="int8")
            if not np.isin(labels, (0, 1)).all():
                raise AssertionError("Prepared test labels contain values outside 0 and 1.")
            for class_label in (0, 1):
                remaining = SAMPLES_PER_CLASS - len(selected[class_label])
                if remaining <= 0:
                    continue
                for row_index in np.flatnonzero(labels == class_label)[:remaining]:
                    selected[class_label].append(
                        (feature_chunk.iloc[int(row_index)].copy(), class_label)
                    )
            if all(len(selected[class_label]) == SAMPLES_PER_CLASS for class_label in (0, 1)):
                break
    finally:
        feature_reader.close()
        label_reader.close()

    if any(len(selected[class_label]) != SAMPLES_PER_CLASS for class_label in (0, 1)):
        raise AssertionError("The prepared test split did not provide five examples of each class.")
    return selected[0] + selected[1]


def _transaction_input(feature_row: pd.Series) -> dict[str, Any]:
    """Map one prepared feature row to the engine's nine accepted inputs."""
    active_types = [
        transaction_type
        for transaction_type in TRANSACTION_TYPES
        if int(feature_row[f"type_{transaction_type}"]) == 1
    ]
    if len(active_types) != 1:
        raise AssertionError("A prepared row must have exactly one active transaction type.")

    integer_history_fields = (
        "sender_previous_tx_count",
        "receiver_previous_tx_count",
        "sender_history_available",
        "receiver_history_available",
    )
    for field_name in integer_history_fields:
        value = float(feature_row[field_name])
        if not math.isfinite(value) or not value.is_integer():
            raise AssertionError(f"Stored historical field '{field_name}' is not integer-valued.")

    transaction = {
        "amount": float(feature_row["amount"]),
        "step": int(feature_row["step"]),
        "type": active_types[0],
        # Preserve these six stored values; do not recalculate historical data.
        "sender_previous_tx_count": int(feature_row["sender_previous_tx_count"]),
        "receiver_previous_tx_count": int(feature_row["receiver_previous_tx_count"]),
        "sender_previous_avg_amount": float(feature_row["sender_previous_avg_amount"]),
        "amount_vs_sender_previous_avg": float(feature_row["amount_vs_sender_previous_avg"]),
        "sender_history_available": int(feature_row["sender_history_available"]),
        "receiver_history_available": int(feature_row["receiver_history_available"]),
    }
    if tuple(transaction) != REQUIRED_INPUT_COLUMNS or "isFraud" in transaction:
        raise AssertionError("Prediction input must contain exactly the nine non-label fields.")
    return transaction


@unittest.skipUnless(
    RUN_SMOKE_TEST,
    "set RUN_REAL_PAYSIM_SMOKE=1 to use local model and prepared test data",
)
class RealPaySimInferenceSmokeTest(unittest.TestCase):
    """Exercise the real model on a small deterministic held-out sample."""

    def test_real_test_split_predictions_are_finite_and_thresholded(self) -> None:
        required_files = (
            DEFAULT_MODEL_PATH,
            DEFAULT_REPORT_PATH,
            TEST_FEATURES_PATH,
            TEST_LABELS_PATH,
        )
        missing_files = [str(path) for path in required_files if not path.is_file()]
        if missing_files:
            self.skipTest("Required local model/report/test-split artifacts are missing.")

        engine = PredictionEngine()
        report = json.loads(DEFAULT_REPORT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(engine.threshold, report["selected_model_threshold"])
        self.assertEqual(
            list(engine.model.booster_.feature_name()),
            list(EXPECTED_FEATURE_COLUMNS),
        )
        self.assertNotIn("isFraud", engine.model.booster_.feature_name())

        selected_rows = _select_deterministic_rows()
        fraud_examples = 0
        non_fraud_examples = 0
        successful_predictions = 0
        errors: list[str] = []

        for feature_row, actual_label in selected_rows:
            if actual_label == 1:
                fraud_examples += 1
            else:
                non_fraud_examples += 1

            transaction = _transaction_input(feature_row)
            self.assertNotIn("isFraud", transaction)
            self.assertEqual(set(transaction), set(REQUIRED_INPUT_COLUMNS))
            try:
                result = engine.predict(transaction)
            except Exception as error:
                errors.append(type(error).__name__)
                continue

            score = result["score"]
            threshold = result["threshold"]
            self.assertTrue(math.isfinite(score))
            self.assertGreaterEqual(score, 0)
            self.assertLessEqual(score, 1)
            self.assertEqual(threshold, report["selected_model_threshold"])
            self.assertEqual(result["threshold_exceeded"], score >= threshold)
            # The held-out label is compared only after the prediction returns.
            self.assertIn(actual_label, (0, 1))
            successful_predictions += 1

        print(
            "Real PaySim smoke sample: "
            f"fraud={fraud_examples}, non_fraud={non_fraud_examples}, "
            f"successful_predictions={successful_predictions}, errors={len(errors)}"
        )
        self.assertEqual(fraud_examples, SAMPLES_PER_CLASS)
        self.assertEqual(non_fraud_examples, SAMPLES_PER_CLASS)
        self.assertEqual(successful_predictions, 2 * SAMPLES_PER_CLASS)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
