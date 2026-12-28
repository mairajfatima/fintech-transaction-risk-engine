"""Opt-in FastAPI integration test using local PaySim artifacts.

Set ``RUN_REAL_PAYSIM_API_SMOKE=1`` to exercise application startup with the
real PredictionEngine and send held-out PaySim rows through TestClient.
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
from fastapi.testclient import TestClient

from app.main import create_app
from src.features import TRANSACTION_TYPES
from src.predict import (
    DEFAULT_MODEL_PATH,
    DEFAULT_REPORT_PATH,
    EXPECTED_FEATURE_COLUMNS,
    REQUIRED_INPUT_COLUMNS,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "test_X.csv"
TEST_LABELS_PATH = PROJECT_ROOT / "data" / "processed" / "test_y.csv"
SAMPLES_PER_CLASS = 5
READ_CHUNK_SIZE = 25_000
RUN_INTEGRATION_TEST = os.environ.get("RUN_REAL_PAYSIM_API_SMOKE") == "1"


def _select_test_rows() -> list[tuple[pd.Series, int]]:
    """Select the first five test rows for each label in prepared-file order."""
    selected: dict[int, list[tuple[pd.Series, int]]] = {0: [], 1: []}
    feature_reader = pd.read_csv(TEST_FEATURES_PATH, chunksize=READ_CHUNK_SIZE)
    label_reader = pd.read_csv(TEST_LABELS_PATH, chunksize=READ_CHUNK_SIZE)
    try:
        for feature_chunk, label_chunk in zip(feature_reader, label_reader, strict=True):
            if tuple(feature_chunk.columns) != EXPECTED_FEATURE_COLUMNS:
                raise AssertionError("Prepared test features do not match the expected model schema.")
            if label_chunk.columns.tolist() != ["isFraud"]:
                raise AssertionError("The label split must contain only isFraud.")
            if len(feature_chunk) != len(label_chunk):
                raise AssertionError("Prepared test feature and label rows are misaligned.")

            labels = label_chunk["isFraud"].to_numpy(dtype="int8")
            if not np.isin(labels, (0, 1)).all():
                raise AssertionError("Prepared labels must be binary.")
            for class_label in (0, 1):
                remaining = SAMPLES_PER_CLASS - len(selected[class_label])
                for row_index in np.flatnonzero(labels == class_label)[:remaining]:
                    selected[class_label].append(
                        (feature_chunk.iloc[int(row_index)].copy(), class_label)
                    )
            if all(len(selected[class_label]) == SAMPLES_PER_CLASS for class_label in (0, 1)):
                break
    finally:
        feature_reader.close()
        label_reader.close()

    if any(len(selected[label]) != SAMPLES_PER_CLASS for label in (0, 1)):
        raise AssertionError("Could not select five examples of each class from the test split.")
    return selected[0] + selected[1]


def _request_from_features(row: pd.Series) -> dict[str, Any]:
    """Build the exact API payload from existing prepared features."""
    active_types = [
        transaction_type
        for transaction_type in TRANSACTION_TYPES
        if int(row[f"type_{transaction_type}"]) == 1
    ]
    if len(active_types) != 1:
        raise AssertionError("Each prepared transaction must have one active type column.")

    for name in (
        "sender_previous_tx_count",
        "receiver_previous_tx_count",
        "sender_history_available",
        "receiver_history_available",
    ):
        value = float(row[name])
        if not math.isfinite(value) or not value.is_integer():
            raise AssertionError(f"Stored feature '{name}' is not integer-valued.")

    payload = {
        "amount": float(row["amount"]),
        "step": int(row["step"]),
        "type": active_types[0],
        # Use the stored historical features exactly; do not rebuild history.
        "sender_previous_tx_count": int(row["sender_previous_tx_count"]),
        "receiver_previous_tx_count": int(row["receiver_previous_tx_count"]),
        "sender_previous_avg_amount": float(row["sender_previous_avg_amount"]),
        "amount_vs_sender_previous_avg": float(row["amount_vs_sender_previous_avg"]),
        "sender_history_available": int(row["sender_history_available"]),
        "receiver_history_available": int(row["receiver_history_available"]),
    }
    if tuple(payload) != REQUIRED_INPUT_COLUMNS or "isFraud" in payload:
        raise AssertionError("The API request must contain exactly nine non-label inputs.")
    return payload


@unittest.skipUnless(
    RUN_INTEGRATION_TEST,
    "set RUN_REAL_PAYSIM_API_SMOKE=1 to use local model and prepared test data",
)
class RealPaySimApiIntegrationTest(unittest.TestCase):
    """Send real prepared rows through the complete local FastAPI application."""

    def test_real_predictions_through_api(self) -> None:
        required_files = (
            DEFAULT_MODEL_PATH,
            DEFAULT_REPORT_PATH,
            TEST_FEATURES_PATH,
            TEST_LABELS_PATH,
        )
        if any(not path.is_file() for path in required_files):
            self.skipTest("Required local model/report/test-split artifacts are missing.")

        report = json.loads(DEFAULT_REPORT_PATH.read_text(encoding="utf-8"))
        expected_threshold = report["selected_model_threshold"]
        selected_rows = _select_test_rows()
        fraud_examples = 0
        non_fraud_examples = 0
        successful_predictions = 0
        errors = 0
        label_matches = 0

        # TestClient enters the app lifespan. create_app() uses its default
        # PredictionEngine factory, so the real model is loaded by normal startup.
        with TestClient(create_app()) as client:
            health_response = client.get("/health")
            self.assertEqual(health_response.status_code, 200)
            self.assertEqual(
                health_response.json(),
                {"status": "ok", "prediction_engine_initialized": True},
            )

            for feature_row, actual_label in selected_rows:
                if actual_label == 1:
                    fraud_examples += 1
                else:
                    non_fraud_examples += 1

                payload = _request_from_features(feature_row)
                self.assertEqual(set(payload), set(REQUIRED_INPUT_COLUMNS))
                self.assertNotIn("isFraud", payload)

                try:
                    response = client.post("/predict", json=payload)
                except Exception:
                    errors += 1
                    continue

                if response.status_code != 200:
                    errors += 1
                    continue
                result = response.json()
                self.assertEqual(
                    set(result), {"score", "threshold", "threshold_exceeded"}
                )
                score = result["score"]
                threshold = result["threshold"]
                self.assertIsInstance(score, (int, float))
                self.assertTrue(math.isfinite(score))
                self.assertGreaterEqual(score, 0)
                self.assertLessEqual(score, 1)
                self.assertEqual(threshold, expected_threshold)
                self.assertEqual(result["threshold_exceeded"], score >= threshold)

                # Compare the held-out label only after the API response exists.
                predicted_label = int(result["threshold_exceeded"])
                self.assertIn(actual_label, (0, 1))
                self.assertIn(predicted_label, (0, 1))
                label_matches += int(predicted_label == actual_label)
                successful_predictions += 1

        print(
            "Real PaySim API integration sample: "
            f"fraud={fraud_examples}, non_fraud={non_fraud_examples}, "
            f"successful_predictions={successful_predictions}, errors={errors}, "
            f"threshold_label_matches={label_matches}"
        )
        self.assertEqual(fraud_examples, SAMPLES_PER_CLASS)
        self.assertEqual(non_fraud_examples, SAMPLES_PER_CLASS)
        self.assertEqual(successful_predictions, 2 * SAMPLES_PER_CLASS)
        self.assertEqual(errors, 0)


if __name__ == "__main__":
    unittest.main()
