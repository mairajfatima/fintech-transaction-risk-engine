"""Focused tests for saved-model transaction prediction."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from src.features import MODEL_FEATURE_COLUMNS as BASIC_FEATURE_COLUMNS
from src.features import TRANSACTION_TYPES
from src.historical_features import HISTORICAL_FEATURE_COLUMNS
from src.predict import EXPECTED_FEATURE_COLUMNS, PredictionEngine


class FakeBooster:
    """Expose the LightGBM feature-name interface needed by the loader."""

    def __init__(self, feature_names: list[str]) -> None:
        self._feature_names = feature_names

    def feature_name(self) -> list[str]:
        return self._feature_names


class FakeModel:
    """Capture prediction inputs and behave like a fitted two-class model."""

    def __init__(self, feature_names: list[str] | None = None) -> None:
        self.booster_ = FakeBooster(feature_names or list(EXPECTED_FEATURE_COLUMNS))
        self.best_iteration_ = 107
        self.seen_features: pd.DataFrame | None = None
        self.seen_iteration: int | None = None

    def predict_proba(self, features: pd.DataFrame, num_iteration: int) -> np.ndarray:
        self.seen_features = features.copy()
        self.seen_iteration = num_iteration
        return np.array([[0.25, 0.75]], dtype="float64")


class PredictionEngineTests(unittest.TestCase):
    """Check schema, threshold, feature construction, and input validation."""

    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory(prefix="predict_test_")
        self.addCleanup(self.temporary_directory.cleanup)
        root = Path(self.temporary_directory.name)
        self.model_path = root / "model.joblib"
        self.report_path = root / "report.json"
        self.model = FakeModel()
        self.report = {
            "selected_model_by_validation_average_precision": "lightgbm",
            "selected_model_threshold": 0.6,
            "features": list(EXPECTED_FEATURE_COLUMNS),
        }
        self._write_report()
        self.engine = self._load_engine()

    def _write_report(self) -> None:
        self.report_path.write_text(json.dumps(self.report), encoding="utf-8")

    def _load_engine(self, model: FakeModel | None = None) -> PredictionEngine:
        with patch("src.predict.joblib.load", return_value=model or self.model):
            return PredictionEngine(self.model_path, self.report_path)

    @staticmethod
    def valid_transaction() -> dict[str, object]:
        return {
            "amount": 25.0,
            "step": 14,
            "type": "TRANSFER",
            "sender_previous_tx_count": 2,
            "receiver_previous_tx_count": 4,
            "sender_previous_avg_amount": 10.0,
            "amount_vs_sender_previous_avg": 2.5,
            "sender_history_available": 1,
            "receiver_history_available": 1,
        }

    def test_valid_prediction_uses_best_iteration_and_threshold(self) -> None:
        result = self.engine.predict(self.valid_transaction())

        self.assertEqual(result, {"score": 0.75, "threshold": 0.6, "threshold_exceeded": True})
        self.assertEqual(self.model.seen_iteration, 107)

    def test_builds_features_in_exact_training_order(self) -> None:
        self.engine.predict(self.valid_transaction())
        features = self.model.seen_features

        self.assertIsNotNone(features)
        assert features is not None
        self.assertEqual(tuple(features.columns), EXPECTED_FEATURE_COLUMNS)
        self.assertEqual(tuple(EXPECTED_FEATURE_COLUMNS), (*BASIC_FEATURE_COLUMNS, *HISTORICAL_FEATURE_COLUMNS))
        self.assertAlmostEqual(float(features.loc[0, "amount_log"]), float(np.log1p(25.0)), places=6)
        self.assertEqual(
            [int(features.loc[0, f"type_{name}"]) for name in TRANSACTION_TYPES],
            [0, 0, 0, 0, 1],
        )

    def test_loads_threshold_from_report(self) -> None:
        self.assertEqual(self.engine.threshold, 0.6)

    def test_loads_model_and_matching_report_from_temporary_paths(self) -> None:
        root = self.model_path.parent
        model_path = root / "lightgbm_v2.joblib"
        report_path = root / "model_evaluation_v2.json"
        joblib.dump(self.model, model_path)
        report_path.write_text(json.dumps(self.report), encoding="utf-8")

        engine = PredictionEngine(model_path, report_path)
        result = engine.predict(self.valid_transaction())

        self.assertIsInstance(engine.model, FakeModel)
        self.assertEqual(engine.model_path, model_path)
        self.assertEqual(engine.report_path, report_path)
        self.assertEqual(result["threshold"], self.report["selected_model_threshold"])
        self.assertEqual(result["score"], 0.75)

    def test_rejects_invalid_amounts(self) -> None:
        for value in (-0.01, np.nan, np.inf, -np.inf, "25"):
            with self.subTest(value=value):
                transaction = self.valid_transaction()
                transaction["amount"] = value
                with self.assertRaises(ValueError):
                    self.engine.predict(transaction)

    def test_rejects_invalid_steps(self) -> None:
        for value in (0, 744, 1.5, np.nan, np.inf):
            with self.subTest(value=value):
                transaction = self.valid_transaction()
                transaction["step"] = value
                with self.assertRaises(ValueError):
                    self.engine.predict(transaction)

    def test_rejects_unknown_transaction_type(self) -> None:
        transaction = self.valid_transaction()
        transaction["type"] = "UNKNOWN"
        with self.assertRaisesRegex(ValueError, "'type'"):
            self.engine.predict(transaction)

    def test_rejects_invalid_historical_counts_and_amounts(self) -> None:
        cases = (
            ("sender_previous_tx_count", -1),
            ("sender_previous_tx_count", 1.5),
            ("receiver_previous_tx_count", np.inf),
            ("sender_previous_avg_amount", -1),
            ("sender_previous_avg_amount", np.nan),
            ("amount_vs_sender_previous_avg", -1),
            ("amount_vs_sender_previous_avg", np.inf),
        )
        for name, value in cases:
            with self.subTest(name=name, value=value):
                transaction = self.valid_transaction()
                transaction[name] = value
                with self.assertRaises(ValueError):
                    self.engine.predict(transaction)

    def test_rejects_missing_or_inconsistent_history_indicators(self) -> None:
        missing = self.valid_transaction()
        del missing["sender_history_available"]
        with self.assertRaisesRegex(ValueError, "Missing required"):
            self.engine.predict(missing)

        inconsistent = self.valid_transaction()
        inconsistent["receiver_history_available"] = 0
        with self.assertRaisesRegex(ValueError, "must match"):
            self.engine.predict(inconsistent)

        invalid_indicator = self.valid_transaction()
        invalid_indicator["sender_history_available"] = 2
        with self.assertRaisesRegex(ValueError, "0 or 1"):
            self.engine.predict(invalid_indicator)

    def test_rejects_missing_or_unexpected_inputs(self) -> None:
        missing = self.valid_transaction()
        del missing["type"]
        with self.assertRaisesRegex(ValueError, "Missing required"):
            self.engine.predict(missing)

        unexpected = self.valid_transaction()
        unexpected["isFraud"] = 0
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            self.engine.predict(unexpected)

    def test_rejects_history_ratios_inconsistent_with_amount_and_average(self) -> None:
        transaction = self.valid_transaction()
        transaction["amount_vs_sender_previous_avg"] = 2.0
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.engine.predict(transaction)

    def test_rejects_report_model_or_feature_schema_mismatch(self) -> None:
        self.report["features"] = list(EXPECTED_FEATURE_COLUMNS[:-1])
        self._write_report()
        with self.assertRaisesRegex(ValueError, "report feature schema"):
            self._load_engine()

        self.report["features"] = list(EXPECTED_FEATURE_COLUMNS)
        self._write_report()
        wrong_model = FakeModel(list(EXPECTED_FEATURE_COLUMNS[:-1]))
        with self.assertRaisesRegex(ValueError, "model feature schema"):
            self._load_engine(wrong_model)

    def test_rejects_report_that_does_not_select_lightgbm(self) -> None:
        self.report["selected_model_by_validation_average_precision"] = "logistic_regression"
        self._write_report()
        with self.assertRaisesRegex(ValueError, "does not select LightGBM"):
            self._load_engine()


if __name__ == "__main__":
    unittest.main()
