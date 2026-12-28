"""Validate one transaction and score it with the saved LightGBM model."""

from __future__ import annotations

import json
import math
from numbers import Real
from pathlib import Path
from typing import Mapping, Any

import joblib
import numpy as np
import pandas as pd

if __package__:
    from .features import MODEL_FEATURE_COLUMNS as BASIC_FEATURE_COLUMNS
    from .features import TRANSACTION_TYPES
    from .historical_features import HISTORICAL_FEATURE_COLUMNS
else:  # Support ``python src/predict.py`` imports from the project root.
    from features import MODEL_FEATURE_COLUMNS as BASIC_FEATURE_COLUMNS
    from features import TRANSACTION_TYPES
    from historical_features import HISTORICAL_FEATURE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "lightgbm_v2.joblib"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "model_evaluation_v2.json"
EXPECTED_FEATURE_COLUMNS = (*BASIC_FEATURE_COLUMNS, *HISTORICAL_FEATURE_COLUMNS)
HISTORY_INPUT_COLUMNS = HISTORICAL_FEATURE_COLUMNS
REQUIRED_INPUT_COLUMNS = ("amount", "step", "type", *HISTORY_INPUT_COLUMNS)
OBSERVED_MIN_STEP = 1
OBSERVED_MAX_STEP = 743


def _finite_number(value: object, name: str) -> float:
    """Return a finite number while rejecting booleans and numeric strings."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"'{name}' must be a finite number.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"'{name}' must be a finite number.")
    return number


def _non_negative_integer(value: object, name: str) -> int:
    """Validate a non-negative integer value, including integer-valued floats."""
    number = _finite_number(value, name)
    if number < 0 or not number.is_integer():
        raise ValueError(f"'{name}' must be a non-negative integer.")
    return int(number)


class PredictionEngine:
    """Load the paired v2 LightGBM model and validation-selected threshold."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        report_path: Path = DEFAULT_REPORT_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.report_path = Path(report_path)
        self.model = joblib.load(self.model_path)
        report = json.loads(self.report_path.read_text(encoding="utf-8"))

        if report.get("selected_model_by_validation_average_precision") != "lightgbm":
            raise ValueError("The evaluation report does not select LightGBM as the primary model.")

        report_features = report.get("features")
        if report_features != list(EXPECTED_FEATURE_COLUMNS):
            raise ValueError("The evaluation report feature schema does not match the expected 14 features.")

        booster = getattr(self.model, "booster_", None)
        if booster is None:
            raise ValueError("The saved LightGBM model is not fitted or has no booster.")
        model_features = list(booster.feature_name())
        if model_features != list(EXPECTED_FEATURE_COLUMNS):
            raise ValueError("The saved LightGBM model feature schema does not match the expected 14 features.")

        threshold = report.get("selected_model_threshold")
        if isinstance(threshold, bool) or not isinstance(threshold, Real):
            raise ValueError("The evaluation report has no valid selected model threshold.")
        self.threshold = float(threshold)
        if not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError("The selected model threshold must be finite and between zero and one.")

        best_iteration = getattr(self.model, "best_iteration_", None)
        if isinstance(best_iteration, bool) or not isinstance(best_iteration, int) or best_iteration <= 0:
            raise ValueError("The saved LightGBM model has no valid best iteration.")
        self.best_iteration = best_iteration

    def _build_feature_row(self, transaction: Mapping[str, object]) -> pd.DataFrame:
        """Validate raw inputs, derive basic features, and preserve model order."""
        if not isinstance(transaction, Mapping):
            raise TypeError("transaction must be a mapping of named input values.")

        missing = [name for name in REQUIRED_INPUT_COLUMNS if name not in transaction]
        if missing:
            raise ValueError(f"Missing required transaction inputs: {', '.join(missing)}.")
        unexpected = sorted(set(transaction) - set(REQUIRED_INPUT_COLUMNS), key=str)
        if unexpected:
            raise ValueError(f"Unexpected transaction inputs: {', '.join(map(str, unexpected))}.")

        amount = _finite_number(transaction["amount"], "amount")
        if amount < 0:
            raise ValueError("'amount' must be non-negative.")

        step_value = _finite_number(transaction["step"], "step")
        if not step_value.is_integer() or not OBSERVED_MIN_STEP <= step_value <= OBSERVED_MAX_STEP:
            raise ValueError(
                f"'step' must be a whole-number observed training step from "
                f"{OBSERVED_MIN_STEP} through {OBSERVED_MAX_STEP}."
            )
        step = int(step_value)

        transaction_type = transaction["type"]
        if not isinstance(transaction_type, str) or transaction_type not in TRANSACTION_TYPES:
            allowed = ", ".join(TRANSACTION_TYPES)
            raise ValueError(f"'type' must be one of: {allowed}.")

        sender_count = _non_negative_integer(
            transaction["sender_previous_tx_count"], "sender_previous_tx_count"
        )
        receiver_count = _non_negative_integer(
            transaction["receiver_previous_tx_count"], "receiver_previous_tx_count"
        )
        sender_average = _finite_number(
            transaction["sender_previous_avg_amount"], "sender_previous_avg_amount"
        )
        if sender_average < 0:
            raise ValueError("'sender_previous_avg_amount' must be non-negative.")
        amount_ratio = _finite_number(
            transaction["amount_vs_sender_previous_avg"], "amount_vs_sender_previous_avg"
        )
        if amount_ratio < 0:
            raise ValueError("'amount_vs_sender_previous_avg' must be non-negative.")

        sender_available = _non_negative_integer(
            transaction["sender_history_available"], "sender_history_available"
        )
        receiver_available = _non_negative_integer(
            transaction["receiver_history_available"], "receiver_history_available"
        )
        if sender_available not in (0, 1) or receiver_available not in (0, 1):
            raise ValueError("History availability indicators must be 0 or 1.")
        if sender_available != int(sender_count > 0):
            raise ValueError("'sender_history_available' must match sender_previous_tx_count.")
        if receiver_available != int(receiver_count > 0):
            raise ValueError("'receiver_history_available' must match receiver_previous_tx_count.")

        if sender_count == 0 and sender_average != 0:
            raise ValueError("A sender with no prior transactions must have a zero prior average.")
        expected_ratio = amount / sender_average if sender_average > 0 else 0.0
        if not math.isfinite(expected_ratio) or not math.isclose(
            amount_ratio, expected_ratio, rel_tol=1e-5, abs_tol=1e-7
        ):
            raise ValueError("'amount_vs_sender_previous_avg' is inconsistent with amount and sender average.")

        row: dict[str, float | int] = {
            "amount": amount,
            "amount_log": math.log1p(amount),
            "step": step,
        }
        row.update(
            {
                f"type_{category}": int(transaction_type == category)
                for category in TRANSACTION_TYPES
            }
        )
        row.update(
            {
                "sender_previous_tx_count": sender_count,
                "receiver_previous_tx_count": receiver_count,
                "sender_previous_avg_amount": sender_average,
                "amount_vs_sender_previous_avg": amount_ratio,
                "sender_history_available": sender_available,
                "receiver_history_available": receiver_available,
            }
        )
        features = pd.DataFrame([row], columns=EXPECTED_FEATURE_COLUMNS, dtype="float32")
        if not np.isfinite(features.to_numpy()).all():
            raise ValueError("The constructed model features contain a non-finite value.")
        return features

    def predict(self, transaction: Mapping[str, object]) -> dict[str, float | bool]:
        """Return a model score and whether it meets the validation threshold."""
        features = self._build_feature_row(transaction)
        probabilities = np.asarray(
            self.model.predict_proba(features, num_iteration=self.best_iteration),
            dtype="float64",
        )
        if probabilities.shape != (1, 2) or not np.isfinite(probabilities).all():
            raise ValueError("The model returned an invalid prediction result.")
        score = float(probabilities[0, 1])
        if not 0 <= score <= 1:
            raise ValueError("The model returned a score outside the zero-to-one range.")
        return {
            "score": score,
            "threshold": self.threshold,
            "threshold_exceeded": score >= self.threshold,
        }
