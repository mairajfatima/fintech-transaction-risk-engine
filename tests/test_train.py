"""Tests for validation-only threshold selection and fraud metric reporting."""

import unittest
from types import SimpleNamespace

import numpy as np

from src.predict import DEFAULT_MODEL_PATH, DEFAULT_REPORT_PATH
from src.train import (
    DEFAULT_MODEL_DIR,
    DEFAULT_REPORT,
    LIGHTGBM_MODEL_NAME,
    _feature_importance,
    choose_f2_threshold,
    evaluate_at_threshold,
)


class TrainingMetricTests(unittest.TestCase):
    """Check threshold selection uses aligned validation probabilities."""

    def test_training_defaults_match_prediction_engine_artifact_paths(self) -> None:
        self.assertEqual(DEFAULT_MODEL_DIR / LIGHTGBM_MODEL_NAME, DEFAULT_MODEL_PATH)
        self.assertEqual(DEFAULT_REPORT, DEFAULT_REPORT_PATH)

    def test_f2_threshold_is_finite_and_in_probability_range(self) -> None:
        labels = np.array([0, 0, 0, 1, 1, 1], dtype="int8")
        probabilities = np.array([0.02, 0.12, 0.4, 0.35, 0.7, 0.9])

        threshold = choose_f2_threshold(labels, probabilities)

        self.assertGreaterEqual(threshold, 0.0)
        self.assertLessEqual(threshold, 1.0)

    def test_evaluation_reports_support_and_fraud_misses(self) -> None:
        labels = np.array([0, 0, 1, 1], dtype="int8")
        probabilities = np.array([0.1, 0.8, 0.7, 0.2])
        metrics = evaluate_at_threshold(labels, probabilities, threshold=0.5)

        self.assertEqual(metrics["non_fraud_support"], 2)
        self.assertEqual(metrics["fraud_support"], 2)
        self.assertEqual(metrics["fraud_detected"], 1)
        self.assertEqual(metrics["fraud_missed"], 1)
        self.assertEqual(metrics["confusion_matrix_labels_0_1"], [[1, 1], [1, 1]])
        self.assertIn("average_precision", metrics)
        self.assertIn("f2_score", metrics)

    def test_threshold_selection_rejects_invalid_probabilities(self) -> None:
        with self.assertRaisesRegex(ValueError, "between zero and one"):
            choose_f2_threshold(np.array([0, 1]), np.array([0.2, np.inf]))

    def test_logistic_importance_keeps_signed_values_and_ranks_by_magnitude(self) -> None:
        preprocessor = SimpleNamespace(
            get_feature_names_out=lambda: np.array(
                ["numeric__small", "transaction_type__type_TRANSFER", "numeric__large"]
            )
        )
        classifier = SimpleNamespace(coef_=np.array([[-0.25, 3.0, -1.5]]))
        model = SimpleNamespace(
            named_steps={"preprocessor": preprocessor, "classifier": classifier}
        )

        importance = _feature_importance(model, "logistic_regression")

        self.assertEqual(
            [item["feature"] for item in importance],
            [
                "transaction_type__type_TRANSFER",
                "numeric__large",
                "numeric__small",
            ],
        )
        self.assertEqual([item["importance"] for item in importance], [3.0, -1.5, -0.25])
        self.assertGreater(importance[0]["importance"], 0)
        self.assertLess(importance[1]["importance"], 0)

    def test_logistic_importance_method_describes_signed_values_and_scaling(self) -> None:
        preprocessor = SimpleNamespace(get_feature_names_out=lambda: np.array(["numeric__amount"]))
        classifier = SimpleNamespace(coef_=np.array([[-0.75]]))
        model = SimpleNamespace(
            named_steps={"preprocessor": preprocessor, "classifier": classifier}
        )

        importance = _feature_importance(model, "logistic_regression")

        self.assertEqual(
            importance[0]["method"],
            "Signed Logistic Regression coefficients (numeric features standardized; "
            "transaction-type one-hot features not standardized; ranked by absolute "
            "coefficient magnitude; global associations, not causal effects)",
        )


if __name__ == "__main__":
    unittest.main()
