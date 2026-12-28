"""Endpoint tests using a fake prediction engine."""

from __future__ import annotations

import json
import math
import unittest
from typing import Any

from fastapi.testclient import TestClient

from app.main import create_app


class FakePredictionEngine:
    """Small stand-in that records requests without loading a model."""

    def __init__(self, failure: Exception | None = None) -> None:
        self.failure = failure
        self.calls: list[dict[str, Any]] = []

    def predict(self, transaction: dict[str, Any]) -> dict[str, float | bool]:
        self.calls.append(transaction)
        if self.failure is not None:
            raise self.failure
        return {
            "score": 0.75,
            "threshold": 0.6,
            "threshold_exceeded": True,
        }


def valid_test_request() -> dict[str, Any]:
    """Return schema-only fixture values; no history is calculated here."""
    return {
        "amount": 25.0,
        "step": 100,
        "type": "TRANSFER",
        "sender_previous_tx_count": 2,
        "receiver_previous_tx_count": 3,
        "sender_previous_avg_amount": 10.0,
        "amount_vs_sender_previous_avg": 2.5,
        "sender_history_available": 1,
        "receiver_history_available": 1,
    }


class PredictionApiTests(unittest.TestCase):
    """Exercise API responses while keeping the real model out of tests."""

    def client_with_factory(self, factory):
        return TestClient(create_app(engine_factory=factory))

    def test_health_reports_initialized_engine(self) -> None:
        engine = FakePredictionEngine()
        with self.client_with_factory(lambda: engine) as client:
            response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"status": "ok", "prediction_engine_initialized": True},
        )

    def test_successful_prediction_preserves_engine_result_fields(self) -> None:
        engine = FakePredictionEngine()
        factory_calls = 0

        def factory() -> FakePredictionEngine:
            nonlocal factory_calls
            factory_calls += 1
            return engine

        with self.client_with_factory(factory) as client:
            first = client.post("/predict", json=valid_test_request())
            second = client.post("/predict", json=valid_test_request())

        self.assertEqual(first.status_code, 200)
        self.assertEqual(
            first.json(),
            {"score": 0.75, "threshold": 0.6, "threshold_exceeded": True},
        )
        self.assertEqual(second.status_code, 200)
        self.assertEqual(factory_calls, 1)
        self.assertEqual(len(engine.calls), 2)

    def test_invalid_amount_step_type_and_history_fields_return_422(self) -> None:
        invalid_values = (
            ("amount", -1.0),
            ("amount", float("nan")),
            ("step", 744),
            ("step", 1.5),
            ("type", "UNKNOWN"),
            ("sender_previous_tx_count", -1),
            ("receiver_previous_tx_count", 1.5),
            ("sender_previous_avg_amount", float("inf")),
            ("amount_vs_sender_previous_avg", -1.0),
            ("sender_history_available", 2),
        )
        with self.client_with_factory(FakePredictionEngine) as client:
            for name, value in invalid_values:
                with self.subTest(name=name, value=value):
                    payload = valid_test_request()
                    payload[name] = value
                    if isinstance(value, float) and not math.isfinite(value):
                        response = client.post(
                            "/predict",
                            content=json.dumps(payload, allow_nan=True),
                            headers={"content-type": "application/json"},
                        )
                    else:
                        response = client.post("/predict", json=payload)
                    self.assertEqual(response.status_code, 422)
                    self.assertEqual(response.json(), {"detail": "Invalid request data."})

    def test_extra_target_field_is_rejected_without_echoing_request(self) -> None:
        payload = valid_test_request()
        payload["amount"] = -987.654
        payload["isFraud"] = 1

        with self.client_with_factory(FakePredictionEngine) as client:
            response = client.post("/predict", json=payload)

        self.assertEqual(response.status_code, 422)
        self.assertNotIn("-987.654", response.text)
        self.assertNotIn("isFraud", response.text)

    def test_engine_validation_failure_returns_generic_422(self) -> None:
        engine = FakePredictionEngine(ValueError("private path: C:\\private\\model.joblib"))
        with self.client_with_factory(lambda: engine) as client:
            response = client.post("/predict", json=valid_test_request())

        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json(), {"detail": "Invalid transaction input."})
        self.assertNotIn("private", response.text)

    def test_engine_initialization_failure_is_reported_by_health_and_predict(self) -> None:
        def failing_factory() -> FakePredictionEngine:
            raise RuntimeError("private path: C:\\private\\model.joblib")

        with self.client_with_factory(failing_factory) as client:
            health_response = client.get("/health")
            prediction_response = client.post("/predict", json=valid_test_request())

        self.assertEqual(health_response.status_code, 503)
        self.assertEqual(
            health_response.json(),
            {
                "detail": {
                    "status": "unavailable",
                    "prediction_engine_initialized": False,
                }
            },
        )
        self.assertEqual(prediction_response.status_code, 503)
        self.assertEqual(
            prediction_response.json(),
            {"detail": "Prediction engine is unavailable."},
        )
        self.assertNotIn("private", health_response.text + prediction_response.text)

    def test_unexpected_engine_failure_returns_generic_500(self) -> None:
        engine = FakePredictionEngine(RuntimeError("internal exception details"))
        with self.client_with_factory(lambda: engine) as client:
            response = client.post("/predict", json=valid_test_request())

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": "Prediction failed."})
        self.assertNotIn("internal exception details", response.text)


if __name__ == "__main__":
    unittest.main()
