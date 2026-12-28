"""Unit tests for the initial PaySim feature transformation."""

import unittest

import numpy as np
import pandas as pd

from src.features import MODEL_FEATURE_COLUMNS, TRANSACTION_TYPES, create_features


class CreateFeaturesTests(unittest.TestCase):
    """Check feature values, fixed columns, separation, and input validation."""

    def make_frame(self, rows: list[dict[str, object]] | None = None) -> pd.DataFrame:
        """Build a small synthetic transaction frame for one test."""
        if rows is None:
            rows = [
                {"amount": 0.0, "step": 1, "type": "PAYMENT", "isFraud": 0},
                {"amount": 12.5, "step": 744, "type": "TRANSFER", "isFraud": 1},
            ]
        frame = pd.DataFrame(rows)

        # Include excluded columns with obvious values to verify they are ignored.
        frame["oldbalanceOrg"] = 100.0
        frame["newbalanceOrig"] = 90.0
        frame["oldbalanceDest"] = 20.0
        frame["newbalanceDest"] = 30.0
        frame["isFlaggedFraud"] = 1
        frame["nameOrig"] = "sender-private-key"
        frame["nameDest"] = "receiver-private-key"
        return frame

    def test_creates_initial_features_and_separates_target(self) -> None:
        frame = self.make_frame()
        X, y = create_features(frame)

        self.assertEqual(tuple(X.columns), MODEL_FEATURE_COLUMNS)
        self.assertNotIn("isFraud", X.columns)
        self.assertEqual(y.name, "isFraud")
        self.assertEqual(y.tolist(), [0, 1])
        self.assertAlmostEqual(X.loc[0, "amount_log"], np.log1p(0.0))
        self.assertAlmostEqual(X.loc[1, "amount_log"], np.log1p(12.5))
        self.assertEqual(X["step"].tolist(), [1, 744])
        self.assertEqual(X.loc[0, "type_PAYMENT"], 1)
        self.assertEqual(X.loc[1, "type_TRANSFER"], 1)
        self.assertEqual(int(X.drop(columns=["amount", "amount_log", "step"]).sum(axis=1).min()), 1)
        self.assertEqual(int(X.drop(columns=["amount", "amount_log", "step"]).sum(axis=1).max()), 1)

        # The transformation should not mutate the source frame.
        self.assertIn("isFraud", frame.columns)
        self.assertIn("nameOrig", frame.columns)

    def test_all_five_types_have_fixed_one_hot_columns(self) -> None:
        frame = self.make_frame(
            [
                {"amount": index + 1.0, "step": index + 1, "type": transaction_type, "isFraud": index % 2}
                for index, transaction_type in enumerate(TRANSACTION_TYPES)
            ]
        )
        X, _ = create_features(frame)

        type_columns = [column for column in X.columns if column.startswith("type_")]
        self.assertEqual(len(type_columns), 5)
        self.assertEqual(X[type_columns].sum(axis=1).tolist(), [1] * 5)
        self.assertEqual(X[type_columns].idxmax(axis=1).tolist(), [f"type_{value}" for value in TRANSACTION_TYPES])

    def test_fixed_type_columns_are_present_for_a_single_type_chunk(self) -> None:
        X, _ = create_features(self.make_frame())
        self.assertEqual([column for column in X if column.startswith("type_")], [
            "type_CASH_IN", "type_CASH_OUT", "type_DEBIT", "type_PAYMENT", "type_TRANSFER"
        ])

    def test_missing_required_column_is_rejected(self) -> None:
        frame = self.make_frame().drop(columns="type")
        with self.assertRaisesRegex(ValueError, "Missing required columns: type"):
            create_features(frame)

    def test_missing_required_value_is_rejected(self) -> None:
        frame = self.make_frame()
        frame.loc[0, "amount"] = np.nan
        with self.assertRaisesRegex(ValueError, "missing values: amount"):
            create_features(frame)

    def test_negative_or_non_finite_amount_is_rejected(self) -> None:
        for invalid_amount in (-1.0, np.inf, -np.inf):
            with self.subTest(amount=invalid_amount):
                frame = self.make_frame()
                frame.loc[0, "amount"] = invalid_amount
                with self.assertRaises(ValueError):
                    create_features(frame)

    def test_non_numeric_amount_is_rejected(self) -> None:
        frame = self.make_frame()
        frame["amount"] = frame["amount"].astype(object)
        frame.loc[0, "amount"] = "not-an-amount"
        with self.assertRaisesRegex(ValueError, "amount.*numeric"):
            create_features(frame)

    def test_invalid_step_is_rejected(self) -> None:
        for invalid_step in (0, 745, 1.5, np.inf):
            with self.subTest(step=invalid_step):
                frame = self.make_frame()
                frame["step"] = frame["step"].astype("float64")
                frame.loc[0, "step"] = invalid_step
                with self.assertRaises(ValueError):
                    create_features(frame)

    def test_unknown_transaction_type_is_rejected(self) -> None:
        frame = self.make_frame()
        frame.loc[0, "type"] = "UNKNOWN"
        with self.assertRaisesRegex(ValueError, "Unknown transaction type"):
            create_features(frame)

    def test_invalid_target_label_is_rejected(self) -> None:
        frame = self.make_frame()
        frame.loc[0, "isFraud"] = 2
        with self.assertRaisesRegex(ValueError, "binary labels 0 and 1"):
            create_features(frame)

    def test_empty_frame_is_rejected(self) -> None:
        frame = self.make_frame().iloc[0:0]
        with self.assertRaisesRegex(ValueError, "at least one transaction"):
            create_features(frame)


if __name__ == "__main__":
    unittest.main()
