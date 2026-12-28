"""Small synthetic tests for strictly prior-step historical features."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.historical_features import (
    HISTORICAL_FEATURE_COLUMNS,
    generate_historical_features,
)


class HistoricalFeatureTests(unittest.TestCase):
    """Verify timing, same-step behavior, row linkage, and chunk handling."""

    def run_rows(
        self,
        rows: list[dict[str, object]],
        chunk_size: int = 100,
    ) -> tuple[pd.DataFrame, object]:
        """Run the CSV processor on a temporary, local synthetic fixture."""
        with tempfile.TemporaryDirectory(prefix="history_feature_test_") as directory:
            root = Path(directory)
            source = root / "transactions.csv"
            output = root / "historical_features.csv"
            pd.DataFrame(rows).to_csv(source, index=False)
            summary = generate_historical_features(source, output, chunk_size=chunk_size)
            result = pd.read_csv(output)
            self.assertEqual(tuple(result.columns), ("row_id", *HISTORICAL_FEATURE_COLUMNS))
            self.assertEqual(result["row_id"].tolist(), list(range(len(rows))))
            return result, summary

    @staticmethod
    def transaction(
        step: int,
        amount: float,
        sender: str,
        receiver: str,
        fraud: int = 0,
        flagged: int = 0,
    ) -> dict[str, object]:
        """Return one synthetic row, including labels the processor must ignore."""
        return {
            "step": step,
            "amount": amount,
            "nameOrig": sender,
            "nameDest": receiver,
            "isFraud": fraud,
            "isFlaggedFraud": flagged,
        }

    def test_first_transaction_has_no_prior_history(self) -> None:
        result, _ = self.run_rows([self.transaction(1, 25.0, "sender-a", "receiver-a")])
        row = result.iloc[0]

        self.assertEqual(row["sender_previous_tx_count"], 0)
        self.assertEqual(row["receiver_previous_tx_count"], 0)
        self.assertEqual(row["sender_previous_avg_amount"], 0.0)
        self.assertEqual(row["amount_vs_sender_previous_avg"], 0.0)
        self.assertEqual(row["sender_history_available"], 0)
        self.assertEqual(row["receiver_history_available"], 0)

    def test_sender_and_receiver_history_across_steps(self) -> None:
        rows = [
            self.transaction(1, 10.0, "sender-a", "receiver-r"),
            self.transaction(2, 30.0, "sender-a", "receiver-r"),
        ]
        result, _ = self.run_rows(rows)
        later = result.iloc[1]

        self.assertEqual(later["sender_previous_tx_count"], 1)
        self.assertEqual(later["receiver_previous_tx_count"], 1)
        self.assertEqual(later["sender_previous_avg_amount"], 10.0)
        self.assertEqual(later["amount_vs_sender_previous_avg"], 3.0)
        self.assertEqual(later["sender_history_available"], 1)
        self.assertEqual(later["receiver_history_available"], 1)

    def test_same_step_transactions_share_the_previous_snapshot(self) -> None:
        rows = [
            self.transaction(1, 10.0, "sender-a", "receiver-r"),
            self.transaction(1, 20.0, "sender-a", "receiver-r"),
            self.transaction(2, 30.0, "sender-a", "receiver-r"),
        ]
        result, _ = self.run_rows(rows)

        # Neither step-1 row can see the other row from step 1.
        self.assertEqual(result.loc[0, "sender_previous_tx_count"], 0)
        self.assertEqual(result.loc[1, "sender_previous_tx_count"], 0)
        self.assertEqual(result.loc[0, "receiver_previous_tx_count"], 0)
        self.assertEqual(result.loc[1, "receiver_previous_tx_count"], 0)

        # Step 2 sees both completed step-1 rows.
        self.assertEqual(result.loc[2, "sender_previous_tx_count"], 2)
        self.assertEqual(result.loc[2, "receiver_previous_tx_count"], 2)
        self.assertEqual(result.loc[2, "sender_previous_avg_amount"], 15.0)
        self.assertEqual(result.loc[2, "amount_vs_sender_previous_avg"], 2.0)

    def test_future_steps_do_not_leak_and_unsorted_rows_keep_source_linkage(self) -> None:
        rows = [
            self.transaction(3, 30.0, "sender-a", "receiver-r"),
            self.transaction(1, 10.0, "sender-a", "receiver-r"),
            self.transaction(2, 20.0, "sender-a", "receiver-r"),
        ]
        result, summary = self.run_rows(rows, chunk_size=2)

        self.assertFalse(summary.input_sorted_by_step)
        # Output is restored to original CSV order. The step-3 row sees steps 1
        # and 2 even though those source rows occur later in the file.
        self.assertEqual(result["row_id"].tolist(), [0, 1, 2])
        self.assertEqual(result.loc[0, "sender_previous_tx_count"], 2)
        self.assertEqual(result.loc[0, "sender_previous_avg_amount"], 15.0)
        self.assertEqual(result.loc[1, "sender_previous_tx_count"], 0)
        self.assertEqual(result.loc[2, "sender_previous_tx_count"], 1)

    def test_zero_previous_average_is_safe(self) -> None:
        rows = [
            self.transaction(1, 0.0, "sender-zero", "receiver-a"),
            self.transaction(2, 50.0, "sender-zero", "receiver-b"),
        ]
        result, _ = self.run_rows(rows)
        later = result.iloc[1]

        self.assertEqual(later["sender_previous_tx_count"], 1)
        self.assertEqual(later["sender_previous_avg_amount"], 0.0)
        self.assertEqual(later["amount_vs_sender_previous_avg"], 0.0)
        self.assertEqual(later["sender_history_available"], 1)
        self.assertTrue(pd.notna(later["amount_vs_sender_previous_avg"]))

    def test_chunk_boundary_inside_a_step_does_not_leak(self) -> None:
        rows = [
            self.transaction(1, 10.0, "sender-a", "receiver-a"),
            self.transaction(1, 20.0, "sender-a", "receiver-b"),
            self.transaction(1, 30.0, "sender-a", "receiver-c"),
            self.transaction(2, 40.0, "sender-a", "receiver-d"),
        ]
        result, summary = self.run_rows(rows, chunk_size=2)

        self.assertTrue(summary.input_sorted_by_step)
        self.assertEqual(result.loc[0:2, "sender_previous_tx_count"].tolist(), [0, 0, 0])
        self.assertEqual(result.loc[3, "sender_previous_tx_count"], 3)
        self.assertEqual(result.loc[3, "sender_previous_avg_amount"], 20.0)

    def test_fraud_labels_and_flags_do_not_change_history_features(self) -> None:
        ordinary = [
            self.transaction(1, 5.0, "sender-a", "receiver-a", fraud=0, flagged=0),
            self.transaction(2, 15.0, "sender-a", "receiver-a", fraud=0, flagged=0),
        ]
        changed_labels = [
            self.transaction(1, 5.0, "sender-a", "receiver-a", fraud=1, flagged=1),
            self.transaction(2, 15.0, "sender-a", "receiver-a", fraud=0, flagged=1),
        ]
        normal_result, _ = self.run_rows(ordinary)
        changed_result, _ = self.run_rows(changed_labels)

        pd.testing.assert_frame_equal(normal_result, changed_result)


if __name__ == "__main__":
    unittest.main()
