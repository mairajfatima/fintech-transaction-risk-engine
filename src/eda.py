"""Memory-conscious exploratory analysis for the PaySim transaction CSV.

Run from the project root with ``python src/eda.py``. The source CSV is read
only; all generated files are written to the local ``reports/`` directory.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

# A non-interactive backend lets this script save charts from a terminal.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"
DEFAULT_REPORTS = PROJECT_ROOT / "reports"
TARGET_COLUMN = "isFraud"
TYPE_COLUMN = "type"
AMOUNT_COLUMN = "amount"
STEP_COLUMN = "step"

# PaySim identifiers can be long strings. Keeping them as strings avoids
# needless numeric conversion and preserves their leading characters.
DTYPES: dict[str, str] = {
    "step": "int32",
    "type": "string",
    "amount": "float64",
    "nameOrig": "string",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "string",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}


def read_chunks(csv_path: Path, chunksize: int):
    """Return a chunk iterator with compact numeric and string data types."""
    return pd.read_csv(csv_path, chunksize=chunksize, dtype=DTYPES)


def create_duplicate_index() -> tuple[sqlite3.Connection, str]:
    """Create an on-disk set used to count repeated full rows across chunks."""
    temporary = tempfile.NamedTemporaryFile(prefix="paysim_rows_", suffix=".sqlite", delete=False)
    temporary_path = temporary.name
    temporary.close()
    connection = sqlite3.connect(temporary_path)
    connection.execute("CREATE TABLE row_hashes (hash_value TEXT PRIMARY KEY)")
    return connection, temporary_path


def add_row_hashes(connection: sqlite3.Connection, frame: pd.DataFrame) -> None:
    """Index stable row hashes so duplicates spanning chunks are counted too."""
    hashes = pd.util.hash_pandas_object(frame, index=False, categorize=True)
    # Hex text avoids SQLite's signed-integer limit for unsigned 64-bit hashes.
    connection.executemany(
        "INSERT OR IGNORE INTO row_hashes (hash_value) VALUES (?)",
        ((f"{value:016x}",) for value in hashes.to_numpy(dtype="uint64")),
    )


def save_plot(path: Path) -> None:
    """Save the active Matplotlib figure and release its memory."""
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def run_eda(csv_path: Path, reports_dir: Path, chunksize: int) -> dict[str, Any]:
    """Scan the dataset in chunks and write summary tables and charts."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    if chunksize <= 0:
        raise ValueError("chunksize must be greater than zero")

    reports_dir.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    missing_counts: dict[str, int] = {}
    fraud_counts = {0: 0, 1: 0}
    type_counts: dict[str, dict[int, int]] = {}
    step_counts: dict[int, dict[int, int]] = {}
    amount_class_totals = {0: 0, 1: 0}
    zero_by_class = {0: 0, 1: 0}
    amount_stats = {
        "count": 0,
        "zero_count": 0,
        "sum": 0.0,
        "sum_squares": 0.0,
        "min": float("inf"),
        "min_positive": float("inf"),
        "max": float("-inf"),
    }
    duplicate_db, duplicate_db_path = create_duplicate_index()
    columns: list[str] = []
    dtypes: dict[str, str] = {}

    try:
        for chunk in read_chunks(csv_path, chunksize):
            if not columns:
                columns = list(chunk.columns)
                dtypes = {name: str(dtype) for name, dtype in chunk.dtypes.items()}
                missing_counts = {name: 0 for name in columns}

            total_rows += len(chunk)
            for column in columns:
                missing_counts[column] += int(chunk[column].isna().sum())

            # Count labels and transaction types without retaining transaction rows.
            labels = chunk[TARGET_COLUMN].value_counts()
            for label in fraud_counts:
                fraud_counts[label] += int(labels.get(label, 0))
            grouped_types = chunk.groupby([TYPE_COLUMN, TARGET_COLUMN], observed=True).size()
            for (transaction_type, label), count in grouped_types.items():
                type_counts.setdefault(str(transaction_type), {0: 0, 1: 0})[int(label)] += int(count)

            # Summarize time by step and target for a compact time-series chart.
            grouped_steps = chunk.groupby([STEP_COLUMN, TARGET_COLUMN], observed=True).size()
            for (step, label), count in grouped_steps.items():
                step_counts.setdefault(int(step), {0: 0, 1: 0})[int(label)] += int(count)

            amounts = chunk[AMOUNT_COLUMN].dropna().to_numpy(dtype="float64")
            if amounts.size:
                amount_stats["count"] += int(amounts.size)
                amount_stats["zero_count"] += int(np.count_nonzero(amounts == 0))
                amount_values = chunk[AMOUNT_COLUMN].to_numpy(dtype="float64")
                target_values = chunk[TARGET_COLUMN].to_numpy(dtype="int8")
                valid_amounts = ~np.isnan(amount_values)
                zero_amounts = valid_amounts & (amount_values == 0)
                for label in amount_class_totals:
                    amount_class_totals[label] += int(
                        np.count_nonzero(valid_amounts & (target_values == label))
                    )
                    zero_by_class[label] += int(
                        np.count_nonzero(zero_amounts & (target_values == label))
                    )
                amount_stats["sum"] += float(amounts.sum())
                amount_stats["sum_squares"] += float(np.square(amounts).sum())
                amount_stats["min"] = min(amount_stats["min"], float(amounts.min()))
                positive_amounts = amounts[amounts > 0]
                if positive_amounts.size:
                    amount_stats["min_positive"] = min(
                        amount_stats["min_positive"], float(positive_amounts.min())
                    )
                amount_stats["max"] = max(amount_stats["max"], float(amounts.max()))

            # Use the actual columns from each complete record to check duplicates.
            add_row_hashes(duplicate_db, chunk)
            duplicate_db.commit()

        if not columns:
            raise ValueError("The input CSV has no rows or columns.")

        unique_hashes = int(duplicate_db.execute("SELECT COUNT(*) FROM row_hashes").fetchone()[0])
        duplicate_rows = total_rows - unique_hashes
    finally:
        duplicate_db.close()
        Path(duplicate_db_path).unlink(missing_ok=True)

    if TARGET_COLUMN not in columns or TYPE_COLUMN not in columns or AMOUNT_COLUMN not in columns or STEP_COLUMN not in columns:
        raise ValueError("The CSV must contain step, type, amount, and isFraud columns.")

    fraud_table = pd.DataFrame(
        [
            {"isFraud": label, "class": "Fraud" if label == 1 else "Non-fraud", "count": count,
             "percentage": (count / total_rows * 100) if total_rows else 0.0}
            for label, count in fraud_counts.items()
        ]
    )
    type_table = pd.DataFrame(
        [
            {"type": transaction_type, "isFraud": label, "class": "Fraud" if label else "Non-fraud", "count": counts[label]}
            for transaction_type, counts in sorted(type_counts.items())
            for label in (0, 1)
        ]
    )
    type_totals = type_table.groupby("type")["count"].transform("sum")
    type_table["percentage_within_type"] = np.where(type_totals > 0, type_table["count"] / type_totals * 100, 0.0)
    step_table = pd.DataFrame(
        [{"step": step, "non_fraud_count": counts[0], "fraud_count": counts[1]}
         for step, counts in sorted(step_counts.items())]
    )
    step_table["total_count"] = step_table["non_fraud_count"] + step_table["fraud_count"]
    step_table["fraud_rate_percent"] = np.where(
        step_table["total_count"] > 0,
        step_table["fraud_count"] / step_table["total_count"] * 100,
        0.0,
    )

    amount_count = amount_stats["count"]
    amount_mean = amount_stats["sum"] / amount_count if amount_count else None
    amount_variance = max(0.0, amount_stats["sum_squares"] / amount_count - amount_mean**2) if amount_count else None
    amount_summary = {
        "count": amount_count,
        "minimum": amount_stats["min"] if amount_count else None,
        "maximum": amount_stats["max"] if amount_count else None,
        "mean": amount_mean,
        "standard_deviation": float(np.sqrt(amount_variance)) if amount_variance is not None else None,
        "note": "Mean and standard deviation are computed from streaming sums; quantiles are not retained in memory.",
    }

    # A second pass builds logarithmic bins after the positive range is known.
    # Zero amounts are counted separately because they cannot appear on a log axis.
    bin_count = 60
    if amount_count and amount_stats["max"] > 0:
        positive_max = amount_stats["max"]
        positive_min = amount_stats["min_positive"]
        if positive_min == positive_max:
            # Give a single observed positive value a narrow, valid bin range.
            positive_min = positive_min / 1.01
            positive_max = positive_max * 1.01
        amount_edges = np.geomspace(positive_min, positive_max, bin_count + 1)
        amount_hist = np.zeros(bin_count, dtype="int64")
        fraud_amount_hist = np.zeros(bin_count, dtype="int64")
        nonfraud_amount_hist = np.zeros(bin_count, dtype="int64")
        for chunk in read_chunks(csv_path, chunksize):
            values = chunk[AMOUNT_COLUMN].to_numpy(dtype="float64")
            labels = chunk[TARGET_COLUMN].to_numpy(dtype="int8")
            valid = ~np.isnan(values)
            positive = valid & (values > 0)
            amount_hist += np.histogram(values[positive], bins=amount_edges)[0]
            fraud_amount_hist += np.histogram(values[positive & (labels == 1)], bins=amount_edges)[0]
            nonfraud_amount_hist += np.histogram(values[positive & (labels == 0)], bins=amount_edges)[0]

        centers = np.sqrt(amount_edges[:-1] * amount_edges[1:])
        amount_report = pd.DataFrame(
            {
                "bin_type": "positive",
                "bin_start": amount_edges[:-1],
                "bin_end": amount_edges[1:],
                "count": amount_hist,
                "fraud_count": fraud_amount_hist,
                "non_fraud_count": nonfraud_amount_hist,
            }
        )
        zero_row = pd.DataFrame(
            [{
                "bin_type": "zero",
                "bin_start": 0.0,
                "bin_end": 0.0,
                "count": amount_stats["zero_count"],
                "fraud_count": zero_by_class[1],
                "non_fraud_count": zero_by_class[0],
            }]
        )
        pd.concat([zero_row, amount_report], ignore_index=True).to_csv(
            reports_dir / "amount_distribution.csv", index=False
        )

        plt.figure(figsize=(10, 5))
        plt.bar(centers, amount_hist, width=np.diff(amount_edges), color="#3973ac", alpha=0.8)
        plt.xscale("log")
        plt.title("Positive transaction amount distribution (log amount scale)")
        plt.xlabel("Positive simulation amount (log scale)")
        plt.ylabel("Transaction count")
        plt.text(
            0.02,
            0.97,
            f"Zero-amount transactions (shown separately): {amount_stats['zero_count']:,}",
            transform=plt.gca().transAxes,
            va="top",
        )
        save_plot(reports_dir / "amount_distribution.png")

        plt.figure(figsize=(10, 5))
        nonfraud_share = nonfraud_amount_hist / max(amount_class_totals[0], 1) * 100
        fraud_share = fraud_amount_hist / max(amount_class_totals[1], 1) * 100
        plt.plot(centers, nonfraud_share, label="Non-fraud", color="#3973ac")
        plt.plot(centers, fraud_share, label="Fraud", color="#c43c39")
        plt.xscale("log")
        plt.title("Amount distribution within each target class")
        plt.xlabel("Positive simulation amount (log scale)")
        plt.ylabel("Share of class transactions per bin (%)")
        plt.text(
            0.02,
            0.97,
            f"Zero amount share: non-fraud {zero_by_class[0] / max(amount_class_totals[0], 1) * 100:.2f}%, "
            f"fraud {zero_by_class[1] / max(amount_class_totals[1], 1) * 100:.2f}%",
            transform=plt.gca().transAxes,
            va="top",
        )
        plt.legend()
        save_plot(reports_dir / "amount_by_fraud.png")
    elif amount_count:
        # This uncommon case means every present amount is zero.
        pd.DataFrame(
            [{"bin_type": "zero", "bin_start": 0.0, "bin_end": 0.0,
                 "count": amount_stats["zero_count"], "fraud_count": zero_by_class[1],
                 "non_fraud_count": zero_by_class[0]}]
        ).to_csv(reports_dir / "amount_distribution.csv", index=False)

    fraud_table.to_csv(reports_dir / "fraud_summary.csv", index=False)
    type_table.to_csv(reports_dir / "fraud_by_type.csv", index=False)
    step_table.to_csv(reports_dir / "step_distribution.csv", index=False)
    pd.DataFrame([{"column": name, "dtype": dtypes[name], "missing_values": missing_counts[name]}
                  for name in columns]).to_csv(reports_dir / "schema_and_missing_values.csv", index=False)

    type_rates = type_table.loc[type_table["isFraud"] == 1].sort_values("type")
    plt.figure(figsize=(9, 5))
    bars = plt.bar(type_rates["type"], type_rates["percentage_within_type"], color="#c43c39")
    plt.title("Fraud rate by transaction type")
    plt.xlabel("Transaction type")
    plt.ylabel("Fraud transactions within type (%)")
    plt.xticks(rotation=30, ha="right")
    for bar, rate in zip(bars, type_rates["percentage_within_type"], strict=True):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{rate:.3f}%", ha="center", va="bottom", fontsize=8)
    save_plot(reports_dir / "fraud_by_type.png")

    plt.figure(figsize=(10, 5))
    plt.plot(step_table["step"], step_table["total_count"], color="#3973ac")
    plt.title("Total transaction volume by simulation step")
    plt.xlabel("Step")
    plt.ylabel("All transactions")
    save_plot(reports_dir / "transactions_by_step.png")

    plt.figure(figsize=(10, 5))
    points = plt.scatter(
        step_table["step"],
        step_table["fraud_rate_percent"],
        c=step_table["total_count"],
        cmap="viridis",
        norm=matplotlib.colors.LogNorm(vmin=1, vmax=max(10, int(step_table["total_count"].max()))),
        s=24,
        alpha=0.85,
    )
    plt.title("Fraud rate by simulation step")
    plt.xlabel("Step (one hour in the simulation)")
    plt.ylabel("Fraud transactions within step (%)")
    colorbar = plt.colorbar(points)
    colorbar.set_label("Total transactions in step (log scale)")
    plt.figtext(
        0.5,
        0.01,
        "Each dot is one step. A 100% rate can occur when a step has very few transactions.",
        ha="center",
        fontsize=9,
    )
    save_plot(reports_dir / "fraud_rate_by_step.png")

    overview = {
        "input_file": str(csv_path),
        "rows": total_rows,
        "columns": columns,
        "data_types": dtypes,
        "missing_values_by_column": missing_counts,
        "duplicate_records": duplicate_rows,
        "duplicate_method": "64-bit pandas row hashes stored in a temporary SQLite index; hash collisions are theoretically possible, so this is a practical hash-based check rather than mathematical proof of equality.",
        "fraud_counts": {"non_fraud": fraud_counts[0], "fraud": fraud_counts[1]},
        "fraud_percentages": {"non_fraud": fraud_counts[0] / total_rows * 100, "fraud": fraud_counts[1] / total_rows * 100},
        "amount_summary": amount_summary,
        "chunk_size": chunksize,
        "domain_notes": {
            "target": TARGET_COLUMN,
            "exclude_from_model_features": ["isFlaggedFraud", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"],
            "retain_for_possible_historical_feature_engineering": ["nameOrig", "nameDest"],
            "raw_identifiers_as_predictors": False,
        },
    }
    with (reports_dir / "eda_summary.json").open("w", encoding="utf-8") as summary_file:
        json.dump(overview, summary_file, indent=2, ensure_ascii=False)

    print(f"Analyzed {total_rows:,} rows in chunks of {chunksize:,}.")
    print(f"Reports and charts saved to: {reports_dir}")
    return overview


def parse_args() -> argparse.Namespace:
    """Read optional input path and chunk-size settings from the command line."""
    parser = argparse.ArgumentParser(description="Explore the PaySim CSV using chunked reads.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to the source CSV.")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS, help="Directory for generated reports.")
    parser.add_argument("--chunksize", type=int, default=100_000, help="Number of rows to process per chunk.")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run_eda(arguments.input, arguments.reports_dir, arguments.chunksize)
