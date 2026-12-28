"""Create leakage-safe, chronological train/validation/test datasets."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__:
    from .features import MODEL_FEATURE_COLUMNS as BASIC_FEATURE_COLUMNS
    from .features import create_features
    from .historical_features import HISTORICAL_FEATURE_COLUMNS
else:  # Support ``python src/prepare_training_data.py`` from the project root.
    from features import MODEL_FEATURE_COLUMNS as BASIC_FEATURE_COLUMNS
    from features import create_features
    from historical_features import HISTORICAL_FEATURE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORIGINAL = PROJECT_ROOT / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"
DEFAULT_HISTORICAL = PROJECT_ROOT / "data" / "processed" / "historical_features.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_CHUNK_SIZE = 100_000
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
TARGET_COLUMN = "isFraud"

MODEL_FEATURE_COLUMNS: tuple[str, ...] = (*BASIC_FEATURE_COLUMNS, *HISTORICAL_FEATURE_COLUMNS)
FORBIDDEN_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        TARGET_COLUMN,
        "row_id",
        "isFlaggedFraud",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "nameOrig",
        "nameDest",
    }
)
SPLITS = ("train", "validation", "test")
SPLIT_FILENAMES = {
    split: (f"{split}_X.csv", f"{split}_y.csv") for split in SPLITS
}
SUMMARY_FILENAME = "split_summary.json"


@dataclass(frozen=True)
class SplitBoundaries:
    """Inclusive final step for each of the three chronological partitions."""

    train_last_step: int
    validation_last_step: int
    test_last_step: int


def choose_split_boundaries(
    rows_by_step: dict[int, int],
    train_fraction: float = TRAIN_FRACTION,
    validation_fraction: float = VALIDATION_FRACTION,
) -> SplitBoundaries:
    """Choose whole-step cutoffs nearest the requested cumulative row shares."""
    if not rows_by_step or any(count < 0 for count in rows_by_step.values()):
        raise ValueError("rows_by_step must contain non-negative counts.")
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1):
        raise ValueError("Split fractions must be between zero and one.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must leave rows for testing.")

    ordered_steps = sorted(rows_by_step)
    if len(ordered_steps) < 3:
        raise ValueError("At least three observed steps are required for three splits.")
    total_rows = sum(rows_by_step.values())
    if total_rows <= 0:
        raise ValueError("The dataset must contain transaction rows.")

    cumulative: list[tuple[int, int]] = []
    running_total = 0
    for step in ordered_steps:
        running_total += rows_by_step[step]
        cumulative.append((step, running_total))

    train_target = total_rows * train_fraction
    train_candidates = cumulative[:-2]
    train_last_step, train_rows = min(
        train_candidates,
        key=lambda item: (abs(item[1] - train_target), item[0]),
    )

    validation_target = total_rows * (train_fraction + validation_fraction)
    validation_candidates = [item for item in cumulative if item[0] > train_last_step][:-1]
    if not validation_candidates:
        raise ValueError("No whole-step boundary remains for validation and testing.")
    validation_last_step, _ = min(
        validation_candidates,
        key=lambda item: (abs(item[1] - validation_target), item[0]),
    )
    test_last_step = ordered_steps[-1]
    return SplitBoundaries(train_last_step, validation_last_step, test_last_step)


def _collect_step_labels(original_csv: Path, chunk_size: int) -> tuple[dict[int, int], dict[int, dict[int, int]]]:
    """Stream step and target columns to calculate split boundaries and labels."""
    rows_by_step: dict[int, int] = {}
    labels_by_step: dict[int, dict[int, int]] = {}
    for chunk in _managed_csv_chunks(
        original_csv,
        usecols=["step", TARGET_COLUMN],
        dtype={"step": "int32", TARGET_COLUMN: "int8"},
        chunksize=chunk_size,
    ):
        if chunk.isna().any().any():
            raise ValueError("Step or target contains missing values during split planning.")
        invalid_labels = ~chunk[TARGET_COLUMN].isin((0, 1))
        if invalid_labels.any():
            raise ValueError("Target labels must contain only 0 and 1.")
        grouped = chunk.groupby(["step", TARGET_COLUMN], observed=True).size()
        for (step, label), count in grouped.items():
            step = int(step)
            label = int(label)
            rows_by_step[step] = rows_by_step.get(step, 0) + int(count)
            labels = labels_by_step.setdefault(step, {0: 0, 1: 0})
            labels[label] += int(count)
    return rows_by_step, labels_by_step


def _managed_csv_chunks(csv_path: Path, **read_options: Any):
    """Yield CSV chunks and close the underlying reader even after an error."""
    reader = pd.read_csv(csv_path, **read_options)
    try:
        yield from reader
    finally:
        reader.close()


def _paired_chunks(first_reader: Any, second_reader: Any):
    """Pair chunk readers and close both when either reader or caller fails."""
    try:
        while True:
            first_chunk = next(first_reader, None)
            second_chunk = next(second_reader, None)
            if first_chunk is None and second_chunk is None:
                return
            yield first_chunk, second_chunk
    finally:
        first_reader.close()
        second_reader.close()


def _split_name(step: int, boundaries: SplitBoundaries) -> str:
    """Return the chronological split name for one step."""
    if step <= boundaries.train_last_step:
        return "train"
    if step <= boundaries.validation_last_step:
        return "validation"
    return "test"


def _class_counts(labels_by_step: dict[int, dict[int, int]], split_steps: list[int]) -> dict[str, int]:
    """Sum fraud and non-fraud support for a set of whole steps."""
    non_fraud = sum(labels_by_step[step][0] for step in split_steps)
    fraud = sum(labels_by_step[step][1] for step in split_steps)
    return {"non_fraud": non_fraud, "fraud": fraud}


def _build_split_summary(
    rows_by_step: dict[int, int],
    labels_by_step: dict[int, dict[int, int]],
    boundaries: SplitBoundaries,
) -> dict[str, Any]:
    """Create an explanatory summary with exact step and class boundaries."""
    ordered_steps = sorted(rows_by_step)
    split_ranges = {
        "train": [step for step in ordered_steps if step <= boundaries.train_last_step],
        "validation": [
            step
            for step in ordered_steps
            if boundaries.train_last_step < step <= boundaries.validation_last_step
        ],
        "test": [step for step in ordered_steps if step > boundaries.validation_last_step],
    }
    total_rows = sum(rows_by_step.values())
    split_summary: dict[str, Any] = {}
    for split, steps in split_ranges.items():
        row_count = sum(rows_by_step[step] for step in steps)
        class_counts = _class_counts(labels_by_step, steps)
        split_summary[split] = {
            "first_step": min(steps),
            "last_step": max(steps),
            "rows": row_count,
            "fraud": class_counts["fraud"],
            "non_fraud": class_counts["non_fraud"],
            "fraud_percentage": class_counts["fraud"] / row_count * 100,
            "row_percentage": row_count / total_rows * 100,
        }

    return {
        "total_rows": total_rows,
        "observed_steps": len(ordered_steps),
        "boundaries": asdict(boundaries),
        "split_method": "Whole-step chronological boundaries nearest cumulative 70% and 85% row targets.",
        "features": list(MODEL_FEATURE_COLUMNS),
        "target": TARGET_COLUMN,
        "splits": split_summary,
    }


def _cast_feature_dtypes(features: pd.DataFrame) -> pd.DataFrame:
    """Use compact dtypes without reducing the precision of raw amount."""
    features = features.copy()
    features["amount"] = features["amount"].astype("float64")
    float32_columns = [
        "amount_log",
        "sender_previous_avg_amount",
        "amount_vs_sender_previous_avg",
    ]
    features[float32_columns] = features[float32_columns].astype("float32")
    features["step"] = features["step"].astype("int16")
    for column in ("sender_previous_tx_count", "receiver_previous_tx_count"):
        features[column] = features[column].astype("int32")
    for column in (
        "type_CASH_IN",
        "type_CASH_OUT",
        "type_DEBIT",
        "type_PAYMENT",
        "type_TRANSFER",
        "sender_history_available",
        "receiver_history_available",
    ):
        features[column] = features[column].astype("uint8")
    return features


def _append_csv(path: Path, frame: pd.DataFrame, header_written: bool) -> None:
    """Append a small batch while writing a header only once."""
    frame.to_csv(path, mode="a", index=False, header=not header_written)


def _validate_one_split(
    split: str,
    x_path: Path,
    y_path: Path,
    expected_rows: int,
    expected_first_step: int,
    expected_last_step: int,
    chunk_size: int,
) -> dict[str, int]:
    """Validate one staged X/y pair without loading the complete split."""
    x_header = pd.read_csv(x_path, nrows=0).columns.tolist()
    y_header = pd.read_csv(y_path, nrows=0).columns.tolist()
    if x_header != list(MODEL_FEATURE_COLUMNS):
        raise ValueError(f"{split} X has missing, extra, or reordered features: {x_header}.")
    if y_header != [TARGET_COLUMN]:
        raise ValueError(f"{split} y must contain only {TARGET_COLUMN}.")
    forbidden = FORBIDDEN_FEATURE_COLUMNS.intersection(x_header)
    if forbidden:
        raise ValueError(f"Forbidden model columns in {split} X: {sorted(forbidden)}.")

    rows = 0
    target_counts = {0: 0, 1: 0}
    minimum_step: int | None = None
    maximum_step: int | None = None
    x_reader = _managed_csv_chunks(x_path, chunksize=chunk_size)
    y_reader = _managed_csv_chunks(y_path, chunksize=chunk_size)
    for x_chunk, y_chunk in _paired_chunks(x_reader, y_reader):
        if x_chunk is None or y_chunk is None or len(x_chunk) != len(y_chunk):
            raise ValueError(f"{split} X/y chunks are not aligned.")

        feature_values = x_chunk.to_numpy(dtype="float64")
        if not np.isfinite(feature_values).all():
            raise ValueError(f"{split} X contains missing or infinite values.")
        labels = pd.to_numeric(y_chunk[TARGET_COLUMN], errors="raise").to_numpy()
        if not np.isin(labels, (0, 1)).all():
            raise ValueError(f"{split} target contains values outside 0 and 1.")
        steps = x_chunk["step"].to_numpy(dtype="int64")
        if steps.size:
            minimum_step = int(steps.min()) if minimum_step is None else min(minimum_step, int(steps.min()))
            maximum_step = int(steps.max()) if maximum_step is None else max(maximum_step, int(steps.max()))
        counts = pd.Series(labels).value_counts()
        for label in target_counts:
            target_counts[label] += int(counts.get(label, 0))
        rows += len(x_chunk)

    if rows != expected_rows:
        raise ValueError(f"{split} has {rows} rows; expected {expected_rows}.")
    if minimum_step != expected_first_step or maximum_step != expected_last_step:
        raise ValueError(
            f"{split} step range is {minimum_step}..{maximum_step}; "
            f"expected {expected_first_step}..{expected_last_step}."
        )
    return {"rows": rows, "fraud": target_counts[1], "non_fraud": target_counts[0]}


def validate_prepared_splits(output_dir: Path, chunk_size: int = DEFAULT_CHUNK_SIZE) -> dict[str, Any]:
    """Check split artifacts, feature schema, finiteness, targets, and chronology."""
    output_dir = Path(output_dir)
    summary_path = output_dir / SUMMARY_FILENAME
    if not summary_path.is_file():
        raise FileNotFoundError(f"Split summary not found: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    prior_last_step = None
    rows_total = 0
    for split in SPLITS:
        x_name, y_name = SPLIT_FILENAMES[split]
        expected = summary["splits"][split]
        validated = _validate_one_split(
            split,
            output_dir / x_name,
            output_dir / y_name,
            int(expected["rows"]),
            int(expected["first_step"]),
            int(expected["last_step"]),
            chunk_size,
        )
        if validated["fraud"] != expected["fraud"] or validated["non_fraud"] != expected["non_fraud"]:
            raise ValueError(f"{split} target counts do not match the split summary.")
        if prior_last_step is not None and int(expected["first_step"]) <= prior_last_step:
            raise ValueError("Chronological splits have overlapping or unordered step ranges.")
        prior_last_step = int(expected["last_step"])
        rows_total += validated["rows"]
    if rows_total != int(summary["total_rows"]):
        raise ValueError(f"Prepared split rows total {rows_total}; expected {summary['total_rows']}.")
    return summary


def prepare_training_data(
    original_csv: Path = DEFAULT_ORIGINAL,
    historical_csv: Path = DEFAULT_HISTORICAL,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, Any]:
    """Align original and historical rows, then write separate X/y split files."""
    original_csv = Path(original_csv)
    historical_csv = Path(historical_csv)
    output_dir = Path(output_dir)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if not original_csv.is_file() or not historical_csv.is_file():
        raise FileNotFoundError("Both the original CSV and historical feature CSV must exist.")

    rows_by_step, labels_by_step = _collect_step_labels(original_csv, chunk_size)
    boundaries = choose_split_boundaries(rows_by_step)
    summary = _build_split_summary(rows_by_step, labels_by_step, boundaries)
    for split in ("validation", "test"):
        if summary["splits"][split]["fraud"] == 0:
            raise ValueError(
                f"Chronological {split} split ({summary['splits'][split]['first_step']}.."
                f"{summary['splits'][split]['last_step']}) contains no fraud rows. Stopping without changing splits."
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    final_paths = [output_dir / name for pair in SPLIT_FILENAMES.values() for name in pair]
    final_paths.append(output_dir / SUMMARY_FILENAME)
    existing = [path for path in final_paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing prepared files: " + ", ".join(path.name for path in existing)
        )

    header_written = {split: False for split in SPLITS}
    rows_emitted = {split: 0 for split in SPLITS}
    row_id_start = 0
    with tempfile.TemporaryDirectory(prefix="prepared_splits_", dir=output_dir) as temp_directory:
        staging_dir = Path(temp_directory)
        staging_paths = {
            split: (staging_dir / names[0], staging_dir / names[1])
            for split, names in SPLIT_FILENAMES.items()
        }

        original_reader = _managed_csv_chunks(
            original_csv,
            usecols=["step", "type", "amount", TARGET_COLUMN],
            dtype={"step": "int32", "type": "string", TARGET_COLUMN: "int8"},
            chunksize=chunk_size,
        )
        historical_reader = _managed_csv_chunks(
            historical_csv,
            usecols=["row_id", *HISTORICAL_FEATURE_COLUMNS],
            dtype={"row_id": "int64"},
            chunksize=chunk_size,
        )
        for original_chunk, historical_chunk in _paired_chunks(original_reader, historical_reader):
            if original_chunk is None or historical_chunk is None:
                raise ValueError("Original and historical files contain different row counts.")
            if len(original_chunk) != len(historical_chunk):
                raise ValueError("Original and historical chunks have different row counts.")

            expected_row_ids = np.arange(
                row_id_start,
                row_id_start + len(original_chunk),
                dtype="int64",
            )
            if not np.array_equal(historical_chunk["row_id"].to_numpy(dtype="int64"), expected_row_ids):
                raise ValueError(f"Historical row_id alignment failed near original row {row_id_start}.")

            basic_X, y = create_features(original_chunk)
            if not basic_X.index.equals(y.index):
                raise ValueError("Basic feature rows and target rows are misaligned.")
            if tuple(basic_X.columns) != BASIC_FEATURE_COLUMNS:
                raise ValueError("Basic feature schema changed unexpectedly.")
            historical_X = historical_chunk.loc[:, list(HISTORICAL_FEATURE_COLUMNS)].copy()
            X = pd.concat([basic_X, historical_X], axis=1)
            if tuple(X.columns) != MODEL_FEATURE_COLUMNS:
                raise ValueError("Combined feature schema does not contain the expected 14 features.")
            if FORBIDDEN_FEATURE_COLUMNS.intersection(X.columns):
                raise ValueError("A forbidden column entered the combined model features.")
            X = _cast_feature_dtypes(X)

            steps = original_chunk["step"].to_numpy(dtype="int32")
            for split in SPLITS:
                if split == "train":
                    mask = steps <= boundaries.train_last_step
                elif split == "validation":
                    mask = (steps > boundaries.train_last_step) & (steps <= boundaries.validation_last_step)
                else:
                    mask = steps > boundaries.validation_last_step
                if not mask.any():
                    continue
                X_split = X.loc[mask]
                y_split = y.loc[mask].rename(TARGET_COLUMN).astype("int8").to_frame()
                if not X_split.index.equals(y_split.index):
                    raise ValueError(f"{split} features and target rows are misaligned.")
                x_path, y_path = staging_paths[split]
                _append_csv(x_path, X_split, header_written[split])
                _append_csv(y_path, y_split, header_written[split])
                header_written[split] = True
                rows_emitted[split] += len(X_split)
            row_id_start += len(original_chunk)

        if row_id_start != summary["total_rows"]:
            raise ValueError(
                f"Prepared {row_id_start} source rows; split planning counted {summary['total_rows']}."
            )
        for split in SPLITS:
            if rows_emitted[split] != summary["splits"][split]["rows"]:
                raise ValueError(f"Prepared {split} row count does not match split planning.")

        # Validate staged files before publishing any final split file.
        staged_summary_path = staging_dir / SUMMARY_FILENAME
        staged_summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        validate_prepared_splits(staging_dir, chunk_size=chunk_size)

        # Publish only after all staged files passed validation.
        for split, names in SPLIT_FILENAMES.items():
            for final_name, staged_path in zip(names, staging_paths[split], strict=True):
                os.replace(staged_path, output_dir / final_name)
        os.replace(staged_summary_path, output_dir / SUMMARY_FILENAME)

    return summary


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for reproducible split generation."""
    parser = argparse.ArgumentParser(description="Prepare chronological PaySim model splits.")
    parser.add_argument("--original", type=Path, default=DEFAULT_ORIGINAL)
    parser.add_argument("--historical", type=Path, default=DEFAULT_HISTORICAL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--chunksize", type=int, default=DEFAULT_CHUNK_SIZE)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = prepare_training_data(args.original, args.historical, args.output_dir, args.chunksize)
    print(json.dumps(result, indent=2))
