"""Build strictly prior-step PaySim history features in bounded memory.

The processor keeps entity history in a temporary SQLite database. It never
loads the complete transaction dataset into a pandas DataFrame and never reads
fraud labels or the simulator's flagged-fraud column.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TextIO

import numpy as np
import pandas as pd


REQUIRED_COLUMNS: tuple[str, ...] = ("step", "amount", "nameOrig", "nameDest")
MAX_STEP = 744
DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data" / "processed" / "historical_features.csv"

HISTORICAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "sender_previous_tx_count",
    "receiver_previous_tx_count",
    "sender_previous_avg_amount",
    "amount_vs_sender_previous_avg",
    "sender_history_available",
    "receiver_history_available",
)
OUTPUT_COLUMNS: tuple[str, ...] = ("row_id", *HISTORICAL_FEATURE_COLUMNS)
SOURCE_DTYPES = {
    "step": "int32",
    "amount": "float64",
    "nameOrig": "string",
    "nameDest": "string",
}


@dataclass(frozen=True)
class HistoricalFeatureSummary:
    """Small run summary returned by the disk-backed feature processor."""

    input_file: str
    output_file: str
    input_rows: int
    output_rows: int
    observed_steps: int
    input_sorted_by_step: bool
    chunk_size: int


def _validate_header(csv_path: Path) -> None:
    """Check that the source contains the columns used by this stage."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")
    columns = pd.read_csv(csv_path, nrows=0).columns
    missing = [column for column in REQUIRED_COLUMNS if column not in columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {', '.join(missing)}.")


def _read_input_chunks(csv_path: Path, chunk_size: int):
    """Read only the columns needed for history, leaving labels and flags out."""
    return pd.read_csv(
        csv_path,
        usecols=list(REQUIRED_COLUMNS),
        dtype=SOURCE_DTYPES,
        chunksize=chunk_size,
    )


def _validate_history_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate history inputs and return a normalized copy of one batch."""
    missing = [column for column in REQUIRED_COLUMNS if frame[column].isna().any()]
    if missing:
        raise ValueError(f"Historical input columns contain missing values: {', '.join(missing)}.")

    amounts = frame["amount"].to_numpy(dtype="float64")
    if not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ValueError("Historical feature amounts must be finite and non-negative.")

    steps = frame["step"].to_numpy(dtype="int32")
    if (steps < 1).any() or (steps > MAX_STEP).any():
        raise ValueError(f"Historical feature steps must be between 1 and {MAX_STEP}.")

    # Copy only these four columns so subsequent row_id or feature columns do
    # not alter the input chunk used by the caller.
    return frame.loc[:, list(REQUIRED_COLUMNS)].copy()


def inspect_step_order(csv_path: Path, chunk_size: int = 100_000) -> tuple[bool, int]:
    """Scan only ``step`` values and report whether the file is nondecreasing.

    The scan crosses chunk boundaries when comparing steps. It also validates
    the known PaySim step range and returns the number of data rows seen.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    _validate_header(csv_path)

    is_sorted = True
    previous_last_step: int | None = None
    row_count = 0
    for chunk in pd.read_csv(
        csv_path,
        usecols=["step"],
        dtype={"step": "int32"},
        chunksize=chunk_size,
    ):
        steps = chunk["step"].to_numpy(dtype="int32")
        if steps.size == 0:
            continue
        if (steps < 1).any() or (steps > MAX_STEP).any():
            raise ValueError(f"Column 'step' must be between 1 and {MAX_STEP}.")
        if previous_last_step is not None and previous_last_step > int(steps[0]):
            is_sorted = False
        if np.any(steps[1:] < steps[:-1]):
            is_sorted = False
        previous_last_step = int(steps[-1])
        row_count += len(chunk)

    if row_count == 0:
        raise ValueError("Input CSV contains no transaction rows.")
    return is_sorted, row_count


def _create_history_tables(connection: sqlite3.Connection) -> None:
    """Create the disk-backed entity state and small temporary lookup tables."""
    connection.executescript(
        """
        CREATE TABLE sender_history (
            entity_id TEXT PRIMARY KEY,
            transaction_count INTEGER NOT NULL,
            amount_sum REAL NOT NULL
        );
        CREATE TABLE receiver_history (
            entity_id TEXT PRIMARY KEY,
            transaction_count INTEGER NOT NULL,
            amount_sum REAL NOT NULL
        );
        CREATE TEMP TABLE current_sender_keys (entity_id TEXT PRIMARY KEY);
        CREATE TEMP TABLE current_receiver_keys (entity_id TEXT PRIMARY KEY);
        """
    )


def _load_prior_state(
    connection: sqlite3.Connection,
    entity_ids: pd.Series,
    role: str,
) -> dict[str, tuple[int, float]]:
    """Load only this batch's prior state, not the full entity table."""
    if role == "sender":
        state_table = "sender_history"
        key_table = "current_sender_keys"
    elif role == "receiver":
        state_table = "receiver_history"
        key_table = "current_receiver_keys"
    else:  # Internal programming error; avoid interpolating arbitrary SQL names.
        raise ValueError(f"Unsupported entity role: {role}")

    connection.execute(f"DELETE FROM {key_table}")
    unique_ids = pd.unique(entity_ids)
    connection.executemany(
        f"INSERT OR IGNORE INTO {key_table} (entity_id) VALUES (?)",
        ((str(entity_id),) for entity_id in unique_ids),
    )
    rows = connection.execute(
        f"""SELECT history.entity_id, history.transaction_count, history.amount_sum
            FROM {state_table} AS history
            INNER JOIN {key_table} AS current_keys USING (entity_id)"""
    )
    return {entity_id: (int(count), float(amount_sum)) for entity_id, count, amount_sum in rows}


def _build_step_features(
    connection: sqlite3.Connection,
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Use the unchanged pre-step SQLite state to create features for a batch."""
    sender_state = _load_prior_state(connection, frame["nameOrig"], "sender")
    receiver_state = _load_prior_state(connection, frame["nameDest"], "receiver")

    sender_counts_map = {entity_id: values[0] for entity_id, values in sender_state.items()}
    sender_sums_map = {entity_id: values[1] for entity_id, values in sender_state.items()}
    receiver_counts_map = {entity_id: values[0] for entity_id, values in receiver_state.items()}

    sender_counts = frame["nameOrig"].map(sender_counts_map).fillna(0).to_numpy(dtype="int64")
    sender_sums = frame["nameOrig"].map(sender_sums_map).fillna(0.0).to_numpy(dtype="float64")
    receiver_counts = frame["nameDest"].map(receiver_counts_map).fillna(0).to_numpy(dtype="int64")

    sender_averages = np.divide(
        sender_sums,
        sender_counts,
        out=np.zeros(len(frame), dtype="float64"),
        where=sender_counts > 0,
    )
    amount_ratios = np.divide(
        frame["amount"].to_numpy(dtype="float64"),
        sender_averages,
        out=np.zeros(len(frame), dtype="float64"),
        where=sender_averages > 0,
    )

    features = pd.DataFrame(
        {
            "row_id": frame["row_id"].to_numpy(dtype="int64"),
            "sender_previous_tx_count": sender_counts,
            "receiver_previous_tx_count": receiver_counts,
            "sender_previous_avg_amount": sender_averages,
            "amount_vs_sender_previous_avg": amount_ratios,
            "sender_history_available": (sender_counts > 0).astype("uint8"),
            "receiver_history_available": (receiver_counts > 0).astype("uint8"),
        }
    )
    if not np.isfinite(features.select_dtypes(include=["number"]).to_numpy()).all():
        raise ValueError("Historical features produced a non-finite value.")
    return features.loc[:, list(OUTPUT_COLUMNS)]


def _aggregate_entity_updates(frame: pd.DataFrame, entity_column: str) -> list[tuple[str, int, float]]:
    """Summarize one step's new count and amount contributions per entity."""
    grouped = frame.groupby(entity_column, sort=False, observed=True)["amount"].agg(
        transaction_count="size",
        amount_sum="sum",
    )
    return [
        (str(entity_id), int(count), float(amount_sum))
        for entity_id, count, amount_sum in grouped.itertuples(index=True, name=None)
    ]


def _apply_step_to_state(connection: sqlite3.Connection, frame: pd.DataFrame) -> None:
    """Add one complete step to entity state after its features are computed."""
    for role, entity_column, state_table in (
        ("sender", "nameOrig", "sender_history"),
        ("receiver", "nameDest", "receiver_history"),
    ):
        updates = _aggregate_entity_updates(frame, entity_column)
        connection.executemany(
            f"""INSERT INTO {state_table} (entity_id, transaction_count, amount_sum)
                VALUES (?, ?, ?)
                ON CONFLICT(entity_id) DO UPDATE SET
                    transaction_count = transaction_count + excluded.transaction_count,
                    amount_sum = amount_sum + excluded.amount_sum""",
            updates,
        )
    connection.commit()


def _write_feature_frame(
    features: pd.DataFrame,
    output_file: TextIO,
    include_header: bool,
) -> None:
    """Append one bounded feature batch to the temporary CSV output."""
    features.to_csv(output_file, index=False, header=include_header)


def _process_sorted_input(
    csv_path: Path,
    connection: sqlite3.Connection,
    output_file: TextIO,
    chunk_size: int,
) -> tuple[int, int]:
    """Process sorted data while carrying the final step across chunk edges."""
    pending: pd.DataFrame | None = None
    next_row_id = 0
    rows_written = 0
    steps_processed = 0
    wrote_header = False

    def process_complete_step(step_frame: pd.DataFrame) -> None:
        nonlocal rows_written, steps_processed, wrote_header
        features = _build_step_features(connection, step_frame)
        _write_feature_frame(features, output_file, include_header=not wrote_header)
        wrote_header = True
        rows_written += len(features)
        steps_processed += 1
        # This update happens after every transaction in the step saw the same
        # prior state snapshot.
        _apply_step_to_state(connection, step_frame)

    for chunk in _read_input_chunks(csv_path, chunk_size):
        chunk = _validate_history_rows(chunk)
        chunk["row_id"] = np.arange(next_row_id, next_row_id + len(chunk), dtype="int64")
        next_row_id += len(chunk)
        combined = chunk if pending is None else pd.concat([pending, chunk], ignore_index=True)
        final_step = int(combined["step"].iloc[-1])
        complete_rows = combined.loc[combined["step"] < final_step]
        pending = combined.loc[combined["step"] == final_step].copy()

        for _, step_frame in complete_rows.groupby("step", sort=True, observed=True):
            process_complete_step(step_frame)

    if pending is not None and not pending.empty:
        process_complete_step(pending)
    if rows_written != next_row_id:
        raise RuntimeError(f"Processed {rows_written} rows but read {next_row_id} rows.")
    return rows_written, steps_processed


def _create_unsorted_staging_tables(connection: sqlite3.Connection) -> None:
    """Create disk tables used when source rows are not ordered by step."""
    connection.executescript(
        """
        CREATE TABLE source_transactions (
            row_id INTEGER PRIMARY KEY,
            step INTEGER NOT NULL,
            amount REAL NOT NULL,
            sender_id TEXT NOT NULL,
            receiver_id TEXT NOT NULL
        );
        CREATE TABLE feature_results (
            row_id INTEGER PRIMARY KEY,
            sender_previous_tx_count INTEGER NOT NULL,
            receiver_previous_tx_count INTEGER NOT NULL,
            sender_previous_avg_amount REAL NOT NULL,
            amount_vs_sender_previous_avg REAL NOT NULL,
            sender_history_available INTEGER NOT NULL,
            receiver_history_available INTEGER NOT NULL
        );
        CREATE TABLE pending_sender_updates (
            entity_id TEXT PRIMARY KEY,
            transaction_count INTEGER NOT NULL,
            amount_sum REAL NOT NULL
        );
        CREATE TABLE pending_receiver_updates (
            entity_id TEXT PRIMARY KEY,
            transaction_count INTEGER NOT NULL,
            amount_sum REAL NOT NULL
        );
        """
    )


def _stage_unsorted_input(connection: sqlite3.Connection, csv_path: Path, chunk_size: int) -> int:
    """Copy only history inputs and source row numbers to temporary SQLite."""
    row_id = 0
    insert_sql = (
        "INSERT INTO source_transactions (row_id, step, amount, sender_id, receiver_id) "
        "VALUES (?, ?, ?, ?, ?)"
    )
    for chunk in _read_input_chunks(csv_path, chunk_size):
        chunk = _validate_history_rows(chunk)
        row_ids = np.arange(row_id, row_id + len(chunk), dtype="int64")
        connection.executemany(
            insert_sql,
            zip(
                row_ids.tolist(),
                chunk["step"].tolist(),
                chunk["amount"].tolist(),
                chunk["nameOrig"].tolist(),
                chunk["nameDest"].tolist(),
                strict=True,
            ),
        )
        row_id += len(chunk)
    connection.execute("CREATE INDEX source_by_step_and_row ON source_transactions(step, row_id)")
    connection.commit()
    return row_id


def _accumulate_pending_updates(connection: sqlite3.Connection, frame: pd.DataFrame) -> None:
    """Accumulate a step's entity aggregates without changing history state."""
    for entity_column, pending_table in (
        ("nameOrig", "pending_sender_updates"),
        ("nameDest", "pending_receiver_updates"),
    ):
        updates = _aggregate_entity_updates(frame, entity_column)
        connection.executemany(
            f"""INSERT INTO {pending_table} (entity_id, transaction_count, amount_sum)
                VALUES (?, ?, ?)
                ON CONFLICT(entity_id) DO UPDATE SET
                    transaction_count = transaction_count + excluded.transaction_count,
                    amount_sum = amount_sum + excluded.amount_sum""",
            updates,
        )


def _apply_pending_updates(connection: sqlite3.Connection) -> None:
    """Commit a complete unsorted-mode step's accumulated state changes."""
    for pending_table, state_table in (
        ("pending_sender_updates", "sender_history"),
        ("pending_receiver_updates", "receiver_history"),
    ):
        cursor = connection.execute(
            f"SELECT entity_id, transaction_count, amount_sum FROM {pending_table}"
        )
        while rows := cursor.fetchmany(10_000):
            connection.executemany(
                f"""INSERT INTO {state_table} (entity_id, transaction_count, amount_sum)
                    VALUES (?, ?, ?)
                    ON CONFLICT(entity_id) DO UPDATE SET
                        transaction_count = transaction_count + excluded.transaction_count,
                        amount_sum = amount_sum + excluded.amount_sum""",
                rows,
            )
        connection.execute(f"DELETE FROM {pending_table}")
    connection.commit()


def _process_unsorted_input(
    connection: sqlite3.Connection,
    output_file: TextIO,
    chunk_size: int,
) -> tuple[int, int]:
    """Process staged source rows in step order and restore source row order."""
    connection.execute("CREATE INDEX feature_result_by_row ON feature_results(row_id)")
    steps = connection.execute("SELECT DISTINCT step FROM source_transactions ORDER BY step")
    steps_processed = 0
    insert_features_sql = (
        "INSERT INTO feature_results (" + ", ".join(OUTPUT_COLUMNS) + ") VALUES ("
        + ", ".join("?" for _ in OUTPUT_COLUMNS)
        + ")"
    )

    for (step,) in steps:
        cursor = connection.execute(
            """SELECT row_id, step, amount, sender_id, receiver_id
               FROM source_transactions WHERE step = ? ORDER BY row_id""",
            (step,),
        )
        while rows := cursor.fetchmany(chunk_size):
            step_frame = pd.DataFrame.from_records(
                rows,
                columns=("row_id", "step", "amount", "nameOrig", "nameDest"),
            )
            features = _build_step_features(connection, step_frame)
            connection.executemany(insert_features_sql, features.itertuples(index=False, name=None))
            _accumulate_pending_updates(connection, step_frame)
        # No state changes are visible to any row in the just-processed step.
        _apply_pending_updates(connection)
        steps_processed += 1

    connection.commit()
    result_cursor = connection.execute(
        "SELECT " + ", ".join(OUTPUT_COLUMNS) + " FROM feature_results ORDER BY row_id"
    )
    wrote_header = False
    rows_written = 0
    while rows := result_cursor.fetchmany(chunk_size):
        result_frame = pd.DataFrame.from_records(rows, columns=OUTPUT_COLUMNS)
        _write_feature_frame(result_frame, output_file, include_header=not wrote_header)
        wrote_header = True
        rows_written += len(result_frame)
    return rows_written, steps_processed


def generate_historical_features(
    input_csv: Path,
    output_csv: Path,
    chunk_size: int = 100_000,
) -> HistoricalFeatureSummary:
    """Generate step-safe historical features and retain source row linkage.

    The output contains ``row_id`` (the zero-based data-row position in the
    original CSV) followed by the six historical features. Existing output
    files are not overwritten.
    """
    input_csv = Path(input_csv)
    output_csv = Path(output_csv)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    _validate_header(input_csv)
    if output_csv.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_csv}")
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    is_sorted, preflight_rows = inspect_step_order(input_csv, chunk_size)
    temporary_output: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            prefix="historical_features_",
            suffix=".tmp",
            dir=output_csv.parent,
            delete=False,
        ) as temporary_file:
            temporary_output = Path(temporary_file.name)

        with tempfile.TemporaryDirectory(prefix="paysim_history_") as temporary_directory:
            database_path = Path(temporary_directory) / "history.sqlite"
            connection = sqlite3.connect(database_path)
            try:
                _create_history_tables(connection)
                with temporary_output.open("w", encoding="utf-8", newline="") as output_file:
                    if is_sorted:
                        rows_written, steps_processed = _process_sorted_input(
                            input_csv,
                            connection,
                            output_file,
                            chunk_size,
                        )
                    else:
                        _create_unsorted_staging_tables(connection)
                        staged_rows = _stage_unsorted_input(connection, input_csv, chunk_size)
                        rows_written, steps_processed = _process_unsorted_input(
                            connection,
                            output_file,
                            chunk_size,
                        )
                        if staged_rows != preflight_rows:
                            raise RuntimeError(
                                f"Preflight saw {preflight_rows} rows but staged {staged_rows}."
                            )
            finally:
                connection.close()

        if rows_written != preflight_rows:
            raise RuntimeError(
                f"Preflight saw {preflight_rows} rows but generated {rows_written} rows."
            )
        # The output is published only after the complete run succeeds.
        os.replace(temporary_output, output_csv)
        temporary_output = None
    finally:
        if temporary_output is not None:
            temporary_output.unlink(missing_ok=True)

    return HistoricalFeatureSummary(
        input_file=str(input_csv),
        output_file=str(output_csv),
        input_rows=preflight_rows,
        output_rows=rows_written,
        observed_steps=steps_processed,
        input_sorted_by_step=is_sorted,
        chunk_size=chunk_size,
    )


def parse_args() -> argparse.Namespace:
    """Read input, output, and chunk-size options for the command-line tool."""
    parser = argparse.ArgumentParser(
        description="Generate strictly earlier-step PaySim historical features."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Source PaySim CSV path.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="New feature CSV path.")
    parser.add_argument("--chunksize", type=int, default=100_000, help="Rows read per chunk.")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    summary = generate_historical_features(
        arguments.input,
        arguments.output,
        chunk_size=arguments.chunksize,
    )
    print(json.dumps(asdict(summary), indent=2))
