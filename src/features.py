"""Create the initial, leakage-aware PaySim model inputs.

This module transforms one DataFrame at a time. Callers can therefore pass
CSV chunks through :func:`create_features` instead of loading the full dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


TARGET_COLUMN = "isFraud"
AMOUNT_COLUMN = "amount"
STEP_COLUMN = "step"
TYPE_COLUMN = "type"
MIN_STEP = 1
MAX_STEP = 744

# These are the literal category values present in the PaySim CSV.
TRANSACTION_TYPES: tuple[str, ...] = (
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
)

# An allowlist makes it clear which values are allowed into the model matrix.
MODEL_FEATURE_COLUMNS: tuple[str, ...] = (
    "amount",
    "amount_log",
    "step",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
)

# Kept as a named constant to make the project exclusions explicit. These
# columns are never copied into X by this module.
EXCLUDED_MODEL_COLUMNS: tuple[str, ...] = (
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFlaggedFraud",
    "nameOrig",
    "nameDest",
)

REQUIRED_COLUMNS: tuple[str, ...] = (
    AMOUNT_COLUMN,
    STEP_COLUMN,
    TYPE_COLUMN,
    TARGET_COLUMN,
)


def _numeric_values(series: pd.Series, column_name: str) -> pd.Series:
    """Convert a validated non-missing column to finite numeric values."""
    try:
        values = pd.to_numeric(series, errors="raise").astype("float64")
    except (TypeError, ValueError) as error:
        raise ValueError(f"Column '{column_name}' must contain numeric values.") from error

    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"Column '{column_name}' must contain only finite values.")
    return values


def create_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate a transaction batch and return model inputs ``X`` and target ``y``.

    ``X`` contains amount, its natural-log transform, the hourly step, and five
    fixed one-hot transaction-type columns. ``y`` contains only ``isFraud``.
    The function does not modify ``frame`` and works on a single chunk at a
    time.

    Args:
        frame: A DataFrame containing the required PaySim input columns. Other
            columns may be present, but are not used as model inputs.

    Returns:
        A pair ``(X, y)`` with matching row indexes.

    Raises:
        ValueError: If required columns are missing, values are invalid, or an
            unknown transaction type is present.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame.")
    if frame.empty:
        raise ValueError("frame must contain at least one transaction row.")
    if not frame.columns.is_unique:
        raise ValueError("frame must have unique column names.")

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}.")

    missing_values = [column for column in REQUIRED_COLUMNS if frame[column].isna().any()]
    if missing_values:
        raise ValueError(f"Required columns contain missing values: {', '.join(missing_values)}.")

    amount_values = _numeric_values(frame[AMOUNT_COLUMN], AMOUNT_COLUMN)
    if (amount_values < 0).any():
        raise ValueError("Column 'amount' must be non-negative.")

    step_values = _numeric_values(frame[STEP_COLUMN], STEP_COLUMN)
    if ((step_values < MIN_STEP) | (step_values > MAX_STEP)).any():
        raise ValueError(f"Column 'step' must be between {MIN_STEP} and {MAX_STEP}.")
    if (step_values % 1 != 0).any():
        raise ValueError("Column 'step' must contain whole-number hourly steps.")

    type_values = frame[TYPE_COLUMN].astype("string")
    unknown_types = sorted(set(type_values.unique()) - set(TRANSACTION_TYPES))
    if unknown_types:
        values = ", ".join(repr(value) for value in unknown_types)
        raise ValueError(f"Unknown transaction type(s): {values}.")

    target_values = _numeric_values(frame[TARGET_COLUMN], TARGET_COLUMN)
    if (target_values % 1 != 0).any() or not target_values.isin((0, 1)).all():
        raise ValueError("Column 'isFraud' must contain only the binary labels 0 and 1.")

    # Construct X from an explicit allowlist. Balance fields, flags, raw IDs,
    # and the target are never copied into the model input matrix.
    X = pd.DataFrame(index=frame.index)
    X["amount"] = amount_values
    X["amount_log"] = np.log1p(amount_values)
    X["step"] = step_values.astype("int32")

    categories = pd.Series(
        pd.Categorical(type_values, categories=TRANSACTION_TYPES),
        index=frame.index,
        name=TYPE_COLUMN,
    )
    type_features = pd.get_dummies(categories, prefix=TYPE_COLUMN, dtype="uint8")
    X = pd.concat([X, type_features], axis=1)
    X = X.loc[:, list(MODEL_FEATURE_COLUMNS)]

    y = target_values.astype("int8").rename(TARGET_COLUMN)
    return X, y
