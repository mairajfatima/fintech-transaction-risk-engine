"""Pydantic request and response schemas for the local prediction API."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


NonNegativeFiniteFloat = Annotated[
    float,
    Field(strict=True, ge=0, allow_inf_nan=False),
]
NonNegativeInteger = Annotated[int, Field(strict=True, ge=0)]
HistoryIndicator = Annotated[int, Field(strict=True, ge=0, le=1)]


class PredictionRequest(BaseModel):
    """Raw transaction fields and caller-provided prior-history features."""

    model_config = ConfigDict(extra="forbid")

    amount: NonNegativeFiniteFloat
    step: Annotated[int, Field(strict=True, ge=1, le=743)]
    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    sender_previous_tx_count: NonNegativeInteger
    receiver_previous_tx_count: NonNegativeInteger
    sender_previous_avg_amount: NonNegativeFiniteFloat
    amount_vs_sender_previous_avg: NonNegativeFiniteFloat
    sender_history_available: HistoryIndicator
    receiver_history_available: HistoryIndicator


class PredictionResponse(BaseModel):
    """Model score and comparison with the validation-selected threshold."""

    score: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    threshold: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    threshold_exceeded: bool


class HealthResponse(BaseModel):
    """API status and prediction-engine initialization state."""

    status: Literal["ok", "unavailable"]
    prediction_engine_initialized: bool
