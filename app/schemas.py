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

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "amount": 30.0,
                    "step": 324,
                    "type": "TRANSFER",
                    "sender_previous_tx_count": 1,
                    "receiver_previous_tx_count": 2,
                    "sender_previous_avg_amount": 10.0,
                    "amount_vs_sender_previous_avg": 3.0,
                    "sender_history_available": 1,
                    "receiver_history_available": 1,
                }
            ]
        },
    )

    amount: Annotated[
        NonNegativeFiniteFloat,
        Field(description="Non-negative transaction amount.", examples=[30.0]),
    ]
    step: Annotated[
        int,
        Field(strict=True, ge=1, le=743, description="Integer hourly step, from 1 to 743.", examples=[324]),
    ]
    type: Annotated[
        Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"],
        Field(description="PaySim transaction type.", examples=["TRANSFER"]),
    ]
    sender_previous_tx_count: Annotated[
        NonNegativeInteger,
        Field(description="Sender transaction count from strictly earlier hourly steps.", examples=[1]),
    ]
    receiver_previous_tx_count: Annotated[
        NonNegativeInteger,
        Field(description="Receiver transaction count from strictly earlier hourly steps.", examples=[2]),
    ]
    sender_previous_avg_amount: Annotated[
        NonNegativeFiniteFloat,
        Field(
            description="Sender average amount from earlier steps; use zero when no history exists.",
            examples=[10.0],
        ),
    ]
    amount_vs_sender_previous_avg: Annotated[
        NonNegativeFiniteFloat,
        Field(
            description="Current amount divided by earlier sender average; use zero when the average is zero.",
            examples=[3.0],
        ),
    ]
    sender_history_available: Annotated[
        HistoryIndicator,
        Field(description="1 when sender_previous_tx_count is positive; otherwise 0.", examples=[1]),
    ]
    receiver_history_available: Annotated[
        HistoryIndicator,
        Field(description="1 when receiver_previous_tx_count is positive; otherwise 0.", examples=[1]),
    ]


class PredictionResponse(BaseModel):
    """Model score and comparison with the validation-selected threshold."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "score": 0.007710557272857132,
                    "threshold": 0.982083611869644,
                    "threshold_exceeded": False,
                }
            ]
        }
    )

    score: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            allow_inf_nan=False,
            description="Uncalibrated model score in the range 0 to 1.",
            examples=[0.007710557272857132],
        ),
    ]
    threshold: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            allow_inf_nan=False,
            description="Threshold selected on validation data.",
            examples=[0.982083611869644],
        ),
    ]
    threshold_exceeded: Annotated[
        bool,
        Field(description="True when score is greater than or equal to threshold.", examples=[False]),
    ]


class HealthResponse(BaseModel):
    """API status and prediction-engine initialization state."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"status": "ok", "prediction_engine_initialized": True}
            ]
        }
    )

    status: Annotated[
        Literal["ok", "unavailable"],
        Field(description="API engine status.", examples=["ok"]),
    ]
    prediction_engine_initialized: Annotated[
        bool,
        Field(
            description="Whether the saved prediction engine initialized successfully.",
            examples=[True],
        ),
    ]
