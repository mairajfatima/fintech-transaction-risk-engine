"""Minimal local FastAPI wrapper around the existing prediction engine."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.schemas import HealthResponse, PredictionRequest, PredictionResponse
from src.predict import PredictionEngine


LOGGER = logging.getLogger(__name__)
EngineFactory = Callable[[], PredictionEngine]


def create_app(engine_factory: EngineFactory = PredictionEngine) -> FastAPI:
    """Create the API and load its prediction engine once during startup."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        try:
            application.state.prediction_engine = engine_factory()
        except Exception:
            # Keep health available and avoid exposing internal paths or errors.
            application.state.prediction_engine = None
            LOGGER.error("Prediction engine initialization failed; prediction service is unavailable.")
        yield

    application = FastAPI(
        title="Fintech Transaction Risk & Fraud Detection Engine",
        description="Local portfolio API for the synthetic PaySim prediction model.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.exception_handler(RequestValidationError)
    async def invalid_request_handler(
        request: Request,
        error: RequestValidationError,
    ) -> JSONResponse:
        # Do not echo submitted transaction values in validation responses.
        return JSONResponse(status_code=422, content={"detail": "Invalid request data."})

    @application.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        initialized = getattr(request.app.state, "prediction_engine", None) is not None
        if not initialized:
            raise HTTPException(
                status_code=503,
                detail={
                    "status": "unavailable",
                    "prediction_engine_initialized": False,
                },
            )
        return HealthResponse(status="ok", prediction_engine_initialized=True)

    @application.post("/predict", response_model=PredictionResponse)
    async def predict(
        payload: PredictionRequest,
        request: Request,
    ) -> PredictionResponse:
        engine: Any = getattr(request.app.state, "prediction_engine", None)
        if engine is None:
            raise HTTPException(status_code=503, detail="Prediction engine is unavailable.")
        try:
            result = engine.predict(payload.model_dump())
        except ValueError as error:
            # PredictionEngine uses ValueError for cross-field input validation.
            # Its details may include input-derived information, so omit them.
            raise HTTPException(status_code=422, detail="Invalid transaction input.") from None
        except Exception:
            LOGGER.error("Prediction request failed.")
            raise HTTPException(status_code=500, detail="Prediction failed.") from None
        return PredictionResponse(**result)

    return application


app = create_app()
