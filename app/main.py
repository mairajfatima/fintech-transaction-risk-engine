"""Minimal local FastAPI wrapper around the existing prediction engine."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import HealthResponse, PredictionRequest, PredictionResponse
from src.predict import PredictionEngine


LOGGER = logging.getLogger(__name__)
EngineFactory = Callable[[], PredictionEngine]
STATIC_DIR = Path(__file__).resolve().parent / "static"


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
        description=(
            "A portfolio API for a model trained on synthetic PaySim transactions. "
            "Submit transaction fields and six caller-supplied historical features. "
            "The returned score is an uncalibrated model score, not a real-world fraud probability."
        ),
        version="1.0.0",
        lifespan=lifespan,
        openapi_tags=[
            {"name": "Service", "description": "Service health and model availability."},
            {"name": "Prediction", "description": "Score one transaction using supplied historical features."},
        ],
    )
    application.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @application.exception_handler(RequestValidationError)
    async def invalid_request_handler(
        request: Request,
        error: RequestValidationError,
    ) -> JSONResponse:
        # Do not echo submitted transaction values in validation responses.
        return JSONResponse(status_code=422, content={"detail": "Invalid request data."})

    @application.get(
        "/",
        include_in_schema=False,
        response_class=FileResponse,
    )
    async def homepage() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @application.get(
        "/guide",
        include_in_schema=False,
        response_class=FileResponse,
    )
    async def developer_guide() -> FileResponse:
        return FileResponse(STATIC_DIR / "guide.html")

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["Service"],
        summary="Check API and prediction engine health",
        description=(
            "Returns HTTP 200 when the prediction engine initialized. "
            "Returns HTTP 503 when the engine is unavailable."
        ),
        responses={503: {"description": "Prediction engine is unavailable."}},
    )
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

    @application.post(
        "/predict",
        response_model=PredictionResponse,
        tags=["Prediction"],
        summary="Score one transaction",
        description=(
            "Accepts three transaction fields and six caller-supplied historical features. "
            "The historical values must come from an earlier-step snapshot; this API does not "
            "calculate or store transaction history. The score is uncalibrated."
        ),
        responses={
            422: {"description": "The request is invalid or historical indicators are inconsistent."},
            503: {"description": "Prediction engine is unavailable."},
        },
    )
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
