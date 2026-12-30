"""Слой (Presentation / Transport): тонкий веб-слой FastAPI без ML-логики."""

import json
import logging
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from service import HeartDiseasePredictor, PredictorConfig
from validation import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ClinicalPredictionResponse,
    HeartDiseaseQueryParams,
    PatientFeaturesBody,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
access_logger = logging.getLogger("heart_disease_api")

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model_pipeline.skops")

HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Общее количество HTTP-запросов к сервису",
    labelnames=["method", "path", "status_code"],
)
HTTP_REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "Время обработки HTTP-запросов в секундах",
    labelnames=["method", "path"],
    buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

state: dict[str, HeartDiseasePredictor] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = PredictorConfig.from_env()
    state["predictor"] = HeartDiseasePredictor.from_skops(
        model_path=MODEL_PATH,
        config=config,
    )
    access_logger.info(
        json.dumps(
            {
                "event": "model_loaded",
                "model_path": MODEL_PATH,
                "decision_threshold": config.decision_threshold,
            }
        )
    )
    yield
    state.clear()


app = FastAPI(
    title="Heart Disease Bayesian Classifier API",
    description="Model-as-a-Service (sklearn.Pipeline + Bayesian Logistic Regression + FastAPI)",
    version="1.0.0",
    lifespan=lifespan,
)


def get_predictor() -> HeartDiseasePredictor:
    predictor = state.get("predictor")
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model artifact is not loaded")
    return predictor


@app.middleware("http")
async def request_logging_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:8])
    start_time = time.perf_counter()

    response = await call_next(request)

    duration_sec = time.perf_counter() - start_time
    latency_ms = round(duration_sec * 1000.0, 2)
    response.headers["X-Request-ID"] = request_id

    path = request.url.path
    if path not in {"/health", "/metrics"}:
        HTTP_REQUESTS_TOTAL.labels(
            method=request.method,
            path=path,
            status_code=str(response.status_code),
        ).inc()
        HTTP_REQUEST_DURATION.labels(method=request.method, path=path).observe(duration_sec)

        access_logger.info(
            json.dumps(
                {
                    "event": "http_request",
                    "request_id": request_id,
                    "method": request.method,
                    "path": path,
                    "status_code": response.status_code,
                    "latency_ms": latency_ms,
                }
            )
        )
    return response


@app.get("/health", summary="Проверка состояния сервиса (Liveness / Readiness)")
def health() -> dict[str, Any]:
    return {"status": "ok", "model_loaded": "predictor" in state}


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Экспорт технических и ML-метрик в формате Prometheus."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/model-info", summary="Метаданные модели и клинические пороги")
def model_info(
    predictor: Annotated[HeartDiseasePredictor, Depends(get_predictor)],
) -> dict[str, Any]:
    clf = predictor.pipeline.named_steps["classifier"]
    return {
        "model_path": MODEL_PATH,
        "pipeline_steps": list(predictor.pipeline.named_steps.keys()),
        "posterior_draws": int(clf.weights_samples_.shape[0]),
        "decision_threshold": predictor.config.decision_threshold,
        "risk_thresholds": {
            "low_upper": predictor.config.low_risk_upper_bound,
            "high_lower": predictor.config.high_risk_lower_bound,
        },
    }


@app.get("/predict", response_model=ClinicalPredictionResponse, summary="Прогноз (GET по ТЗ)")
def predict_get(
    params: Annotated[HeartDiseaseQueryParams, Depends()],
    predictor: Annotated[HeartDiseasePredictor, Depends(get_predictor)],
) -> ClinicalPredictionResponse:
    return predictor.predict(asdict(params))


@app.post("/predict", response_model=ClinicalPredictionResponse, summary="Прогноз (POST для продакшена)")
def predict_post(
    body: PatientFeaturesBody,
    predictor: Annotated[HeartDiseasePredictor, Depends(get_predictor)],
) -> ClinicalPredictionResponse:
    return predictor.predict(body.model_dump())


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    summary="Пакетный прогноз для списка пациентов (Batch POST)",
)
def predict_batch(
    body: BatchPredictionRequest,
    predictor: Annotated[HeartDiseasePredictor, Depends(get_predictor)],
) -> BatchPredictionResponse:
    return predictor.predict_batch([patient.model_dump() for patient in body.patients])
