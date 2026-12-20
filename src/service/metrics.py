"""Размерность метрик ограничена маршрутом, вариантом модели и статусом."""

import json
import logging
import re
from time import perf_counter
from uuid import uuid4

from fastapi import Request
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Gauge, Histogram

log = logging.getLogger("uvicorn.error")
REQUESTS = Counter("prediction_requests_total", "Запросы инференса", ["endpoint", "status", "model_variant"])
LATENCY = Histogram(
    "prediction_latency_seconds",
    "Время обработки запроса",
    ["endpoint", "model_variant"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.3, 0.5, 1.0, 2.5, 5.0),
)
PROBA = Histogram(
    "prediction_probability",
    "Распределение вероятностей",
    ["model_variant"],
    buckets=[i / 10 for i in range(11)],
)
MODEL_LOADED = Gauge("model_loaded", "Модель загружена")
ENDPOINTS = {"/predict": "predict", "/predict/batch": "batch", "/explain": "explain"}


async def access_log(request: Request, call_next):
    started = perf_counter()
    request_id = request.headers.get("X-Request-ID", "")
    if not re.fullmatch(r"[a-zA-Z0-9._:/-]{1,128}", request_id):
        request_id = str(uuid4())
    request.state.request_id = request_id
    try:
        response = await call_next(request)
    except Exception:
        log.exception("request_id=%s необработанная ошибка", request_id)
        response = JSONResponse({"detail": "Внутренняя ошибка сервиса"}, status_code=500)

    elapsed = perf_counter() - started
    variant = getattr(request.state, "variant", "unrouted")
    path = request.url.path
    if path in ENDPOINTS:
        endpoint = ENDPOINTS[path]
        REQUESTS.labels(endpoint, "ok" if response.status_code < 400 else "error", variant).inc()
        LATENCY.labels(endpoint, variant).observe(elapsed)
        response.headers["X-Model-Variant"] = variant
    response.headers["X-Request-ID"] = request_id
    log.info(
        json.dumps(
            {
                "method": request.method,
                "path": path,
                "status": response.status_code,
                "duration_ms": round(elapsed * 1000, 2),
                "model_variant": variant,
                "request_id": request_id,
            }
        )
    )
    return response
