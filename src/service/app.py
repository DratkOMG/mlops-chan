"""HTTP-интерфейс модели оттока. Один процесс обслуживает один снимок реестра."""

import os
import secrets
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from hashlib import sha256
from threading import Lock
from typing import Annotated, Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.config import feature_columns, load_params
from src.model_loader import load_model
from src.service.metrics import MODEL_LOADED, PROBA, access_log, log
from src.service.schemas import (
    BatchPrediction,
    BatchRequest,
    Contribution,
    Customer,
    Explanation,
    HealthResponse,
    Prediction,
)


@dataclass(frozen=True)
class Snapshot:
    models: dict[str, tuple[Any, str]]
    columns: list[str]
    threshold: float
    share: float

    def route(self, customer: Customer) -> str:
        if not self.share:
            return "champion"
        key = customer.customer_id or customer.model_dump_json()
        bucket = int.from_bytes(sha256(key.encode()).digest()[:8], "big") / 2**64
        return "challenger" if bucket < self.share else "champion"

    def frame(self, customers: list[Customer]) -> pd.DataFrame:
        df = pd.DataFrame([c.model_dump() for c in customers], columns=self.columns)
        # Если все total_charges пропущены, pandas иначе оставит столбец объектным.
        df["total_charges"] = df["total_charges"].astype(float)
        return df

    def predict(self, df: pd.DataFrame, variant: str) -> list[Prediction]:
        model, version = self.models[variant]
        predictions = [
            Prediction(
                churn_probability=float(p),
                churn=int(p >= self.threshold),
                threshold=self.threshold,
                model_version=version,
                model_variant=variant,
            )
            for p in model.predict_proba(df)[:, 1]
        ]
        for item in predictions:
            PROBA.labels(variant).observe(item.churn_probability)
        return predictions


reload_lock = Lock()


def refresh(app: FastAPI, share: float | None = None) -> Snapshot:
    with reload_lock:
        if share is None:
            share = float(os.getenv("CANARY_SHARE", "0"))
        params = load_params()
        threshold = float(params["train"]["threshold"])
        if not (0 <= share <= 1 and 0 <= threshold <= 1):
            raise ValueError("Недопустимая доля трафика или порог классификации")
        models = {"champion": load_model("champion")}
        if share:
            models["challenger"] = load_model("challenger")
        # Публикуем только полностью загруженный снимок. Текущие запросы закончат на старом.
        snapshot = Snapshot(models, feature_columns(params), threshold, share)
        app.state.snapshot = snapshot
        MODEL_LOADED.set(1)
        return snapshot


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.snapshot = None
    MODEL_LOADED.set(0)
    try:
        refresh(app)
    except Exception:
        log.exception("request_id=startup Ошибка загрузки модели")
    yield


app = FastAPI(title="Прогноз оттока клиентов", version="1.1.0", lifespan=lifespan)
app.middleware("http")(access_log)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Не отражаем исходные значения полей клиента и не сериализуем NaN/Inf.
    errors = [{k: err[k] for k in ("loc", "type", "msg")} for err in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


def get_snapshot(request: Request) -> Snapshot:
    snapshot = request.app.state.snapshot
    if snapshot is None:
        raise HTTPException(503, "Модель не загружена")
    return snapshot


def describe(snapshot: Snapshot | None) -> HealthResponse:
    if snapshot is None:
        return HealthResponse(status="degraded", model_loaded=False)
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_version=snapshot.models["champion"][1],
        canary_share=snapshot.share,
        challenger_version=snapshot.models["challenger"][1] if snapshot.share else None,
    )


@app.get("/health", tags=["service"])
def health(request: Request) -> HealthResponse:
    """Состояние процесса и загруженных моделей."""
    return describe(request.app.state.snapshot)


@app.get("/model/info", tags=["service"])
def model_info(request: Request) -> dict:
    """Версии API и модели, рабочий порог и порядок входных признаков."""
    snapshot = get_snapshot(request)
    return {
        "api_version": request.app.version,
        "model_version": snapshot.models["champion"][1],
        "threshold": snapshot.threshold,
        "features": snapshot.columns,
    }


@app.get("/ready", tags=["service"])
def ready(request: Request) -> HealthResponse:
    """Готовность к прогнозу. При отсутствии модели возвращает 503."""
    return describe(get_snapshot(request))


@app.post("/reload", tags=["service"])
def reload_model(
    request: Request, canary_share: Annotated[float | None, Query(ge=0, le=1)] = None
) -> HealthResponse:
    """Перечитать модель и порог. При ошибке сохранить ранее загруженные версии."""
    token = os.environ.get("RELOAD_TOKEN")
    if token and not secrets.compare_digest(
        request.headers.get("Authorization", "").encode(), f"Bearer {token}".encode()
    ):
        raise HTTPException(401, "Требуется токен обновления", headers={"WWW-Authenticate": "Bearer"})
    try:
        return describe(refresh(request.app, canary_share))
    except Exception as exc:
        log.exception("request_id=%s Ошибка обновления модели", request.state.request_id)
        raise HTTPException(503, "Не удалось обновить модели") from exc


@app.post("/predict", tags=["inference"])
def predict(customer: Customer, request: Request) -> Prediction:
    """Вероятность оттока и решение для одного клиента."""
    snapshot = get_snapshot(request)
    variant = request.state.variant = snapshot.route(customer)
    return snapshot.predict(snapshot.frame([customer]), variant)[0]


@app.post("/predict/batch", tags=["inference"])
def batch(body: BatchRequest, request: Request) -> BatchPrediction:
    """Для каждой задействованной модели один вызов на весь её поднабор."""
    snapshot = get_snapshot(request)
    groups = defaultdict(list)
    for index, customer in enumerate(body.items):
        groups[snapshot.route(customer)].append(index)
    request.state.variant = next(iter(groups)) if len(groups) == 1 else "mixed"
    by_index = {}
    for variant, indices in groups.items():
        frame = snapshot.frame([body.items[i] for i in indices])
        by_index.update(zip(indices, snapshot.predict(frame, variant), strict=True))
    count = len(body.items)
    return BatchPrediction(count=count, predictions=[by_index[i] for i in range(count)])


@app.post("/explain", tags=["inference"])
def explain(customer: Customer, request: Request) -> Explanation:
    """Пять вкладов в логит клиента или глобальных важностей для деревьев."""
    snapshot = get_snapshot(request)
    variant = request.state.variant = snapshot.route(customer)
    model, _ = snapshot.models[variant]
    frame = snapshot.frame([customer])
    classifier = model[-1]
    features = model[:-1]
    if hasattr(classifier, "coef_"):
        row = features.transform(frame)
        values = row.toarray() if hasattr(row, "toarray") else np.asarray(row)
        weights = values[0] * classifier.coef_[0]
        method = "linear_contribution"
    else:
        weights = classifier.feature_importances_
        method = "global_importance"
    names = features.get_feature_names_out()
    top = [
        Contribution(feature=str(names[i]), contribution=float(weights[i]))
        for i in np.argsort(-np.abs(weights))[:5]
    ]
    prediction = snapshot.predict(frame, variant)[0]
    return Explanation(**prediction.model_dump(), method=method, top_features=top)


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})
