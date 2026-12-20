"""Проверки до обучения и перед переводом кандидата в Production."""

import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import TARGET


def data_issue(data: pd.DataFrame, columns: list[str]) -> str | None:
    if len(data) < 1000:
        return "too_few_rows"
    if not {*columns, TARGET, "customer_id"}.issubset(data):
        return "missing_columns"
    if data["customer_id"].isna().any() or not data["customer_id"].is_unique:
        return "invalid_customer_id"
    if data[columns].isna().mean().max() > 0.05:
        return "too_many_nulls"
    labels = data[TARGET]
    if set(labels) != {0, 1} or labels.value_counts().min() < 5:
        return "incomplete_labels"
    return None


def compare(champion, candidate, holdout: pd.DataFrame, columns: list[str]) -> dict:
    x, y = holdout[columns], holdout[TARGET]
    old = float(roc_auc_score(y, champion.predict_proba(x)[:, 1]))
    new = float(roc_auc_score(y, candidate.predict_proba(x)[:, 1]))
    return {"old_auc": old, "new_auc": new, "gain": new - old, "holdout_n": len(x)}


def canary_ok(stats: dict) -> bool:
    old, new = stats["champion"], stats["challenger"]
    return (
        min(old["requests"], new["requests"]) >= 10
        and new["error_rate"] <= old["error_rate"]
        and new["error_rate"] < 0.05
        and new["p95_ms"] <= min(500, max(old["p95_ms"] * 1.25, old["p95_ms"] + 20))
    )


def measure(client, replay: pd.DataFrame) -> dict:
    # Фиксированное окно запросов вместо ожидания фонового трафика.
    times = {"champion": [], "challenger": []}
    failures = dict.fromkeys(times, 0)
    for i, record in enumerate(json.loads(replay.to_json(orient="records"))):
        start = perf_counter()
        response = client.post("/predict", json={**record, "customer_id": f"probe-{i}"})
        duration = (perf_counter() - start) * 1000
        key = response.headers.get("X-Model-Variant")
        if key not in times:
            raise RuntimeError(f"Unrouted canary request: HTTP {response.status_code}")
        times[key].append(duration)
        failures[key] += int(response.is_error)
    return {
        key: {
            "requests": len(values),
            "error_rate": failures[key] / len(values) if values else 1,
            "p95_ms": float(np.percentile(values, 95)) if values else None,
        }
        for key, values in times.items()
    }
