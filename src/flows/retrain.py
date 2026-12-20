"""Ночная проверка данных, сравнение моделей и канареечный выпуск."""

import argparse
import hashlib
import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import joblib
import mlflow
import pandas as pd
from mlflow.models import infer_signature
from prefect import flow, get_run_logger, task
from sklearn.model_selection import train_test_split

from src.config import TARGET, feature_columns, load_params, resolve
from src.data.prepare import fill_charges
from src.flows.canary import MODEL, route
from src.flows.guards import compare, data_issue
from src.model_loader import load_model
from src.monitoring.drift import build_report, summarize
from src.train import build_model, revision


@task(retries=2, retry_delay_seconds=30)
def collect_fresh_data(current: str) -> pd.DataFrame:
    return pd.read_csv(resolve(current))


@task
def check_drift(fresh, columns, reference_dir):
    train = pd.read_csv(resolve(reference_dir) / "train.csv")
    return summarize(build_report(train, fresh, columns))


@task
def train_and_compare(fresh, params, columns):
    train, holdout = train_test_split(
        fill_charges(fresh),
        test_size=params["data"]["test_size"],
        stratify=fresh[TARGET],
        random_state=params["seed"],
    )
    old_model, version = load_model("champion")
    if not version.startswith("registry:"):
        raise RuntimeError("Champion unavailable in registry, refusing to replace a local fallback")
    candidate = build_model(params)
    candidate.fit(train[columns], train[TARGET])
    metrics = compare(old_model, candidate, holdout, columns)
    return candidate, version.split(":")[1], metrics, holdout[columns]


def register(model, example, metrics, tags):
    # Один и тот же артефакт доступен через pyfunc и облегчённый загрузчик API.
    with mlflow.start_run(run_name="churn-refresh") as run:
        mlflow.set_tags(tags)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            model,
            "model",
            pyfunc_predict_fn="predict_proba",
            signature=infer_signature(example, model.predict_proba(example)),
            pip_requirements=["scikit-learn==1.6.1", "pandas==2.2.3", "numpy==1.26.4"],
        )
        with TemporaryDirectory() as work:
            path = Path(work) / "model.joblib"
            joblib.dump(model, path)
            mlflow.log_artifact(str(path), "model")
        return mlflow.register_model(f"runs:/{run.info.run_id}/model", MODEL).version


@task
def rollout(candidate, old, metrics, replay, service_url, tags):
    registry = mlflow.MlflowClient()
    version = register(candidate, replay.iloc[:5], metrics, tags)
    if service_url is None:
        # Изолированная репетиция на настоящем FastAPI без сетевого порта.
        from fastapi.testclient import TestClient

        from src.service.app import app

        client = TestClient(app, raise_server_exceptions=False)
    else:
        client = httpx.Client(base_url=service_url, timeout=30, trust_env=False)
    with client:
        accepted, stats = route(registry, client, old, version, replay.head(600))
    return accepted, stats, version


@flow(name="churn-retrain")
def retrain_flow(
    current: str = "data/raw/fresh.csv",
    service_url: str | None = "http://localhost:8000",
    min_gain: float | None = None,
    log_file: str = "reports/retrain_log.jsonl",
) -> str:
    return run_checks(current, service_url, min_gain, log_file, get_run_logger(), use_prefect=True)


def run_checks(current, service_url, min_gain, log_file, logger=None, *, use_prefect=False):
    """Общая логика. Второй оркестратор вызывает функции шагов без запуска Prefect."""
    logger = logger or logging.getLogger(__name__)

    def invoke(step, *args):
        return (step if use_prefect else step.fn)(*args)

    params = load_params()
    if min_gain is None:
        min_gain = params["mlflow"]["min_gain"]
    if min_gain < 0:
        raise ValueError("min_gain must be non-negative")
    columns = feature_columns(params)
    record = {
        "current": Path(current).name,
        "algorithm": params["train"]["model"],
        "min_gain": min_gain,
        "drifted_columns": [],
        "metrics": {},
        "mode": "http" if service_url else "in-process",
    }
    outcome = "failed"
    try:
        fresh = invoke(collect_fresh_data, current)
        tags = {"git_sha": revision(), "data_md5": hashlib.md5(resolve(current).read_bytes()).hexdigest()}
        record.update(tags)
        logger.info("Свежая выборка из %d строк, минимальный прирост %.4f", len(fresh), min_gain)
        issue = data_issue(fresh, columns)
        if issue:
            record["reason"] = issue
            outcome = "skipped"
            return outcome
        drift = invoke(check_drift, fresh, columns, params["data"]["processed_dir"])
        record["drifted_columns"] = drift["drifted_columns"]
        logger.info("Дрейф признаков %s", record["drifted_columns"])
        if not drift["dataset_drift"]:
            record["reason"] = "no_drift"
            outcome = "skipped"
            return outcome
        if not os.getenv("MLFLOW_TRACKING_URI"):
            raise RuntimeError("Set MLFLOW_TRACKING_URI to the same registry used by the API")
        candidate, old, metrics, replay = invoke(train_and_compare, fresh, params, columns)
        record.update(metrics=metrics, original_version=old)
        logger.info("Сравнение на одной выборке %s", metrics)
        if metrics["gain"] < min_gain:
            record["reason"] = "gain_below_minimum"
            outcome = "rejected"
            return outcome
        accepted, stats, new = invoke(rollout, candidate, old, metrics, replay, service_url, tags)
        record.update(canary=stats, candidate_version=new)
        outcome = "promoted" if accepted else "rejected"
        record["reason"] = "canary_passed" if accepted else "canary_failed"
        return outcome
    finally:
        record.update(time=datetime.now(UTC).isoformat(), outcome=outcome)
        logger.info("Результат проверки: %s", record)
        target = resolve(log_file)
        target.parent.mkdir(exist_ok=True, parents=True)
        with target.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", default="data/raw/fresh.csv")
    parser.add_argument("--min-gain", type=float)
    parser.add_argument("--service-url", default="http://localhost:8000")
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    settings = dict(current=args.current, service_url=args.service_url, min_gain=args.min_gain)
    if args.serve:
        retrain_flow.serve(name="nightly-retrain", cron="0 3 * * *", parameters=settings)
    else:
        retrain_flow(**settings)


if __name__ == "__main__":
    main()
