"""Доверенный Registry или локальная модель, собранная вместе с образом."""

import io
import logging
import os

import joblib
import requests

from src.config import feature_columns, load_params, resolve

log = logging.getLogger(__name__)


def _registered(uri, name, alias):
    if uri.startswith(("http://", "https://")):
        base = uri.rstrip("/")
        response = requests.get(
            base + "/api/2.0/mlflow/registered-models/alias", params={"name": name, "alias": alias}, timeout=3
        )
        response.raise_for_status()
        info = response.json()["model_version"]
        response = requests.get(
            base + "/get-artifact", params={"run_id": info["run_id"], "path": "model/model.joblib"}, timeout=8
        )
        response.raise_for_status()
        return joblib.load(io.BytesIO(response.content)), info["version"]
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=uri)
    version = client.get_model_version_by_alias(name, alias)
    path = client.download_artifacts(version.run_id, "model/model.joblib")
    return joblib.load(path), version.version


def load_model(alias="champion"):
    params = load_params()
    uri = os.getenv("MLFLOW_TRACKING_URI")
    try:
        if not uri:
            raise ConnectionError("MLFLOW_TRACKING_URI is not configured")
        model, version = _registered(uri, params["mlflow"]["model"], alias)
        origin = f"registry:{version}"
    except Exception as exc:
        if alias != "champion":
            raise RuntimeError(f"Cannot load @{alias}") from exc
        log.warning("Registry unavailable (%s); using local pipeline", type(exc).__name__)
        model = joblib.load(resolve("models/model.joblib"))
        origin = "local:" + joblib.hash(model)[:12]
    expected = feature_columns(params)
    actual = list(getattr(model, "feature_names_in_", []))
    if actual != expected:
        raise RuntimeError(f"Model signature mismatch: expected {expected}, got {actual}")
    return model, origin


def version_details(alias="champion"):
    from mlflow import MlflowClient

    client = MlflowClient()
    info = client.get_model_version_by_alias(load_params()["mlflow"]["model"], alias)
    return {
        "version": info.version,
        "registered_ms": info.creation_timestamp,
        "git_sha": client.get_run(info.run_id).data.tags.get("git_sha"),
    }
