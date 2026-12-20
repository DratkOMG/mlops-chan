"""Три запуска с временным реестром, изолированным от рабочей БД."""

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow

from src.config import TARGET, feature_columns, load_params
from src.data.generate import generate
from src.flows.retrain import MODEL, register, retrain_flow
from src.train import build_model, revision


def main():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        uri = (root / "store").as_uri()
        os.environ["MLFLOW_TRACKING_URI"] = uri
        os.environ["MLFLOW_REGISTRY_URI"] = uri
        mlflow.set_tracking_uri(uri)
        mlflow.set_registry_uri(uri)
        mlflow.set_experiment("rehearsal")
        params = load_params()
        cols = feature_columns(params)
        seed = params["seed"]
        # Слабая начальная модель для демонстрации положительного прироста.
        initial = generate(60, seed + 2)
        old = build_model(params)
        old.fit(initial[cols], initial[TARGET])
        tags = {
            "git_sha": revision(),
            "data_md5": hashlib.md5(initial.to_csv(index=False).encode()).hexdigest(),
        }
        version = register(old, initial[cols].head(), {}, tags)
        client = mlflow.MlflowClient()
        client.set_registered_model_alias(MODEL, "champion", version)
        client.transition_model_version_stage(MODEL, version, "Production")
        for drift, gain, expected in [
            (False, 0.005, "skipped"),
            (True, 0.5, "rejected"),
            (True, 0.005, "promoted"),
        ]:
            path = root / ("shift.csv" if drift else "stable.csv")
            generate(5000, seed + (1000 if drift else 1), drift).to_csv(path, index=False)
            result = retrain_flow(current=str(path), min_gain=gain, service_url=None)
            if result != expected:
                raise RuntimeError(f"Expected {expected}, got {result}")


if __name__ == "__main__":
    main()
