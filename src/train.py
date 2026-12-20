"""Обучение. Выбор гиперпараметров ведём только на валидационной выборке."""

import argparse
import hashlib
import platform
import subprocess

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import TARGET, feature_columns, load_params, resolve
from src.features import build_preprocessor
from src.metrics import score, select_threshold, write_json

ALGORITHMS = {
    "logreg": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
}


def build_model(params: dict) -> Pipeline:
    cfg = params["train"]
    name = cfg["model"]
    classifier = ALGORITHMS[name](random_state=params["seed"], **cfg[name])
    return Pipeline([("preprocessor", build_preprocessor(params)), ("model", classifier)])


def revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=resolve("."), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def fit(params):
    folder = resolve(params["data"]["processed_dir"])
    train, val = (pd.read_csv(folder / f"{name}.csv") for name in ("train", "val"))
    cols = feature_columns(params)
    model = build_model(params).fit(train[cols], train[TARGET])
    proba = model.predict_proba(val[cols])[:, 1]
    result = score(val[TARGET], proba, params["evaluate"]["threshold"])
    result["best_threshold"] = select_threshold(val[TARGET], proba)
    result["best_f1"] = score(val[TARGET], proba, result["best_threshold"])["f1"]
    return model, result, val, proba


def metadata(params, metrics):
    return {
        "model": params["train"]["model"],
        "git_sha": revision(),
        "validation_metrics": metrics,
        "python": platform.python_version(),
        "features": feature_columns(params),
        "seed": params["seed"],
        "data_md5": hashlib.md5(resolve(params["data"]["raw_path"]).read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    params = load_params()
    model, metrics, val, proba = fit(params)
    meta = metadata(params, metrics)
    write_json(resolve("models/model_meta.json"), meta)
    joblib.dump(model, resolve("models/model.joblib"), compress=3)
    write_json(resolve("reports/train_metrics.json"), metrics)
    print(meta["model"], metrics)
    if not args.no_mlflow and params["mlflow"]["enabled"]:
        from src.tracking import log_run

        log_run(params, model, metrics, val, proba, meta)


if __name__ == "__main__":
    main()
