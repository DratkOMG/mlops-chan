"""Единственное применение отложенной тестовой выборки в пайплайне."""

import joblib
import pandas as pd

from src.config import TARGET, feature_columns, load_params, resolve
from src.metrics import score, write_json
from src.monitoring.segments import check_segments


def main():
    params = load_params()
    gate = params["evaluate"]
    test = pd.read_csv(resolve(params["data"]["processed_dir"]) / "test.csv")
    model = joblib.load(resolve("models/model.joblib"))
    proba = model.predict_proba(test[feature_columns(params)])[:, 1]
    metrics = score(test[TARGET], proba, gate["threshold"])
    write_json(resolve("reports/eval_metrics.json"), metrics)
    print("test", metrics)
    if metrics["roc_auc"] < gate["min_roc_auc"]:
        raise SystemExit("ROC-AUC below required minimum")
    check_segments(test, proba, gate["min_roc_auc_segment"])


if __name__ == "__main__":
    main()
