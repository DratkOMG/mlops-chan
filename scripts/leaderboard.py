"""Снимок пяти лучших завершённых прогонов по валидационному ROC-AUC."""

import mlflow
from mlflow.exceptions import MlflowException

from src.config import load_params, resolve


def main():
    conf = load_params()["mlflow"]
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(conf["experiment"])
    if exp is None:
        raise SystemExit("Run python -m scripts.experiments in the same store first")
    try:
        current = client.get_model_version_by_alias(conf["model"], "champion").run_id
    except MlflowException:
        current = None
    runs = client.search_runs(
        [exp.experiment_id],
        "attributes.status = 'FINISHED'",
        order_by=["metrics.roc_auc DESC"],
        max_results=5,
    )
    lines = [
        "# Пять лучших запусков по ROC-AUC на валидации",
        "",
        "| Модель | Настройка | ROC-AUC | F1 (лучший) | git_sha | Запуск | Алиас |",
        "|---|---|---:|---:|---|---|---|",
    ]
    for run in runs:
        p, m = run.data.params, run.data.metrics
        key = {"logreg": "C", "gradient_boosting": "learning_rate", "random_forest": "max_depth"}[p["model"]]
        mark = "@champion" if run.info.run_id == current else ""
        lines.append(
            f"| {p['model']} | {key}={p[key]} | {m['roc_auc']:.6f} | {m['best_f1']:.5f} | {run.data.tags['git_sha'][:8]} | {run.info.run_id} | {mark} |"
        )
    resolve("reports/LEADERBOARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
