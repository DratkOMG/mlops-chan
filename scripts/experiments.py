"""Сравнить три семейства моделей без изменения файлов рабочего пайплайна."""

import argparse
from copy import deepcopy

import mlflow

from src.config import load_params, resolve
from src.tracking import log_run
from src.train import fit, metadata

GRID = {
    "logreg": ("C", [0.01, 0.1, 1.0, 10.0]),
    "random_forest": ("max_depth", [4, 7, 9, 12]),
    "gradient_boosting": ("learning_rate", [0.025, 0.05, 0.08, 0.12]),
}


def register_top(ranked, name):
    """Только для изолированного учебного реестра. Явный флаг --register-demo."""
    client = mlflow.MlflowClient()
    versions = []
    for _, run_id in reversed(ranked[:3]):
        info = mlflow.register_model(f"runs:/{run_id}/model", name)
        versions.append(info.version)
        client.transition_model_version_stage(
            name, info.version, "Production", archive_existing_versions=True
        )
        client.set_registered_model_alias(name, "champion", info.version)
    for version in versions[-2:]:
        client.transition_model_version_stage(name, version, "Production", archive_existing_versions=True)
        client.set_registered_model_alias(name, "champion", version)
        current = client.get_model_version_by_alias(name, "champion")
        assert current.version == version
        print("Verified @champion", version, flush=True)
    client.set_registered_model_alias(name, "challenger", versions[-2])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--register-demo", action="store_true", help="Replace @champion in a lab registry")
    args = parser.parse_args()
    base = load_params()
    rows = []
    ranked = []
    for family, (key, values) in GRID.items():
        for value in values:
            params = deepcopy(base)
            cfg = params["train"]
            cfg["model"] = family
            cfg["threshold"] = 0.5
            params["evaluate"]["threshold"] = 0.5
            cfg[family][key] = value
            model, metrics, val, proba = fit(params)
            run_id = log_run(params, model, metrics, val, proba, metadata(params))
            ranked.append((metrics["roc_auc"], run_id))
            text = f"| {family} | {key}={value} | {metrics['roc_auc']:.6f} | {metrics['f1']:.5f} | {metrics['best_threshold']:.7f} | {metrics['best_f1']:.5f} |"
            print(text, flush=True)
            rows.append(text)
    header = [
        "# Сравнение на валидационной выборке",
        "",
        "Выборка едина для всех запусков. В каждой группе изменяется только указанный параметр. Полные конфигурации и графики находятся в артефактах MLflow.",
        "",
        "| Модель | Параметр | ROC-AUC | F1 при 0,5 | Порог по F1 | Лучший F1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    resolve("reports/SWEEP.md").write_text("\n".join(header + rows) + "\n", encoding="utf-8")
    if args.register_demo:
        register_top(sorted(ranked, reverse=True), base["mlflow"]["model"])


if __name__ == "__main__":
    main()
