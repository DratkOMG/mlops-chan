"""Сравнение обучающей и свежей выборок, контрольная группа и срезы."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import TARGET, feature_columns, load_params, resolve
from src.data.generate import generate
from src.data.prepare import fill_charges
from src.monitoring.segments import segment_scores


def build_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list):
    from evidently import ColumnMapping
    from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
    from evidently.report import Report

    # Порог 30% соответствует сдвигу трёх из десяти признаков. Метку в долю не включаем.
    metrics = [DataDriftPreset(columns=columns, drift_share=0.3)]
    keep = list(columns)
    target = None
    if TARGET in reference and TARGET in current:
        metrics.append(TargetDriftPreset())
        target = TARGET
        keep.append(TARGET)
    mapping = ColumnMapping(target=target, prediction=None)
    report = Report(metrics=metrics)
    report.run(reference_data=reference[keep], current_data=current[keep], column_mapping=mapping)
    return report


def summarize(report) -> dict:
    results = [metric["result"] for metric in report.as_dict()["metrics"]]
    overview = next(m for m in results if "dataset_drift" in m)
    columns = next(m["drift_by_columns"] for m in results if "drift_by_columns" in m)
    drifted = sorted(k for k, v in columns.items() if v["drift_detected"] and k != TARGET)
    return {
        "dataset_drift": bool(overview["dataset_drift"]),
        "share_of_drifted_columns": float(overview["share_of_drifted_columns"]),
        "n_drifted_columns": len(drifted),
        "drifted_columns": drifted,
        "tests": {k: v["stattest_name"] for k, v in columns.items()},
    }


def roc_auc(df, probabilities):
    if TARGET not in df or df[TARGET].nunique() != 2:
        return None
    return float(roc_auc_score(df[TARGET], probabilities))


def segment_report(test, proba, train, current, columns):
    out = [
        "# Качество на тестовой выборке",
        "",
        f"Общая ROC-AUC = {roc_auc(test, proba):.4f}.",
        "",
        "| Признак | Группа | Клиентов | ROC-AUC | Δ к общей |",
        "|---|---|---:|---:|---:|",
    ]
    for s in segment_scores(test, proba):
        auc = s["roc_auc"]
        delta = f"{auc:.4f} | {auc - roc_auc(test, proba):+.4f}" if auc is not None else "н/д | н/д"
        out.append(f"| {s['field']} | {s['value']} | {s['n']} | {delta} |")
    # Фиксированный признак исключён из сравнения.
    fiber = summarize(
        build_report(
            train.loc[train.internet_service == "fiber"],
            current.loc[current.internet_service == "fiber"],
            [column for column in columns if column != "internet_service"],
        )
    )
    out.extend(
        [
            "",
            "## Оптическое подключение",
            "",
            f"Сдвиг внутри сегмента fiber по {fiber['share_of_drifted_columns']:.1%} из 9 оставшихся "
            f"признаков ({', '.join(fiber['drifted_columns']) or 'нет сдвигов'}). "
            "Сравнение с общей выборкой в [DRIFT.md](DRIFT.md).",
            "",
            "Для групп с одним классом ROC-AUC не определена. Проверка при оценке модели "
            "охватывает группы с двумя классами и числом строк больше 200.",
        ]
    )
    return "\n".join(out) + "\n"


def experiments(train, validation, model, columns, seed, summary):
    control = summarize(build_report(train, validation, columns))
    old, new = summary["test_roc_auc"], summary["current_roc_auc"]
    out = [
        "# Контроль сдвига данных",
        "",
        "## Контрольная выборка",
        "",
        f"Train и val взяты из одного распределения. Доля смещённых признаков "
        f"{control['share_of_drifted_columns']:.0%}, dataset_drift = {control['dataset_drift']}. "
        "Этот тест помогает выявить ложную тревогу из-за случайного разброса или несовместимой обработки данных.",
        "",
        "## Текущая выгрузка",
        "",
        f"Доля смещённых признаков {summary['share_of_drifted_columns']:.0%}. "
        f"Обнаружены изменения в {', '.join(summary['drifted_columns']) or '0 признаках'}.",
        f"Медиана прогноза на первых 200 клиентах теста и выгрузки "
        f"{summary['test_median']:.4f} → {summary['current_median']:.4f}.",
    ]
    if new is not None:
        out.append(f"ROC-AUC на тесте {old:.4f}, на свежей выборке {new:.4f}. Изменение {new - old:+.4f}.")
    out.extend(
        [
            "",
            "## Четыре смеси с возрастающей долей данных следующего квартала",
            "",
            "| Доля новых | n | seed (обычные / новые) | Доля сдвигов | ROC-AUC |",
            "|---:|---:|---|---:|---:|",
        ]
    )
    for i, size in enumerate((3000, 4000, 5000, 6000), start=1):
        fresh = size * i // 4
        key = seed + i * 10
        parts = [generate(fresh, key + 1, drift=True)]
        if size > fresh:
            parts.append(generate(size - fresh, key))
        mix = pd.concat(parts, ignore_index=True)
        stats = summarize(build_report(train, mix, columns))
        auc = roc_auc(mix, model.predict_proba(fill_charges(mix)[columns])[:, 1])
        out.append(
            f"| {i * 25}% | {size} | {key if i < 4 else '—'} / {key + 1} | "
            f"{stats['share_of_drifted_columns']:.0%} | {auc:.4f} |"
        )
    out.extend(
        [
            "",
            "Меняются и размер, и состав выборок. Различия ROC-AUC включают шум измерения. "
            "Генератор меняет распределение входов, сохраняя правило расчёта целевой переменной. "
            "Строгое снижение ROC-AUC при росте сдвига не гарантировано.",
        ]
    )
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=Path, default="data/raw/fresh.csv")
    parser.add_argument("--out", type=Path, default="reports")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    params = load_params()
    columns = feature_columns(params)
    data = resolve(params["data"]["processed_dir"])
    train, val, test = [pd.read_csv(data / f"{name}.csv") for name in ("train", "val", "test")]
    current = pd.read_csv(args.current)
    model = joblib.load(resolve("models/model.joblib"))
    old = model.predict_proba(test[columns])[:, 1]
    new = model.predict_proba(fill_charges(current)[columns])[:, 1]
    report = build_report(train, current, columns)
    summary = summarize(report)
    summary.update(
        test_roc_auc=roc_auc(test, old),
        current_roc_auc=roc_auc(current, new),
        test_median=float(np.median(old[:200])),
        current_median=float(np.median(new[:200])),
    )
    report.save_html(str(args.out / "drift.html"))
    (args.out / "drift.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out / "SEGMENTS.md").write_text(
        segment_report(test, old, train, current, columns), encoding="utf-8"
    )
    result = experiments(train, val, model, columns, params["seed"], summary)
    (args.out / "DRIFT.md").write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
