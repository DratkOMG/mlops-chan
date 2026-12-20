"""Разрезы качества общие для проверки модели и отчёта о дрейфе."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import TARGET


def segment_scores(df: pd.DataFrame, proba) -> list[dict]:
    scored = df.assign(
        probability=np.asarray(proba),
        tenure=pd.cut(df["tenure_months"], [-np.inf, 12, 36, np.inf], labels=["≤12", "13–36", ">36"]),
    )
    scores = []
    for field in ("contract_type", "internet_service", "tenure"):
        for value, group in scored.groupby(field, observed=True):
            labels = group[TARGET]
            scores.append(
                {
                    "field": field,
                    "value": str(value),
                    "n": len(group),
                    "roc_auc": float(roc_auc_score(labels, group["probability"]))
                    if labels.nunique() == 2
                    else None,
                }
            )
    return scores


def check_segments(df: pd.DataFrame, proba, minimum: float) -> None:
    failures = [
        f"{s['field']}={s['value']} ({s['n']} rows, ROC-AUC {s['roc_auc']:.4f})"
        for s in segment_scores(df, proba)
        if s["n"] > 200 and s["roc_auc"] is not None and s["roc_auc"] < minimum
    ]
    if failures:
        raise ValueError(f"Segment ROC-AUC below {minimum}: " + ", ".join(failures))
