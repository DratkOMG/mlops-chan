"""Блокируем обучение на неполной или поврежденной выгрузке."""

import pandas as pd

from src.config import TARGET, feature_columns, load_params, resolve
from src.metrics import write_json


def validate(df, cfg, columns=None):
    columns = feature_columns(load_params()) if columns is None else columns
    if not {*columns, TARGET, "customer_id"}.issubset(df.columns) or not df.columns.is_unique:
        return {"schema": False}
    lo, hi = cfg["target_rate"]
    checks = {
        "schema": True,
        "rows": len(df) >= cfg["min_rows"],
        "missing": df.isna().mean().max() <= cfg["max_missing_share"],
        "churn": df[TARGET].isin([0, 1]).all() and lo < df[TARGET].mean() < hi,
        "unique": df["customer_id"].notna().all() and df["customer_id"].is_unique,
        "binary": df[["has_tech_support", "is_senior"]].isin([0, 1]).all().all(),
        "usage": df[["num_support_calls", "avg_monthly_gb", "total_charges"]].ge(0).all().all(),
        "tenure": df["tenure_months"].between(*cfg["tenure_range"]).all(),
        "charges": (df["monthly_charges"] > 0).all(),
    }
    return {name: bool(ok) for name, ok in checks.items()}


def main():
    params = load_params()
    df = pd.read_csv(resolve(params["data"]["processed_dir"]) / "train.csv")
    checks = validate(df, params["validate"], feature_columns(params))
    write_json(resolve("reports/validation.json"), checks)
    print(checks)
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
