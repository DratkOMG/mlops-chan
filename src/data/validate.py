"""Блокируем обучение на неполной или поврежденной выгрузке."""

import pandas as pd

from src.config import TARGET, load_params, resolve
from src.metrics import write_json


def validate(df, cfg):
    lo, hi = cfg["target_rate"]
    checks = {
        "rows": len(df) >= cfg["min_rows"],
        "missing": df.isna().mean().max() <= cfg["max_missing_share"],
        "churn": df[TARGET].isin([0, 1]).all() and lo < df[TARGET].mean() < hi,
        "unique": not df["customer_id"].duplicated().any(),
        "tenure": df["tenure_months"].between(*cfg["tenure_range"]).all(),
        "charges": (df["monthly_charges"] > 0).all(),
    }
    return {name: bool(ok) for name, ok in checks.items()}


def main():
    params = load_params()
    df = pd.read_csv(resolve(params["data"]["processed_dir"]) / "train.csv")
    checks = validate(df, params["validate"])
    write_json(resolve("reports/validation.json"), checks)
    print(checks)
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
