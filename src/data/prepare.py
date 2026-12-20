"""Стратифицированное разбиение с отдельной выборкой для выбора порога."""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import TARGET, load_params, resolve


def fill_charges(frame: pd.DataFrame) -> pd.DataFrame:
    """Применяем одно правило при обучении, переобучении и в HTTP-сервисе."""
    estimate = frame["monthly_charges"] * frame["tenure_months"]
    return frame.assign(total_charges=frame["total_charges"].astype(float).fillna(estimate))


def split_data(frame: pd.DataFrame, params: dict) -> dict[str, pd.DataFrame]:
    data = params["data"]
    if frame["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer_id before split")
    df = fill_charges(frame)
    rest, test = train_test_split(
        df, test_size=data["test_size"], stratify=df[TARGET], random_state=params["seed"]
    )
    train, val = train_test_split(
        rest,
        test_size=data["val_size"] / (1 - data["test_size"]),
        stratify=rest[TARGET],
        random_state=params["seed"],
    )
    return {"train": train, "val": val, "test": test}


def main():
    params = load_params()
    folder = resolve(params["data"]["processed_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    for name, part in split_data(pd.read_csv(resolve(params["data"]["raw_path"])), params).items():
        part.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n")
        print(name, len(part), f"churn={part[TARGET].mean():.3f}")


if __name__ == "__main__":
    main()
