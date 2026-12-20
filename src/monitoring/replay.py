"""Сравнить медианы на двух срезах через API или в процессе FastAPI."""

import argparse
import json
from statistics import median
from time import sleep

import httpx
import pandas as pd

from src.config import feature_columns, load_params, resolve


def replay(client, path, columns):
    frame = pd.read_csv(path, nrows=200)
    inputs = json.loads(frame[columns].to_json(orient="records"))
    response = client.post("/predict/batch", json={"items": inputs})
    response.raise_for_status()
    results = response.json()["predictions"]
    return {
        "n": len(results),
        "version": sorted({x["model_version"] for x in results}),
        "median": median(x["churn_probability"] for x in results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="Адрес запущенного API. По умолчанию локальный TestClient")
    parser.add_argument("--pause", type=float, default=0, help="Секунды между выборками для Grafana")
    args = parser.parse_args()
    params = load_params()
    columns = feature_columns(params)
    if args.url:
        client = httpx.Client(base_url=args.url, timeout=30, trust_env=False)
    else:
        from fastapi.testclient import TestClient

        from src.service.app import app

        client = TestClient(app)
    with client:
        test = replay(client, resolve(params["data"]["processed_dir"]) / "test.csv", columns)
        sleep(args.pause)
        current = replay(client, resolve("data/raw/fresh.csv"), columns)
    if test["version"] != current["version"] or len(test["version"]) != 1:
        raise RuntimeError("Нельзя сравнить разные версии или смесь моделей")
    report = {"mode": "http" if args.url else "in-process", "test": test, "current": current}
    resolve("reports/replay.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
