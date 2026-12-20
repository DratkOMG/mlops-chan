"""Сравнить время обработки сотни запросов и одного батча из тех же записей."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import httpx

ROOT = Path(__file__).resolve().parents[1]


def measure(client: httpx.Client, customer: dict, size: int) -> dict:
    items = [customer | {"customer_id": str(i)} for i in range(size)]
    started = perf_counter()
    single = [client.post("/predict", json=item).raise_for_status().json() for item in items]
    split = perf_counter()
    batch = client.post("/predict/batch", json={"items": items}).raise_for_status().json()
    ended = perf_counter()
    if batch["count"] != size or any(
        abs(x["churn_probability"] - y["churn_probability"]) > 1e-8
        or x["model_version"] != y["model_version"]
        for x, y in zip(single, batch["predictions"], strict=True)
    ):
        raise RuntimeError("Ответы сервиса различаются")
    return {
        "single_total_ms": round((split - started) * 1000, 3),
        "batch_ms": round((ended - split) * 1000, 3),
    }


def plot(rows: list[dict], size: int, reports: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, title, field, color in zip(
        axes,
        [f"{size} запросов /predict", f"/predict/batch из {size} строк"],
        ["single_total_ms", "batch_ms"],
        ["#3259B4", "#078473"],
        strict=True,
    ):
        values = [row[field] for row in rows]
        xs = list(range(1, len(rows) + 1))
        ax.bar(xs, values, color=color)
        ax.set_xticks(xs)
        ax.set_title(f"{title} · медиана {median(values):.1f} мс")
        ax.set(xlabel="Серия", ylabel="Время всей серии, мс")
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(reports / "benchmark.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if not (1 <= args.size <= 1000 and args.rounds >= 1):
        parser.error("Допустимы 1–1000 строк, минимум одна серия")
    customer = json.loads((ROOT / "examples/request.json").read_text(encoding="utf-8"))
    with httpx.Client(base_url=args.url, timeout=30, trust_env=False) as client:
        model = client.post("/predict", json=customer).raise_for_status().json()["model_version"]
        rows = [measure(client, customer, args.size) for _ in range(args.rounds)]
    report = {
        "model_version": model,
        "size": args.size,
        "median_single_total_ms": median(r["single_total_ms"] for r in rows),
        "median_batch_ms": median(r["batch_ms"] for r in rows),
        "runs": rows,
    }
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    plot(rows, args.size, out)


if __name__ == "__main__":
    main()
