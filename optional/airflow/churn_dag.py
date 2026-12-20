"""Airflow 2.10. Корень проекта доступен воркеру в CHURN_ROOT."""

import os
from datetime import UTC, datetime, timedelta

from airflow.decorators import dag, task

ROOT = os.getenv("CHURN_ROOT", "/opt/churn")


@dag(
    dag_id="churn_daily_check",
    schedule="0 3 * * *",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    catchup=False,
    max_active_runs=1,
)
def daily_check():
    @task(retries=2, retry_delay=timedelta(seconds=30))
    def ready(root):
        from pathlib import Path

        path = Path(root) / "data/raw/fresh.csv"
        if path.stat().st_size == 0:
            raise ValueError("Empty file")
        return str(path)

    @task.external_python(python=f"{ROOT}/.venv/bin/python")
    def refresh(root, path):
        import os
        import sys

        sys.path.insert(0, root)
        from src.flows.retrain import run_checks

        return run_checks(path, os.environ["CHURN_SERVICE_URL"], 0.005, "reports/retrain_log.jsonl")

    refresh(ROOT, ready(ROOT))


churn_daily_check = daily_check()
