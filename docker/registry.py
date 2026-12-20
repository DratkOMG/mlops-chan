"""Initialise an empty lab registry without overwriting an existing promotion."""

import json
import os
import sys
from pathlib import Path
from urllib.parse import quote_plus

import boto3
import mlflow
from mlflow.exceptions import MlflowException


def start_server():
    os.environ["AWS_SECRET_ACCESS_KEY"] = Path("/run/minio/password").read_text()
    password = quote_plus(Path("/run/postgres/password").read_text())
    os.execlp(
        "mlflow",
        "mlflow",
        "server",
        "--host",
        "0.0.0.0",
        "--port",
        "5000",
        "--workers",
        "2",
        "--backend-store-uri",
        f"postgresql://mlflow:{password}@postgres:5432/mlflow",
        "--serve-artifacts",
        "--artifacts-destination",
        "s3://mlflow",
    )


def ensure_bucket():
    os.environ["AWS_SECRET_ACCESS_KEY"] = Path("/run/minio/password").read_text()
    s3 = boto3.client("s3", endpoint_url=os.environ["MLFLOW_S3_ENDPOINT_URL"])
    if not any(bucket["Name"] == "mlflow" for bucket in s3.list_buckets()["Buckets"]):
        s3.create_bucket(Bucket="mlflow")


def seed():
    client = mlflow.MlflowClient()
    try:
        if "champion" in client.get_registered_model("churn").aliases:
            return
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise

    mlflow.set_experiment("compose-bootstrap")
    with mlflow.start_run(run_name="fallback-from-image") as run:
        results = json.loads(Path("eval_metrics.json").read_text())
        metrics = results.get("metrics", results)
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.log_artifact("model.joblib", "model")
        model = mlflow.register_model(f"runs:/{run.info.run_id}/model", "churn")
        client.transition_model_version_stage(
            "churn", model.version, "Production", archive_existing_versions=True
        )
        client.set_registered_model_alias("churn", "champion", model.version)


if __name__ == "__main__":
    {"server": start_server, "bucket": ensure_bucket, "seed": seed}[sys.argv[1]]()
