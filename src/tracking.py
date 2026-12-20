"""MLflow работает отдельно от DVC, чтобы воспроизведение не требовало сети."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib
import mlflow
from mlflow.models import infer_signature
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

from src.config import TARGET, feature_columns

matplotlib.use("Agg")


def log_run(params, model, metrics, val, proba, meta):
    from matplotlib import pyplot as plt

    cfg = params["train"]
    name = cfg["model"]
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment"])
    with mlflow.start_run(run_name=name) as run, TemporaryDirectory() as tmp:
        mlflow.log_params({"model": name, "seed": params["seed"], **cfg[name]})
        mlflow.set_tags({"git_sha": meta["git_sha"], "data_md5": meta["data_md5"]})
        mlflow.log_metrics(metrics)
        mlflow.log_dict(meta, "report/metadata.json")
        mlflow.log_dict(metrics, "report/validation.json")
        mlflow.log_dict(params, "report/params.yaml")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        RocCurveDisplay.from_predictions(val[TARGET], proba, ax=axes[0])
        ConfusionMatrixDisplay.from_predictions(val[TARGET], proba >= metrics["best_threshold"], ax=axes[1])
        axes[1].set_title(f"Validation at {metrics['best_threshold']:.3f}")
        mlflow.log_figure(fig, "report/validation.png")
        plt.close(fig)
        sample = val[feature_columns(params)].head(5)
        mlflow.sklearn.log_model(
            model,
            "model",
            input_example=sample,
            pyfunc_predict_fn="predict_proba",
            signature=infer_signature(sample, model.predict_proba(sample)),
            pip_requirements=[
                "scikit-learn==1.6.1",
                "numpy==1.26.4",
                "pandas==2.2.3",
                "scipy==1.15.3",
                "joblib==1.5.2",
            ],
        )
        path = Path(tmp) / "model.joblib"
        joblib.dump(model, path, compress=3)
        mlflow.log_artifact(str(path), "model")
        return run.info.run_id
