"""Проверка версии на одинаковой выборке. Без --apply реестр не меняется."""

import argparse

import joblib
import mlflow
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import TARGET, feature_columns, load_params, resolve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("version", type=int)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    params = load_params()
    name = params["mlflow"]["model"]
    client = mlflow.MlflowClient()
    current = client.get_model_version_by_alias(name, "champion")
    candidate = client.get_model_version(name, str(args.version))
    df = pd.read_csv(resolve(params["data"]["processed_dir"]) / "test.csv")
    cols = feature_columns(params)

    def auc(version):
        pipeline = joblib.load(client.download_artifacts(version.run_id, "model/model.joblib"))
        if list(pipeline.feature_names_in_) != cols:
            raise ValueError("Incompatible model signature")
        return roc_auc_score(df[TARGET], pipeline.predict_proba(df[cols])[:, 1])

    original, new = auc(current), auc(candidate)
    print(f"v{current.version} {original:.6f} -> v{candidate.version} {new:.6f}")
    if new - original < params["mlflow"]["min_gain"]:
        print("Rejected: insufficient gain")
        return
    if not args.apply:
        print("Eligible; apply explicitly after reviewing segment metrics and threshold")
        return
    if client.get_model_version_by_alias(name, "champion").version != current.version:
        raise RuntimeError("Champion changed, repeat comparison")
    client.transition_model_version_stage(
        name, candidate.version, "Production", archive_existing_versions=True
    )
    client.set_registered_model_alias(name, "champion", candidate.version)
    print(f"Promoted version {candidate.version}")


if __name__ == "__main__":
    main()
