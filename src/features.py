"""Единое преобразование признаков при обучении и инференсе."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import TARGET, feature_columns


def build_preprocessor(params: dict) -> ColumnTransformer:
    columns = feature_columns(params)
    if {TARGET, "customer_id"}.intersection(columns) or len(set(columns)) != len(columns):
        raise ValueError("Target, identifier or duplicate in features")
    fields = params["features"]
    return ColumnTransformer(
        [
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), fields["numeric"]),
            (
                "categorical",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                fields["categorical"],
            ),
            ("binary", "passthrough", fields["binary"]),
        ]
    )
