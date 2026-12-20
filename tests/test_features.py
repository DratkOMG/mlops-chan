from copy import deepcopy

import numpy as np
import pytest

from src.config import feature_columns
from src.features import build_preprocessor


@pytest.mark.parametrize("column", ["customer_id", "churn", "tenure_months"])
def test_leakage_and_duplicates(config, column):
    invalid = deepcopy(config)
    invalid["features"]["numeric"].append(column)
    with pytest.raises(ValueError):
        build_preprocessor(invalid)


def test_single_unseen_and_missing(config, split, fitted):
    row = split["val"][feature_columns(config)].head(1).assign(payment_method="unknown", total_charges=np.nan)
    matrix = fitted[:-1].transform(row)
    assert np.isfinite(matrix).all() and len(matrix) == 1
    assert fitted.predict_proba(row).shape == (1, 2)


def test_scale_learned_from_train_only(config, split, fitted):
    transformer = fitted[0].named_transformers_["numeric"]
    np.testing.assert_allclose(transformer[-1].mean_, split["train"][config["features"]["numeric"]].mean())
