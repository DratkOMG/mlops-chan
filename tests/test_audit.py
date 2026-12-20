"""Регрессии на границах подготовки данных, API и реестра."""

from time import perf_counter
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.config import TARGET, feature_columns
from src.data.generate import generate
from src.data.prepare import split_data
from src.data.validate import validate
from src.flows import canary
from src.flows.guards import data_issue


def test_seed_and_target_alignment(config, split):
    original = generate(4000, config["seed"])
    labels = original.set_index("customer_id")[TARGET]
    repeated = split_data(original, config)
    for name, part in split.items():
        pd.testing.assert_frame_equal(repeated[name], part)
        actual = part.set_index("customer_id")[TARGET]
        pd.testing.assert_series_equal(actual, labels.loc[actual.index])


def test_bad_schema_is_reported(split, config):
    train = split["train"]
    cfg = config["validate"]
    assert not validate(train.drop(columns="payment_method"), cfg)["schema"]
    assert not validate(train.assign(is_senior=2), cfg)["binary"]
    assert not validate(train.assign(num_support_calls=-1), cfg)["usage"]
    assert data_issue(train.assign(customer_id="reused"), feature_columns(config)) == "invalid_customer_id"


def test_repeated_rows_and_reordered_columns(fitted, split, config):
    sample = split["val"][feature_columns(config)]
    expected = fitted.predict_proba(sample)
    doubled = pd.concat([sample, sample]).iloc[:, ::-1]
    np.testing.assert_allclose(fitted.predict_proba(doubled), np.tile(expected, (2, 1)))


def test_tenure_reduces_risk(fitted, split, config):
    """Ловит инверсию шкалы стажа или потерю признаков длительности договора."""
    sample = split["val"][feature_columns(config)]

    def risk(months):
        frame = sample.assign(tenure_months=months, total_charges=sample.monthly_charges * months)
        return fitted.predict_proba(frame)[:, 1].mean()

    assert risk(60) < risk(3)


def test_thousand_predictions_under_one_second(fitted, split, config):
    """Лимит полного батча API. Один вызов конвейера должен укладываться в секунду."""
    sample = split["train"][feature_columns(config)].head(1000)
    start = perf_counter()
    assert fitted.predict_proba(sample).shape == (1000, 2)
    assert perf_counter() - start < 1


def test_concurrent_promotion_is_preserved(monkeypatch):
    registry = Mock()
    registry.get_model_version_by_alias.side_effect = [Mock(version=v) for v in ("1", "3", "3")]
    reload = Mock()
    monkeypatch.setattr(canary, "reload_service", reload)
    sample = {"requests": 100, "error_rate": 0, "p95_ms": 50}
    monkeypatch.setattr(canary, "measure", Mock(return_value={"champion": sample, "challenger": sample}))
    client = Mock()
    with pytest.raises(RuntimeError, match="changed during canary"):
        canary.route(registry, client, "1", "2", None)
    registry.set_registered_model_alias.assert_called_once_with("churn", "challenger", "2")
    reload.assert_called_with(client, "3")
