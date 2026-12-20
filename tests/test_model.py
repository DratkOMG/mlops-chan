from time import perf_counter

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src import model_loader
from src.config import TARGET, feature_columns
from src.train import build_model


def test_target_shift_is_detected(fitted, config, split):
    val = split["test"]
    p = fitted.predict_proba(val[feature_columns(config)])[:, 1]
    assert roc_auc_score(val[TARGET], p) > 0.70
    assert roc_auc_score(1 - val[TARGET], p) < 0.30
    assert roc_auc_score(np.roll(val[TARGET], 1), p) < 0.60


def test_repeatable_training(fitted, config, split):
    columns = feature_columns(config)
    train = split["train"]
    other = build_model(config).fit(train[columns], train[TARGET])
    x = split["val"][columns]
    np.testing.assert_allclose(fitted.predict_proba(x), other.predict_proba(x), rtol=1e-8)


def test_long_contract_reduces_risk(fitted, config, split):
    sample = split["val"][feature_columns(config)]

    def risk(contract):
        return fitted.predict_proba(sample.assign(contract_type=contract))[:, 1].mean()

    assert risk("two_year") < risk("month-to-month")


def test_support_calls_increase_risk(fitted, config, split):
    """Ловит потерю или инверсию признака обращений при подготовке."""
    sample = split["val"][feature_columns(config)]
    low, high = [fitted.predict_proba(sample.assign(num_support_calls=n))[:, 1] for n in (0, 5)]
    assert high.mean() > low.mean()


def test_order_equivariance(fitted, config, split):
    sample = split["val"][feature_columns(config)]
    np.testing.assert_allclose(fitted.predict_proba(sample), fitted.predict_proba(sample.iloc[::-1])[::-1])


def test_batch_independence(fitted, config, split):
    sample = split["val"][feature_columns(config)]
    np.testing.assert_allclose(fitted.predict_proba(sample.head(1))[0], fitted.predict_proba(sample)[0])


def test_inference_budget(fitted, config, split):
    """Оставляем 250 мс из бюджета 500 мс на сеть и сериализацию."""
    sample = split["val"][feature_columns(config)].head(100)
    start = perf_counter()
    fitted.predict_proba(sample)
    assert perf_counter() - start < 0.25


def test_loader_refuses_wrong_features(monkeypatch, fitted):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "file:///test")
    monkeypatch.setattr(model_loader, "_registered", lambda *args: (fitted, "5"))
    monkeypatch.setattr(model_loader, "feature_columns", lambda conf: ["unexpected"])
    with pytest.raises(RuntimeError, match="signature mismatch"):
        model_loader.load_model()


def test_registry_outage(monkeypatch, fitted):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(model_loader.joblib, "load", lambda path: fitted)
    assert model_loader.load_model()[1].startswith("local:")
    with pytest.raises(RuntimeError):
        model_loader.load_model("challenger")
