"""Порог качества и откат при неудачном переключении."""

from unittest.mock import Mock, call

import pandas as pd
import pytest

from src.data.generate import generate
from src.flows import canary
from src.flows.guards import canary_ok, compare, data_issue


def test_data_check_requires_size_and_complete_labels():
    data = generate(1000, 44)
    columns = ["monthly_charges", "tenure_months"]
    assert not data_issue(data, columns)
    assert data_issue(data.head(999), columns) == "too_few_rows"
    assert data_issue(data.drop(columns="churn"), columns) == "missing_columns"
    assert data_issue(data.assign(churn=0), columns) == "incomplete_labels"
    data.loc[:50, "monthly_charges"] = None
    assert data_issue(data, columns) == "too_many_nulls"


def test_identical_holdout_for_champion_and_challenger():
    holdout = pd.DataFrame({"value": [1, 2], "churn": [0, 1]})
    old, candidate = Mock(), Mock()
    old.predict_proba.return_value = pd.DataFrame([[0, 1], [1, 0]]).values
    candidate.predict_proba.return_value = pd.DataFrame([[1, 0], [0, 1]]).values
    metrics = compare(old, candidate, holdout, ["value"])
    assert metrics["gain"] == 1
    assert old.predict_proba.call_args.args[0] is candidate.predict_proba.call_args.args[0]


@pytest.mark.parametrize("changes", [{"p95_ms": 350}, {"requests": 8}, {"error_rate": 0.01}])
def test_bad_canary_never_promoted(monkeypatch, changes):
    sample = {"requests": 100, "error_rate": 0, "p95_ms": 50}
    stats = {"champion": sample, "challenger": {**sample, **changes}}
    assert not canary_ok(stats)
    registry = Mock()
    registry.get_model_version_by_alias.return_value.version = "1"
    monkeypatch.setattr(canary, "measure", Mock(return_value=stats))
    reload = Mock()
    monkeypatch.setattr(canary, "reload_service", reload)
    client = Mock()
    assert canary.route(registry, client, "1", "2", None) == (False, stats)
    reload.assert_has_calls([call(client, "1", "2"), call(client, "1")])
    registry.set_registered_model_alias.assert_called_once_with("churn", "challenger", "2")
    registry.transition_model_version_stage.assert_not_called()


def test_restore_alias_and_reload_old_version_on_switch_fault(monkeypatch):
    sample = {"requests": 100, "error_rate": 0, "p95_ms": 50}
    registry = Mock()
    registry.get_model_version_by_alias.side_effect = [Mock(version=v) for v in ("1", "1", "2")]
    monkeypatch.setattr(canary, "measure", Mock(return_value={"champion": sample, "challenger": sample}))
    reload = Mock(side_effect=[None, RuntimeError("reload failed"), None])
    monkeypatch.setattr(canary, "reload_service", reload)
    client = Mock()
    with pytest.raises(RuntimeError, match="reload failed"):
        canary.route(registry, client, "1", "2", None)
    registry.set_registered_model_alias.assert_has_calls(
        [call("churn", "champion", "2"), call("churn", "champion", "1")]
    )
    reload.assert_called_with(client, "1")
