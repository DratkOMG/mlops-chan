"""Проверки разрезов, порога и разбора отчёта."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.data.generate import generate
from src.monitoring.drift import summarize
from src.monitoring.segments import check_segments, segment_scores


def test_gate_detects_local_failure_despite_high_overall_auc():
    frame = generate(4000, 134)
    frame["contract_type"] = "one_year"
    frame.loc[:240, "contract_type"] = "two_year"
    proba = frame.churn.astype(float).to_numpy(copy=True)
    proba[:241] = 1 - proba[:241]
    with pytest.raises(ValueError, match="contract_type=two_year"):
        check_segments(frame, proba, 0.70)


def test_tiny_segment_skipped_and_single_class_undefined():
    frame = generate(200, 320)
    frame["churn"] = 0
    check_segments(frame, np.ones(200), 0.7)
    assert all(score["roc_auc"] is None for score in segment_scores(frame, np.ones(200)))


def test_evidently_summary_reads_column_table_separately():
    report = SimpleNamespace(
        as_dict=lambda: {
            "metrics": [
                {"result": {"dataset_drift": True, "share_of_drifted_columns": 0.5}},
                {
                    "result": {
                        "drift_by_columns": {
                            "payment_method": {"drift_detected": False, "stattest_name": "js"},
                            "monthly_charges": {"drift_detected": True, "stattest_name": "wasserstein"},
                        }
                    }
                },
            ]
        }
    )
    summary = summarize(report)
    assert summary["n_drifted_columns"] == 1
    assert summary["drifted_columns"] == ["monthly_charges"]
