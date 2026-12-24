"""Контракт API с моделью, обученной в памяти, без внешнего MLflow."""

import json

import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.config import TARGET, feature_columns, load_params, resolve
from src.data.generate import generate
from src.features import build_preprocessor
from src.service import app as service

VALID = json.loads(resolve("examples/request.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def models():
    params = load_params()
    df = generate(n=500, seed=params["seed"])
    x, y = df[feature_columns(params)], df[TARGET]
    estimators = {
        "champion": LogisticRegression(max_iter=500),
        "challenger": RandomForestClassifier(n_estimators=5, random_state=params["seed"]),
    }
    return {
        name: (make_pipeline(build_preprocessor(params), estimator).fit(x, y), f"test:{name}")
        for name, estimator in estimators.items()
    }


@pytest.fixture
def client(models, monkeypatch):
    monkeypatch.setenv("CANARY_SHARE", "0")
    monkeypatch.delenv("RELOAD_TOKEN", raising=False)
    monkeypatch.setattr(service, "load_model", models.__getitem__)
    with TestClient(service.app) as c:
        yield c


def test_health_and_ready(client):
    assert client.get("/health").json()["model_loaded"]
    assert client.get("/ready").json()["model_version"] == "test:champion"


def test_model_info(client):
    info = client.get("/model/info").json()
    assert info["features"] == feature_columns(load_params())
    assert info["model_version"] == client.get("/health").json()["model_version"]
    assert info["threshold"] == client.post("/predict", json=VALID).json()["threshold"]
    assert info["api_version"] == service.app.version


def test_missing_total_matches_training_rule(client):
    exact = VALID["monthly_charges"] * VALID["tenure_months"]
    items = [dict(VALID, total_charges=value) for value in (None, exact)]
    items.append({key: value for key, value in VALID.items() if key != "total_charges"})
    response = client.post("/predict/batch", json={"items": items})
    a, b, c = response.json()["predictions"]
    assert a == b == c
    assert a["threshold"] == load_params()["evaluate"]["threshold"]
    single = client.post("/predict", json=items[0])
    assert single.status_code == 200
    # Порядок суммирования для одной строки и батча может отличаться.
    probability = pytest.approx(b["churn_probability"], rel=0, abs=1e-15)
    assert single.json() == {**b, "churn_probability": probability}


def test_bad_row_rejects_whole_batch(client):
    response = client.post("/predict/batch", json={"items": [VALID, dict(VALID, tenure_months=-1)]})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "items", 1, "tenure_months"]


def test_predict(client):
    response = client.post("/predict", json=VALID, headers={"X-Request-ID": "contract-1"})
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "contract-1"
    result = response.json()
    assert 0 <= result["churn_probability"] <= 1
    assert result["churn"] == int(result["churn_probability"] >= result["threshold"])
    assert result["model_version"] == "test:champion"
    assert result["model_variant"] == "champion"


def test_missing_total_is_supported(client):
    assert client.post("/predict", json={k: v for k, v in VALID.items() if k != "total_charges"}).is_success


def test_missing_required_feature(client):
    response = client.post("/predict", json={k: v for k, v in VALID.items() if k != "monthly_charges"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == "monthly_charges"


def test_non_finite_rejected_without_echoing_input(client):
    payload = json.dumps(VALID | {"monthly_charges": float("inf")})
    response = client.post("/predict", content=payload, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert "input" not in response.json()["detail"][0]


def test_protected_reload(client, monkeypatch):
    monkeypatch.setenv("RELOAD_TOKEN", "test-token")
    assert client.post("/reload").status_code == 401
    assert client.post("/reload", headers={"Authorization": "Bearer test-token"}).is_success


@pytest.mark.parametrize(
    "invalid", [{"contract_type": "lifetime"}, {"tenure_months": -1}, {"churn": 1}, {"is_senior": 2}]
)
def test_bad_row(client, invalid):
    response = client.post("/predict", json=VALID | invalid)
    assert response.status_code == 422
    assert response.headers["X-Request-ID"]
    assert response.json()["detail"][0]["loc"][-1] in invalid


@pytest.mark.parametrize("size", [0, 1001])
def test_bad_batch_size(client, size):
    assert client.post("/predict/batch", json={"items": [VALID] * size}).status_code == 422


def test_batch_and_routing_agree(client):
    response = client.post("/reload", params={"canary_share": 0.5})
    assert response.json()["challenger_version"] == "test:challenger"
    rows = [VALID | {"customer_id": str(i), "tenure_months": i} for i in range(12)]
    first = client.post("/predict/batch", json={"items": rows}).json()
    assert first["count"] == len(rows)
    assert {row["model_variant"] for row in first["predictions"]} == {"champion", "challenger"}
    for row, item in zip(rows, first["predictions"], strict=True):
        response = client.post("/predict", json=row)
        assert response.headers["X-Model-Variant"] == item["model_variant"]
        assert response.json()["churn_probability"] == pytest.approx(item["churn_probability"])
        assert response.json()["model_version"] == item["model_version"]
    assert client.post("/reload?canary_share=0").json()["canary_share"] == 0


@pytest.mark.parametrize("share, method", [(0, "linear_contribution"), (1, "global_importance")])
def test_explanation(client, share, method):
    client.post("/reload", params={"canary_share": share}).raise_for_status()
    body = client.post("/explain", json=VALID).json()
    assert body["method"] == method
    weights = [abs(c["contribution"]) for c in body["top_features"]]
    assert len(weights) == 5
    assert weights == sorted(weights, reverse=True)


def test_metrics(client):
    client.post("/predict", json=VALID).raise_for_status()
    client.post("/predict", json={})
    body = client.get("/metrics").text
    assert "model_loaded 1.0" in body
    assert 'le="0.3"' in body
    assert 'status="error"' in body
    assert 'model_variant="champion"' in body
    assert "prediction_probability_count" in body


def unavailable(alias):
    raise FileNotFoundError(alias)


def test_bad_reload_keeps_model(client, monkeypatch):
    assert client.post("/reload?canary_share=2").status_code == 422
    monkeypatch.setattr(service, "load_model", unavailable)
    assert client.post("/reload").status_code == 503
    assert client.post("/predict", json=VALID).json()["model_version"] == "test:champion"


def test_no_model_returns_503(monkeypatch, models):
    monkeypatch.setattr(service, "load_model", unavailable)
    monkeypatch.setenv("CANARY_SHARE", "0")
    monkeypatch.delenv("RELOAD_TOKEN", raising=False)
    with TestClient(service.app) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.get("/ready").status_code == 503
        assert c.post("/predict", json=VALID).status_code == 503
        assert "model_loaded 0.0" in c.get("/metrics").text
        monkeypatch.setattr(service, "load_model", models.__getitem__)
        assert c.post("/reload").status_code == 200
        assert c.get("/ready").status_code == 200


def test_docs_examples(client):
    assert client.get("/docs").is_success
    assert client.get("/openapi.json").json()["components"]["schemas"]["Customer"]["examples"][0] == VALID
