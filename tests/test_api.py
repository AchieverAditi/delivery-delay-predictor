import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app import scoring


@pytest.fixture
def client(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    slack = rng.normal(10, 6, 500)
    y = (rng.random(500) < 1 / (1 + np.exp(0.4 * slack))).astype(int)
    model = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression())
    model.fit(pd.DataFrame({"slack_route": slack}), y)
    bundle = {
        "model": model,
        "features": ["slack_route"],
        "high_risk_cutoff": 0.2,
        "seller_state": {"s1": "SP"},
        "route_days": {"SP>RJ": 10.0, "SP>SP": 6.0},
        "trained_through": "2018-08-31",
    }
    path = tmp_path / "bundle.joblib"
    joblib.dump(bundle, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    scoring.load_bundle.cache_clear()
    from app.main import app

    yield TestClient(app)
    scoring.load_bundle.cache_clear()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_tighter_promise_means_higher_risk(client):
    tight = client.post("/predict", json={"seller_id": "s1", "customer_state": "RJ", "promised_days": 8}).json()
    loose = client.post("/predict", json={"seller_id": "s1", "customer_state": "RJ", "promised_days": 30}).json()
    assert tight["risk_score"] > loose["risk_score"]
    assert tight["slack_days"] == -2.0


def test_unknown_route_falls_back(client):
    r = client.post("/predict", json={"seller_id": "s1", "customer_state": "AM", "promised_days": 20}).json()
    assert r["route_known"] is False


def test_unknown_seller_404(client):
    r = client.post("/predict", json={"seller_id": "nope", "customer_state": "RJ", "promised_days": 20})
    assert r.status_code == 404


def test_bad_input_422(client):
    r = client.post("/predict", json={"seller_id": "s1", "customer_state": "rj", "promised_days": 20})
    assert r.status_code == 422
def test_sample_sellers_and_home(client):
    assert client.get("/sample-sellers").json() == {"sellers": ["s1"]}
    assert client.get("/").status_code == 200