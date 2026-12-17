from app.data import FEATURES, generate_synthetic

VALID_RECORD = {
    "age": 44,
    "annual_income": 85_000,
    "credit_utilization": 0.35,
    "num_open_accounts": 6,
    "tenure_months": 72,
    "transaction_count_30d": 55,
    "avg_transaction_amount": 80.0,
    "late_payments_12m": 1,
}


def test_health_and_model_endpoints(client):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True
    assert health.json()["production_version"] == 1

    model = client.get("/model")
    assert model.status_code == 200
    body = model.json()
    assert body["version"] == 1
    assert "pr_auc" in body["metrics"]


def test_predict_endpoint(client):
    response = client.post("/predict", json=VALID_RECORD)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["model_version"] == 1


def test_predict_rejects_out_of_range_input(client):
    bad = {**VALID_RECORD, "credit_utilization": 1.7}
    assert client.post("/predict", json=bad).status_code == 422


def test_metrics_endpoint_is_prometheus_text(client):
    client.post("/predict", json=VALID_RECORD)
    response = client.get("/metrics")
    assert response.status_code == 200
    text = response.text
    assert "http_requests_total" in text
    assert "predictions_total" in text
    assert "http_request_latency_seconds_count" in text


def test_drift_endpoint_flags_shifted_batch(client):
    shifted = generate_synthetic(n=300, seed=7, shifted=True)
    records = shifted[FEATURES].to_dict(orient="records")
    response = client.post("/drift", json={"records": records})
    assert response.status_code == 200
    body = response.json()
    assert body["trigger_retraining"] is True
    assert body["prediction_drift"] is not None
    assert set(body["features"]) == set(FEATURES)
