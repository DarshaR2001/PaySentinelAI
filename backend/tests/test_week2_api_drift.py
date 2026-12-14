from __future__ import annotations

import os
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from backend.app.main import app
from backend.app.ml.features import ALL_FEATURES
from ml_pipeline.monitor_drift import MONITORED_FEATURES, evaluate_and_persist_drift


def test_tc04_scoring_api_contract():
    """TC-04: Valid & boundary payloads return HTTP 200 with schema; malformed returns HTTP 422."""
    with TestClient(app) as client:
        valid_payload = {
            "account_id": "C_TEST_001",
            "merchant_id": "M_TEST_001",
            "txn_type": "TRANSFER",
            "amount_usd": 12500.00,
            "oldbalanceOrg": 12500.00,
            "newbalanceOrig": 0.00,
            "oldbalanceDest": 0.00,
            "newbalanceDest": 0.00,
            "step": 42,
            "merchant_memo": "Wire transfer test",
        }
        r = client.post("/api/v1/score", json=valid_payload)
        assert r.status_code == 200, r.text
        data = r.json()
        assert 0.0 <= data["fraud_probability"] <= 1.0
        assert data["recommended_action"] in ("APPROVE", "CHALLENGE", "BLOCK")
        assert len(data["top_5_shap_reasons"]) == 5
        assert data["latency_ms"] < 25.0

        # Boundary payload (zero amount)
        boundary = {**valid_payload, "amount_usd": 0.0, "oldbalanceOrg": 0.0, "newbalanceOrig": 0.0}
        r_bound = client.post("/api/v1/score", json=boundary)
        assert r_bound.status_code == 200

        # Malformed payload (negative amount + invalid txn_type) -> HTTP 422
        bad_payload = {**valid_payload, "amount_usd": -50.0, "txn_type": "CRYPTO_WIRE"}
        r_bad = client.post("/api/v1/score", json=bad_payload)
        assert r_bad.status_code == 422


def test_tc05_synthetic_drift_monitor_persists_alert():
    """TC-05: Inject 2.5x shifted transaction amounts and verify persisted drift alert in Postgres."""
    sample = np.load("artifacts/test_sample.npz")
    shifted = pd.DataFrame(sample["X_test"][:250], columns=ALL_FEATURES)[MONITORED_FEATURES].copy()
    shifted["amount"] = shifted["amount"] * 2.5
    shifted["log_amount"] = np.log1p(np.maximum(shifted["amount"], 0.0))
    shifted["orig_balance_ratio"] = shifted["orig_balance_ratio"] * 2.5
    shifted["amount_zscore_type"] = shifted["amount_zscore_type"] + 3.0

    result = evaluate_and_persist_drift(override_current_df=shifted, alert_min_drifted=2)
    assert result["alert_triggered"] is True
    assert result["drifted_feature_count"] >= 2

    sync_url = os.getenv(
        "DATABASE_URL",
        "postgresql+asyncpg://paysentinel:paysentinel@localhost:5432/paysentinel",
    ).replace("postgresql+asyncpg://", "postgresql+psycopg2://")
    engine = create_engine(sync_url)
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT alert_triggered, drifted_feature_count FROM drift_reports WHERE report_id = :rid"),
            {"rid": result["report_id"]},
        ).fetchone()
    assert row is not None and row[0] is True and row[1] >= 2
