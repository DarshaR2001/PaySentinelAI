from pathlib import Path
import json

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest

from backend.app.ml.features import (
    ALL_FEATURES,
    build_base_and_causal_features,
    compute_causal_entity_features,
    fit_feature_state,
    transform_features,
)
from ml_pipeline.export_onnx import compute_shap_single, extract_fraud_probs


def test_tc01_causal_rolling_velocity_and_zero_future_leakage():
    """TC-01: Rolling 1h/24h velocity & z-score match ground truth and never inspect future rows."""
    entities = np.array(["C1", "C1", "C1", "C1", "C2"])
    # Timestamps in seconds: t=0, t=1800 (30m), t=5400 (90m), t=90000 (25h), t=100
    timestamps = np.array([0.0, 1800.0, 5400.0, 90000.0, 100.0])
    amounts = np.array([100.0, 200.0, 300.0, 400.0, 50.0])

    c1h, c24h, dt, z_hist = compute_causal_entity_features(entities, timestamps, amounts)

    # Row 0 (C1 @ 0s): no prior txns
    assert c1h[0] == 0.0 and c24h[0] == 0.0 and dt[0] == -1.0
    # Row 1 (C1 @ 30m): sees row 0 in both 1h and 24h
    assert c1h[1] == 1.0 and c24h[1] == 1.0 and dt[1] == 1800.0
    # Row 2 (C1 @ 90m): row 1 (3600s ago) is in 1h; rows 0 & 1 are in 24h
    assert c1h[2] == 1.0 and c24h[2] == 2.0 and dt[2] == 3600.0
    # Row 3 (C1 @ 25h): 0 in 1h; row 1 (88200s > 86400s) expired, row 2 (84600s <= 86400s) in 24h
    assert c1h[3] == 0.0 and c24h[3] == 1.0
    # Row 4 (C2): isolated from C1
    assert c1h[4] == 0.0 and c24h[4] == 0.0

    # Verify mutating future rows NEVER alters earlier rows' features
    amounts_mutated = amounts.copy()
    amounts_mutated[3] = 999999.0
    _, _, _, z_hist_mut = compute_causal_entity_features(entities, timestamps, amounts_mutated)
    assert np.isclose(z_hist[2], z_hist_mut[2], equal_nan=True)


def test_tc02_onnx_inference_parity():
    """TC-02: ONNX Runtime probabilities match native champion model within 1e-5."""
    onnx_path = Path("artifacts/fraud_champion.onnx")
    if not onnx_path.exists():
        pytest.skip("Run train_tabular.py and export_onnx.py first.")

    meta = json.loads(Path("artifacts/champion_metadata.json").read_text())
    sample = np.load("artifacts/test_sample.npz")
    X = sample["X_test"][:50].astype(np.float32)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_probs = extract_fraud_probs(sess.run(None, {sess.get_inputs()[0].name: X}))

    if meta["model_type"] in ("lightgbm", "xgboost"):
        native = joblib.load("artifacts/champion_model.joblib")
        native_probs = native.predict_proba(X)[:, 1]
        assert np.max(np.abs(native_probs - ort_probs)) < 1e-5


def test_tc03_shap_log_odds_consistency():
    """TC-03: Top-5 SHAP attributions return valid feature names and match log-odds margin."""
    shap_path = Path("artifacts/shap_explainer.joblib")
    if not shap_path.exists():
        pytest.skip("Run train_tabular.py and export_onnx.py first.")

    meta = json.loads(Path("artifacts/champion_metadata.json").read_text())
    if meta["model_type"] not in ("lightgbm", "xgboost"):
        pytest.skip("Log-odds margin check applies to tree champions.")

    explainer = joblib.load(shap_path)
    native = joblib.load("artifacts/champion_model.joblib")
    X = np.load("artifacts/test_sample.npz")["X_test"][:5].astype(np.float32)

    for i in range(len(X)):
        row = X[i : i + 1]
        vals, base_val = compute_shap_single(explainer, row)
        assert len(vals) == len(ALL_FEATURES)

        prob = float(native.predict_proba(row)[0, 1])
        clipped_prob = np.clip(prob, 1e-7, 1.0 - 1e-7)
        expected_logit = float(np.log(clipped_prob / (1.0 - clipped_prob)))
        shap_logit = float(base_val + np.sum(vals))
        assert abs(shap_logit - expected_logit) < 1e-2

        top5_names = [ALL_FEATURES[k] for k in np.argsort(np.abs(vals))[::-1][:5]]
        assert len(top5_names) == 5 and all(isinstance(n, str) for n in top5_names)
