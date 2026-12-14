from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, Tuple

import joblib
import numpy as np
import onnxruntime as ort

from backend.app.ml.features import ALL_FEATURES, FeatureState


class FraudScorer:
    """Loads the exported ONNX champion & SHAP explainer once for sub-millisecond CPU inference."""

    def __init__(self, artifacts_dir: str | Path = "artifacts") -> None:
        self.artifacts_dir = Path(artifacts_dir)
        onnx_path = Path(os.getenv("ONNX_MODEL_PATH", self.artifacts_dir / "fraud_champion.onnx"))
        self.state = FeatureState.load(self.artifacts_dir / "feature_state.json")
        self.meta = json.loads((self.artifacts_dir / "champion_metadata.json").read_text(encoding="utf-8"))
        self.explainer = joblib.load(self.artifacts_dir / "shap_explainer.joblib")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

        self.model_version = f"{self.meta['model_type']}:{self.meta['run_id'][:8]}"
        self.block_threshold = float(self.meta.get("threshold_1pct_fpr", 0.5))
        self.challenge_threshold = max(0.15, self.block_threshold * 0.5)

        self._orig_history: Dict[str, Deque[Tuple[float, float]]] = defaultdict(lambda: deque(maxlen=500))
        self._dest_history: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=500))

    def _compute_online_velocity(
        self, account_id: str, merchant_id: str, ts_sec: float, amount: float
    ) -> Tuple[float, float, float, float, float, float, float]:
        orig_q = self._orig_history[account_id]
        dest_q = self._dest_history[merchant_id]

        while orig_q and (ts_sec - orig_q[0][0]) > 86400.0:
            orig_q.popleft()
        while dest_q and (ts_sec - dest_q[0]) > 86400.0:
            dest_q.popleft()

        orig_24h = float(len(orig_q))
        orig_1h = float(sum(1 for t, _ in orig_q if (ts_sec - t) <= 3600.0))
        orig_dt = float(ts_sec - orig_q[-1][0]) if orig_q else -1.0

        dest_24h = float(len(dest_q))
        dest_1h = float(sum(1 for t in dest_q if (ts_sec - t) <= 3600.0))
        dest_dt = float(ts_sec - dest_q[-1]) if dest_q else -1.0

        if len(orig_q) >= 2:
            past_amts = [a for _, a in orig_q]
            mean = sum(past_amts) / len(past_amts)
            var = sum((a - mean) ** 2 for a in past_amts) / len(past_amts)
            z_hist = float((amount - mean) / (math.sqrt(var) + 1e-6))
        else:
            z_hist = float("nan")

        orig_q.append((ts_sec, amount))
        dest_q.append(ts_sec)
        return orig_1h, orig_24h, dest_1h, dest_24h, orig_dt, dest_dt, z_hist

    def build_feature_dict(self, payload: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, float]]:
        txn_type = str(payload["txn_type"]).upper()
        amount = float(payload["amount_usd"])
        step = int(payload.get("step", 1))
        ts_sec = float(payload.get("timestamp_sec", step * 3600.0))

        old_orig = float(payload["oldbalanceOrg"])
        new_orig = float(payload["newbalanceOrig"])
        old_dest = float(payload["oldbalanceDest"])
        new_dest = float(payload["newbalanceDest"])

        orig_1h, orig_24h, dest_1h, dest_24h, orig_dt, dest_dt, z_hist = self._compute_online_velocity(
            payload["account_id"], payload["merchant_id"], ts_sec, amount
        )

        type_mean = self.state.type_amount_mean.get(txn_type, self.state.global_amount_mean)
        type_std = self.state.type_amount_std.get(txn_type, self.state.global_amount_std)
        z_type = float((amount - type_mean) / (type_std + 1e-6))
        if math.isnan(z_hist):
            z_hist = z_type

        type_idx = float(self.state.type_to_idx.get(txn_type, len(self.state.type_to_idx)))

        feat_map: Dict[str, float] = {
            "type_id": type_idx,
            "amount": amount,
            "log_amount": float(math.log1p(max(amount, 0.0))),
            "hour_of_day": float(step % 24),
            "day_of_month": float(step // 24),
            "oldbalanceOrg": old_orig,
            "newbalanceOrig": new_orig,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
            "orig_balance_ratio": float(amount / (old_orig + 1.0)),
            "orig_balance_delta": float(old_orig - new_orig - amount),
            "dest_balance_delta": float(new_dest - old_dest - amount),
            "is_orig_emptied": 1.0 if (old_orig > 0 and new_orig == 0) else 0.0,
            "is_dest_merchant": 1.0 if str(payload["merchant_id"]).startswith("M") else 0.0,
            "orig_txn_count_1h": orig_1h,
            "orig_txn_count_24h": orig_24h,
            "dest_txn_count_1h": dest_1h,
            "dest_txn_count_24h": dest_24h,
            "orig_secs_since_last_txn": orig_dt,
            "dest_secs_since_last_txn": dest_dt,
            "amount_zscore_type": z_type,
            "orig_amount_zscore_hist": z_hist,
        }
        vec = np.array([[feat_map[name] for name in ALL_FEATURES]], dtype=np.float32)
        return vec, feat_map

    def score(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        vec, feat_map = self.build_feature_dict(payload)

        ort_out = self.session.run(None, {self.input_name: vec})
        probs_out = ort_out[1] if len(ort_out) > 1 else ort_out[0]
        if isinstance(probs_out, list):
            fraud_prob = float(probs_out[0][1])
        else:
            arr = np.asarray(probs_out, dtype=np.float64)
            fraud_prob = float(arr[0, 1] if arr.ndim == 2 else arr.ravel()[0])

        raw_shap = self.explainer.shap_values(vec)
        if isinstance(raw_shap, list):
            shap_vals = np.asarray(raw_shap[-1], dtype=np.float64).ravel()
        else:
            s_arr = np.asarray(raw_shap, dtype=np.float64)
            shap_vals = s_arr[0, :, 1] if s_arr.ndim == 3 else s_arr.ravel()

        top5_idx = np.argsort(np.abs(shap_vals))[::-1][:5]
        top5 = [
            {
                "feature": ALL_FEATURES[int(i)],
                "feature_value": round(float(feat_map[ALL_FEATURES[int(i)]]), 4),
                "shap_impact": round(float(shap_vals[int(i)]), 6),
                "direction": "increases_risk" if float(shap_vals[int(i)]) > 0 else "decreases_risk",
            }
            for i in top5_idx
        ]

        if fraud_prob >= self.block_threshold:
            action = "BLOCK"
        elif fraud_prob >= self.challenge_threshold:
            action = "CHALLENGE"
        else:
            action = "APPROVE"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "fraud_prob": round(fraud_prob, 6),
            "action": action,
            "model_version": self.model_version,
            "latency_ms": latency_ms,
            "shap_top5": top5,
            "feature_payload": feat_map,
        }
