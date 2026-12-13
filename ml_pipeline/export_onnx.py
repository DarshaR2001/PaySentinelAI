from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Tuple

import joblib
import mlflow
import numpy as np
import onnxruntime as ort
import shap
import torch
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient
from onnxmltools import convert_lightgbm, convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType

from backend.app.ml.features import ALL_FEATURES, NUMERIC_FEATURES, FeatureState
from ml_pipeline.train_tabular import TabularMLP, standardize_for_mlp


def extract_fraud_probs(ort_outputs) -> np.ndarray:
    """Normalizes ONNX Runtime probability outputs across zipmap=False and dict formats."""
    probs_out = ort_outputs[1] if len(ort_outputs) > 1 else ort_outputs[0]
    if isinstance(probs_out, list):
        return np.array([float(d[1]) for d in probs_out], dtype=np.float64)
    arr = np.asarray(probs_out, dtype=np.float64)
    return arr[:, 1] if arr.ndim == 2 else arr.ravel()


def export_champion_to_onnx(
    model_type: str, model_obj, n_features: int, output_path: Path
) -> None:
    initial_types = [("float_input", FloatTensorType([None, n_features]))]

    if model_type == "lightgbm":
        onnx_model = convert_lightgbm(
            model_obj, initial_types=initial_types, target_opset=15, zipmap=False
        )
        output_path.write_bytes(onnx_model.SerializeToString())
    elif model_type == "xgboost":
        onnx_model = convert_xgboost(
            model_obj, initial_types=initial_types, target_opset=15
        )
        output_path.write_bytes(onnx_model.SerializeToString())
    elif model_type == "pytorch_mlp":
        dummy = torch.zeros((1, n_features), dtype=torch.float32)
        torch.onnx.export(
            model_obj,
            dummy,
            str(output_path),
            input_names=["float_input"],
            output_names=["fraud_prob"],
            dynamic_axes={"float_input": {0: "batch"}, "fraud_prob": {0: "batch"}},
            opset_version=15,
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")


def compute_shap_single(explainer, x_row: np.ndarray) -> Tuple[np.ndarray, float]:
    raw_vals = explainer.shap_values(x_row)
    if isinstance(raw_vals, list):
        vals = np.asarray(raw_vals[-1], dtype=np.float64).ravel()
    else:
        arr = np.asarray(raw_vals, dtype=np.float64)
        vals = arr[0, :, 1] if arr.ndim == 3 else arr.ravel()

    base = explainer.expected_value
    if isinstance(base, (list, np.ndarray)):
        base_val = float(np.asarray(base).ravel()[-1])
    else:
        base_val = float(base)
    return vals, base_val


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Export MLflow Champion Model to ONNX + SHAP")
    parser.add_argument("--model-name", type=str, default="paysentinel-fraud-clf")
    parser.add_argument("--stage", type=str, default="Production")
    parser.add_argument("--output", type=Path, default=Path("artifacts/fraud_champion.onnx"))
    args = parser.parse_args()

    artifacts_dir = Path("artifacts")
    meta_path = artifacts_dir / "champion_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError("Run ml_pipeline/train_tabular.py first.")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    state = FeatureState.load(artifacts_dir / "feature_state.json")
    model_type = meta["model_type"]

    # Verify registration in MLflow
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(mlflow_uri)
    client = MlflowClient(tracking_uri=mlflow_uri)
    try:
        mv = client.get_model_version_by_alias(args.model_name, args.stage.lower())
        print(f"[MLflow] Resolved {args.model_name}@{args.stage.lower()} -> v{mv.version}")
    except Exception:
        print(f"[MLflow] Using local champion metadata (run_id={meta['run_id']})")

    # Load native champion
    sample = np.load(artifacts_dir / "test_sample.npz")
    X_test = sample["X_test"].astype(np.float32)

    if model_type in ("lightgbm", "xgboost"):
        model_obj = joblib.load(artifacts_dir / "champion_model.joblib")
        X_eval = X_test[:100]
        native_probs = model_obj.predict_proba(X_eval)[:, 1].astype(np.float64)
    else:
        model_obj = TabularMLP(len(state.type_to_idx), len(NUMERIC_FEATURES), emb_dim=8)
        model_obj.load_state_dict(torch.load(artifacts_dir / "champion_model.pt", weights_only=True))
        model_obj.eval()
        X_eval = standardize_for_mlp(X_test[:100], state)
        with torch.no_grad():
            native_probs = model_obj(torch.from_numpy(X_eval)).numpy().astype(np.float64)

    # Export to ONNX
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_champion_to_onnx(model_type, model_obj, len(ALL_FEATURES), args.output)
    print(f"[ONNX] Exported champion ({model_type}) to {args.output}")

    # TC-02: Verify ONNX vs native probability parity within 1e-5
    sess = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    ort_probs = extract_fraud_probs(sess.run(None, {input_name: X_eval}))
    max_diff = float(np.max(np.abs(native_probs - ort_probs)))
    print(f"[TC-02] Max ONNX vs native prob diff: {max_diff:.2e} (target < 1e-5)")
    assert max_diff < 1e-5, f"ONNX parity failed: max_diff={max_diff}"

    # Build & persist SHAP explainer
    if model_type in ("lightgbm", "xgboost"):
        explainer = shap.TreeExplainer(model_obj)
    else:
        bg = standardize_for_mlp(sample["X_background"][:50], state)
        explainer = shap.KernelExplainer(
            lambda z: model_obj(torch.from_numpy(z.astype(np.float32))).detach().numpy(), bg
        )
    shap_path = artifacts_dir / "shap_explainer.joblib"
    joblib.dump(explainer, shap_path)

    # NFR-01: Benchmark single-transaction ONNX + SHAP CPU p95 latency (< 25 ms)
    latencies_ms = []
    for i in range(200):
        row = X_eval[i % len(X_eval) : (i % len(X_eval)) + 1]
        t0 = time.perf_counter()
        _ = extract_fraud_probs(sess.run(None, {input_name: row}))
        vals, _ = compute_shap_single(explainer, row)
        top5_idx = np.argsort(np.abs(vals))[::-1][:5]
        _ = [(ALL_FEATURES[k], float(vals[k])) for k in top5_idx]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    print(f"[NFR-01] Single-txn ONNX + SHAP CPU latency -> p50: {p50:.2f} ms | p95: {p95:.2f} ms (target < 25 ms)")

    # Log ONNX artifact and latency back to champion MLflow run
    with mlflow.start_run(run_id=meta["run_id"]):
        mlflow.log_artifact(str(args.output), artifact_path="onnx")
        mlflow.log_artifact(str(shap_path), artifact_path="shap")
        mlflow.log_metrics({"onnx_shap_p50_ms": p50, "onnx_shap_p95_ms": p95, "onnx_max_diff": max_diff})


if __name__ == "__main__":
    main()
