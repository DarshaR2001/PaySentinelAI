from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, TensorDataset

from backend.app.ml.features import (
    ALL_FEATURES,
    NUMERIC_FEATURES,
    FeatureState,
    build_base_and_causal_features,
    chronological_split,
    fit_feature_state,
    transform_features,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_paysim_csv(data_dir: Path) -> Path:
    csvs = sorted(data_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV dataset found in {data_dir}")
    for c in csvs:
        if "PS_" in c.name or "paysim" in c.name.lower():
            return c
    return csvs[0]


def select_threshold_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, target_fpr: float = 0.01) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    valid = np.where(fpr <= target_fpr)[0]
    if len(valid) == 0:
        return 0.5
    best_idx = valid[np.argmax(tpr[valid])]
    thr = float(thresholds[best_idx])
    return float(np.clip(thr, 1e-6, 1.0 - 1e-6))


def evaluate_predictions(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    positives = max(int((y_true == 1).sum()), 1)
    negatives = max(int((y_true == 0).sum()), 1)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "recall_at_1pct_fpr": float(tp / positives),
        "false_decline_rate": float(fp / negatives),
        "threshold": float(threshold),
    }


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1.0 - probs)
        alpha_t = torch.where(targets == 1, self.alpha, 1.0 - self.alpha)
        loss = alpha_t * ((1.0 - pt) ** self.gamma) * bce
        return loss.mean()


class TabularMLP(nn.Module):
    """PyTorch Tabular MLP with Entity Embedding for transaction type."""

    def __init__(self, num_categories: int, num_numeric: int, emb_dim: int = 8) -> None:
        super().__init__()
        self.type_emb = nn.Embedding(num_categories + 1, emb_dim)
        self.net = nn.Sequential(
            nn.Linear(emb_dim + num_numeric, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cat_idx = torch.clamp(x[:, 0].long(), 0, self.type_emb.num_embeddings - 1)
        num_x = x[:, 1:]
        emb = self.type_emb(cat_idx)
        logits = self.net(torch.cat([emb, num_x], dim=1)).squeeze(-1)
        return torch.sigmoid(logits)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        cat_idx = torch.clamp(x[:, 0].long(), 0, self.type_emb.num_embeddings - 1)
        num_x = x[:, 1:]
        emb = self.type_emb(cat_idx)
        return self.net(torch.cat([emb, num_x], dim=1)).squeeze(-1)


def standardize_for_mlp(X: np.ndarray, state: FeatureState) -> np.ndarray:
    X_std = X.copy().astype(np.float32)
    for i, col in enumerate(NUMERIC_FEATURES, start=1):
        X_std[:, i] = (X_std[:, i] - state.numeric_mean[col]) / state.numeric_std[col]
    return np.clip(X_std, -10.0, 10.0)


def train_lightgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int,
    seed: int,
) -> Tuple[lgb.LGBMClassifier, Dict[str, Any]]:
    scale_pos = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary",
            "n_estimators": trial.suggest_int("n_estimators", 120, 350),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 100),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "scale_pos_weight": min(scale_pos, 50.0),
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(25, verbose=False)],
        )
        probs = model.predict_proba(X_val)[:, 1]
        return float(average_precision_score(y_val, probs))

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(objective, n_trials=n_trials)

    best_params = {
        **study.best_params,
        "objective": "binary",
        "scale_pos_weight": min(scale_pos, 50.0),
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
    }
    best_model = lgb.LGBMClassifier(**best_params)
    best_model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(25, verbose=False)],
    )
    return best_model, best_params


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int,
    seed: int,
) -> Tuple[xgb.XGBClassifier, Dict[str, Any]]:
    scale_pos = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "n_estimators": trial.suggest_int("n_estimators", 120, 350),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "scale_pos_weight": min(scale_pos, 50.0),
            "random_state": seed,
            "n_jobs": -1,
            "early_stopping_rounds": 25,
        }
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        probs = model.predict_proba(X_val)[:, 1]
        return float(average_precision_score(y_val, probs))

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(objective, n_trials=n_trials)

    best_params = {
        **study.best_params,
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "scale_pos_weight": min(scale_pos, 50.0),
        "random_state": seed,
        "n_jobs": -1,
        "early_stopping_rounds": 25,
    }
    best_model = xgb.XGBClassifier(**best_params)
    best_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return best_model, best_params


def train_pytorch_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    state: FeatureState,
    epochs: int,
    seed: int,
) -> Tuple[TabularMLP, Dict[str, Any]]:
    set_global_seed(seed)
    X_tr_std = standardize_for_mlp(X_train, state)
    X_va_std = standardize_for_mlp(X_val, state)

    train_ds = TensorDataset(
        torch.from_numpy(X_tr_std), torch.from_numpy(y_train.astype(np.float32))
    )
    loader = DataLoader(train_ds, batch_size=2048, shuffle=True)

    model = TabularMLP(
        num_categories=len(state.type_to_idx),
        num_numeric=len(NUMERIC_FEATURES),
        emb_dim=8,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = FocalLoss(alpha=0.85, gamma=2.0)

    best_ap = -1.0
    best_weights = None
    X_va_tensor = torch.from_numpy(X_va_std)

    for _ in range(epochs):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            logits = model.forward_logits(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = model(X_va_tensor).numpy()
        val_ap = float(average_precision_score(y_val, val_probs))
        if val_ap > best_ap:
            best_ap = val_ap
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}

    if best_weights is not None:
        model.load_state_dict(best_weights)
    model.eval()
    return model, {"epochs": epochs, "batch_size": 2048, "lr": 1e-3, "loss": "FocalLoss(0.85, 2.0)"}


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="PaySentinel AI Chronological Tabular ML Trainer")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--split", choices=["chronological"], default="chronological")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=500_000,
        help="Chronological rows to load (0 = full 6.36M PaySim dataset)",
    )
    parser.add_argument("--n-trials", type=int, default=8, help="Optuna trials per tree model")
    parser.add_argument("--mlp-epochs", type=int, default=6, help="Training epochs for PyTorch MLP")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-name", type=str, default="paysentinel-fraud-clf")
    args = parser.parse_args()

    set_global_seed(args.seed)
    csv_path = find_paysim_csv(args.data_dir)
    dataset_hash = compute_sha256(csv_path)
    print(f"[Data] Loading {csv_path.name} (sha256={dataset_hash[:12]}...)")

    nrows = None if args.max_rows == 0 else args.max_rows
    df = pd.read_csv(csv_path, nrows=nrows)
    print(f"[Data] Loaded {len(df):,} rows | Fraud rate: {df['isFraud'].mean() * 100:.4f}%")

    # Compute strictly causal features across the time-ordered stream, then split chronologically
    df = df.sort_values("step", kind="mergesort").reset_index(drop=True)
    raw_feats = build_base_and_causal_features(df)
    raw_feats["step"] = df["step"].values
    raw_feats["isFraud"] = df["isFraud"].values

    train_raw, val_raw, test_raw = chronological_split(raw_feats, time_col="step")
    print(
        f"[Split] Train: {len(train_raw):,} (fraud={int(train_raw['isFraud'].sum())}) | "
        f"Val: {len(val_raw):,} (fraud={int(val_raw['isFraud'].sum())}) | "
        f"Test: {len(test_raw):,} (fraud={int(test_raw['isFraud'].sum())})"
    )

    # Fit encoders & z-score stats STRICTLY on training timestamps (NFR-02)
    state = fit_feature_state(train_raw)
    X_train = transform_features(train_raw, state).to_numpy(dtype=np.float32)
    y_train = train_raw["isFraud"].to_numpy(dtype=np.int32)
    X_val = transform_features(val_raw, state).to_numpy(dtype=np.float32)
    y_val = val_raw["isFraud"].to_numpy(dtype=np.int32)
    X_test = transform_features(test_raw, state).to_numpy(dtype=np.float32)
    y_test = test_raw["isFraud"].to_numpy(dtype=np.int32)

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)
    state.save(artifacts_dir / "feature_state.json")

    # Save a small chronological test sample for ONNX parity & latency benchmarks (TC-02, NFR-01)
    np.savez_compressed(
        artifacts_dir / "test_sample.npz",
        X_test=X_test[:2000],
        y_test=y_test[:2000],
        X_background=X_train[:500],
    )

    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("paysentinel-tabular-fraud")

    env_meta = {
        "seed": args.seed,
        "dataset_file": csv_path.name,
        "dataset_sha256": dataset_hash,
        "rows_used": len(df),
        "split_strategy": args.split,
        "python_version": platform.python_version(),
        "lightgbm_version": lgb.__version__,
        "xgboost_version": xgb.__version__,
        "torch_version": torch.__version__,
    }

    results = []
    champion: Dict[str, Any] = {"val_pr_auc": -1.0}

    # 1. LightGBM
    print("\n[1/3] Tuning & training LightGBM...")
    with mlflow.start_run(run_name="lightgbm_optuna") as run:
        lgb_model, lgb_params = train_lightgbm(X_train, y_train, X_val, y_val, args.n_trials, args.seed)
        val_prob = lgb_model.predict_proba(X_val)[:, 1]
        test_prob = lgb_model.predict_proba(X_test)[:, 1]
        thr = select_threshold_at_fpr(y_val, val_prob, target_fpr=0.01)
        val_metrics = evaluate_predictions(y_val, val_prob, thr)
        test_metrics = evaluate_predictions(y_test, test_prob, thr)

        mlflow.log_params({**env_meta, **{f"hp_{k}": v for k, v in lgb_params.items()}})
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        model_path = artifacts_dir / "lightgbm_model.joblib"
        joblib.dump(lgb_model, model_path)
        mlflow.log_artifact(str(model_path), artifact_path="model")
        mlflow.log_artifact(str(artifacts_dir / "feature_state.json"), artifact_path="metadata")

        results.append({"model": "lightgbm", **test_metrics})
        if val_metrics["pr_auc"] > champion["val_pr_auc"]:
            champion = {
                "model_type": "lightgbm",
                "model_obj": lgb_model,
                "run_id": run.info.run_id,
                "val_pr_auc": val_metrics["pr_auc"],
                "test_metrics": test_metrics,
                "threshold": thr,
            }

    # 2. XGBoost
    print("[2/3] Tuning & training XGBoost...")
    with mlflow.start_run(run_name="xgboost_optuna") as run:
        xgb_model, xgb_params = train_xgboost(X_train, y_train, X_val, y_val, args.n_trials, args.seed)
        val_prob = xgb_model.predict_proba(X_val)[:, 1]
        test_prob = xgb_model.predict_proba(X_test)[:, 1]
        thr = select_threshold_at_fpr(y_val, val_prob, target_fpr=0.01)
        val_metrics = evaluate_predictions(y_val, val_prob, thr)
        test_metrics = evaluate_predictions(y_test, test_prob, thr)

        mlflow.log_params({**env_meta, **{f"hp_{k}": v for k, v in xgb_params.items()}})
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        model_path = artifacts_dir / "xgboost_model.joblib"
        joblib.dump(xgb_model, model_path)
        mlflow.log_artifact(str(model_path), artifact_path="model")
        mlflow.log_artifact(str(artifacts_dir / "feature_state.json"), artifact_path="metadata")

        results.append({"model": "xgboost", **test_metrics})
        if val_metrics["pr_auc"] > champion["val_pr_auc"]:
            champion = {
                "model_type": "xgboost",
                "model_obj": xgb_model,
                "run_id": run.info.run_id,
                "val_pr_auc": val_metrics["pr_auc"],
                "test_metrics": test_metrics,
                "threshold": thr,
            }

    # 3. PyTorch Tabular MLP (Entity Embeddings + Focal Loss)
    print("[3/3] Training PyTorch Tabular MLP (Entity Embeddings + Focal Loss)...")
    with mlflow.start_run(run_name="pytorch_tabular_mlp") as run:
        mlp_model, mlp_params = train_pytorch_mlp(
            X_train, y_train, X_val, y_val, state, args.mlp_epochs, args.seed
        )
        with torch.no_grad():
            val_prob = mlp_model(torch.from_numpy(standardize_for_mlp(X_val, state))).numpy()
            test_prob = mlp_model(torch.from_numpy(standardize_for_mlp(X_test, state))).numpy()
        thr = select_threshold_at_fpr(y_val, val_prob, target_fpr=0.01)
        val_metrics = evaluate_predictions(y_val, val_prob, thr)
        test_metrics = evaluate_predictions(y_test, test_prob, thr)

        mlflow.log_params({**env_meta, **{f"hp_{k}": v for k, v in mlp_params.items()}})
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        mlp_path = artifacts_dir / "pytorch_mlp.pt"
        torch.save(mlp_model.state_dict(), mlp_path)
        mlflow.log_artifact(str(mlp_path), artifact_path="model")
        mlflow.log_artifact(str(artifacts_dir / "feature_state.json"), artifact_path="metadata")

        results.append({"model": "pytorch_mlp", **test_metrics})
        if val_metrics["pr_auc"] > champion["val_pr_auc"]:
            champion = {
                "model_type": "pytorch_mlp",
                "model_obj": mlp_model,
                "run_id": run.info.run_id,
                "val_pr_auc": val_metrics["pr_auc"],
                "test_metrics": test_metrics,
                "threshold": thr,
            }

    # Save champion metadata locally & register in MLflow Model Registry
    champ_meta = {
        "model_name": args.model_name,
        "model_type": champion["model_type"],
        "run_id": champion["run_id"],
        "threshold_1pct_fpr": champion["threshold"],
        "feature_names": ALL_FEATURES,
        "test_metrics": champion["test_metrics"],
        "comparison_table": results,
    }
    with open(artifacts_dir / "champion_metadata.json", "w", encoding="utf-8") as f:
        json.dump(champ_meta, f, indent=2)

    if champion["model_type"] in ("lightgbm", "xgboost"):
        joblib.dump(champion["model_obj"], artifacts_dir / "champion_model.joblib")
    else:
        torch.save(champion["model_obj"].state_dict(), artifacts_dir / "champion_model.pt")

    client = MlflowClient(tracking_uri=mlflow_uri)
    model_uri = f"runs:/{champion['run_id']}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=args.model_name)
    client.set_registered_model_alias(args.model_name, "production", mv.version)
    try:
        client.transition_model_version_stage(args.model_name, mv.version, stage="Production")
    except Exception:
        pass  # MLflow 3.x uses aliases (@production) instead of deprecated stages

    print("\n=== Chronological Held-Out Test Comparison ===")
    summary_df = pd.DataFrame(results)[
        ["model", "pr_auc", "roc_auc", "recall_at_1pct_fpr", "false_decline_rate", "threshold"]
    ]
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(
        f"\n[Champion] {champion['model_type']} registered as "
        f"{args.model_name}@production (v{mv.version}, run_id={champion['run_id']})"
    )


if __name__ == "__main__":
    main()
