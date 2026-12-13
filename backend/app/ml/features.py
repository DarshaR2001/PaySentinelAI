from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

NUMERIC_FEATURES: List[str] = [
    "amount",
    "log_amount",
    "hour_of_day",
    "day_of_month",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "orig_balance_ratio",
    "orig_balance_delta",
    "dest_balance_delta",
    "is_orig_emptied",
    "is_dest_merchant",
    "orig_txn_count_1h",
    "orig_txn_count_24h",
    "dest_txn_count_1h",
    "dest_txn_count_24h",
    "orig_secs_since_last_txn",
    "dest_secs_since_last_txn",
    "amount_zscore_type",
    "orig_amount_zscore_hist",
]

CATEGORICAL_FEATURE: str = "type_id"
ALL_FEATURES: List[str] = [CATEGORICAL_FEATURE] + NUMERIC_FEATURES


@dataclass
class FeatureState:
    type_to_idx: Dict[str, int]
    type_amount_mean: Dict[str, float]
    type_amount_std: Dict[str, float]
    global_amount_mean: float
    global_amount_std: float
    numeric_mean: Dict[str, float]
    numeric_std: Dict[str, float]
    feature_names: List[str]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "FeatureState":
        with open(path, "r", encoding="utf-8") as f:
            return cls(**json.load(f))


def compute_causal_entity_features(
    entity_ids: np.ndarray,
    timestamps_sec: np.ndarray,
    amounts: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal O(N log N) rolling window computation.
    For each transaction i, inspects ONLY strictly earlier rows j (t_j <= t_i, j before i)
    belonging to the same entity, guaranteeing zero future data leakage.
    """
    n = len(timestamps_sec)
    codes, _ = pd.factorize(entity_ids, sort=False)
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    amt = np.asarray(amounts, dtype=np.float64) if amounts is not None else None

    # Primary sort: entity code, Secondary: timestamp, Tie-breaker: original row order
    order = np.lexsort((np.arange(n), ts, codes))

    count_1h = np.zeros(n, dtype=np.float32)
    count_24h = np.zeros(n, dtype=np.float32)
    secs_since_last = np.full(n, -1.0, dtype=np.float32)
    hist_zscore = np.full(n, np.nan, dtype=np.float32)

    prev_ent = -1
    left_1h = 0
    left_24h = 0
    prior_cnt = 0
    prior_sum = 0.0
    prior_sq = 0.0

    for pos in range(n):
        idx = int(order[pos])
        ent = int(codes[idx])
        t = float(ts[idx])

        if ent != prev_ent:
            prev_ent = ent
            left_1h = pos
            left_24h = pos
            prior_cnt = 0
            prior_sum = 0.0
            prior_sq = 0.0
            secs_since_last[idx] = -1.0
            count_1h[idx] = 0.0
            count_24h[idx] = 0.0
            hist_zscore[idx] = np.nan
        else:
            prev_t = float(ts[order[pos - 1]])
            secs_since_last[idx] = float(t - prev_t)

            while left_1h < pos and (t - float(ts[order[left_1h]])) > 3600.0:
                left_1h += 1
            while left_24h < pos and (t - float(ts[order[left_24h]])) > 86400.0:
                left_24h += 1

            count_1h[idx] = float(pos - left_1h)
            count_24h[idx] = float(pos - left_24h)

            if amt is not None and prior_cnt >= 2:
                mean = prior_sum / prior_cnt
                var = max((prior_sq / prior_cnt) - (mean * mean), 0.0)
                std = math.sqrt(var)
                hist_zscore[idx] = float((amt[idx] - mean) / (std + 1e-6))

        if amt is not None:
            a = float(amt[idx])
            prior_cnt += 1
            prior_sum += a
            prior_sq += a * a

    return count_1h, count_24h, secs_since_last, hist_zscore


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    time_col: str = "step",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Splits strictly on non-overlapping timestamp cutoffs so no time step crosses splits."""
    df_sorted = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
    n = len(df_sorted)
    train_cut = int(df_sorted.loc[int(n * train_frac) - 1, time_col])
    val_cut = int(df_sorted.loc[int(n * (train_frac + val_frac)) - 1, time_col])

    train_df = df_sorted[df_sorted[time_col] <= train_cut].copy()
    val_df = df_sorted[(df_sorted[time_col] > train_cut) & (df_sorted[time_col] <= val_cut)].copy()
    test_df = df_sorted[df_sorted[time_col] > val_cut].copy()

    if len(val_df) == 0 or len(test_df) == 0:
        # Fallback to strict index split if dataset has very few distinct steps
        t1 = int(n * train_frac)
        t2 = int(n * (train_frac + val_frac))
        train_df = df_sorted.iloc[:t1].copy()
        val_df = df_sorted.iloc[t1:t2].copy()
        test_df = df_sorted.iloc[t2:].copy()

    return train_df, val_df, test_df


def build_base_and_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Computes stateless and strictly causal historical signals over a time-ordered dataframe."""
    out = pd.DataFrame(index=df.index)
    ts_sec = (
        df["timestamp_sec"].to_numpy(dtype=np.float64)
        if "timestamp_sec" in df.columns
        else df["step"].to_numpy(dtype=np.float64) * 3600.0
    )
    amount = df["amount"].to_numpy(dtype=np.float64)

    orig_1h, orig_24h, orig_dt, orig_z_hist = compute_causal_entity_features(
        df["nameOrig"].to_numpy(), ts_sec, amount
    )
    dest_1h, dest_24h, dest_dt, _ = compute_causal_entity_features(
        df["nameDest"].to_numpy(), ts_sec, None
    )

    out["type"] = df["type"].astype(str)
    out["amount"] = amount.astype(np.float32)
    out["log_amount"] = np.log1p(np.maximum(amount, 0.0)).astype(np.float32)
    out["hour_of_day"] = (df["step"].to_numpy(dtype=np.int64) % 24).astype(np.float32)
    out["day_of_month"] = (df["step"].to_numpy(dtype=np.int64) // 24).astype(np.float32)

    old_orig = df["oldbalanceOrg"].to_numpy(dtype=np.float64)
    new_orig = df["newbalanceOrig"].to_numpy(dtype=np.float64)
    old_dest = df["oldbalanceDest"].to_numpy(dtype=np.float64)
    new_dest = df["newbalanceDest"].to_numpy(dtype=np.float64)

    out["oldbalanceOrg"] = old_orig.astype(np.float32)
    out["newbalanceOrig"] = new_orig.astype(np.float32)
    out["oldbalanceDest"] = old_dest.astype(np.float32)
    out["newbalanceDest"] = new_dest.astype(np.float32)
    out["orig_balance_ratio"] = (amount / (old_orig + 1.0)).astype(np.float32)
    out["orig_balance_delta"] = (old_orig - new_orig - amount).astype(np.float32)
    out["dest_balance_delta"] = (new_dest - old_dest - amount).astype(np.float32)
    out["is_orig_emptied"] = ((old_orig > 0) & (new_orig == 0)).astype(np.float32)
    out["is_dest_merchant"] = df["nameDest"].astype(str).str.startswith("M").astype(np.float32)

    out["orig_txn_count_1h"] = orig_1h
    out["orig_txn_count_24h"] = orig_24h
    out["dest_txn_count_1h"] = dest_1h
    out["dest_txn_count_24h"] = dest_24h
    out["orig_secs_since_last_txn"] = orig_dt
    out["dest_secs_since_last_txn"] = dest_dt
    out["orig_amount_zscore_hist"] = orig_z_hist
    return out


def fit_feature_state(train_feats: pd.DataFrame) -> FeatureState:
    """Fits category maps and amount/feature statistics strictly on training data (NFR-02)."""
    unique_types = sorted(train_feats["type"].unique().tolist())
    type_to_idx = {t: i for i, t in enumerate(unique_types)}

    type_amount_mean: Dict[str, float] = {}
    type_amount_std: Dict[str, float] = {}
    for t, grp in train_feats.groupby("type"):
        type_amount_mean[str(t)] = float(grp["amount"].mean())
        std_val = float(grp["amount"].std(ddof=0))
        type_amount_std[str(t)] = std_val if std_val > 1e-6 else 1.0

    global_mean = float(train_feats["amount"].mean())
    global_std = float(train_feats["amount"].std(ddof=0)) or 1.0

    temp = train_feats.copy()
    temp["amount_zscore_type"] = _compute_type_zscore(
        temp, type_amount_mean, type_amount_std, global_mean, global_std
    )
    temp["orig_amount_zscore_hist"] = temp["orig_amount_zscore_hist"].fillna(
        temp["amount_zscore_type"]
    )

    numeric_mean: Dict[str, float] = {}
    numeric_std: Dict[str, float] = {}
    for col in NUMERIC_FEATURES:
        numeric_mean[col] = float(temp[col].mean())
        s = float(temp[col].std(ddof=0))
        numeric_std[col] = s if s > 1e-6 else 1.0

    return FeatureState(
        type_to_idx=type_to_idx,
        type_amount_mean=type_amount_mean,
        type_amount_std=type_amount_std,
        global_amount_mean=global_mean,
        global_amount_std=global_std,
        numeric_mean=numeric_mean,
        numeric_std=numeric_std,
        feature_names=ALL_FEATURES,
    )


def _compute_type_zscore(
    feats: pd.DataFrame,
    type_mean: Dict[str, float],
    type_std: Dict[str, float],
    global_mean: float,
    global_std: float,
) -> pd.Series:
    means = feats["type"].map(type_mean).fillna(global_mean)
    stds = feats["type"].map(type_std).fillna(global_std)
    return ((feats["amount"] - means) / (stds + 1e-6)).astype(np.float32)


def transform_features(feats: pd.DataFrame, state: FeatureState) -> pd.DataFrame:
    """Applies training-fitted encoders and z-scores to produce the exact model matrix."""
    out = feats.copy()
    unknown_idx = len(state.type_to_idx)
    out[CATEGORICAL_FEATURE] = (
        out["type"].map(state.type_to_idx).fillna(unknown_idx).astype(np.float32)
    )
    out["amount_zscore_type"] = _compute_type_zscore(
        out,
        state.type_amount_mean,
        state.type_amount_std,
        state.global_amount_mean,
        state.global_amount_std,
    )
    out["orig_amount_zscore_hist"] = (
        out["orig_amount_zscore_hist"].fillna(out["amount_zscore_type"]).astype(np.float32)
    )
    return out[ALL_FEATURES].astype(np.float32)
