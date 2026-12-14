from __future__ import annotations

import argparse
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy.stats import ks_2samp
from sqlalchemy import create_engine, text

from backend.app.ml.features import ALL_FEATURES

MONITORED_FEATURES: List[str] = [
    "amount",
    "log_amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "orig_balance_ratio",
    "amount_zscore_type",
]


def run_evidently_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> Dict:
    """Runs Evidently AI DataDriftPreset across both 0.7+ and 0.4-0.6 APIs with KS verification."""
    evidently_engine = "ks_fallback"
    drifted_features: List[str] = []
    feature_stats: Dict[str, Dict[str, float | bool]] = {}

    try:
        try:
            from evidently import Report
            from evidently.presets import DataDriftPreset

            report = Report([DataDriftPreset()])
            snapshot = report.run(current_data=cur_df, reference_data=ref_df)
            raw_dict = snapshot.dict()
            evidently_engine = "evidently_v0.7+"
        except Exception:
            from evidently.metric_preset import DataDriftPreset
            from evidently.report import Report

            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=ref_df, current_data=cur_df)
            raw_dict = report.as_dict()
            evidently_engine = "evidently_v0.4-0.6"

        for m in raw_dict.get("metrics", []):
            res = m.get("result", {})
            if "drift_by_columns" in res:
                for col, info in res["drift_by_columns"].items():
                    is_drifted = bool(info.get("drift_detected", False))
                    feature_stats[col] = {
                        "drift_detected": is_drifted,
                        "drift_score": round(float(info.get("drift_score", 0.0)), 6),
                        "ref_mean": round(float(ref_df[col].mean()), 4),
                        "cur_mean": round(float(cur_df[col].mean()), 4),
                    }
                    if is_drifted:
                        drifted_features.append(col)
    except Exception:
        pass

    if not feature_stats:
        for col in MONITORED_FEATURES:
            stat, p_val = ks_2samp(ref_df[col].to_numpy(), cur_df[col].to_numpy())
            is_drifted = bool(p_val < 0.01 and stat > 0.15)
            feature_stats[col] = {
                "drift_detected": is_drifted,
                "ks_stat": round(float(stat), 4),
                "p_value": round(float(p_val), 6),
                "ref_mean": round(float(ref_df[col].mean()), 4),
                "cur_mean": round(float(cur_df[col].mean()), 4),
            }
            if is_drifted:
                drifted_features.append(col)

    return {
        "engine": evidently_engine,
        "monitored_features": MONITORED_FEATURES,
        "drifted_features": drifted_features,
        "drifted_feature_count": len(drifted_features),
        "feature_details": feature_stats,
    }


def evaluate_and_persist_drift(
    limit: int = 500,
    alert_min_drifted: int = 2,
    override_current_df: pd.DataFrame | None = None,
) -> Dict:
    load_dotenv()
    sync_url = os.getenv(
        "DATABASE_URL",
        "postgresql+asyncpg://paysentinel:paysentinel@localhost:5432/paysentinel",
    ).replace("postgresql+asyncpg://", "postgresql+psycopg2://")
    engine = create_engine(sync_url)

    sample = np.load(Path("artifacts/test_sample.npz"))
    ref_full = pd.DataFrame(sample["X_background"], columns=ALL_FEATURES)
    ref_df = ref_full[MONITORED_FEATURES].copy()

    now = datetime.now(timezone.utc)
    if override_current_df is not None:
        cur_df = override_current_df[MONITORED_FEATURES].copy()
        window_start, window_end = now, now
    else:
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT event_ts, feature_payload_json FROM transactions "
                    "ORDER BY event_ts DESC LIMIT :lim"
                ),
                {"lim": limit},
            ).fetchall()
        if len(rows) < 20:
            raise ValueError(f"Need at least 20 logged transactions for drift check; found {len(rows)}.")
        window_start = rows[-1][0]
        window_end = rows[0][0]
        cur_df = pd.DataFrame([r[1] for r in rows])[MONITORED_FEATURES].astype(float)

    summary = run_evidently_drift(ref_df, cur_df)
    alert_triggered = summary["drifted_feature_count"] >= alert_min_drifted
    report_id = str(uuid.uuid4())

    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO drift_reports
                (report_id, window_start, window_end, drifted_feature_count, alert_triggered, report_summary_json)
                VALUES (:rid, :ws, :we, :cnt, :alert, CAST(:summary AS jsonb))
                """
            ),
            {
                "rid": report_id,
                "ws": window_start,
                "we": window_end,
                "cnt": summary["drifted_feature_count"],
                "alert": alert_triggered,
                "summary": json.dumps(summary),
            },
        )

    return {
        "report_id": report_id,
        "drifted_feature_count": summary["drifted_feature_count"],
        "alert_triggered": alert_triggered,
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PaySentinel AI Evidently Drift Monitor")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--alert-min-drifted", type=int, default=2)
    args = parser.parse_args()

    res = evaluate_and_persist_drift(limit=args.limit, alert_min_drifted=args.alert_min_drifted)
    print(
        f"[Drift] report_id={res['report_id']} | engine={res['summary']['engine']} | "
        f"drifted={res['drifted_feature_count']} | alert_triggered={res['alert_triggered']}"
    )
    print(f"[Drift] Drifted features: {res['summary']['drifted_features']}")


if __name__ == "__main__":
    main()
