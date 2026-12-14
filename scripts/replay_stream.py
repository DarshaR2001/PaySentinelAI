from __future__ import annotations

import argparse
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="PaySentinel AI Payment Stream Replay Simulator")
    parser.add_argument("--api-url", type=str, default="http://localhost:8000/api/v1/score")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--rate", type=float, default=25.0, help="Target requests per second")
    parser.add_argument("--duration-sec", type=float, default=10.0)
    parser.add_argument("--amount-multiplier", type=float, default=1.0, help=">1.0 injects synthetic amount drift")
    args = parser.parse_args()

    csvs = sorted(args.data_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No PaySim CSV found in {args.data_dir}")

    total_target = max(int(args.rate * args.duration_sec), 1)
    df = pd.read_csv(csvs[0], nrows=max(total_target, 5000)).sample(n=total_target, random_state=42)

    latencies = []
    actions = {"APPROVE": 0, "CHALLENGE": 0, "BLOCK": 0}
    interval = 1.0 / max(args.rate, 0.1)

    with httpx.Client(timeout=10.0) as client:
        for _, row in df.iterrows():
            t0 = time.perf_counter()
            payload = {
                "account_id": str(row["nameOrig"]),
                "merchant_id": str(row["nameDest"]),
                "txn_type": str(row["type"]),
                "amount_usd": round(float(row["amount"]) * args.amount_multiplier, 2),
                "oldbalanceOrg": float(row["oldbalanceOrg"]),
                "newbalanceOrig": float(row["newbalanceOrig"]),
                "oldbalanceDest": float(row["oldbalanceDest"]),
                "newbalanceDest": float(row["newbalanceDest"]),
                "step": int(row["step"]),
                "merchant_memo": f"POS payment at {row['nameDest']}",
            }
            resp = client.post(args.api_url, json=payload)
            resp.raise_for_status()
            body = resp.json()
            latencies.append(float(body["latency_ms"]))
            actions[body["recommended_action"]] += 1

            elapsed = time.perf_counter() - t0
            if elapsed < interval:
                time.sleep(interval - elapsed)

    print(
        f"[Replay] Sent {len(latencies)} txns (mult={args.amount_multiplier}x) | "
        f"Actions: {actions} | API model p50={np.percentile(latencies, 50):.2f}ms, "
        f"p95={np.percentile(latencies, 95):.2f}ms"
    )


if __name__ == "__main__":
    main()
