from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models import DriftReport, RiskPrediction, Transaction
from backend.app.db.session import get_db

router = APIRouter(prefix="/api/v1", tags=["scoring-and-monitoring"])


class ScoreRequest(BaseModel):
    txn_id: Optional[str] = Field(default=None, max_length=64)
    account_id: str = Field(..., min_length=1, max_length=64)
    merchant_id: str = Field(..., min_length=1, max_length=64)
    txn_type: Literal["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
    amount_usd: float = Field(..., ge=0.0, le=1e9)
    oldbalanceOrg: float = Field(..., ge=0.0)
    newbalanceOrig: float = Field(..., ge=0.0)
    oldbalanceDest: float = Field(..., ge=0.0)
    newbalanceDest: float = Field(..., ge=0.0)
    step: int = Field(default=1, ge=1)
    merchant_memo: str = Field(default="", max_length=500)


class ShapReason(BaseModel):
    feature: str
    feature_value: float
    shap_impact: float
    direction: Literal["increases_risk", "decreases_risk"]


class ScoreResponse(BaseModel):
    txn_id: str
    fraud_probability: float
    recommended_action: Literal["APPROVE", "CHALLENGE", "BLOCK"]
    model_version: str
    latency_ms: float
    top_5_shap_reasons: List[ShapReason]


@router.post("/score", response_model=ScoreResponse)
async def score_transaction(
    payload: ScoreRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> ScoreResponse:
    scorer = request.app.state.scorer
    txn_id = payload.txn_id or str(uuid.uuid4())
    result = scorer.score(payload.model_dump())

    now = datetime.now(timezone.utc)
    txn = Transaction(
        txn_id=txn_id,
        account_id=payload.account_id,
        amount_usd=payload.amount_usd,
        merchant_id=payload.merchant_id,
        merchant_memo=payload.merchant_memo,
        event_ts=now,
        feature_payload_json=result["feature_payload"],
    )
    pred = RiskPrediction(
        txn_id=txn_id,
        model_version=result["model_version"],
        fraud_prob=result["fraud_prob"],
        decision=result["action"],
        shap_top5_json=result["shap_top5"],
        latency_ms=result["latency_ms"],
        created_at=now,
    )
    db.add(txn)
    await db.flush()
    db.add(pred)
    await db.commit()

    return ScoreResponse(
        txn_id=txn_id,
        fraud_probability=result["fraud_prob"],
        recommended_action=result["action"],
        model_version=result["model_version"],
        latency_ms=result["latency_ms"],
        top_5_shap_reasons=result["shap_top5"],
    )


@router.get("/predictions/recent")
async def list_recent_predictions(limit: int = 25, db: AsyncSession = Depends(get_db)):
    stmt = (
        select(RiskPrediction, Transaction)
        .join(Transaction, RiskPrediction.txn_id == Transaction.txn_id)
        .order_by(desc(RiskPrediction.created_at))
        .limit(min(limit, 200))
    )
    rows = (await db.execute(stmt)).all()
    return [
        {
            "txn_id": p.txn_id,
            "account_id": t.account_id,
            "merchant_id": t.merchant_id,
            "amount_usd": t.amount_usd,
            "fraud_probability": p.fraud_prob,
            "decision": p.decision,
            "model_version": p.model_version,
            "latency_ms": p.latency_ms,
            "shap_top5": p.shap_top5_json,
            "created_at": p.created_at.isoformat(),
        }
        for p, t in rows
    ]


@router.get("/drift/latest")
async def get_latest_drift_report(db: AsyncSession = Depends(get_db)):
    stmt = select(DriftReport).order_by(desc(DriftReport.window_end)).limit(1)
    report = (await db.execute(stmt)).scalar_one_or_none()
    if report is None:
        return {"status": "no_reports_yet"}
    return {
        "report_id": report.report_id,
        "window_start": report.window_start.isoformat(),
        "window_end": report.window_end.isoformat(),
        "drifted_feature_count": report.drifted_feature_count,
        "alert_triggered": report.alert_triggered,
        "summary": report.report_summary_json,
    }
