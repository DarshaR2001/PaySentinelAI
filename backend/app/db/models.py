from __future__ import annotations

import uuid
from datetime import date, datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import Boolean, Date, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Transaction(Base):
    __tablename__ = "transactions"

    txn_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: str(uuid.uuid4()))
    account_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    amount_usd: Mapped[float] = mapped_column(Float, nullable=False)
    merchant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    merchant_memo: Mapped[str] = mapped_column(Text, default="", nullable=False)
    event_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    feature_payload_json: Mapped[dict] = mapped_column(JSONB, nullable=False)


class RiskPrediction(Base):
    __tablename__ = "risk_predictions"

    pred_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: str(uuid.uuid4()))
    txn_id: Mapped[str] = mapped_column(ForeignKey("transactions.txn_id", ondelete="CASCADE"), index=True)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    fraud_prob: Mapped[float] = mapped_column(Float, nullable=False)
    decision: Mapped[str] = mapped_column(String(16), nullable=False)  # APPROVE, CHALLENGE, BLOCK
    shap_top5_json: Mapped[list] = mapped_column(JSONB, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class PolicyDocument(Base):
    __tablename__ = "policy_documents"

    chunk_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: str(uuid.uuid4()))
    policy_code: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(256), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(384), nullable=False)
    effective_date: Mapped[date] = mapped_column(Date, nullable=False)


class InvestigationCase(Base):
    __tablename__ = "investigation_cases"

    case_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: str(uuid.uuid4()))
    txn_id: Mapped[str] = mapped_column(ForeignKey("transactions.txn_id", ondelete="CASCADE"), index=True)
    thread_id: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="OPEN", nullable=False)  # OPEN, AWAITING_HUMAN, RESOLVED
    model_backend: Mapped[str] = mapped_column(String(64), nullable=False)
    triage_json: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)
    tool_trace_json: Mapped[list] = mapped_column(JSONB, default=list, nullable=False)
    token_cost_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AnalystDecision(Base):
    __tablename__ = "analyst_decisions"

    decision_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: str(uuid.uuid4()))
    case_id: Mapped[str] = mapped_column(ForeignKey("investigation_cases.case_id", ondelete="CASCADE"), index=True)
    analyst_id: Mapped[str] = mapped_column(String(64), nullable=False)
    resolution: Mapped[str] = mapped_column(String(32), nullable=False)  # APPROVE_REFUND, DENY_DISPUTE, ESCALATE
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    decided_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class DriftReport(Base):
    __tablename__ = "drift_reports"

    report_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: str(uuid.uuid4()))
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    window_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    drifted_feature_count: Mapped[int] = mapped_column(Integer, nullable=False)
    alert_triggered: Mapped[bool] = mapped_column(Boolean, nullable=False)
    report_summary_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
