from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.score import router as score_router
from backend.app.db.session import engine
from backend.app.ml.scorer import FraudScorer


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.scorer = FraudScorer("artifacts")
    yield
    await engine.dispose()


app = FastAPI(
    title="PaySentinel AI",
    description="Real-Time Payment Fraud Scoring & Agentic Dispute Investigation Engine",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(score_router)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_version": app.state.scorer.model_version,
    }
