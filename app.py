"""FastAPI serving layer for the Recommendation Intelligence Engine."""

from __future__ import annotations

import io
import json
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "hybrid_recommender.joblib"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"
feedback_adjustments: dict[str, dict[str, float]] = defaultdict(dict)


def load_runtime() -> None:
    app.state.engine = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    app.state.metrics = (
        json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else None
    )


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_runtime()
    yield


app = FastAPI(
    title="Recommendation Intelligence Engine",
    version="1.0.0",
    description="Hybrid ranking, cold-start discovery, feedback reranking, and evidence APIs",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


class FeedbackRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=80)
    item_id: str = Field(min_length=1, max_length=80)
    event_type: str = Field(pattern="^(like|save|purchase|not_interested)$")


def require_engine():
    engine = getattr(app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Model unavailable; run ./scripts/reproduce.sh")
    return engine


@app.get("/", include_in_schema=False)
async def dashboard() -> FileResponse:
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/api/health")
async def health() -> dict:
    ready = getattr(app.state, "engine", None) is not None
    return {
        "status": "ready" if ready else "setup_required",
        "model_loaded": ready,
        "feedback_sessions": len(feedback_adjustments),
        "version": app.version,
    }


@app.get("/api/metrics")
async def metrics() -> dict:
    payload = getattr(app.state, "metrics", None)
    if payload is None:
        raise HTTPException(status_code=503, detail="Metrics unavailable")
    return payload


@app.get("/api/users")
async def users(limit: int = Query(30, ge=1, le=200)) -> dict:
    engine = require_engine()
    counts = engine.interactions.groupby("user_id").size()
    records = []
    for user_id in engine.user_ids[:limit]:
        records.append(
            {
                "user_id": user_id,
                "interactions": int(counts.get(user_id, 0)),
                "top_categories": engine.user_categories.get(user_id, []),
            }
        )
    return {"users": records, "total": len(engine.user_ids)}


@app.get("/api/catalog")
async def catalog() -> dict:
    engine = require_engine()
    category_rows = (
        engine.items.groupby("category")
        .agg(items=("item_id", "count"), mean_price=("price", "mean"))
        .reset_index()
    )
    return {
        "items": len(engine.items),
        "categories": [
            {
                "category": row.category,
                "items": int(row.items),
                "mean_price": round(float(row.mean_price), 2),
            }
            for row in category_rows.itertuples(index=False)
        ],
    }


@app.get("/api/recommendations")
async def recommendations(
    user_id: str | None = None,
    interests: str = "",
    category: str | None = None,
    strategy: str = Query("hybrid", pattern="^(hybrid|collaborative|content|popularity)$"),
    limit: int = Query(10, ge=1, le=30),
) -> dict:
    engine = require_engine()
    interest_values = [value.strip() for value in interests.split(",") if value.strip()]
    session_key = user_id or "anonymous"
    try:
        ranked = engine.recommend(
            user_id=user_id,
            limit=limit,
            interests=interest_values,
            category=category,
            strategy=strategy,
            adjustments=feedback_adjustments.get(session_key),
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "mode": "known_user" if user_id in engine.user_to_index else "cold_start",
        "user_id": user_id,
        "interests": interest_values,
        "strategy": strategy,
        "count": len(ranked),
        "recommendations": ranked,
    }


@app.get("/api/similar/{item_id}")
async def similar(item_id: str, limit: int = Query(6, ge=1, le=20)) -> dict:
    engine = require_engine()
    try:
        result = engine.similar_items(item_id, limit=limit)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=f"Unknown item: {item_id}") from error
    return {"item_id": item_id, "similar_items": result}


@app.post("/api/feedback")
async def feedback(request: FeedbackRequest) -> dict:
    engine = require_engine()
    if request.item_id not in engine.item_to_index:
        raise HTTPException(status_code=404, detail="Unknown item")
    adjustment = {"like": 0.18, "save": 0.24, "purchase": 0.35, "not_interested": -2.0}[
        request.event_type
    ]
    feedback_adjustments[request.user_id][request.item_id] = adjustment
    return {
        "status": "accepted",
        "user_id": request.user_id,
        "item_id": request.item_id,
        "event_type": request.event_type,
        "reranking_active": True,
    }


@app.get("/api/activity")
async def activity(limit: int = Query(8, ge=1, le=30)) -> dict:
    engine = require_engine()
    joined = engine.interactions.tail(limit).merge(
        engine.items[["item_id", "title", "category"]], on="item_id", how="left"
    )
    return {
        "events": [
            {
                "user_id": str(row.user_id),
                "event_type": str(row.event_type),
                "title": str(row.title),
                "category": str(row.category),
                "timestamp": row.timestamp.isoformat(),
            }
            for row in joined.sort_values("timestamp", ascending=False).itertuples(index=False)
        ]
    }


@app.get("/api/export/recommendations")
async def export_recommendations(user_id: str = "USR-0001") -> StreamingResponse:
    engine = require_engine()
    frame = pd.DataFrame(engine.recommend(user_id, limit=20))
    buffer = io.StringIO()
    frame.drop(columns=["signals"], errors="ignore").to_csv(buffer, index=False)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="recommendations-{user_id}.csv"'},
    )
