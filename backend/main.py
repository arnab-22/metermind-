"""FastAPI application for MeterMind — Revenue Protection System."""

from __future__ import annotations

import math
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.config import settings
from backend.core.daily_engine import analyze_daily_data
from backend.core.ingestion import ingest_and_standardize
from backend.core.interval_engine import analyze_interval_data
from backend.core.ml_scoring import MODEL_VERSION, score_meters
from backend.db import AnalysisRun, ConsumerRisk, get_db, init_db
from backend.storage import read_meter_timeseries, save_parquet


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="MeterMind — Revenue Protection System API",
    version="1.0.0",
    lifespan=lifespan,
)

ALLOWED_EXTENSIONS = {".xlsx", ".xls", ".csv"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials="*" not in settings.cors_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _clean_json_value(v: Any) -> Any:
    """Convert NaN/Inf/datetime to JSON-safe primitives."""
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if isinstance(v, datetime):
        return v.isoformat()
    return v


def _clean_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: _clean_json_value(v) for k, v in row.items()} for row in records]


def _serialize_consumer(row: ConsumerRisk) -> dict[str, Any]:
    return {
        "meter_id": row.meter_id,
        "detected_mode": row.detected_mode,
        "risk_score": round(float(row.risk_score), 2),
        "risk_level": row.risk_level,
        "rule_score": round(float(row.rule_score), 2),
        "ml_score": round(float(row.ml_score), 2),
        "reason_tags": row.reason_tags,
        "metrics": row.metrics_json or {},
        "run_id": row.run_id,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "metermind-api",
        "model_version": MODEL_VERSION,
        "db_mode": "cloud_postgres" if settings.use_cloud_db else "local_sqlite",
        "storage_mode": "cloudflare_r2" if settings.use_cloud_storage else "local_parquet",
    }


@app.post("/analyze")
async def analyze_file(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    raw_filename = file.filename or "upload.xlsx"
    filename = Path(raw_filename).name[:255] or "upload.xlsx"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}.",
        )

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    try:
        detected_mode, clean_df, meta = ingest_and_standardize(raw_bytes, filename=filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if detected_mode == "interval_3phase":
        enriched_ts_df, features_df = analyze_interval_data(clean_df)
    else:
        enriched_ts_df, features_df = analyze_daily_data(clean_df)

    scored_df = score_meters(features_df, detected_mode, ts_df=clean_df)
    run_id = uuid.uuid4().hex[:12]

    try:
        storage_path = save_parquet(enriched_ts_df, run_id=run_id, mode=detected_mode)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to persist Parquet data: {exc}") from exc

    now = datetime.now(timezone.utc)
    consumers_payload: list[dict[str, Any]] = []
    high_cnt = med_cnt = low_cnt = 0

    meta_cols = {
        "meter_id",
        "detected_mode",
        "model_version",
        "risk_score",
        "risk_level",
        "rule_score",
        "ml_score",
        "reason_tags",
    }
    for row in scored_df.to_dicts():
        meter_id = str(row["meter_id"])
        risk_score = float(row["risk_score"])
        risk_level = str(row["risk_level"])
        rule_score = float(row["rule_score"])
        ml_score = float(row["ml_score"])
        reason_tags = str(row["reason_tags"])

        if risk_level == "High":
            high_cnt += 1
        elif risk_level == "Medium":
            med_cnt += 1
        else:
            low_cnt += 1

        metrics = {k: _clean_json_value(v) for k, v in row.items() if k not in meta_cols}

        existing = db.query(ConsumerRisk).filter(ConsumerRisk.meter_id == meter_id).first()
        if existing:
            existing.detected_mode = detected_mode
            existing.risk_score = risk_score
            existing.risk_level = risk_level
            existing.rule_score = rule_score
            existing.ml_score = ml_score
            existing.reason_tags = reason_tags
            existing.metrics_json = metrics
            existing.run_id = run_id
            existing.storage_path = storage_path
            existing.updated_at = now
        else:
            db.add(
                ConsumerRisk(
                    meter_id=meter_id,
                    detected_mode=detected_mode,
                    risk_score=risk_score,
                    risk_level=risk_level,
                    rule_score=rule_score,
                    ml_score=ml_score,
                    reason_tags=reason_tags,
                    metrics_json=metrics,
                    run_id=run_id,
                    storage_path=storage_path,
                    updated_at=now,
                )
            )

        consumers_payload.append(
            {
                "meter_id": meter_id,
                "detected_mode": detected_mode,
                "risk_score": round(risk_score, 2),
                "risk_level": risk_level,
                "rule_score": round(rule_score, 2),
                "ml_score": round(ml_score, 2),
                "reason_tags": reason_tags,
                "metrics": metrics,
                "run_id": run_id,
                "updated_at": now.isoformat(),
            }
        )

    db.add(
        AnalysisRun(
            run_id=run_id,
            filename=filename,
            detected_mode=detected_mode,
            meter_count=len(consumers_payload),
            high_risk_count=high_cnt,
            medium_risk_count=med_cnt,
            low_risk_count=low_cnt,
            total_rows=int(meta.get("clean_rows", clean_df.height)),
            dropped_rows=int(meta.get("dropped_rows", 0)),
            storage_path=storage_path,
            created_at=now,
        )
    )
    try:
        db.commit()
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to save analysis results: {exc}") from exc

    avg_risk = (
        round(sum(c["risk_score"] for c in consumers_payload) / len(consumers_payload), 2)
        if consumers_payload
        else 0.0
    )

    return {
        "run_id": run_id,
        "filename": filename,
        "detected_mode": detected_mode,
        "model_version": MODEL_VERSION,
        "summary_kpis": {
            "total_meters": len(consumers_payload),
            "high_risk_count": high_cnt,
            "medium_risk_count": med_cnt,
            "low_risk_count": low_cnt,
            "avg_risk_score": avg_risk,
            "clean_rows": int(meta.get("clean_rows", clean_df.height)),
            "dropped_rows": int(meta.get("dropped_rows", 0)),
            "storage_mode": "cloudflare_r2" if settings.use_cloud_storage else "local_parquet",
        },
        "consumers": consumers_payload,
    }


@app.get("/consumers")
def list_consumers(
    detected_mode: str | None = Query(default=None, description="Filter by interval_3phase or daily_energy"),
    db: Session = Depends(get_db),
):
    q = db.query(ConsumerRisk)
    if detected_mode:
        q = q.filter(ConsumerRisk.detected_mode == detected_mode)
    rows = q.order_by(desc(ConsumerRisk.risk_score), ConsumerRisk.meter_id).all()
    return {
        "count": len(rows),
        "consumers": [_serialize_consumer(r) for r in rows],
    }


@app.get("/runs")
def list_runs(db: Session = Depends(get_db)):
    rows = db.query(AnalysisRun).order_by(desc(AnalysisRun.created_at)).limit(100).all()
    return {
        "count": len(rows),
        "runs": [
            {
                "run_id": r.run_id,
                "filename": r.filename,
                "detected_mode": r.detected_mode,
                "meter_count": r.meter_count,
                "high_risk_count": r.high_risk_count,
                "medium_risk_count": r.medium_risk_count,
                "low_risk_count": r.low_risk_count,
                "total_rows": r.total_rows,
                "dropped_rows": r.dropped_rows,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ],
    }


@app.get("/consumers/{meter_id}/timeseries")
def get_consumer_timeseries(
    meter_id: str,
    db: Session = Depends(get_db),
):
    consumer = db.query(ConsumerRisk).filter(ConsumerRisk.meter_id == meter_id).first()
    if consumer is None:
        raise HTTPException(status_code=404, detail=f"Meter '{meter_id}' not found.")

    if not consumer.storage_path:
        raise HTTPException(status_code=404, detail=f"No timeseries storage found for meter '{meter_id}'.")

    try:
        ts_df = read_meter_timeseries(consumer.storage_path, meter_id=meter_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read timeseries: {exc}") from exc

    records = _clean_records(ts_df.to_dicts())
    return {
        "meter_id": consumer.meter_id,
        "detected_mode": consumer.detected_mode,
        "risk_score": round(float(consumer.risk_score), 2),
        "risk_level": consumer.risk_level,
        "reason_tags": consumer.reason_tags,
        "metrics": consumer.metrics_json or {},
        "point_count": len(records),
        "timeseries": records,
    }
