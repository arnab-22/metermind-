"""FastAPI application for MeterMind — Revenue Protection System."""

from __future__ import annotations

import gc
import hmac
import json
import logging
import math
import os
import tempfile
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import desc
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from backend.config import settings
from backend.core.daily_engine import analyze_daily_data
from backend.core.ingestion import (
    compute_header_signature,
    load_dataframe,
    run_smart_ingestion,
)
from backend.core.interval_engine import analyze_interval_data
from backend.core.ml_scoring import (
    EXPECTED_FEATURE_COLS,
    get_interval_model_info,
    get_model_version,
    score_meters,
)
from backend.db import (
    AnalysisRun,
    ConsumerRisk,
    MappingProfile,
    MeterFeatureSnapshot,
    MeterTicketFeedback,
    SessionLocal,
    get_db,
    init_db,
)
from backend.retrain import (
    ModelConflictError,
    delete_model_version,
    get_feedback_status,
    get_model_history,
    restore_active_models_from_db,
    retrain_available_models,
    rollback_model,
)
from backend.storage import read_meter_timeseries, save_parquet

logger = logging.getLogger(__name__)


def _configured_api_key() -> str:
    return os.getenv("METERMIND_API_KEY", "").strip()


def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    expected = _configured_api_key()
    if not expected:
        return
    provided = (x_api_key or "").strip()
    if not provided:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")
    if not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    if not _configured_api_key():
        logger.warning("METERMIND_API_KEY is not set; mutating endpoints are unauthenticated.")
    db = SessionLocal()
    try:
        restore_active_models_from_db(db)
    except Exception as exc:
        logger.warning("Startup model restore skipped due to error: %s", exc)
    finally:
        db.close()
    yield


app = FastAPI(
    title="MeterMind — Revenue Protection System API",
    version="1.0.0",
    lifespan=lifespan,
)

ALLOWED_EXTENSIONS = {".xlsx", ".xls", ".csv"}
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB


def _max_upload_bytes() -> int:
    raw = os.getenv("METERMIND_MAX_UPLOAD_MB", "").strip()
    if raw:
        try:
            mb = float(raw)
            if mb > 0:
                return int(mb * 1024 * 1024)
        except ValueError:
            pass
    return int(settings.max_upload_mb * 1024 * 1024)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials="*" not in settings.cors_origins,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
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
    daily_ver = get_model_version()
    interval_ver = get_interval_model_info().get("model_version") or "base_interval_v1"
    return {
        "status": "ok",
        "service": "metermind-api",
        "model_version": daily_ver,
        "active_models": {
            "daily_energy": daily_ver,
            "interval_3phase": interval_ver,
        },
        "db_mode": "cloud_postgres" if settings.use_cloud_db else "local_sqlite",
        "storage_mode": settings.storage_backend_label,
    }


@app.post("/analyze", dependencies=[Depends(require_api_key)])
async def analyze_file(
    file: UploadFile = File(...),
    column_mapping: str | None = Form(default=None),
    save_profile: bool = Form(default=True),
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

    max_bytes = _max_upload_bytes()
    max_mb_label = max_bytes / (1024 * 1024)
    tmp_path: Path | None = None
    total_written = 0

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp_file:
            tmp_path = Path(tmp_file.name)
            while True:
                chunk = await file.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > max_bytes:
                    tmp_file.close()
                    tmp_path.unlink(missing_ok=True)
                    tmp_path = None
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds the {max_mb_label:g} MB upload limit.",
                    )
                tmp_file.write(chunk)

        if total_written == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        override_map: dict[str, str] | None = None
        if column_mapping:
            try:
                parsed = json.loads(column_mapping)
                if not isinstance(parsed, dict):
                    raise ValueError("column_mapping must be a JSON object.")
                override_map = {str(k): str(v) for k, v in parsed.items() if v}
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid column_mapping JSON: {exc}") from exc

        # Look up saved vendor mapping profile by SHA-256 header signature
        saved_map: dict[str, str] | None = None
        try:
            preview_df = await run_in_threadpool(load_dataframe, tmp_path, filename=filename)
            file_headers = set(preview_df.columns)
            header_sig = compute_header_signature(list(preview_df.columns))
            del preview_df

            # Validate explicit user-submitted column_mapping before running ingestion or saving
            if override_map is not None:
                missing_req = [req for req in ("meter_id", "timestamp") if req not in override_map]
                if missing_req:
                    raise HTTPException(
                        status_code=400,
                        detail=f"column_mapping is missing required field(s): {', '.join(missing_req)}.",
                    )
                unknown_raw = [raw for raw in override_map.values() if raw not in file_headers]
                if unknown_raw:
                    raise HTTPException(
                        status_code=400,
                        detail=f"column_mapping references column(s) not found in file: {', '.join(unknown_raw)}.",
                    )
                seen_targets: set[str] = set()
                dup_targets: list[str] = []
                for raw in override_map.values():
                    if raw in seen_targets:
                        dup_targets.append(raw)
                    seen_targets.add(raw)
                if dup_targets:
                    raise HTTPException(
                        status_code=400,
                        detail=f"column_mapping maps raw column(s) to multiple canonical fields: {', '.join(dup_targets)}.",
                    )

            if override_map is None:
                prof = (
                    db.query(MappingProfile)
                    .filter(MappingProfile.header_signature == header_sig)
                    .first()
                )
                if prof and prof.mapping_json:
                    saved_map = json.loads(prof.mapping_json)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            ingestion = await run_in_threadpool(
                run_smart_ingestion,
                tmp_path,
                filename=filename,
                saved_mapping=saved_map,
                override_mapping=override_map,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
            gc.collect()

    ingestion_report = ingestion["ingestion_report"]
    if ingestion["status"] == "reject":
        return JSONResponse(
            status_code=400,
            content={
                "detail": ingestion.get("reason", "File rejected by ingestion gatekeeper."),
                "ingestion_report": ingestion_report,
            },
        )

    if ingestion["status"] == "needs_mapping":
        return {
            "status": "needs_mapping",
            "header_signature": ingestion["header_signature"],
            "headers": ingestion["headers"],
            "suggested_mapping": ingestion["suggested_mapping"],
            "sample_rows": ingestion["sample_rows"],
            "ingestion_report": ingestion_report,
        }

    # Save confirmed mapping profile for future uploads with matching header signature
    if override_map and save_profile:
        now_prof = datetime.now(timezone.utc)
        existing_prof = (
            db.query(MappingProfile)
            .filter(MappingProfile.header_signature == ingestion_report["header_signature"])
            .first()
        )
        if existing_prof:
            existing_prof.mapping_json = json.dumps(override_map)
            existing_prof.updated_at = now_prof
        else:
            db.add(
                MappingProfile(
                    header_signature=ingestion_report["header_signature"],
                    profile_name=filename[:120],
                    mapping_json=json.dumps(override_map),
                    created_at=now_prof,
                    updated_at=now_prof,
                )
            )
        try:
            db.commit()
        except Exception:
            db.rollback()

    detected_mode = ingestion["mode"]
    clean_df = ingestion["df"]
    meta = ingestion["meta"]

    if detected_mode == "interval_3phase":
        enriched_ts_df, features_df = analyze_interval_data(
            clean_df, interval_minutes=meta.get("interval_minutes")
        )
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

        # Persist exact feature snapshot for closed-loop retraining
        if detected_mode == "daily_energy":
            snapshot_features = {col: metrics.get(col, 0.0) for col in EXPECTED_FEATURE_COLS}
        else:
            snapshot_features = dict(metrics)

        db.add(
            MeterFeatureSnapshot(
                run_id=run_id,
                meter_id=meter_id,
                detected_mode=detected_mode,
                features_json=snapshot_features,
                created_at=now,
            )
        )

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

    clean_rows_count = int(meta.get("clean_rows", clean_df.height))
    dropped_rows_count = int(meta.get("dropped_rows", 0))
    run_record = AnalysisRun(
        run_id=run_id,
        filename=filename,
        detected_mode=detected_mode,
        meter_count=len(consumers_payload),
        high_risk_count=high_cnt,
        medium_risk_count=med_cnt,
        low_risk_count=low_cnt,
        total_rows=clean_rows_count,
        dropped_rows=dropped_rows_count,
        storage_path=storage_path,
        created_at=now,
    )
    db.add(run_record)
    try:
        db.commit()
        db.refresh(run_record)
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to save analysis results: {exc}") from exc

    # Explicitly release large DataFrames for low-RAM containers (Render 512 MB tier)
    del clean_df, enriched_ts_df, features_df, scored_df, ingestion
    gc.collect()

    avg_risk = (
        round(sum(c["risk_score"] for c in consumers_payload) / len(consumers_payload), 2)
        if consumers_payload
        else 0.0
    )

    return {
        "status": "accept",
        "batch_id": _format_batch_id(run_record),
        "run_id": run_id,
        "filename": filename,
        "detected_mode": detected_mode,
        "model_version": get_model_version(),
        "ingestion_report": ingestion_report,
        "summary_kpis": {
            "total_meters": len(consumers_payload),
            "high_risk_count": high_cnt,
            "medium_risk_count": med_cnt,
            "low_risk_count": low_cnt,
            "avg_risk_score": avg_risk,
            "clean_rows": clean_rows_count,
            "dropped_rows": dropped_rows_count,
            "storage_mode": settings.storage_backend_label,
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


def _format_batch_id(run: AnalysisRun) -> str:
    year = run.created_at.year if run.created_at else datetime.now(timezone.utc).year
    return f"BATCH-{year}-{int(run.id):03d}"


def _next_ticket_id(db: Session) -> str:
    existing = (
        db.query(MeterTicketFeedback.ticket_id)
        .filter(MeterTicketFeedback.ticket_id.is_not(None))
        .all()
    )
    max_num = 1000
    for (tid,) in existing:
        if tid and tid.startswith("TK-"):
            suffix = tid[3:]
            if suffix.isdigit():
                max_num = max(max_num, int(suffix))
    return f"TK-{max_num + 1}"


VALID_INSPECTION_STATUSES = {"Pending", "Dispatched", "Completed"}
VALID_FEEDBACK_LABELS = {"Booked as Theft", "False Positive", ""}


class TicketUpdateRequest(BaseModel):
    meter_id: str = Field(..., min_length=1, max_length=128)
    raise_ticket: bool = False
    inspection_status: str | None = None
    feedback_label: str | None = None
    notes: str | None = None


@app.get("/runs")
def list_runs(db: Session = Depends(get_db)):
    rows = db.query(AnalysisRun).order_by(desc(AnalysisRun.created_at)).limit(100).all()
    return {
        "count": len(rows),
        "runs": [
            {
                "batch_id": _format_batch_id(r),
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


@app.get("/runs/{run_id}")
def get_run_report(run_id: str, db: Session = Depends(get_db)):
    run = db.query(AnalysisRun).filter(AnalysisRun.run_id == run_id).first()
    if run is None:
        raise HTTPException(status_code=404, detail=f"Batch run '{run_id}' not found.")

    consumers = (
        db.query(ConsumerRisk)
        .filter(ConsumerRisk.run_id == run_id)
        .order_by(desc(ConsumerRisk.risk_score), ConsumerRisk.meter_id)
        .all()
    )
    return {
        "batch_id": _format_batch_id(run),
        "run_id": run.run_id,
        "filename": run.filename,
        "detected_mode": run.detected_mode,
        "meter_count": run.meter_count,
        "high_risk_count": run.high_risk_count,
        "medium_risk_count": run.medium_risk_count,
        "low_risk_count": run.low_risk_count,
        "total_rows": run.total_rows,
        "dropped_rows": run.dropped_rows,
        "created_at": run.created_at.isoformat() if run.created_at else None,
        "consumers": [_serialize_consumer(c) for c in consumers],
    }


@app.get("/tickets")
def list_tickets(
    meter_id: str | None = Query(default=None, description="Optional case-insensitive Meter ID search across all analyzed meters"),
    db: Session = Depends(get_db),
):
    """Return high-risk meters (or all meters matching meter_id search) merged with ticket/feedback state."""
    all_ticket_rows = db.query(MeterTicketFeedback).all()
    ticket_rows = {t.meter_id: t for t in all_ticket_rows}

    search_query = (meter_id or "").strip()
    if search_query:
        matched_consumers = (
            db.query(ConsumerRisk)
            .filter(ConsumerRisk.meter_id.ilike(f"%{search_query}%"))
            .order_by(desc(ConsumerRisk.risk_score), ConsumerRisk.meter_id)
            .all()
        )
        include_extra_tickets = False
    else:
        matched_consumers = (
            db.query(ConsumerRisk)
            .filter(ConsumerRisk.risk_score >= 70.0)
            .order_by(desc(ConsumerRisk.risk_score), ConsumerRisk.meter_id)
            .all()
        )
        include_extra_tickets = True

    seen_ids = set()
    items: list[dict[str, Any]] = []
    for c in matched_consumers:
        seen_ids.add(c.meter_id)
        t = ticket_rows.get(c.meter_id)
        items.append(
            {
                "meter_id": c.meter_id,
                "run_id": c.run_id,
                "detected_mode": c.detected_mode,
                "risk_score": round(float(c.risk_score), 2),
                "risk_level": c.risk_level,
                "reason_tags": c.reason_tags,
                "ticket_id": t.ticket_id if t else None,
                "inspection_status": t.inspection_status if t else "Pending",
                "feedback_label": t.feedback_label if t else None,
                "notes": t.notes if t else "",
                "updated_at": t.updated_at.isoformat() if (t and t.updated_at) else None,
            }
        )

    # Include any ticket/feedback row not already in the list (or matching search)
    for mid, t in ticket_rows.items():
        if mid in seen_ids:
            continue
        if search_query and search_query.lower() not in mid.lower():
            continue
        if not include_extra_tickets and not search_query:
            continue
        items.append(
            {
                "meter_id": t.meter_id,
                "run_id": t.run_id,
                "detected_mode": None,
                "risk_score": round(float(t.risk_score), 2),
                "risk_level": "High" if t.risk_score > 70 else ("Medium" if t.risk_score >= 40 else "Low"),
                "reason_tags": "",
                "ticket_id": t.ticket_id,
                "inspection_status": t.inspection_status,
                "feedback_label": t.feedback_label,
                "notes": t.notes,
                "updated_at": t.updated_at.isoformat() if t.updated_at else None,
            }
        )

    items.sort(key=lambda x: (-x["risk_score"], x["meter_id"]))

    # Summary KPIs reflect all persisted tickets globally
    unresolved_tickets = sum(
        1 for t in all_ticket_rows if t.ticket_id and t.inspection_status != "Completed"
    )
    theft_confirmed = sum(1 for t in all_ticket_rows if t.feedback_label == "Booked as Theft")
    false_positives = sum(1 for t in all_ticket_rows if t.feedback_label == "False Positive")

    return {
        "count": len(items),
        "search_query": search_query or None,
        "summary": {
            "unresolved_tickets": unresolved_tickets,
            "theft_confirmed": theft_confirmed,
            "false_positives": false_positives,
        },
        "tickets": items,
    }


@app.post("/tickets/update", dependencies=[Depends(require_api_key)])
def update_ticket(payload: TicketUpdateRequest, db: Session = Depends(get_db)):
    """Raise a ticket, update inspection status, or log field feedback for a meter."""
    if payload.inspection_status is not None and payload.inspection_status not in VALID_INSPECTION_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid inspection_status. Allowed: {sorted(VALID_INSPECTION_STATUSES)}",
        )
    if payload.feedback_label is not None and payload.feedback_label not in VALID_FEEDBACK_LABELS:
        raise HTTPException(
            status_code=400,
            detail="Invalid feedback_label. Allowed: 'Booked as Theft', 'False Positive', or empty.",
        )

    consumer = db.query(ConsumerRisk).filter(ConsumerRisk.meter_id == payload.meter_id).first()
    ticket = db.query(MeterTicketFeedback).filter(MeterTicketFeedback.meter_id == payload.meter_id).first()

    if consumer is None and ticket is None:
        raise HTTPException(status_code=404, detail=f"Meter '{payload.meter_id}' not found.")

    now = datetime.now(timezone.utc)
    if ticket is None:
        ticket = MeterTicketFeedback(
            meter_id=payload.meter_id,
            run_id=consumer.run_id if consumer else "",
            risk_score=float(consumer.risk_score) if consumer else 0.0,
            inspection_status="Pending",
            notes="",
            updated_at=now,
        )
        db.add(ticket)
    elif consumer is not None:
        ticket.run_id = consumer.run_id
        ticket.risk_score = float(consumer.risk_score)

    if payload.raise_ticket and not ticket.ticket_id:
        ticket.ticket_id = _next_ticket_id(db)

    if payload.inspection_status is not None:
        ticket.inspection_status = payload.inspection_status

    if payload.feedback_label is not None:
        ticket.feedback_label = payload.feedback_label or None

    if payload.notes is not None:
        ticket.notes = payload.notes[:2000]

    ticket.updated_at = now
    try:
        db.commit()
        db.refresh(ticket)
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to update ticket: {exc}") from exc

    return {
        "meter_id": ticket.meter_id,
        "run_id": ticket.run_id,
        "risk_score": round(float(ticket.risk_score), 2),
        "ticket_id": ticket.ticket_id,
        "inspection_status": ticket.inspection_status,
        "feedback_label": ticket.feedback_label,
        "notes": ticket.notes,
        "updated_at": ticket.updated_at.isoformat() if ticket.updated_at else None,
    }


@app.get("/model/feedback-status")
def model_feedback_status(db: Session = Depends(get_db)):
    """Return active model version and readiness of verified field feedback."""
    return get_feedback_status(db)


@app.post("/model/retrain", dependencies=[Depends(require_api_key)])
def trigger_model_retrain(db: Session = Depends(get_db)):
    """Retrain daily_energy and/or interval_3phase models with verified feedback and hot-reload."""
    try:
        return retrain_available_models(db)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model retraining failed: {exc}") from exc


class ModelRollbackRequest(BaseModel):
    model_mode: str = Field(..., description="'daily_energy' or 'interval_3phase'")
    version: str = Field(..., min_length=1, max_length=64)


@app.get("/model/history")
def model_history(db: Session = Depends(get_db)):
    """Return saved model version history across daily_energy and interval_3phase."""
    return get_model_history(db)


@app.post("/model/rollback", dependencies=[Depends(require_api_key)])
def trigger_model_rollback(payload: ModelRollbackRequest, db: Session = Depends(get_db)):
    """Switch/activate between original baseline models and any retained retrained version."""
    try:
        return rollback_model(db, payload.model_mode, payload.version)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model rollback failed: {exc}") from exc


@app.delete("/model/{model_mode}/{version}", dependencies=[Depends(require_api_key)])
def remove_model_version(model_mode: str, version: str, db: Session = Depends(get_db)):
    """Delete an inactive, non-original faulty model from DB, B2, and local cache."""
    try:
        return delete_model_version(db, model_mode, version)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ModelConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model deletion failed: {exc}") from exc


@app.get("/ingestion/profiles")
def list_mapping_profiles(db: Session = Depends(get_db)):
    """List saved vendor column mapping profiles."""
    rows = db.query(MappingProfile).order_by(desc(MappingProfile.updated_at)).all()
    return {
        "count": len(rows),
        "profiles": [
            {
                "id": p.id,
                "header_signature": p.header_signature,
                "profile_name": p.profile_name,
                "mapping": json.loads(p.mapping_json) if p.mapping_json else {},
                "created_at": p.created_at.isoformat() if p.created_at else None,
                "updated_at": p.updated_at.isoformat() if p.updated_at else None,
            }
            for p in rows
        ],
    }


@app.delete("/ingestion/profiles/{profile_id}", dependencies=[Depends(require_api_key)])
def delete_mapping_profile(profile_id: int, db: Session = Depends(get_db)):
    """Delete a saved column mapping profile."""
    prof = db.query(MappingProfile).filter(MappingProfile.id == profile_id).first()
    if prof is None:
        raise HTTPException(status_code=404, detail=f"Mapping profile {profile_id} not found.")
    db.delete(prof)
    try:
        db.commit()
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to delete profile: {exc}") from exc
    return {"deleted": True, "id": profile_id}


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
