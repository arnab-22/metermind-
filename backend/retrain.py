"""Real-data-only cumulative retraining engine with asymmetric gates, retention & protected deletion."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.config import settings
from backend.core.ml_scoring import (
    EXPECTED_FEATURE_COLS,
    INTERVAL_FEATURE_COLS,
    MODEL_ARTIFACT_PATH,
    clear_interval_model,
    get_active_model_info,
    get_interval_model_info,
    reload_active_model,
    reload_interval_model,
)
from backend.db import (
    MeterFeatureSnapshot,
    MeterTicketFeedback,
    ModelArtifact,
    ModelTrainingRun,
)
from backend.storage import (
    delete_model_object,
    download_model_bytes,
    upload_model_bytes,
)

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent / "models"
# Confirmed REAL 30-meter dataset (20 OK from ok meters data.xlsx + 10 suspect from suspect meter data.xlsx)
BASE_DAILY_SEED_PATH = MODELS_DIR / "base_training_features.json"

BASE_DAILY_VERSION = "supervised_v1"
BASE_INTERVAL_VERSION = "base_interval_v1"
PROTECTED_ORIGINAL_VERSIONS = {
    ("daily_energy", BASE_DAILY_VERSION),
    ("interval_3phase", BASE_INTERVAL_VERSION),
}

FEEDBACK_LABEL_MAP = {
    "Booked as Theft": 1,
    "Confirmed Theft": 1,
    "False Positive": 0,
}

# Guardrail thresholds to prevent deploying regressed models
MIN_COMBINED_ACCURACY = 0.70
MIN_COMBINED_RECALL = 0.70
MIN_BASE_OK_ACCURACY = 0.75


class ModelConflictError(Exception):
    """Raised when attempting to delete a currently active model."""


def _retrain_thresholds() -> tuple[int, int]:
    """Return (min_false_positives, min_theft) reading env overrides dynamically."""
    fp_raw = os.getenv("METERMIND_MIN_RETRAIN_FALSE_POSITIVES", "").strip()
    th_raw = os.getenv("METERMIND_MIN_RETRAIN_THEFT", "").strip()
    min_fp = int(fp_raw) if fp_raw.isdigit() else int(settings.min_retrain_false_positives)
    min_th = int(th_raw) if th_raw.isdigit() else int(settings.min_retrain_theft)
    return max(0, min_fp), max(0, min_th)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_safe_version(version: str) -> str:
    clean = (version or "").strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean or "\x00" in clean:
        raise ValueError(f"Invalid model version identifier: '{version}'.")
    return clean


def _safe_finite_float(val: Any) -> float:
    if val is None:
        return 0.0
    try:
        num = float(val)
    except (TypeError, ValueError):
        return 0.0
    return num if math.isfinite(num) else 0.0


def _load_real_daily_base() -> tuple[np.ndarray, np.ndarray]:
    """Load confirmed real 30-meter base feature matrix for daily_energy only."""
    if not BASE_DAILY_SEED_PATH.exists():
        raise FileNotFoundError(f"Real daily base training dataset not found at '{BASE_DAILY_SEED_PATH}'.")
    data = json.loads(BASE_DAILY_SEED_PATH.read_text(encoding="utf-8"))
    if list(data.get("feature_cols", [])) != EXPECTED_FEATURE_COLS:
        raise RuntimeError(
            f"Base seed feature mismatch in '{BASE_DAILY_SEED_PATH}': "
            f"expected {EXPECTED_FEATURE_COLS}, got {data.get('feature_cols')}"
        )
    X_base = np.asarray(data["X"], dtype=float)
    y_base = np.asarray(data["y"], dtype=int)
    X_base = np.nan_to_num(X_base, nan=0.0, posinf=0.0, neginf=0.0)
    return X_base, y_base


def seed_original_models(db: Session) -> None:
    """Idempotently seed bundled original baseline models with is_original=True."""
    now = datetime.now(timezone.utc)

    # Daily baseline (supervised_v1)
    daily_orig = (
        db.query(ModelArtifact)
        .filter(
            ModelArtifact.model_mode == "daily_energy",
            ModelArtifact.version == BASE_DAILY_VERSION,
        )
        .first()
    )
    if daily_orig is None:
        has_active_daily = (
            db.query(ModelArtifact)
            .filter(ModelArtifact.model_mode == "daily_energy", ModelArtifact.is_active.is_(True))
            .first()
            is not None
        )
        checksum = (
            _sha256_bytes(MODEL_ARTIFACT_PATH.read_bytes())
            if MODEL_ARTIFACT_PATH.exists()
            else "0" * 64
        )
        db.add(
            ModelArtifact(
                model_mode="daily_energy",
                version=BASE_DAILY_VERSION,
                storage_backend="bundled",
                storage_key=str(MODEL_ARTIFACT_PATH.resolve()),
                sha256=checksum,
                is_active=not has_active_daily,
                is_original=True,
                metrics_json=json.dumps({"note": "Bundled real-data base v1 model", "base_rows": 30}),
                created_at=now,
            )
        )
    elif not daily_orig.is_original:
        daily_orig.is_original = True

    # Interval baseline (base_interval_v1 — rules + daily rollup fallback)
    int_orig = (
        db.query(ModelArtifact)
        .filter(
            ModelArtifact.model_mode == "interval_3phase",
            ModelArtifact.version == BASE_INTERVAL_VERSION,
        )
        .first()
    )
    if int_orig is None:
        has_active_int = (
            db.query(ModelArtifact)
            .filter(ModelArtifact.model_mode == "interval_3phase", ModelArtifact.is_active.is_(True))
            .first()
            is not None
        )
        db.add(
            ModelArtifact(
                model_mode="interval_3phase",
                version=BASE_INTERVAL_VERSION,
                storage_backend="bundled",
                storage_key="bundled:base_interval_v1",
                sha256="0" * 64,
                is_active=not has_active_int,
                is_original=True,
                metrics_json=json.dumps({"note": "Bundled rules + daily rollup fallback"}),
                created_at=now,
            )
        )
    elif not int_orig.is_original:
        int_orig.is_original = True

    try:
        db.commit()
    except Exception:
        db.rollback()
        raise


def _collect_verified_feedback_deduped(
    db: Session,
    detected_mode: str,
    expected_cols: list[str],
) -> tuple[list[list[float]], list[int], int, int, int]:
    """Join verified feedback labels with snapshots, deduplicating by (meter_id, mode, run_id).

    Returns (X_fb, y_fb, theft_count, fp_count, deduplicated_count).
    """
    feedback_rows = (
        db.query(MeterTicketFeedback)
        .filter(MeterTicketFeedback.feedback_label.in_(list(FEEDBACK_LABEL_MAP.keys())))
        .order_by(desc(MeterTicketFeedback.updated_at), desc(MeterTicketFeedback.id))
        .all()
    )

    seen_keys: set[tuple[str, str, str]] = set()
    deduplicated_count = 0
    X_fb: list[list[float]] = []
    y_fb: list[int] = []
    theft_count = 0
    fp_count = 0

    for row in feedback_rows:
        label = FEEDBACK_LABEL_MAP.get(row.feedback_label or "")
        if label is None:
            continue

        snap = (
            db.query(MeterFeatureSnapshot)
            .filter(
                MeterFeatureSnapshot.meter_id == row.meter_id,
                MeterFeatureSnapshot.run_id == row.run_id,
                MeterFeatureSnapshot.detected_mode == detected_mode,
            )
            .order_by(desc(MeterFeatureSnapshot.created_at))
            .first()
        )
        if snap is None:
            snap = (
                db.query(MeterFeatureSnapshot)
                .filter(
                    MeterFeatureSnapshot.meter_id == row.meter_id,
                    MeterFeatureSnapshot.detected_mode == detected_mode,
                )
                .order_by(desc(MeterFeatureSnapshot.created_at))
                .first()
            )
        if snap is None or not snap.features_json:
            continue

        feats = snap.features_json
        if not all(col in feats for col in expected_cols):
            continue

        dedup_key = (str(row.meter_id).strip().upper(), detected_mode, str(snap.run_id or row.run_id or "").strip())
        if dedup_key in seen_keys:
            deduplicated_count += 1
            continue
        seen_keys.add(dedup_key)

        vec = [_safe_finite_float(feats.get(col)) for col in expected_cols]
        X_fb.append(vec)
        y_fb.append(label)
        if label == 1:
            theft_count += 1
        else:
            fp_count += 1

    return X_fb, y_fb, theft_count, fp_count, deduplicated_count


def _diagnose_unmatched_feedback(db: Session, limit: int = 5) -> list[dict[str, str]]:
    """Return up to `limit` verified feedback meters lacking valid feature snapshots."""
    feedback_rows = (
        db.query(MeterTicketFeedback)
        .filter(MeterTicketFeedback.feedback_label.in_(list(FEEDBACK_LABEL_MAP.keys())))
        .order_by(desc(MeterTicketFeedback.updated_at))
        .all()
    )

    unmatched: list[dict[str, str]] = []
    for row in feedback_rows:
        snaps = (
            db.query(MeterFeatureSnapshot)
            .filter(MeterFeatureSnapshot.meter_id == row.meter_id)
            .order_by(desc(MeterFeatureSnapshot.created_at))
            .all()
        )
        if not snaps:
            unmatched.append({"meter_id": row.meter_id, "reason": "no_snapshot"})
        else:
            matched = False
            saw_mode_mismatch = False
            saw_missing_keys = False
            for s in snaps:
                if s.detected_mode == "daily_energy":
                    if s.features_json and all(c in s.features_json for c in EXPECTED_FEATURE_COLS):
                        matched = True
                        break
                    saw_missing_keys = True
                elif s.detected_mode == "interval_3phase":
                    if s.features_json and all(c in s.features_json for c in INTERVAL_FEATURE_COLS):
                        matched = True
                        break
                    saw_missing_keys = True
                else:
                    saw_mode_mismatch = True

            if not matched:
                reason = (
                    "missing_keys"
                    if saw_missing_keys
                    else ("mode_mismatch" if saw_mode_mismatch else "no_snapshot")
                )
                unmatched.append({"meter_id": row.meter_id, "reason": reason})

        if len(unmatched) >= limit:
            break

    return unmatched


def _next_model_version(db: Session, prefix: str) -> str:
    """Increment <prefix>_v1 -> <prefix>_v1.1 -> <prefix>_v1.2 ... (numeric sort)."""
    runs = db.query(ModelTrainingRun.model_version).all()
    artifacts = db.query(ModelArtifact.version).all()
    pattern = re.compile(rf"^{re.escape(prefix)}_v1\.(\d+)$")
    max_minor = 0
    for (ver,) in list(runs) + list(artifacts):
        if not ver:
            continue
        match = pattern.fullmatch(str(ver))
        if match:
            max_minor = max(max_minor, int(match.group(1)))
    return f"{prefix}_v1.{max_minor + 1}"


def _previous_feedback_count(db: Session, model_mode: str) -> int:
    """Return total feedback_count used in the most recent non-original training artifact for mode."""
    prev = (
        db.query(ModelArtifact)
        .filter(ModelArtifact.model_mode == model_mode, ModelArtifact.is_original.is_(False))
        .order_by(desc(ModelArtifact.created_at), desc(ModelArtifact.id))
        .first()
    )
    if prev is None or not prev.metrics_json:
        return 0
    try:
        meta = json.loads(prev.metrics_json)
        return int(meta.get("feedback_count") or 0)
    except Exception:
        return 0


def _detect_phase_confounding_warning(X: np.ndarray, y: np.ndarray) -> str | None:
    """Warn if class-0 and class-1 differ systematically by single-phase vs 3-phase spread."""
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] < 4:
        return None
    spread = np.nan_to_num(X[:, 3].astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    c0 = spread[y == 0]
    c1 = spread[y == 1]
    if len(c0) == 0 or len(c1) == 0:
        return None
    c0_single_pct = float((c0 == 0.0).mean())
    c1_single_pct = float((c1 == 0.0).mean())
    if abs(c0_single_pct - c1_single_pct) >= 0.60:
        return (
            "Phase-confounding warning: False Positives and Confirmed Theft differ "
            f"systematically by phase type ({c0_single_pct * 100:.0f}% vs {c1_single_pct * 100:.0f}% single-phase). "
            "Collect balanced single-phase and 3-phase feedback."
        )
    return None


def _train_and_validate(
    X_all: np.ndarray,
    y_all: np.ndarray,
    sample_weights: np.ndarray,
    base_ok_mask: np.ndarray | None = None,
) -> tuple[Pipeline, dict[str, float]]:
    X_all = np.nan_to_num(X_all.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", random_state=42)),
        ]
    )
    pipeline.fit(X_all, y_all, clf__sample_weight=sample_weights)

    y_pred = pipeline.predict(X_all)
    y_prob = pipeline.predict_proba(X_all)[:, 1]

    if base_ok_mask is not None and np.any(base_ok_mask):
        ok_acc = float(accuracy_score(y_all[base_ok_mask], y_pred[base_ok_mask]))
    else:
        c0_mask = y_all == 0
        ok_acc = float(accuracy_score(y_all[c0_mask], y_pred[c0_mask])) if np.any(c0_mask) else 1.0

    metrics = {
        "accuracy": round(float(accuracy_score(y_all, y_pred)), 4),
        "precision": round(float(precision_score(y_all, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_all, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_all, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_all, y_prob)), 4)
        if len(np.unique(y_all)) > 1
        else 1.0,
        "base_ok_accuracy": round(ok_acc, 4),
    }

    if (
        metrics["accuracy"] < MIN_COMBINED_ACCURACY
        or metrics["recall"] < MIN_COMBINED_RECALL
        or metrics["base_ok_accuracy"] < MIN_BASE_OK_ACCURACY
    ):
        raise RuntimeError(
            f"Retrained model failed guardrail checks and was NOT activated: {metrics}"
        )

    return pipeline, metrics


def get_feedback_status(db: Session) -> dict[str, Any]:
    """Return active model versions, asymmetric gate progress, and unmatched diagnostics."""
    daily_info = get_active_model_info()
    interval_info = get_interval_model_info()
    min_fp, min_theft = _retrain_thresholds()

    total_theft = (
        db.query(MeterTicketFeedback)
        .filter(MeterTicketFeedback.feedback_label.in_(["Booked as Theft", "Confirmed Theft"]))
        .count()
    )
    total_fp = (
        db.query(MeterTicketFeedback)
        .filter(MeterTicketFeedback.feedback_label == "False Positive")
        .count()
    )

    daily_X, _, daily_theft, daily_fp, _ = _collect_verified_feedback_deduped(
        db, "daily_energy", EXPECTED_FEATURE_COLS
    )
    interval_X, _, interval_theft, interval_fp, _ = _collect_verified_feedback_deduped(
        db, "interval_3phase", INTERVAL_FEATURE_COLS
    )

    ready_daily = len(daily_X)
    ready_interval = len(interval_X)
    total_ready = ready_daily + ready_interval

    last_run = (
        db.query(ModelTrainingRun)
        .order_by(desc(ModelTrainingRun.trained_at))
        .first()
    )
    prev_used = int(last_run.feedback_count) if last_run else 0
    new_since_last = max(0, total_ready - prev_used)

    unmatched = _diagnose_unmatched_feedback(db, limit=5)

    return {
        "active_model_version": daily_info["model_version"],
        "active_interval_model_version": interval_info["model_version"],
        "theft_confirmed": total_theft,
        "false_positives": total_fp,
        "total_verified_labels": total_theft + total_fp,
        "min_retrain_false_positives": min_fp,
        "min_retrain_theft": min_theft,
        "ready_daily_feedback": ready_daily,
        "ready_daily_theft": daily_theft,
        "ready_daily_false_positive": daily_fp,
        "ready_interval_feedback": ready_interval,
        "ready_interval_theft": interval_theft,
        "ready_interval_false_positive": interval_fp,
        "interval_gate_met": (interval_fp >= min_fp and interval_theft >= min_theft),
        "total_ready_feedback": total_ready,
        "new_labels_since_last_train": new_since_last,
        "unmatched_feedback_meters": unmatched,
        "last_trained_at": (
            last_run.trained_at.isoformat()
            if (last_run and last_run.trained_at)
            else daily_info.get("trained_at")
        ),
    }


def _save_and_persist_artifact(
    db: Session,
    model_mode: str,
    pipeline: Pipeline,
    feature_cols: list[str],
    new_version: str,
    filename_prefix: str,
    lineage: dict[str, int],
    metrics: dict[str, float],
    output_dir: Path | None = None,
) -> tuple[Path, str, str, str]:
    """Write .joblib locally, compute SHA-256, upload to B2 if configured, then record DB rows."""
    now = datetime.now(timezone.utc)
    trained_at_iso = now.isoformat()

    target_dir = Path(output_dir) if output_dir is not None else MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = target_dir / f"{filename_prefix}_{new_version}.joblib"

    artifact = {
        "model": pipeline,
        "feature_cols": list(feature_cols),
        "model_version": new_version,
        "trained_at": trained_at_iso,
    }
    joblib.dump(artifact, artifact_path)
    raw_bytes = artifact_path.read_bytes()
    checksum = _sha256_bytes(raw_bytes)

    remote_key = f"models/{model_mode}/{new_version}.joblib"
    if settings.use_cloud_storage:
        storage_backend, storage_key = upload_model_bytes(remote_key, raw_bytes)
    else:
        storage_backend, storage_key = "local_disk", str(artifact_path.resolve())

    meta_payload = {
        **metrics,
        **lineage,
        "feedback_count": lineage["previous_feedback_rows"] + lineage["new_feedback_rows"],
        "theft_count": lineage["total_theft_count"],
        "false_positive_count": lineage["total_false_positive_count"],
        "base_samples_used": lineage["base_rows"],
    }

    db.query(ModelArtifact).filter(
        ModelArtifact.model_mode == model_mode,
        ModelArtifact.is_active.is_(True),
    ).update({"is_active": False}, synchronize_session=False)

    db.add(
        ModelArtifact(
            model_mode=model_mode,
            version=new_version,
            storage_backend=storage_backend,
            storage_key=storage_key,
            sha256=checksum,
            is_active=True,
            is_original=False,
            metrics_json=json.dumps(meta_payload),
            created_at=now,
        )
    )
    db.add(
        ModelTrainingRun(
            model_version=new_version,
            artifact_path=str(artifact_path.resolve()),
            feedback_count=meta_payload["feedback_count"],
            theft_count=lineage["total_theft_count"],
            false_positive_count=lineage["total_false_positive_count"],
            metrics_json=meta_payload,
            trained_at=now,
        )
    )
    try:
        db.commit()
    except Exception as exc:
        db.rollback()
        if storage_backend != "local_disk":
            logger.warning(
                "DB commit failed after uploading '%s' to %s (%s); remote object may be orphaned.",
                storage_key,
                storage_backend,
                exc,
            )
        raise

    return artifact_path, trained_at_iso, storage_backend, checksum


def _ensure_local_verified_artifact(
    art: ModelArtifact,
    models_dir: Path | None = None,
) -> Path:
    """Return local path to a verified ModelArtifact, downloading atomically if missing."""
    target_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    if art.storage_backend == "local_disk":
        local_path = Path(art.storage_key)
    else:
        local_path = target_dir / f"{art.model_mode}_{art.version}.joblib"

    if art.storage_backend != "local_disk" and local_path.resolve() == MODEL_ARTIFACT_PATH.resolve():
        raise RuntimeError(f"Refusing to overwrite bundled base artifact '{MODEL_ARTIFACT_PATH}'.")

    if local_path.exists():
        data = local_path.read_bytes()
        if _sha256_bytes(data) == art.sha256:
            return local_path
        logger.warning(
            "Local cached artifact %s failed SHA-256 check; re-fetching from %s.",
            local_path,
            art.storage_backend,
        )

    data = download_model_bytes(art.storage_key, art.storage_backend)
    actual_sha = _sha256_bytes(data)
    if actual_sha != art.sha256:
        raise ValueError(
            f"SHA-256 mismatch for {art.model_mode}/{art.version}: "
            f"expected {art.sha256}, got {actual_sha}"
        )

    fd, tmp_name = tempfile.mkstemp(dir=str(local_path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as tmp_file:
            tmp_file.write(data)
        os.replace(tmp_name, local_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return local_path


def restore_active_models_from_db(
    db: Session,
    models_dir: Path | None = None,
) -> dict[str, str | None]:
    """Seed original baselines and restore active retrained models on startup."""
    seed_original_models(db)
    restored: dict[str, str | None] = {"daily_energy": None, "interval_3phase": None}

    for mode in ("daily_energy", "interval_3phase"):
        art = (
            db.query(ModelArtifact)
            .filter(
                ModelArtifact.model_mode == mode,
                ModelArtifact.is_active.is_(True),
                ModelArtifact.is_original.is_(False),
            )
            .order_by(desc(ModelArtifact.created_at))
            .first()
        )
        if art is None:
            continue

        try:
            local_path = _ensure_local_verified_artifact(art, models_dir=models_dir)
            if mode == "daily_energy":
                reload_active_model(local_path)
            else:
                reload_interval_model(local_path)
            restored[mode] = art.version
            logger.info("Restored active %s model '%s' from %s.", mode, art.version, art.storage_backend)
        except Exception as exc:
            logger.warning(
                "Failed to restore active %s model '%s' (%s). Falling back to base v1.",
                mode,
                art.version,
                exc,
            )
            if mode == "daily_energy":
                reload_active_model(MODEL_ARTIFACT_PATH)
            else:
                clear_interval_model()

    return restored


def get_model_history(db: Session) -> dict[str, Any]:
    """Return version history for both modes (originals marked is_original=True)."""
    seed_original_models(db)
    rows = db.query(ModelArtifact).order_by(desc(ModelArtifact.created_at), desc(ModelArtifact.id)).all()
    items: list[dict[str, Any]] = []

    for r in rows:
        try:
            metrics = json.loads(r.metrics_json) if r.metrics_json else {}
        except Exception:
            metrics = {}

        is_orig = bool(r.is_original) or ((r.model_mode, r.version) in PROTECTED_ORIGINAL_VERSIONS)
        items.append(
            {
                "id": r.id,
                "model_mode": r.model_mode,
                "version": r.version,
                "is_active": bool(r.is_active),
                "is_original": is_orig,
                "storage_backend": r.storage_backend,
                "sha256": r.sha256,
                "metrics": metrics,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
        )

    return {
        "count": len(items),
        "history": items,
    }


def rollback_model(
    db: Session,
    model_mode: str,
    version: str,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Activate/switch between original baseline models and any retained retrained version."""
    model_mode = (model_mode or "").strip()
    version = _validate_safe_version(version)
    if model_mode not in {"daily_energy", "interval_3phase"}:
        raise ValueError("model_mode must be 'daily_energy' or 'interval_3phase'.")

    seed_original_models(db)
    is_base = (model_mode, version) in PROTECTED_ORIGINAL_VERSIONS
    if is_base:
        db.query(ModelArtifact).filter(
            ModelArtifact.model_mode == model_mode,
            ModelArtifact.is_active.is_(True),
        ).update({"is_active": False}, synchronize_session=False)
        orig_row = (
            db.query(ModelArtifact)
            .filter(ModelArtifact.model_mode == model_mode, ModelArtifact.version == version)
            .first()
        )
        if orig_row is not None:
            orig_row.is_active = True
        db.commit()

        if model_mode == "daily_energy":
            reload_active_model(MODEL_ARTIFACT_PATH)
        else:
            clear_interval_model()

        return {
            "model_mode": model_mode,
            "active_version": version,
            "storage_backend": "bundled",
            "is_original": True,
        }

    art = (
        db.query(ModelArtifact)
        .filter(ModelArtifact.model_mode == model_mode, ModelArtifact.version == version)
        .first()
    )
    if art is None:
        raise LookupError(f"Model artifact '{model_mode}/{version}' not found.")

    local_path = _ensure_local_verified_artifact(art, models_dir=models_dir)

    db.query(ModelArtifact).filter(
        ModelArtifact.model_mode == model_mode,
        ModelArtifact.is_active.is_(True),
    ).update({"is_active": False}, synchronize_session=False)
    art.is_active = True
    try:
        db.commit()
    except Exception:
        db.rollback()
        raise

    if model_mode == "daily_energy":
        reload_active_model(local_path)
    else:
        reload_interval_model(local_path)

    return {
        "model_mode": model_mode,
        "active_version": art.version,
        "storage_backend": art.storage_backend,
        "is_original": bool(art.is_original),
    }


def delete_model_version(
    db: Session,
    model_mode: str,
    version: str,
) -> dict[str, Any]:
    """Delete an inactive, non-original faulty model from DB, B2, and local cache."""
    model_mode = (model_mode or "").strip()
    version = _validate_safe_version(version)
    if model_mode not in {"daily_energy", "interval_3phase"}:
        raise ValueError("model_mode must be 'daily_energy' or 'interval_3phase'.")

    if (model_mode, version) in PROTECTED_ORIGINAL_VERSIONS:
        raise PermissionError("Original baseline models cannot be deleted.")

    art = (
        db.query(ModelArtifact)
        .filter(ModelArtifact.model_mode == model_mode, ModelArtifact.version == version)
        .first()
    )
    if art is None:
        raise LookupError(f"Model artifact '{model_mode}/{version}' not found.")

    if bool(art.is_original):
        raise PermissionError("Original baseline models cannot be deleted.")

    if bool(art.is_active):
        raise ModelConflictError(
            "Switch to another model (such as the original baseline) before deleting the active model."
        )

    storage_backend = art.storage_backend
    storage_key = art.storage_key

    # Delete DB record first (AnalysisRun has no FK to ModelArtifact so history stays readable)
    db.delete(art)
    try:
        db.commit()
    except Exception:
        db.rollback()
        raise

    # Clean up remote B2 object idempotently
    b2_ok, b2_status = delete_model_object(storage_key, storage_backend)
    warning_msg = None
    if not b2_ok:
        warning_msg = f"Model deleted from DB, but remote cleanup warned: {b2_status}"
        logger.warning(warning_msg)

    # Remove local cached copy (never touch bundled original!)
    local_removed = False
    candidate = Path(storage_key) if storage_backend == "local_disk" else (MODELS_DIR / f"{model_mode}_{version}.joblib")
    if candidate.exists() and candidate.resolve() != MODEL_ARTIFACT_PATH.resolve():
        try:
            candidate.unlink()
            local_removed = True
        except OSError as exc:
            logger.warning("Could not remove local cache '%s': %s", candidate, exc)

    return {
        "deleted": True,
        "model_mode": model_mode,
        "version": version,
        "storage_backend": storage_backend,
        "remote_cleanup_status": b2_status,
        "local_cache_removed": local_removed,
        "warning": warning_msg,
    }


def retrain_daily_model(
    db: Session,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Cumulatively retrain daily_energy using confirmed REAL base data + verified feedback."""
    X_fb_list, y_fb_list, theft_count, fp_count, dedup_count = _collect_verified_feedback_deduped(
        db, "daily_energy", EXPECTED_FEATURE_COLS
    )
    total_fb = len(X_fb_list)
    if total_fb < 1:
        raise ValueError(
            "Retraining daily_energy requires at least 1 verified feedback sample with saved features."
        )

    prev_fb = _previous_feedback_count(db, "daily_energy")
    new_fb = max(0, total_fb - prev_fb)

    X_base, y_base = _load_real_daily_base()
    X_fb = np.nan_to_num(np.asarray(X_fb_list, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    y_fb = np.asarray(y_fb_list, dtype=int)

    X_all = np.vstack([X_base, X_fb])
    y_all = np.concatenate([y_base, y_fb])
    weights = np.concatenate([np.ones(len(y_base)), np.full(len(y_fb), 2.0)])
    base_ok_mask = np.concatenate([y_base == 0, np.zeros(len(y_fb), dtype=bool)])

    pipeline, metrics = _train_and_validate(X_all, y_all, weights, base_ok_mask=base_ok_mask)
    new_version = _next_model_version(db, "supervised")

    lineage = {
        "base_rows": int(len(y_base)),
        "previous_feedback_rows": min(prev_fb, total_fb),
        "new_feedback_rows": new_fb,
        "deduplicated_rows": dedup_count,
        "total_false_positive_count": fp_count,
        "total_theft_count": theft_count,
        "training_samples_total": int(len(y_all)),
    }

    artifact_path, trained_at_iso, storage_backend, checksum = _save_and_persist_artifact(
        db=db,
        model_mode="daily_energy",
        pipeline=pipeline,
        feature_cols=EXPECTED_FEATURE_COLS,
        new_version=new_version,
        filename_prefix="daily_changeover",
        lineage=lineage,
        metrics=metrics,
        output_dir=output_dir,
    )
    reload_active_model(artifact_path)

    return {
        "mode": "daily_energy",
        "model_version": new_version,
        "storage_backend": storage_backend,
        "sha256": checksum,
        "feedback_samples_used": total_fb,
        "theft_count": theft_count,
        "false_positive_count": fp_count,
        "base_samples_used": int(len(y_base)),
        **lineage,
        "metrics": metrics,
        "warning": None,
        "trained_at": trained_at_iso,
    }


def retrain_interval_model(
    db: Session,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Real-data-only cumulative retraining for interval_3phase with 15 FP / 10 Theft gate.

    Zero synthetic seed rows are loaded or concatenated.
    """
    min_fp, min_theft = _retrain_thresholds()
    X_fb_list, y_fb_list, theft_count, fp_count, dedup_count = _collect_verified_feedback_deduped(
        db, "interval_3phase", INTERVAL_FEATURE_COLS
    )
    total_fb = len(X_fb_list)

    if fp_count < min_fp or theft_count < min_theft:
        raise ValueError(
            f"Retrain blocked: need at least {min_fp} False Positives and {min_theft} "
            f"Confirmed Theft verified samples (currently {fp_count} / {theft_count})."
        )

    prev_fb = _previous_feedback_count(db, "interval_3phase")
    new_fb = max(0, total_fb - prev_fb)

    X_all = np.nan_to_num(np.asarray(X_fb_list, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    y_all = np.asarray(y_fb_list, dtype=int)
    weights = np.ones(len(y_all), dtype=float)

    pipeline, metrics = _train_and_validate(X_all, y_all, weights, base_ok_mask=(y_all == 0))
    warning_msg = _detect_phase_confounding_warning(X_all, y_all)
    if warning_msg:
        logger.warning("interval_3phase retrain warning: %s", warning_msg)

    new_version = _next_model_version(db, "interval_changeover")
    lineage = {
        "base_rows": 0,  # Zero synthetic data!
        "previous_feedback_rows": min(prev_fb, total_fb),
        "new_feedback_rows": new_fb,
        "deduplicated_rows": dedup_count,
        "total_false_positive_count": fp_count,
        "total_theft_count": theft_count,
        "training_samples_total": int(len(y_all)),
    }

    artifact_path, trained_at_iso, storage_backend, checksum = _save_and_persist_artifact(
        db=db,
        model_mode="interval_3phase",
        pipeline=pipeline,
        feature_cols=INTERVAL_FEATURE_COLS,
        new_version=new_version,
        filename_prefix="interval_model",
        lineage=lineage,
        metrics=metrics,
        output_dir=output_dir,
    )
    reload_interval_model(artifact_path)

    return {
        "mode": "interval_3phase",
        "model_version": new_version,
        "storage_backend": storage_backend,
        "sha256": checksum,
        "feedback_samples_used": total_fb,
        "theft_count": theft_count,
        "false_positive_count": fp_count,
        "base_samples_used": 0,
        **lineage,
        "metrics": metrics,
        "warning": warning_msg,
        "trained_at": trained_at_iso,
    }


def retrain_available_models(
    db: Session,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Retrain whichever mode(s) satisfy their real-data feedback gates."""
    min_fp, min_theft = _retrain_thresholds()
    daily_X, _, _, _, _ = _collect_verified_feedback_deduped(db, "daily_energy", EXPECTED_FEATURE_COLS)
    interval_X, _, int_theft, int_fp, _ = _collect_verified_feedback_deduped(
        db, "interval_3phase", INTERVAL_FEATURE_COLS
    )
    unmatched = _diagnose_unmatched_feedback(db, limit=5)

    interval_eligible = (int_fp >= min_fp and int_theft >= min_theft)
    if not daily_X and not interval_eligible:
        if interval_X:
            raise ValueError(
                f"Retrain blocked: need at least {min_fp} False Positives and {min_theft} "
                f"Confirmed Theft verified samples (currently {int_fp} / {int_theft})."
            )
        total_labeled = (
            db.query(MeterTicketFeedback)
            .filter(MeterTicketFeedback.feedback_label.in_(list(FEEDBACK_LABEL_MAP.keys())))
            .count()
        )
        hint = ""
        if unmatched:
            ids = ", ".join(f"{u['meter_id']} ({u['reason']})" for u in unmatched[:3])
            hint = f" Unmatched labeled meter(s): {ids}. Re-upload their source file to capture snapshots."
        raise ValueError(
            f"Retraining requires at least 1 verified daily_energy sample or "
            f"{min_fp} False Positives + {min_theft} Confirmed Theft interval_3phase samples "
            f"(currently 0 daily, {int_fp} FP / {int_theft} Theft interval; total labeled rows: {total_labeled}).{hint}"
        )

    results: dict[str, Any] = {}
    retrained_modes: list[str] = []
    warnings: list[str] = []
    total_used = 0
    total_theft = 0
    total_fp = 0

    if daily_X:
        res_d = retrain_daily_model(db, output_dir=output_dir)
        results["daily_energy"] = res_d
        retrained_modes.append("daily_energy")
        total_used += res_d["feedback_samples_used"]
        total_theft += res_d["theft_count"]
        total_fp += res_d["false_positive_count"]
        if res_d.get("warning"):
            warnings.append(res_d["warning"])

    if interval_eligible:
        res_i = retrain_interval_model(db, output_dir=output_dir)
        results["interval_3phase"] = res_i
        retrained_modes.append("interval_3phase")
        total_used += res_i["feedback_samples_used"]
        total_theft += res_i["theft_count"]
        total_fp += res_i["false_positive_count"]
        if res_i.get("warning"):
            warnings.append(res_i["warning"])
    elif interval_X:
        warnings.append(
            f"Skipped interval_3phase: need at least {min_fp} False Positives and {min_theft} "
            f"Confirmed Theft verified samples (currently {int_fp} / {int_theft})."
        )

    primary = results.get("interval_3phase") or results["daily_energy"]
    return {
        "retrained_modes": retrained_modes,
        "model_version": primary["model_version"],
        "feedback_samples_used": total_used,
        "theft_count": total_theft,
        "false_positive_count": total_fp,
        "base_rows": primary["base_rows"],
        "previous_feedback_rows": primary["previous_feedback_rows"],
        "new_feedback_rows": primary["new_feedback_rows"],
        "deduplicated_rows": primary["deduplicated_rows"],
        "total_false_positive_count": primary["total_false_positive_count"],
        "total_theft_count": primary["total_theft_count"],
        "training_samples_total": primary["training_samples_total"],
        "metrics": primary["metrics"],
        "warning": " ".join(warnings) if warnings else None,
        "trained_at": primary["trained_at"],
        "unmatched_feedback_meters": unmatched,
        "results": results,
    }
