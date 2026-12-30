"""Closed-loop supervised model retraining engine with off-disk persistence & rollback."""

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
from backend.storage import download_model_bytes, upload_model_bytes

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent / "models"
BASE_DAILY_SEED_PATH = MODELS_DIR / "base_training_features.json"
BASE_INTERVAL_SEED_PATH = MODELS_DIR / "base_interval_features.json"

BASE_DAILY_VERSION = "supervised_v1"
BASE_INTERVAL_VERSION = "base_interval_v1"

FEEDBACK_LABEL_MAP = {
    "Booked as Theft": 1,
    "False Positive": 0,
}

# Guardrail thresholds to prevent deploying regressed models
MIN_COMBINED_ACCURACY = 0.70
MIN_COMBINED_RECALL = 0.70
MIN_BASE_OK_ACCURACY = 0.75


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_finite_float(val: Any) -> float:
    if val is None:
        return 0.0
    try:
        num = float(val)
    except (TypeError, ValueError):
        return 0.0
    return num if math.isfinite(num) else 0.0


def _load_base_seed(seed_path: Path, expected_cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    if not seed_path.exists():
        raise FileNotFoundError(f"Base training seed not found at '{seed_path}'.")
    data = json.loads(seed_path.read_text(encoding="utf-8"))
    if list(data.get("feature_cols", [])) != expected_cols:
        raise RuntimeError(
            f"Base seed feature mismatch in '{seed_path}': "
            f"expected {expected_cols}, got {data.get('feature_cols')}"
        )
    X_base = np.asarray(data["X"], dtype=float)
    y_base = np.asarray(data["y"], dtype=int)
    X_base = np.nan_to_num(X_base, nan=0.0, posinf=0.0, neginf=0.0)
    return X_base, y_base


def _collect_verified_feedback(
    db: Session,
    detected_mode: str,
    expected_cols: list[str],
) -> tuple[list[list[float]], list[int], int, int]:
    """Join verified feedback labels with feature snapshots for a specific mode."""
    feedback_rows = (
        db.query(MeterTicketFeedback)
        .filter(MeterTicketFeedback.feedback_label.in_(list(FEEDBACK_LABEL_MAP.keys())))
        .all()
    )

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

        vec = [_safe_finite_float(feats.get(col)) for col in expected_cols]
        X_fb.append(vec)
        y_fb.append(label)
        if label == 1:
            theft_count += 1
        else:
            fp_count += 1

    return X_fb, y_fb, theft_count, fp_count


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
                reason = "missing_keys" if saw_missing_keys else ("mode_mismatch" if saw_mode_mismatch else "no_snapshot")
                unmatched.append({"meter_id": row.meter_id, "reason": reason})

        if len(unmatched) >= limit:
            break

    return unmatched


def _next_model_version(db: Session, prefix: str) -> str:
    """Increment <prefix>_v1 -> <prefix>_v1.1 -> <prefix>_v1.2 ..."""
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


def _train_and_validate(
    X_base: np.ndarray,
    y_base: np.ndarray,
    X_fb_list: list[list[float]],
    y_fb_list: list[int],
) -> tuple[Pipeline, dict[str, float]]:
    X_fb = np.nan_to_num(np.asarray(X_fb_list, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    y_fb = np.asarray(y_fb_list, dtype=int)

    X_all = np.vstack([X_base, X_fb])
    y_all = np.concatenate([y_base, y_fb])
    weights = np.concatenate(
        [
            np.ones(len(y_base), dtype=float),
            np.full(len(y_fb), 2.0, dtype=float),
        ]
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", random_state=42)),
        ]
    )
    pipeline.fit(X_all, y_all, clf__sample_weight=weights)

    y_pred = pipeline.predict(X_all)
    y_prob = pipeline.predict_proba(X_all)[:, 1]
    base_ok_mask = y_base == 0
    base_ok_pred = pipeline.predict(X_base[base_ok_mask])

    metrics = {
        "accuracy": round(float(accuracy_score(y_all, y_pred)), 4),
        "precision": round(float(precision_score(y_all, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_all, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_all, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_all, y_prob)), 4)
        if len(np.unique(y_all)) > 1
        else 1.0,
        "base_ok_accuracy": round(float(accuracy_score(y_base[base_ok_mask], base_ok_pred)), 4)
        if np.any(base_ok_mask)
        else 1.0,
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
    """Return active model versions, feedback readiness, and unmatched diagnostics."""
    daily_info = get_active_model_info()
    interval_info = get_interval_model_info()

    total_theft = (
        db.query(MeterTicketFeedback)
        .filter(MeterTicketFeedback.feedback_label == "Booked as Theft")
        .count()
    )
    total_fp = (
        db.query(MeterTicketFeedback)
        .filter(MeterTicketFeedback.feedback_label == "False Positive")
        .count()
    )

    daily_X, _, daily_theft, daily_fp = _collect_verified_feedback(
        db, "daily_energy", EXPECTED_FEATURE_COLS
    )
    interval_X, _, interval_theft, interval_fp = _collect_verified_feedback(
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
        "ready_daily_feedback": ready_daily,
        "ready_daily_theft": daily_theft,
        "ready_daily_false_positive": daily_fp,
        "ready_interval_feedback": ready_interval,
        "ready_interval_theft": interval_theft,
        "ready_interval_false_positive": interval_fp,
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
    feedback_count: int,
    theft_count: int,
    fp_count: int,
    base_count: int,
    metrics: dict[str, float],
    output_dir: Path | None = None,
) -> tuple[Path, str, str, str]:
    """Write .joblib locally, compute SHA-256, upload to B2 if configured, then record DB rows.

    Only marks is_active=True after off-disk persistence succeeds.
    """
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

    # Persist to Backblaze B2 when configured; keep local path in local mode
    remote_key = f"models/{model_mode}/{new_version}.joblib"
    if settings.use_cloud_storage:
        storage_backend, storage_key = upload_model_bytes(remote_key, raw_bytes)
    else:
        storage_backend, storage_key = "local_disk", str(artifact_path.resolve())

    meta_payload = {
        **metrics,
        "feedback_count": feedback_count,
        "theft_count": theft_count,
        "false_positive_count": fp_count,
        "base_samples_used": base_count,
    }

    # Deactivate prior artifacts for this mode and activate the new one atomically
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
            metrics_json=json.dumps(meta_payload),
            created_at=now,
        )
    )
    db.add(
        ModelTrainingRun(
            model_version=new_version,
            artifact_path=str(artifact_path.resolve()),
            feedback_count=feedback_count,
            theft_count=theft_count,
            false_positive_count=fp_count,
            metrics_json=metrics,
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

    # Never allow remote downloads to overwrite bundled base v1 artifact
    if art.storage_backend != "local_disk" and local_path.resolve() == MODEL_ARTIFACT_PATH.resolve():
        raise RuntimeError(
            f"Refusing to overwrite bundled base artifact '{MODEL_ARTIFACT_PATH}'."
        )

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
    """Restore active retrained models from DB/B2 on startup with SHA-256 verification."""
    restored: dict[str, str | None] = {"daily_energy": None, "interval_3phase": None}

    for mode in ("daily_energy", "interval_3phase"):
        art = (
            db.query(ModelArtifact)
            .filter(ModelArtifact.model_mode == mode, ModelArtifact.is_active.is_(True))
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
    """Return version history for both modes including bundled base v1 rollback entries."""
    rows = db.query(ModelArtifact).order_by(desc(ModelArtifact.created_at)).all()
    items: list[dict[str, Any]] = []
    seen_daily_v1 = False
    seen_interval_v1 = False

    has_active_daily = any(r.model_mode == "daily_energy" and r.is_active for r in rows)
    has_active_interval = any(r.model_mode == "interval_3phase" and r.is_active for r in rows)

    for r in rows:
        if r.model_mode == "daily_energy" and r.version == BASE_DAILY_VERSION:
            seen_daily_v1 = True
        if r.model_mode == "interval_3phase" and r.version == BASE_INTERVAL_VERSION:
            seen_interval_v1 = True

        try:
            metrics = json.loads(r.metrics_json) if r.metrics_json else {}
        except Exception:
            metrics = {}

        items.append(
            {
                "id": r.id,
                "model_mode": r.model_mode,
                "version": r.version,
                "is_active": bool(r.is_active),
                "storage_backend": r.storage_backend,
                "sha256": r.sha256,
                "metrics": metrics,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
        )

    if not seen_daily_v1:
        info = get_active_model_info()
        items.append(
            {
                "id": None,
                "model_mode": "daily_energy",
                "version": BASE_DAILY_VERSION,
                "is_active": not has_active_daily,
                "storage_backend": "bundled",
                "sha256": None,
                "metrics": {"note": "Bundled base v1 model"},
                "created_at": info.get("trained_at"),
            }
        )

    if not seen_interval_v1:
        items.append(
            {
                "id": None,
                "model_mode": "interval_3phase",
                "version": BASE_INTERVAL_VERSION,
                "is_active": not has_active_interval,
                "storage_backend": "bundled",
                "sha256": None,
                "metrics": {"note": "Bundled rules + daily rollup fallback"},
                "created_at": None,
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
    """Roll back active model for a mode to base v1 or a stored ModelArtifact version."""
    if model_mode not in {"daily_energy", "interval_3phase"}:
        raise ValueError("model_mode must be 'daily_energy' or 'interval_3phase'.")

    is_base = (
        (model_mode == "daily_energy" and version == BASE_DAILY_VERSION)
        or (model_mode == "interval_3phase" and version == BASE_INTERVAL_VERSION)
    )
    if is_base:
        db.query(ModelArtifact).filter(
            ModelArtifact.model_mode == model_mode,
            ModelArtifact.is_active.is_(True),
        ).update({"is_active": False}, synchronize_session=False)
        db.commit()

        if model_mode == "daily_energy":
            reload_active_model(MODEL_ARTIFACT_PATH)
        else:
            clear_interval_model()

        return {
            "model_mode": model_mode,
            "active_version": version,
            "storage_backend": "bundled",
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

    if model_mode == "daily_energy":
        reload_active_model(local_path)
    else:
        reload_interval_model(local_path)

    return {
        "model_mode": model_mode,
        "active_version": art.version,
        "storage_backend": art.storage_backend,
    }


def retrain_daily_model(
    db: Session,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Retrain the daily_energy supervised classifier with verified field feedback."""
    X_fb_list, y_fb_list, theft_count, fp_count = _collect_verified_feedback(
        db, "daily_energy", EXPECTED_FEATURE_COLS
    )
    feedback_count = len(X_fb_list)
    if feedback_count < 1:
        raise ValueError(
            "Retraining daily_energy requires at least 1 verified feedback sample with saved features."
        )

    X_base, y_base = _load_base_seed(BASE_DAILY_SEED_PATH, EXPECTED_FEATURE_COLS)
    pipeline, metrics = _train_and_validate(X_base, y_base, X_fb_list, y_fb_list)
    new_version = _next_model_version(db, "supervised")

    artifact_path, trained_at_iso, storage_backend, checksum = _save_and_persist_artifact(
        db=db,
        model_mode="daily_energy",
        pipeline=pipeline,
        feature_cols=EXPECTED_FEATURE_COLS,
        new_version=new_version,
        filename_prefix="daily_changeover",
        feedback_count=feedback_count,
        theft_count=theft_count,
        fp_count=fp_count,
        base_count=int(len(y_base)),
        metrics=metrics,
        output_dir=output_dir,
    )
    reload_active_model(artifact_path)

    return {
        "mode": "daily_energy",
        "model_version": new_version,
        "storage_backend": storage_backend,
        "sha256": checksum,
        "feedback_samples_used": feedback_count,
        "theft_count": theft_count,
        "false_positive_count": fp_count,
        "base_samples_used": int(len(y_base)),
        "metrics": metrics,
        "trained_at": trained_at_iso,
    }


def retrain_interval_model(
    db: Session,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Retrain the interval_3phase supervised classifier with verified field feedback."""
    X_fb_list, y_fb_list, theft_count, fp_count = _collect_verified_feedback(
        db, "interval_3phase", INTERVAL_FEATURE_COLS
    )
    feedback_count = len(X_fb_list)
    if feedback_count < 1:
        raise ValueError(
            "Retraining interval_3phase requires at least 1 verified feedback sample with saved features."
        )

    X_base, y_base = _load_base_seed(BASE_INTERVAL_SEED_PATH, INTERVAL_FEATURE_COLS)
    pipeline, metrics = _train_and_validate(X_base, y_base, X_fb_list, y_fb_list)
    new_version = _next_model_version(db, "interval_changeover")

    artifact_path, trained_at_iso, storage_backend, checksum = _save_and_persist_artifact(
        db=db,
        model_mode="interval_3phase",
        pipeline=pipeline,
        feature_cols=INTERVAL_FEATURE_COLS,
        new_version=new_version,
        filename_prefix="interval_model",
        feedback_count=feedback_count,
        theft_count=theft_count,
        fp_count=fp_count,
        base_count=int(len(y_base)),
        metrics=metrics,
        output_dir=output_dir,
    )
    reload_interval_model(artifact_path)

    return {
        "mode": "interval_3phase",
        "model_version": new_version,
        "storage_backend": storage_backend,
        "sha256": checksum,
        "feedback_samples_used": feedback_count,
        "theft_count": theft_count,
        "false_positive_count": fp_count,
        "base_samples_used": int(len(y_base)),
        "metrics": metrics,
        "trained_at": trained_at_iso,
    }


def retrain_available_models(
    db: Session,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Retrain whichever mode(s) have verified feedback with saved features."""
    daily_X, _, _, _ = _collect_verified_feedback(db, "daily_energy", EXPECTED_FEATURE_COLS)
    interval_X, _, _, _ = _collect_verified_feedback(db, "interval_3phase", INTERVAL_FEATURE_COLS)
    unmatched = _diagnose_unmatched_feedback(db, limit=5)

    if not daily_X and not interval_X:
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
            f"Retraining requires at least 1 verified feedback sample (daily_energy or interval_3phase) "
            f"with saved features. Currently ready: 0 daily, 0 interval "
            f"(total labeled feedback rows: {total_labeled}).{hint}"
        )

    results: dict[str, Any] = {}
    retrained_modes: list[str] = []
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

    if interval_X:
        res_i = retrain_interval_model(db, output_dir=output_dir)
        results["interval_3phase"] = res_i
        retrained_modes.append("interval_3phase")
        total_used += res_i["feedback_samples_used"]
        total_theft += res_i["theft_count"]
        total_fp += res_i["false_positive_count"]

    primary = results.get("daily_energy") or results["interval_3phase"]
    return {
        "retrained_modes": retrained_modes,
        "model_version": primary["model_version"],
        "feedback_samples_used": total_used,
        "theft_count": total_theft,
        "false_positive_count": total_fp,
        "metrics": primary["metrics"],
        "trained_at": primary["trained_at"],
        "unmatched_feedback_meters": unmatched,
        "results": results,
    }
