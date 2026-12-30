"""Closed-loop supervised model retraining engine with guardrails & hot-reload."""

from __future__ import annotations

import json
import re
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

from backend.core.ml_scoring import (
    EXPECTED_FEATURE_COLS,
    get_active_model_info,
    reload_active_model,
)
from backend.db import MeterFeatureSnapshot, MeterTicketFeedback, ModelTrainingRun

MODELS_DIR = Path(__file__).resolve().parent / "models"
BASE_SEED_PATH = MODELS_DIR / "base_training_features.json"

FEEDBACK_LABEL_MAP = {
    "Booked as Theft": 1,
    "False Positive": 0,
}

# Guardrail thresholds to prevent deploying regressed models
MIN_COMBINED_ACCURACY = 0.70
MIN_COMBINED_RECALL = 0.70
MIN_BASE_OK_ACCURACY = 0.75


def _load_base_training_data() -> tuple[np.ndarray, np.ndarray]:
    """Load base 30-meter feature matrix from JSON seed (works inside Docker/Render)."""
    if not BASE_SEED_PATH.exists():
        raise FileNotFoundError(
            f"Base training seed not found at '{BASE_SEED_PATH}'."
        )
    data = json.loads(BASE_SEED_PATH.read_text(encoding="utf-8"))
    if list(data.get("feature_cols", [])) != EXPECTED_FEATURE_COLS:
        raise RuntimeError(
            f"Base seed feature mismatch: expected {EXPECTED_FEATURE_COLS}, "
            f"got {data.get('feature_cols')}"
        )
    X_base = np.asarray(data["X"], dtype=float)
    y_base = np.asarray(data["y"], dtype=int)
    X_base = np.nan_to_num(X_base, nan=0.0, posinf=0.0, neginf=0.0)
    return X_base, y_base


def _collect_verified_daily_feedback(db: Session) -> tuple[list[list[float]], list[int], int, int]:
    """Join verified feedback labels with daily_energy feature snapshots."""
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
                MeterFeatureSnapshot.detected_mode == "daily_energy",
            )
            .order_by(desc(MeterFeatureSnapshot.created_at))
            .first()
        )
        if snap is None:
            snap = (
                db.query(MeterFeatureSnapshot)
                .filter(
                    MeterFeatureSnapshot.meter_id == row.meter_id,
                    MeterFeatureSnapshot.detected_mode == "daily_energy",
                )
                .order_by(desc(MeterFeatureSnapshot.created_at))
                .first()
            )
        if snap is None or not snap.features_json:
            continue

        feats = snap.features_json
        if not all(col in feats for col in EXPECTED_FEATURE_COLS):
            continue

        vec = [float(feats.get(col) or 0.0) for col in EXPECTED_FEATURE_COLS]
        X_fb.append(vec)
        y_fb.append(label)
        if label == 1:
            theft_count += 1
        else:
            fp_count += 1

    return X_fb, y_fb, theft_count, fp_count


def _next_model_version(db: Session) -> str:
    """Increment supervised_v1 -> supervised_v1.1 -> supervised_v1.2 ..."""
    runs = db.query(ModelTrainingRun.model_version).all()
    max_minor = 0
    for (ver,) in runs:
        if not ver:
            continue
        match = re.fullmatch(r"supervised_v1\.(\d+)", str(ver))
        if match:
            max_minor = max(max_minor, int(match.group(1)))
    return f"supervised_v1.{max_minor + 1}"


def get_feedback_status(db: Session) -> dict[str, Any]:
    """Return active model info and verified field feedback readiness."""
    info = get_active_model_info()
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
    X_fb, _y_fb, ready_theft, ready_fp = _collect_verified_daily_feedback(db)
    ready_count = len(X_fb)

    last_run = (
        db.query(ModelTrainingRun)
        .order_by(desc(ModelTrainingRun.trained_at))
        .first()
    )
    prev_used = int(last_run.feedback_count) if last_run else 0
    new_since_last = max(0, ready_count - prev_used)

    return {
        "active_model_version": info["model_version"],
        "theft_confirmed": total_theft,
        "false_positives": total_fp,
        "total_verified_labels": total_theft + total_fp,
        "ready_daily_feedback": ready_count,
        "ready_theft_feedback": ready_theft,
        "ready_false_positive_feedback": ready_fp,
        "new_labels_since_last_train": new_since_last,
        "last_trained_at": (
            last_run.trained_at.isoformat()
            if (last_run and last_run.trained_at)
            else info.get("trained_at")
        ),
    }


def retrain_daily_model(
    db: Session,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Retrain the daily supervised classifier with verified field feedback & guardrails."""
    X_fb_list, y_fb_list, theft_count, fp_count = _collect_verified_daily_feedback(db)
    feedback_count = len(X_fb_list)

    if feedback_count < 1:
        total_labeled = (
            db.query(MeterTicketFeedback)
            .filter(MeterTicketFeedback.feedback_label.in_(list(FEEDBACK_LABEL_MAP.keys())))
            .count()
        )
        raise ValueError(
            f"Retraining requires at least 1 verified daily_energy feedback sample with saved features. "
            f"Currently ready: 0 (total labeled feedback rows across all modes: {total_labeled})."
        )

    X_base, y_base = _load_base_training_data()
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

    # Guardrail validation on combined dataset + base normal (OK) meters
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

    new_version = _next_model_version(db)
    now = datetime.now(timezone.utc)
    trained_at_iso = now.isoformat()

    target_dir = Path(output_dir) if output_dir is not None else MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = target_dir / f"daily_changeover_{new_version}.joblib"

    artifact = {
        "model": pipeline,
        "feature_cols": list(EXPECTED_FEATURE_COLS),
        "model_version": new_version,
        "trained_at": trained_at_iso,
    }
    joblib.dump(artifact, artifact_path)

    training_run = ModelTrainingRun(
        model_version=new_version,
        artifact_path=str(artifact_path.resolve()),
        feedback_count=feedback_count,
        theft_count=theft_count,
        false_positive_count=fp_count,
        metrics_json=metrics,
        trained_at=now,
    )
    db.add(training_run)
    try:
        db.commit()
    except Exception:
        db.rollback()
        raise

    # Hot-reload the newly trained model in memory
    reload_active_model(artifact_path)

    return {
        "model_version": new_version,
        "feedback_samples_used": feedback_count,
        "theft_count": theft_count,
        "false_positive_count": fp_count,
        "base_samples_used": int(len(y_base)),
        "metrics": metrics,
        "trained_at": trained_at_iso,
    }
