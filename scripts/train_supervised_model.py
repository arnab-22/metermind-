"""Train supervised daily changeover classifier for MeterMind.

Loads:
  - "ok meters data.xlsx" (15-min interval data aggregated to daily kWh/kVAh, label = 0)
  - "suspect meter data.xlsx" (daily register data with null daily_kwh dropped, label = 1)

Extracts 6 per-meter features via backend/core/daily_engine.py, evaluates with
5-fold StratifiedKFold CV, trains the final Pipeline on all meters, and saves
the model bundle to backend/models/daily_changeover_v1.joblib.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.daily_engine import analyze_daily_data  # noqa: E402
from backend.core.ingestion import ingest_and_standardize  # noqa: E402

FEATURE_COLS = [
    "zero_day_ratio",
    "max_zero_streak",
    "max_toggle_spike_kwh",
    "mean_daily_kwh",
    "std_daily_kwh",
    "mean_pf",
]

OK_FILE = PROJECT_ROOT / "ok meters data.xlsx"
SUSPECT_FILE = PROJECT_ROOT / "suspect meter data.xlsx"
MODEL_OUTPUT_PATH = PROJECT_ROOT / "backend" / "models" / "daily_changeover_v1.joblib"


def load_ok_daily() -> pl.DataFrame:
    """Load 15-min interval OK meters and aggregate Int-kWh-I / Int-kVAh-I to daily."""
    mode, df, _ = ingest_and_standardize(OK_FILE)
    if mode != "interval_3phase":
        raise ValueError(f"Expected interval_3phase for {OK_FILE.name}, got {mode}")

    daily_df = (
        df.with_columns(pl.col("timestamp").dt.date().alias("date"))
        .group_by(["meter_id", "date"])
        .agg(
            pl.col("Int-kWh-I").fill_null(0.0).sum().alias("daily_kwh"),
            pl.col("Int-kVAh-I").fill_null(0.0).sum().alias("daily_kvah"),
        )
        .with_columns(pl.col("date").cast(pl.Datetime("us")).alias("timestamp"))
        .select(["meter_id", "date", "timestamp", "daily_kwh", "daily_kvah"])
        .sort(["meter_id", "date"])
    )
    return daily_df


def load_suspect_daily() -> pl.DataFrame:
    """Load daily energy suspect meters (null daily_kwh already dropped)."""
    mode, df, _ = ingest_and_standardize(SUSPECT_FILE)
    if mode != "daily_energy":
        raise ValueError(f"Expected daily_energy for {SUSPECT_FILE.name}, got {mode}")

    daily_df = (
        df.with_columns(pl.col("timestamp").dt.date().alias("date"))
        .select(["meter_id", "date", "timestamp", "daily_kwh", "daily_kvah"])
        .sort(["meter_id", "date"])
    )
    return daily_df


def build_training_dataset() -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """Build combined per-meter feature table, X matrix, and y label vector."""
    ok_daily = load_ok_daily()
    suspect_daily = load_suspect_daily()

    _, ok_features = analyze_daily_data(ok_daily)
    _, suspect_features = analyze_daily_data(suspect_daily)

    ok_features = ok_features.with_columns(pl.lit(0).cast(pl.Int64).alias("label"))
    suspect_features = suspect_features.with_columns(pl.lit(1).cast(pl.Int64).alias("label"))

    combined = pl.concat([ok_features, suspect_features], how="vertical").sort("meter_id")

    X = combined.select(FEATURE_COLS).fill_null(0.0).to_numpy().astype(float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = combined.get_column("label").to_numpy().astype(int)
    return combined, X, y


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", random_state=42)),
        ]
    )


def evaluate_cv(X: np.ndarray, y: np.ndarray, n_splits: int = 5) -> dict[str, float]:
    """Evaluate pipeline using StratifiedKFold cross-validation."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    accs, precs, recs, f1s, aucs = [], [], [], [], []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        pipe = build_pipeline()
        pipe.fit(X[train_idx], y[train_idx])
        y_pred = pipe.predict(X[test_idx])
        y_prob = pipe.predict_proba(X[test_idx])[:, 1]

        acc = accuracy_score(y[test_idx], y_pred)
        prec = precision_score(y[test_idx], y_pred, zero_division=0)
        rec = recall_score(y[test_idx], y_pred, zero_division=0)
        f1 = f1_score(y[test_idx], y_pred, zero_division=0)
        auc = roc_auc_score(y[test_idx], y_prob)

        accs.append(acc)
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)
        aucs.append(auc)
        print(
            f"  Fold {fold}: Accuracy={acc:.4f}  Precision={prec:.4f}  "
            f"Recall={rec:.4f}  F1={f1:.4f}  ROC-AUC={auc:.4f}"
        )

    metrics = {
        "accuracy": float(np.mean(accs)),
        "precision": float(np.mean(precs)),
        "recall": float(np.mean(recs)),
        "f1": float(np.mean(f1s)),
        "roc_auc": float(np.mean(aucs)),
    }
    return metrics


def main() -> None:
    print("Loading datasets and extracting daily per-meter features...")
    combined, X, y = build_training_dataset()
    n_ok = int((y == 0).sum())
    n_suspect = int((y == 1).sum())
    print(f"Total meters: {len(y)} (OK label=0: {n_ok}, Suspect label=1: {n_suspect})")
    print(f"Features: {FEATURE_COLS}")

    print("\n5-Fold StratifiedKFold Cross-Validation:")
    metrics = evaluate_cv(X, y, n_splits=5)
    print("\nMean CV Metrics:")
    print(f"  Accuracy : {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall   : {metrics['recall']:.4f}")
    print(f"  F1       : {metrics['f1']:.4f}")
    print(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")

    # Train final model on all meters
    final_model = build_pipeline()
    final_model.fit(X, y)

    artifact = {
        "model": final_model,
        "feature_cols": FEATURE_COLS,
        "model_version": "supervised_v1",
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_OUTPUT_PATH)
    print(f"\nSaved model artifact to: {MODEL_OUTPUT_PATH}")
    print(f"Model version: {artifact['model_version']} | Trained at: {artifact['trained_at']}")


if __name__ == "__main__":
    main()
