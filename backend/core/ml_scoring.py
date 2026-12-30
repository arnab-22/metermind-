"""Supervised ML risk scoring (daily_changeover_v1) + deterministic reason tags."""

from __future__ import annotations

import math
import threading
from pathlib import Path

import joblib
import numpy as np
import polars as pl

from backend.core.daily_engine import analyze_daily_data

MODEL_ARTIFACT_PATH = Path(__file__).resolve().parent.parent / "models" / "daily_changeover_v1.joblib"

EXPECTED_FEATURE_COLS = [
    "zero_day_ratio",
    "max_zero_streak",
    "max_toggle_spike_kwh",
    "mean_daily_kwh",
    "std_daily_kwh",
    "mean_pf",
]

INTERVAL_FEATURE_COLS = [
    "zero_load_ratio",
    "max_step_spike",
    "mean_neutral_imbalance",
    "max_phase_spread",
    "recurring_flatline_hours",
    "step_spike_count",
]


def _load_artifact_generic(path: Path, expected_cols: list[str]) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Supervised model artifact not found at '{path}'. "
            "Run 'python scripts/train_supervised_model.py' to generate it."
        )
    artifact = joblib.load(path)
    required_keys = {"model", "feature_cols", "model_version"}
    missing = required_keys - set(artifact.keys())
    if missing:
        raise RuntimeError(
            f"Invalid supervised model artifact at '{path}': missing keys {sorted(missing)}"
        )
    if list(artifact["feature_cols"]) != expected_cols:
        raise RuntimeError(
            f"Feature schema mismatch in '{path}': "
            f"expected {expected_cols}, got {list(artifact['feature_cols'])}"
        )
    return artifact


def load_model_artifact(path: Path = MODEL_ARTIFACT_PATH) -> dict:
    """Load the serialized daily supervised model bundle."""
    return _load_artifact_generic(path, EXPECTED_FEATURE_COLS)


def load_interval_model_artifact(path: Path) -> dict:
    """Load a serialized interval_3phase supervised model bundle."""
    return _load_artifact_generic(path, INTERVAL_FEATURE_COLS)


_LOCK = threading.RLock()
_ARTIFACT = load_model_artifact()
_MODEL = _ARTIFACT["model"]
FEATURE_COLS: list[str] = list(_ARTIFACT["feature_cols"])
MODEL_VERSION: str = str(_ARTIFACT["model_version"])
_ACTIVE_ARTIFACT_PATH: Path = MODEL_ARTIFACT_PATH
_TRAINED_AT: str | None = _ARTIFACT.get("trained_at")

# Optional hot-reloaded supervised model for interval_3phase mode
_INTERVAL_MODEL = None
_INTERVAL_MODEL_VERSION: str | None = None
_INTERVAL_ARTIFACT_PATH: Path | None = None
_INTERVAL_TRAINED_AT: str | None = None


def reload_active_model(path: Path | None = None) -> dict:
    """Atomically reload the active daily supervised model artifact in memory."""
    global _ARTIFACT, _MODEL, FEATURE_COLS, MODEL_VERSION, _ACTIVE_ARTIFACT_PATH, _TRAINED_AT
    target_path = Path(path).resolve() if path is not None else MODEL_ARTIFACT_PATH
    artifact = load_model_artifact(target_path)
    with _LOCK:
        _ARTIFACT = artifact
        _MODEL = artifact["model"]
        FEATURE_COLS = list(artifact["feature_cols"])
        MODEL_VERSION = str(artifact["model_version"])
        _ACTIVE_ARTIFACT_PATH = target_path
        _TRAINED_AT = artifact.get("trained_at")
    return get_active_model_info()


def reload_interval_model(path: Path) -> dict:
    """Atomically load/hot-reload an interval_3phase supervised model artifact."""
    global _INTERVAL_MODEL, _INTERVAL_MODEL_VERSION, _INTERVAL_ARTIFACT_PATH, _INTERVAL_TRAINED_AT
    target_path = Path(path).resolve()
    artifact = load_interval_model_artifact(target_path)
    with _LOCK:
        _INTERVAL_MODEL = artifact["model"]
        _INTERVAL_MODEL_VERSION = str(artifact["model_version"])
        _INTERVAL_ARTIFACT_PATH = target_path
        _INTERVAL_TRAINED_AT = artifact.get("trained_at")
    return get_interval_model_info()


def clear_interval_model() -> None:
    """Reset the optional interval supervised model (used by tests)."""
    global _INTERVAL_MODEL, _INTERVAL_MODEL_VERSION, _INTERVAL_ARTIFACT_PATH, _INTERVAL_TRAINED_AT
    with _LOCK:
        _INTERVAL_MODEL = None
        _INTERVAL_MODEL_VERSION = None
        _INTERVAL_ARTIFACT_PATH = None
        _INTERVAL_TRAINED_AT = None


def get_model_version() -> str:
    """Return the currently loaded daily model version string."""
    with _LOCK:
        return MODEL_VERSION


def get_active_model_info() -> dict:
    """Return metadata for the currently loaded daily model."""
    with _LOCK:
        return {
            "model_version": MODEL_VERSION,
            "trained_at": _TRAINED_AT,
            "artifact_path": str(_ACTIVE_ARTIFACT_PATH),
            "feature_cols": list(FEATURE_COLS),
        }


def get_interval_model_info() -> dict:
    """Return metadata for the optional loaded interval_3phase model."""
    with _LOCK:
        return {
            "model_version": _INTERVAL_MODEL_VERSION,
            "trained_at": _INTERVAL_TRAINED_AT,
            "artifact_path": str(_INTERVAL_ARTIFACT_PATH) if _INTERVAL_ARTIFACT_PATH else None,
            "feature_cols": list(INTERVAL_FEATURE_COLS),
        }


def _predict_interval_supervised_proba(interval_features_df: pl.DataFrame) -> np.ndarray | None:
    """Return calibrated probability * 100 from the optional interval model, or None if inactive."""
    with _LOCK:
        model = _INTERVAL_MODEL
    if model is None:
        return None
    missing = [c for c in INTERVAL_FEATURE_COLS if c not in interval_features_df.columns]
    if missing:
        raise ValueError(f"Missing required interval features for supervised scoring: {missing}")

    X = (
        interval_features_df.select(INTERVAL_FEATURE_COLS)
        .with_columns(
            [pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0) for c in INTERVAL_FEATURE_COLS]
        )
        .to_numpy()
    )
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    probs = model.predict_proba(X)[:, 1] * 100.0
    return np.clip(probs, 0.0, 100.0)


def _classify_risk_level(score: float) -> str:
    if score > 70.0:
        return "High"
    if score >= 40.0:
        return "Medium"
    return "Low"


def _predict_supervised_proba(daily_features_df: pl.DataFrame) -> np.ndarray:
    """Return calibrated probability * 100 in [0, 100] using the saved supervised model."""
    missing = [c for c in EXPECTED_FEATURE_COLS if c not in daily_features_df.columns]
    if missing:
        raise ValueError(f"Missing required daily features for supervised scoring: {missing}")

    X = (
        daily_features_df.select(EXPECTED_FEATURE_COLS)
        .with_columns([pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0) for c in EXPECTED_FEATURE_COLS])
        .to_numpy()
    )
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    with _LOCK:
        probs = _MODEL.predict_proba(X)[:, 1] * 100.0
    return np.clip(probs, 0.0, 100.0)


def _safe_num(val: object, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def _interval_rule_score_and_tags(row: dict) -> tuple[float, list[str]]:
    tags: list[str] = []
    score = 0.0

    zero_ratio = _safe_num(row.get("zero_load_ratio"))
    flatline_hrs = _safe_num(row.get("recurring_flatline_hours"))
    max_step = _safe_num(row.get("max_step_spike"))
    neu_imb = _safe_num(row.get("mean_neutral_imbalance"))
    phase_spread = _safe_num(row.get("max_phase_spread"))
    step_count = int(_safe_num(row.get("step_spike_count")))

    if zero_ratio >= 0.05:
        score += min(45.0, zero_ratio * 90.0)
        tags.append(
            f"Active voltage with zero/baseline load ({zero_ratio * 100:.1f}% of valid intervals)"
        )
    elif zero_ratio > 0.0:
        score += zero_ratio * 40.0

    if flatline_hrs >= 1.0:
        score += min(25.0, flatline_hrs * 2.5)
        tags.append(f"Recurring flatline ({flatline_hrs:.2f} hrs)")

    if step_count >= 1 and max_step >= 2.0:
        score += min(20.0, max_step * 2.0 + step_count * 1.5)
        tags.append(f"Abrupt current step-spike ({max_step:.2f} A max)")

    if neu_imb >= 1.5:
        score += min(15.0, (neu_imb - 1.0) * 5.0)
        tags.append(f"Phase-neutral imbalance ({neu_imb:.2f} A mean)")

    if phase_spread >= 5.0:
        score += min(10.0, (phase_spread - 4.0) * 1.5)
        tags.append(f"High 3-phase spread ({phase_spread:.2f} A max)")

    if not tags:
        tags.append("Normal consumption pattern")

    return min(100.0, max(0.0, score)), tags


def _daily_rule_score_and_tags(row: dict) -> tuple[float, list[str]]:
    tags: list[str] = []
    score = 0.0

    zero_ratio = float(row.get("zero_day_ratio") or 0.0)
    max_streak = int(row.get("max_zero_streak") or 0)
    toggle_kwh = float(row.get("max_toggle_spike_kwh") or 0.0)
    toggle_count = int(row.get("toggle_spike_count") or 0)
    max_to_mean = float(row.get("max_to_mean_ratio") or 0.0)
    mean_pf = float(row.get("mean_pf") or 0.0)

    if zero_ratio > 0.0:
        score += min(45.0, zero_ratio * 55.0)
    if max_streak >= 3:
        score += min(30.0, max_streak * 3.0)
        tags.append(f"Prolonged zero-consumption streak ({max_streak} consecutive days)")
    elif zero_ratio >= 0.2:
        tags.append(f"Elevated zero-consumption days ({zero_ratio * 100:.1f}%)")

    if toggle_count >= 1 and toggle_kwh > 0.0:
        score += min(25.0, 12.0 + toggle_count * 4.0)
        tags.append(f"Abrupt 0-to-active toggle spike ({toggle_kwh:.2f} kWh max)")

    if max_to_mean >= 2.0:
        score += min(10.0, (max_to_mean - 1.5) * 4.0)
        tags.append(f"Consumption surge ratio ({max_to_mean:.2f}x mean)")

    if 0.0 < mean_pf < 0.75:
        score += min(10.0, (0.75 - mean_pf) * 25.0)
        tags.append(f"Low average power factor ({mean_pf:.2f})")

    if not tags:
        tags.append("Normal daily energy profile")

    return min(100.0, max(0.0, score)), tags


def _rollup_interval_to_daily_ml_scores(ts_df: pl.DataFrame) -> dict[str, float]:
    """Aggregate 15-min interval kWh/kVAh to daily totals and score with supervised model."""
    if ts_df.height == 0:
        return {}

    daily_df = (
        ts_df.with_columns(pl.col("timestamp").dt.date().alias("date"))
        .group_by(["meter_id", "date"])
        .agg(
            pl.col("Int-kWh-I").fill_null(0.0).sum().alias("daily_kwh"),
            pl.col("Int-kVAh-I").fill_null(0.0).sum().alias("daily_kvah"),
        )
        .with_columns(pl.col("date").cast(pl.Datetime("us")).alias("timestamp"))
        .select(["meter_id", "timestamp", "daily_kwh", "daily_kvah"])
        .sort(["meter_id", "timestamp"])
    )
    _, daily_features = analyze_daily_data(daily_df)
    if daily_features.height == 0:
        return {}

    probs = _predict_supervised_proba(daily_features)
    return {
        str(mid): float(prob)
        for mid, prob in zip(daily_features.get_column("meter_id").to_list(), probs)
    }


def score_meters(
    features_df: pl.DataFrame,
    mode: str,
    ts_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Compute calibrated 0-100 risk scores using the supervised ML model.

    - daily_energy: risk_score = model.predict_proba(X)[:, 1] * 100
    - interval_3phase: rolls up Int-kWh-I / Int-kVAh-I to daily totals for the
      base supervised probability (0-100) and blends it with 15-minute
      electrical changeover triggers (0.75 * ml_score + 0.25 * rule_score).
    """
    current_version = get_model_version()
    if features_df.height == 0:
        return features_df.with_columns(
            pl.lit(0.0).alias("rule_score"),
            pl.lit(0.0).alias("ml_score"),
            pl.lit(0.0).alias("risk_score"),
            pl.lit("Low").alias("risk_level"),
            pl.lit("").alias("reason_tags"),
            pl.lit(mode).alias("detected_mode"),
            pl.lit(current_version).alias("model_version"),
        )

    rule_scores: list[float] = []
    final_ml_scores: list[float] = []
    risk_scores: list[float] = []
    risk_levels: list[str] = []
    reason_tags_list: list[str] = []

    if mode == "daily_energy":
        ml_probs = _predict_supervised_proba(features_df)
        for idx, row in enumerate(features_df.to_dicts()):
            r_score, tags = _daily_rule_score_and_tags(row)
            m_score = float(ml_probs[idx])
            combined = round(min(100.0, max(0.0, m_score)), 2)

            rule_scores.append(round(r_score, 2))
            final_ml_scores.append(round(m_score, 2))
            risk_scores.append(combined)
            risk_levels.append(_classify_risk_level(combined))
            reason_tags_list.append("; ".join(tags))

    elif mode == "interval_3phase":
        interval_probs = _predict_interval_supervised_proba(features_df)
        daily_ml_map = (
            _rollup_interval_to_daily_ml_scores(ts_df)
            if (interval_probs is None and ts_df is not None)
            else None
        )
        if interval_probs is not None:
            with _LOCK:
                current_version = _INTERVAL_MODEL_VERSION or current_version

        for idx, row in enumerate(features_df.to_dicts()):
            mid = str(row["meter_id"])
            r_score, tags = _interval_rule_score_and_tags(row)

            if interval_probs is not None:
                m_score = float(interval_probs[idx])
                combined = 0.75 * m_score + 0.25 * r_score
            elif daily_ml_map is not None and mid in daily_ml_map:
                m_score = float(daily_ml_map[mid])
                combined = 0.75 * m_score + 0.25 * r_score
            else:
                # Fallback if caller invoked score_meters without ts_df
                m_score = 0.0
                combined = r_score

            combined = round(min(100.0, max(0.0, combined)), 2)
            rule_scores.append(round(r_score, 2))
            final_ml_scores.append(round(m_score, 2))
            risk_scores.append(combined)
            risk_levels.append(_classify_risk_level(combined))
            reason_tags_list.append("; ".join(tags))
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return features_df.with_columns(
        pl.Series("rule_score", rule_scores, dtype=pl.Float64),
        pl.Series("ml_score", final_ml_scores, dtype=pl.Float64),
        pl.Series("risk_score", risk_scores, dtype=pl.Float64),
        pl.Series("risk_level", risk_levels, dtype=pl.Utf8),
        pl.Series("reason_tags", reason_tags_list, dtype=pl.Utf8),
        pl.lit(mode).alias("detected_mode"),
        pl.lit(current_version).alias("model_version"),
    ).sort("risk_score", descending=True)
