"""IsolationForest anomaly scoring + deterministic 0-100 risk engine & reason tags."""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.ensemble import IsolationForest


def _classify_risk_level(score: float) -> str:
    if score > 70.0:
        return "High"
    if score >= 40.0:
        return "Medium"
    return "Low"


def _compute_isolation_forest_scores(X: np.ndarray) -> np.ndarray | None:
    """Return normalized anomaly scores in [0, 100], or None if n < 3."""
    n = X.shape[0]
    if n < 3:
        return None

    X_clean = np.nan_to_num(X.astype(float), nan=0.0, posinf=0.0, neginf=0.0)

    # If all rows are identical, IsolationForest yields uniform scores -> return zeros
    if np.all(np.std(X_clean, axis=0) == 0.0):
        return np.zeros(n, dtype=float)

    clf = IsolationForest(
        n_estimators=100,
        contamination="auto",
        random_state=42,
    )
    clf.fit(X_clean)
    # Higher raw score_samples => more normal; invert so higher => more anomalous
    raw_anomaly = -clf.score_samples(X_clean)
    min_s, max_s = float(raw_anomaly.min()), float(raw_anomaly.max())
    if max_s - min_s < 1e-9:
        return np.zeros(n, dtype=float)
    return ((raw_anomaly - min_s) / (max_s - min_s)) * 100.0


def _score_interval_row(row: dict) -> tuple[float, list[str]]:
    tags: list[str] = []
    score = 0.0

    zero_ratio = float(row.get("zero_load_ratio") or 0.0)
    flatline_hrs = float(row.get("recurring_flatline_hours") or 0.0)
    max_step = float(row.get("max_step_spike") or 0.0)
    neu_imb = float(row.get("mean_neutral_imbalance") or 0.0)
    phase_spread = float(row.get("max_phase_spread") or 0.0)
    step_count = int(row.get("step_spike_count") or 0)

    # Deterministic rule weights (sum capped at 100)
    if zero_ratio >= 0.05:
        score += min(45.0, zero_ratio * 90.0)
        tags.append(f"Active voltage with zero/baseline load ({zero_ratio * 100:.1f}% of valid intervals)")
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


def _score_daily_row(row: dict) -> tuple[float, list[str]]:
    tags: list[str] = []
    score = 0.0

    zero_ratio = float(row.get("zero_day_ratio") or 0.0)
    max_streak = int(row.get("max_zero_streak") or 0)
    toggle_kwh = float(row.get("max_toggle_spike_kwh") or 0.0)
    toggle_count = int(row.get("toggle_spike_count") or 0)
    max_to_mean = float(row.get("max_to_mean_ratio") or 0.0)
    mean_pf = float(row.get("mean_pf") or 0.0)

    # Zero-consumption ratio & streak carry heavy weight for changeover theft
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


def score_meters(features_df: pl.DataFrame, mode: str) -> pl.DataFrame:
    """Combine IsolationForest and deterministic rules into 0-100 risk scores."""
    if features_df.height == 0:
        return features_df.with_columns(
            pl.lit(0.0).alias("rule_score"),
            pl.lit(0.0).alias("ml_score"),
            pl.lit(0.0).alias("risk_score"),
            pl.lit("Low").alias("risk_level"),
            pl.lit("").alias("reason_tags"),
            pl.lit(mode).alias("detected_mode"),
        )

    if mode == "interval_3phase":
        ml_cols = [
            "zero_load_ratio",
            "max_step_spike",
            "mean_neutral_imbalance",
            "recurring_flatline_hours",
        ]
        row_scorer = _score_interval_row
    elif mode == "daily_energy":
        ml_cols = [
            "zero_day_ratio",
            "max_zero_streak",
            "max_toggle_spike_kwh",
            "mean_daily_kwh",
            "mean_pf",
        ]
        row_scorer = _score_daily_row
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    X = features_df.select(ml_cols).fill_null(0.0).to_numpy()
    ml_scores = _compute_isolation_forest_scores(X)

    rule_scores: list[float] = []
    final_ml_scores: list[float] = []
    risk_scores: list[float] = []
    risk_levels: list[str] = []
    reason_tags_list: list[str] = []

    for idx, row in enumerate(features_df.to_dicts()):
        r_score, tags = row_scorer(row)
        rule_scores.append(round(r_score, 2))
        if ml_scores is not None:
            m_score = float(ml_scores[idx])
            combined = 0.70 * r_score + 0.30 * m_score
        else:
            m_score = 0.0
            combined = r_score

        combined = round(min(100.0, max(0.0, combined)), 2)
        final_ml_scores.append(round(m_score, 2))
        risk_scores.append(combined)
        risk_levels.append(_classify_risk_level(combined))
        reason_tags_list.append("; ".join(tags))

    return features_df.with_columns(
        pl.Series("rule_score", rule_scores, dtype=pl.Float64),
        pl.Series("ml_score", final_ml_scores, dtype=pl.Float64),
        pl.Series("risk_score", risk_scores, dtype=pl.Float64),
        pl.Series("risk_level", risk_levels, dtype=pl.Utf8),
        pl.Series("reason_tags", reason_tags_list, dtype=pl.Utf8),
        pl.lit(mode).alias("detected_mode"),
    ).sort("risk_score", descending=True)
