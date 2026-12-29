"""Pure Polars daily kWh/kVAh changeover detection & feature engineering."""

from __future__ import annotations

import polars as pl


def analyze_daily_data(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Apply changeover detection rules on standardized daily energy data.

    Returns:
        (enriched_timeseries_df, per_meter_features_df)
    """
    if df.height == 0:
        empty_ts = df.clone()
        empty_features = pl.DataFrame(
            schema={
                "meter_id": pl.Utf8,
                "total_days": pl.Int64,
                "zero_days": pl.Int64,
                "zero_day_ratio": pl.Float64,
                "max_zero_streak": pl.Int64,
                "max_toggle_spike_kwh": pl.Float64,
                "mean_daily_kwh": pl.Float64,
                "std_daily_kwh": pl.Float64,
                "mean_nonzero_kwh": pl.Float64,
                "max_to_mean_ratio": pl.Float64,
                "mean_pf": pl.Float64,
                "toggle_spike_count": pl.Int64,
                "anomaly_count": pl.Int64,
            }
        )
        return empty_ts, empty_features

    ordered = df.sort(["meter_id", "timestamp"])

    enriched = ordered.with_columns(
        (pl.col("daily_kwh") == 0.0).fill_null(False).alias("is_zero_day"),
        pl.when(
            pl.col("daily_kvah").is_not_null() & (pl.col("daily_kvah") > 0.0)
        )
        .then((pl.col("daily_kwh") / pl.col("daily_kvah")).clip(0.0, 1.5))
        .otherwise(None)
        .alias("power_factor"),
        pl.col("daily_kwh").shift(1).over("meter_id").alias("_prev_kwh"),
    ).with_columns(
        (
            pl.col("_prev_kwh").is_not_null()
            & (pl.col("_prev_kwh") == 0.0)
            & (pl.col("daily_kwh") > 0.0)
        )
        .fill_null(False)
        .alias("flag_toggle_spike"),
        pl.when(
            pl.col("_prev_kwh").is_not_null()
            & (pl.col("_prev_kwh") == 0.0)
            & (pl.col("daily_kwh") > 0.0)
        )
        .then(pl.col("daily_kwh"))
        .otherwise(0.0)
        .alias("toggle_spike_kwh"),
    ).with_columns(
        (pl.col("is_zero_day") | pl.col("flag_toggle_spike")).alias("is_anomaly")
    ).drop(["_prev_kwh"])

    # Compute longest consecutive zero-day streak per meter_id
    run_df = enriched.with_columns(
        (
            (pl.col("is_zero_day") != pl.col("is_zero_day").shift(1).over("meter_id"))
            .fill_null(True)
            .cum_sum()
            .over("meter_id")
        ).alias("_run_id")
    )

    streak_df = (
        run_df.filter(pl.col("is_zero_day"))
        .group_by(["meter_id", "_run_id"])
        .agg(pl.len().cast(pl.Int64).alias("_streak_len"))
        .group_by("meter_id")
        .agg(pl.col("_streak_len").max().cast(pl.Int64).alias("max_zero_streak"))
    )

    features = (
        enriched.group_by("meter_id")
        .agg(
            pl.len().cast(pl.Int64).alias("total_days"),
            pl.col("is_zero_day").sum().cast(pl.Int64).alias("zero_days"),
            pl.col("flag_toggle_spike").sum().cast(pl.Int64).alias("toggle_spike_count"),
            pl.col("is_anomaly").sum().cast(pl.Int64).alias("anomaly_count"),
            pl.col("toggle_spike_kwh").max().fill_null(0.0).alias("max_toggle_spike_kwh"),
            pl.col("daily_kwh").mean().fill_null(0.0).alias("mean_daily_kwh"),
            pl.col("daily_kwh").std().fill_null(0.0).alias("std_daily_kwh"),
            pl.col("daily_kwh")
            .filter(pl.col("daily_kwh") > 0.0)
            .mean()
            .fill_null(0.0)
            .alias("mean_nonzero_kwh"),
            pl.col("daily_kwh").max().fill_null(0.0).alias("_max_daily_kwh"),
            pl.col("power_factor")
            .filter(pl.col("power_factor").is_not_null())
            .mean()
            .fill_null(0.0)
            .alias("mean_pf"),
        )
        .join(streak_df, on="meter_id", how="left")
        .with_columns(
            pl.col("max_zero_streak").fill_null(0).cast(pl.Int64),
            pl.when(pl.col("total_days") > 0)
            .then(pl.col("zero_days") / pl.col("total_days"))
            .otherwise(0.0)
            .alias("zero_day_ratio"),
            pl.when(pl.col("mean_nonzero_kwh") > 0.0)
            .then(pl.col("_max_daily_kwh") / pl.col("mean_nonzero_kwh"))
            .otherwise(0.0)
            .alias("max_to_mean_ratio"),
        )
        .select(
            [
                "meter_id",
                "total_days",
                "zero_days",
                "zero_day_ratio",
                "max_zero_streak",
                "max_toggle_spike_kwh",
                "mean_daily_kwh",
                "std_daily_kwh",
                "mean_nonzero_kwh",
                "max_to_mean_ratio",
                "mean_pf",
                "toggle_spike_count",
                "anomaly_count",
            ]
        )
        .sort("meter_id")
    )

    return enriched, features
