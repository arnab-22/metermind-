"""Pure Polars 15-minute 3-phase changeover detection & feature engineering."""

from __future__ import annotations

import polars as pl

OUTAGE_VOLTAGE_THRESHOLD = 150.0
ACTIVE_VOLTAGE_THRESHOLD = 180.0
ZERO_CURRENT_THRESHOLD = 0.2
ZERO_ENERGY_THRESHOLD = 0.005
MIN_STEP_SPIKE_AMPS = 2.0
INTERVAL_HOURS = 0.25  # 15-minute interval


def analyze_interval_data(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Apply changeover detection rules on standardized 15-minute 3-phase data.

    Returns:
        (enriched_timeseries_df, per_meter_features_df)
    """
    if df.height == 0:
        empty_ts = df.clone()
        empty_features = pl.DataFrame(
            schema={
                "meter_id": pl.Utf8,
                "total_intervals": pl.Int64,
                "valid_intervals": pl.Int64,
                "outage_intervals": pl.Int64,
                "zero_load_intervals": pl.Int64,
                "zero_load_ratio": pl.Float64,
                "max_step_spike": pl.Float64,
                "mean_neutral_imbalance": pl.Float64,
                "max_phase_spread": pl.Float64,
                "recurring_flatline_hours": pl.Float64,
                "step_spike_count": pl.Int64,
                "anomaly_count": pl.Int64,
            }
        )
        return empty_ts, empty_features

    ordered = df.sort(["meter_id", "timestamp"])

    # Step 1: Outage filter, zero/baseline load flag, rolling delta, imbalance, spread
    enriched = ordered.with_columns(
        (pl.col("Vavg").is_not_null() & (pl.col("Vavg") < OUTAGE_VOLTAGE_THRESHOLD))
        .fill_null(False)
        .alias("is_outage"),
        (
            pl.col("Iavg") - pl.col("Iavg").shift(1).over("meter_id")
        ).alias("iavg_delta"),
        (pl.col("Iavg") - pl.col("Avg_NeuCurr")).abs().alias("neutral_imbalance"),
        (
            pl.max_horizontal(["IR", "IY", "IB"]) - pl.min_horizontal(["IR", "IY", "IB"])
        ).alias("phase_spread"),
    )

    enriched = enriched.with_columns(
        (
            (~pl.col("is_outage"))
            & pl.col("Vavg").is_not_null()
            & (pl.col("Vavg") >= ACTIVE_VOLTAGE_THRESHOLD)
            & (
                (pl.col("Iavg").is_not_null() & (pl.col("Iavg") <= ZERO_CURRENT_THRESHOLD))
                | (
                    pl.col("Int-kWh-I").is_not_null()
                    & (pl.col("Int-kWh-I") <= ZERO_ENERGY_THRESHOLD)
                )
            )
        )
        .fill_null(False)
        .alias("flag_zero_load"),
        pl.col("iavg_delta").abs().alias("abs_iavg_delta"),
    )

    # Step 2: Detect abrupt toggle-back step spikes per meter
    meter_delta_stats = enriched.filter(~pl.col("is_outage")).group_by("meter_id").agg(
        pl.col("abs_iavg_delta").median().fill_null(0.0).alias("_median_abs_delta")
    )

    enriched = enriched.join(meter_delta_stats, on="meter_id", how="left").with_columns(
        pl.col("_median_abs_delta").fill_null(0.0),
        pl.col("flag_zero_load").shift(1).over("meter_id").fill_null(False).alias("_prev_zero_load"),
    )

    dynamic_threshold = pl.max_horizontal(
        pl.lit(MIN_STEP_SPIKE_AMPS),
        pl.col("_median_abs_delta") * 3.0,
    )

    enriched = enriched.with_columns(
        (
            (~pl.col("is_outage"))
            & pl.col("iavg_delta").is_not_null()
            & (
                (pl.col("iavg_delta") >= dynamic_threshold)
                | (
                    pl.col("_prev_zero_load")
                    & (pl.col("Iavg").fill_null(0.0) >= 0.5)
                    & (pl.col("iavg_delta") >= 0.5)
                )
            )
        )
        .fill_null(False)
        .alias("flag_step_spike")
    ).with_columns(
        (pl.col("flag_zero_load") | pl.col("flag_step_spike")).alias("is_anomaly")
    )

    # Step 3: Recurring flatline hours (consecutive flag_zero_load runs of length >= 2)
    run_df = enriched.with_columns(
        (
            (pl.col("flag_zero_load") != pl.col("flag_zero_load").shift(1).over("meter_id"))
            .fill_null(True)
            .cum_sum()
            .over("meter_id")
        ).alias("_run_id")
    )

    flatline_hours_df = (
        run_df.filter(pl.col("flag_zero_load"))
        .group_by(["meter_id", "_run_id"])
        .agg(pl.len().alias("_run_len"))
        .filter(pl.col("_run_len") >= 2)
        .group_by("meter_id")
        .agg((pl.col("_run_len").sum() * INTERVAL_HOURS).alias("recurring_flatline_hours"))
    )

    # Drop internal helper columns from timeseries output
    enriched = enriched.drop(["_median_abs_delta", "_prev_zero_load"])

    # Step 4: Aggregate per-meter features
    features = (
        enriched.group_by("meter_id")
        .agg(
            pl.len().cast(pl.Int64).alias("total_intervals"),
            (~pl.col("is_outage")).sum().cast(pl.Int64).alias("valid_intervals"),
            pl.col("is_outage").sum().cast(pl.Int64).alias("outage_intervals"),
            pl.col("flag_zero_load").sum().cast(pl.Int64).alias("zero_load_intervals"),
            pl.col("flag_step_spike").sum().cast(pl.Int64).alias("step_spike_count"),
            pl.col("is_anomaly").sum().cast(pl.Int64).alias("anomaly_count"),
            pl.col("iavg_delta")
            .filter(~pl.col("is_outage") & pl.col("iavg_delta").is_not_null())
            .max()
            .fill_null(0.0)
            .clip(lower_bound=0.0)
            .alias("max_step_spike"),
            pl.col("neutral_imbalance")
            .filter(~pl.col("is_outage") & pl.col("neutral_imbalance").is_not_null())
            .mean()
            .fill_null(0.0)
            .alias("mean_neutral_imbalance"),
            pl.col("phase_spread")
            .filter(~pl.col("is_outage") & pl.col("phase_spread").is_not_null())
            .max()
            .fill_null(0.0)
            .alias("max_phase_spread"),
        )
        .join(flatline_hours_df, on="meter_id", how="left")
        .with_columns(
            pl.col("recurring_flatline_hours").fill_null(0.0),
            pl.when(pl.col("valid_intervals") > 0)
            .then(pl.col("zero_load_intervals") / pl.col("valid_intervals"))
            .otherwise(0.0)
            .alias("zero_load_ratio"),
        )
        .select(
            [
                "meter_id",
                "total_intervals",
                "valid_intervals",
                "outage_intervals",
                "zero_load_intervals",
                "zero_load_ratio",
                "max_step_spike",
                "mean_neutral_imbalance",
                "max_phase_spread",
                "recurring_flatline_hours",
                "step_spike_count",
                "anomaly_count",
            ]
        )
        .sort("meter_id")
    )

    return enriched, features
