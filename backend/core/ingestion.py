"""Excel/CSV ingestion, automatic schema detection, and standardization."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Literal, Union

import polars as pl

ModeType = Literal["interval_3phase", "daily_energy"]

# Column signature sets (lowercase, stripped)
_INTERVAL_INDICATOR_COLS = {
    "interval_end_time",
    "ir",
    "iy",
    "ib",
    "vrn",
    "vyn",
    "vbn",
    "avg_neucurr",
    "int-kwh-i",
    "int-kvah-i",
    "iavg",
    "vavg",
}

_DAILY_INDICATOR_COLS = {
    "meterno",
    "end_time",
    "cons_ckwh",
    "cons_ckvah",
    "daily_kwh",
    "daily_kvah",
}

_TIMESTAMP_FORMATS = [
    "%d-%m-%Y %H:%M:%S",
    "%d-%m-%Y %H:%M",
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%m/%d/%Y %I:%M:%S %p",
    "%m/%d/%Y %I:%M %p",
    "%m-%d-%Y %I:%M:%S %p",
    "%m-%d-%Y %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S%.f",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%S%.f",
    "%Y-%m-%dT%H:%M:%SZ",
    "%Y-%m-%d",
]


def _normalize_headers(columns: list[str]) -> dict[str, str]:
    """Return mapping of lowercase stripped column name -> original name."""
    return {str(c).strip().lower(): c for c in columns}


def detect_mode(df: pl.DataFrame) -> ModeType:
    """Automatically classify a dataframe into interval_3phase or daily_energy."""
    if df.width == 0:
        raise ValueError("Uploaded file contains no columns.")

    lower_cols = set(_normalize_headers(df.columns).keys())

    phase_hits = lower_cols & {"ir", "iy", "ib", "vrn", "vyn", "vbn", "avg_neucurr", "int-kwh-i", "int-kvah-i", "interval_end_time"}
    if len(phase_hits) >= 2:
        return "interval_3phase"

    has_voltage_or_current = bool(lower_cols & {"ir", "iy", "ib", "vrn", "vyn", "vbn", "iavg", "vavg", "avg_neucurr"})
    daily_hits = lower_cols & _DAILY_INDICATOR_COLS
    if not has_voltage_or_current and ("cons_ckwh" in lower_cols or "daily_kwh" in lower_cols) and len(daily_hits) >= 2:
        return "daily_energy"

    # Broader fallback for interval files with fewer phase columns
    if len(lower_cols & _INTERVAL_INDICATOR_COLS) >= 3:
        return "interval_3phase"

    raise ValueError(
        f"Unable to detect schema mode from columns: {df.columns}. "
        "Expected either 15-minute 3-phase interval headers "
        "(e.g. meter_id, interval_end_time, IR, IY, IB, VRN, VYN, VBN, Int-kWh-I) "
        "or daily energy headers (e.g. MeterNo, End_time, Cons_CkWh, Cons_CkVAh)."
    )


def _read_excel_fallback_openpyxl(data: bytes) -> pl.DataFrame:
    """Fallback Excel reader using openpyxl when fastexcel/calamine fails."""
    import openpyxl

    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        ws = wb.active
        if ws is None:
            raise ValueError("Excel workbook contains no active worksheet.")
        rows_iter = ws.iter_rows(values_only=True)
        try:
            header_row = next(rows_iter)
        except StopIteration:
            return pl.DataFrame()

        headers = [
            str(h).strip() if h is not None and str(h).strip() != "" else f"col_{i}"
            for i, h in enumerate(header_row)
        ]
        records: list[dict[str, str | None]] = []
        for row in rows_iter:
            if row is None or all(v is None for v in row):
                continue
            record: dict[str, str | None] = {}
            for i, col_name in enumerate(headers):
                val = row[i] if i < len(row) else None
                record[col_name] = None if val is None else str(val)
            records.append(record)

        if not records:
            return pl.DataFrame(schema={h: pl.Utf8 for h in headers})
        return pl.DataFrame(records, schema={h: pl.Utf8 for h in headers})
    finally:
        wb.close()


def load_dataframe(source: Union[bytes, str, Path], filename: str | None = None) -> pl.DataFrame:
    """Load an .xlsx, .xls, or .csv file into a Polars DataFrame safely."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise ValueError(f"File not found: {path}")
        raw_bytes = path.read_bytes()
        name = filename or path.name
    elif isinstance(source, bytes):
        raw_bytes = source
        name = filename or ""
    else:
        raise ValueError("Source must be bytes, str, or Path.")

    if not raw_bytes or len(raw_bytes.strip()) == 0:
        raise ValueError("Uploaded file is empty.")

    ext = Path(name).suffix.lower()
    if not ext:
        # Detect XLSX magic bytes (PK zip header)
        ext = ".xlsx" if raw_bytes[:2] == b"PK" else ".csv"

    try:
        if ext in {".xlsx", ".xls"}:
            try:
                df = pl.read_excel(
                    io.BytesIO(raw_bytes),
                    engine="calamine",
                    infer_schema_length=0,
                )
            except Exception:
                df = _read_excel_fallback_openpyxl(raw_bytes)
        elif ext == ".csv":
            try:
                df = pl.read_csv(
                    io.BytesIO(raw_bytes),
                    infer_schema_length=0,
                    ignore_errors=True,
                )
            except Exception as exc:
                raise ValueError(f"Failed to parse CSV file: {exc}") from exc
        else:
            raise ValueError(f"Unsupported file format '{ext}'. Please upload .xlsx, .xls, or .csv.")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to read file '{name}': {exc}") from exc

    if df.height == 0 or df.width == 0:
        raise ValueError("Uploaded file contains no data rows.")

    # Strip whitespace from column names
    df = df.rename({c: str(c).strip() for c in df.columns})
    return df


def parse_timestamp_expr(col_name: str, dtype: pl.DataType) -> pl.Expr:
    """Build a Polars expression that parses mixed timestamp formats into Datetime."""
    if isinstance(dtype, pl.Datetime):
        return pl.col(col_name).cast(pl.Datetime("us"))
    if dtype == pl.Date:
        return pl.col(col_name).cast(pl.Datetime("us"))

    s = pl.col(col_name).cast(pl.Utf8, strict=False).str.strip_chars()
    candidates = [s.str.to_datetime(format=fmt, strict=False) for fmt in _TIMESTAMP_FORMATS]
    return pl.coalesce(candidates).cast(pl.Datetime("us"))


def _safe_float(df: pl.DataFrame, col_name: str | None) -> pl.Expr:
    """Cast a column to Float64 safely, returning null Float64 literal if missing."""
    if col_name is None or col_name not in df.columns:
        return pl.lit(None, dtype=pl.Float64)
    return (
        pl.col(col_name)
        .cast(pl.Utf8, strict=False)
        .str.strip_chars()
        .str.replace_all(",", "")
        .cast(pl.Float64, strict=False)
    )


def _find_col(lower_map: dict[str, str], *candidates: str) -> str | None:
    for cand in candidates:
        found = lower_map.get(cand.lower())
        if found is not None:
            return found
    return None


def standardize_interval_3phase(df: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Standardize 15-minute 3-phase interval data."""
    lower_map = _normalize_headers(df.columns)

    meter_col = _find_col(lower_map, "meter_id", "meterno", "meter_no", "meterid")
    time_col = _find_col(lower_map, "interval_end_time", "end_time", "timestamp", "datetime")

    if meter_col is None or time_col is None:
        raise ValueError(
            "Interval 3-phase mode requires meter_id and interval_end_time columns. "
            f"Found: {df.columns}"
        )

    ir_col = _find_col(lower_map, "ir", "i_r")
    iy_col = _find_col(lower_map, "iy", "i_y")
    ib_col = _find_col(lower_map, "ib", "i_b")
    vrn_col = _find_col(lower_map, "vrn", "v_r", "vr")
    vyn_col = _find_col(lower_map, "vyn", "v_y", "vy")
    vbn_col = _find_col(lower_map, "vbn", "v_b", "vb")
    iavg_col = _find_col(
        lower_map, "iavg", "avg_phase_current", "phase_current", "load_current", "i_avg"
    )
    vavg_col = _find_col(lower_map, "vavg", "avg_voltage", "voltage", "v_avg")
    neu_col = _find_col(
        lower_map, "avg_neucurr", "avg_neutral_current", "neutral_current", "neut_curr", "i_n", "inutp"
    )
    kwh_col = _find_col(lower_map, "int-kwh-i", "int_kwh_i", "kwh")
    kvah_col = _find_col(lower_map, "int-kvah-i", "int_kvah_i", "kvah")

    out = df.select(
        pl.col(meter_col).cast(pl.Utf8, strict=False).str.strip_chars().alias("meter_id"),
        parse_timestamp_expr(time_col, df.schema[time_col]).alias("timestamp"),
        _safe_float(df, ir_col).alias("IR"),
        _safe_float(df, iy_col).alias("IY"),
        _safe_float(df, ib_col).alias("IB"),
        _safe_float(df, vrn_col).alias("VRN"),
        _safe_float(df, vyn_col).alias("VYN"),
        _safe_float(df, vbn_col).alias("VBN"),
        _safe_float(df, iavg_col).alias("Iavg"),
        _safe_float(df, vavg_col).alias("Vavg"),
        _safe_float(df, neu_col).alias("Avg_NeuCurr"),
        _safe_float(df, kwh_col).alias("Int-kWh-I"),
        _safe_float(df, kvah_col).alias("Int-kVAh-I"),
    )

    # Filter invalid meter_id or timestamp rows
    raw_rows = out.height
    out = out.filter(
        pl.col("meter_id").is_not_null()
        & (pl.col("meter_id") != "")
        & pl.col("timestamp").is_not_null()
    )

    if out.height == 0:
        raise ValueError("No valid rows remained after parsing meter_id and interval_end_time.")

    # Compute 3-phase fallback Iavg if missing or all-null
    computed_iavg = False
    if out.get_column("Iavg").is_null().all():
        out = out.with_columns(pl.mean_horizontal(["IR", "IY", "IB"]).alias("Iavg"))
        computed_iavg = True
    else:
        # Fill individual nulls where phase values exist
        out = out.with_columns(
            pl.col("Iavg").fill_null(pl.mean_horizontal(["IR", "IY", "IB"])).alias("Iavg")
        )

    # Compute 3-phase fallback Vavg if missing or all-null
    computed_vavg = False
    if out.get_column("Vavg").is_null().all():
        out = out.with_columns(pl.mean_horizontal(["VRN", "VYN", "VBN"]).alias("Vavg"))
        computed_vavg = True
    else:
        out = out.with_columns(
            pl.col("Vavg").fill_null(pl.mean_horizontal(["VRN", "VYN", "VBN"])).alias("Vavg")
        )

    out = out.sort(["meter_id", "timestamp"])

    meta = {
        "raw_rows": raw_rows,
        "clean_rows": out.height,
        "dropped_rows": raw_rows - out.height,
        "meter_count": int(out.get_column("meter_id").n_unique()),
        "computed_iavg_fallback": computed_iavg,
        "computed_vavg_fallback": computed_vavg,
    }
    return out, meta


def standardize_daily_energy(df: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Standardize daily energy (kWh/kVAh) register data."""
    lower_map = _normalize_headers(df.columns)

    meter_col = _find_col(lower_map, "meterno", "meter_id", "meter_no", "meterid")
    time_col = _find_col(lower_map, "end_time", "timestamp", "date", "datetime")
    kwh_col = _find_col(lower_map, "cons_ckwh", "daily_kwh", "kwh")
    kvah_col = _find_col(lower_map, "cons_ckvah", "daily_kvah", "kvah")

    if meter_col is None or time_col is None or kwh_col is None:
        raise ValueError(
            "Daily energy mode requires MeterNo, End_time, and Cons_CkWh columns. "
            f"Found: {df.columns}"
        )

    # Preserve any optional voltage / phase current / neutral current columns present
    ir_col = _find_col(lower_map, "ir", "i_r")
    iy_col = _find_col(lower_map, "iy", "i_y")
    ib_col = _find_col(lower_map, "ib", "i_b")
    vrn_col = _find_col(lower_map, "vrn", "v_r", "vr")
    vyn_col = _find_col(lower_map, "vyn", "v_y", "vy")
    vbn_col = _find_col(lower_map, "vbn", "v_b", "vb")
    iavg_col = _find_col(
        lower_map, "iavg", "avg_phase_current", "phase_current", "load_current", "i_avg"
    )
    vavg_col = _find_col(lower_map, "vavg", "avg_voltage", "voltage", "v_avg")
    neu_col = _find_col(
        lower_map, "avg_neucurr", "avg_neutral_current", "neutral_current", "neut_curr", "i_n", "inutp"
    )
    has_electrical = any(
        c is not None for c in (ir_col, iy_col, ib_col, vrn_col, vyn_col, vbn_col, iavg_col, vavg_col, neu_col)
    )

    select_exprs = [
        pl.col(meter_col).cast(pl.Utf8, strict=False).str.strip_chars().alias("meter_id"),
        parse_timestamp_expr(time_col, df.schema[time_col]).alias("timestamp"),
        _safe_float(df, kwh_col).alias("daily_kwh"),
        _safe_float(df, kvah_col).alias("daily_kvah"),
    ]
    if has_electrical:
        select_exprs.extend(
            [
                _safe_float(df, ir_col).alias("IR"),
                _safe_float(df, iy_col).alias("IY"),
                _safe_float(df, ib_col).alias("IB"),
                _safe_float(df, vrn_col).alias("VRN"),
                _safe_float(df, vyn_col).alias("VYN"),
                _safe_float(df, vbn_col).alias("VBN"),
                _safe_float(df, iavg_col).alias("Iavg"),
                _safe_float(df, vavg_col).alias("Vavg"),
                _safe_float(df, neu_col).alias("Avg_NeuCurr"),
            ]
        )

    out = df.select(select_exprs)

    if has_electrical:
        if out.get_column("Iavg").is_null().all():
            out = out.with_columns(pl.mean_horizontal(["IR", "IY", "IB"]).alias("Iavg"))
        else:
            out = out.with_columns(
                pl.col("Iavg").fill_null(pl.mean_horizontal(["IR", "IY", "IB"])).alias("Iavg")
            )
        if out.get_column("Vavg").is_null().all():
            out = out.with_columns(pl.mean_horizontal(["VRN", "VYN", "VBN"]).alias("Vavg"))
        else:
            out = out.with_columns(
                pl.col("Vavg").fill_null(pl.mean_horizontal(["VRN", "VYN", "VBN"])).alias("Vavg")
            )

    raw_rows = out.height
    null_kwh_rows = int(out.get_column("daily_kwh").is_null().sum())

    out = out.filter(
        pl.col("meter_id").is_not_null()
        & (pl.col("meter_id") != "")
        & pl.col("timestamp").is_not_null()
        & pl.col("daily_kwh").is_not_null()
    )

    if out.height == 0:
        raise ValueError("No valid rows remained after dropping null daily_kwh and invalid timestamps.")

    out = out.sort(["meter_id", "timestamp"])

    meta = {
        "raw_rows": raw_rows,
        "clean_rows": out.height,
        "dropped_rows": raw_rows - out.height,
        "dropped_null_kwh_rows": null_kwh_rows,
        "meter_count": int(out.get_column("meter_id").n_unique()),
    }
    return out, meta


def ingest_and_standardize(
    source: Union[bytes, str, Path],
    filename: str | None = None,
) -> tuple[ModeType, pl.DataFrame, dict]:
    """Load file, detect schema mode, and return standardized DataFrame + metadata."""
    raw_df = load_dataframe(source, filename=filename)
    mode = detect_mode(raw_df)
    if mode == "interval_3phase":
        clean_df, meta = standardize_interval_3phase(raw_df)
    else:
        clean_df, meta = standardize_daily_energy(raw_df)
    return mode, clean_df, meta
