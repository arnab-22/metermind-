"""4-Stage Smart Ingestion Gatekeeper for MeterMind.

Stage 1 — Relevance Gate & Header Matching (SHA-256 signature, exact aliases,
          rapidfuzz fuzzy matching with negative guardrails, value fingerprinting)
Stage 2 — Self-Standardization into Canonical Polars Schema (missing sensors stay null,
          unit inference & scaling, cumulative .diff() + rollover handling,
          dedup, dynamic median interval_minutes, 3-phase averages)
Stage 3 — Declarative Schema Validation via pandera.polars (lazy=True, preserves theft signals)
Stage 4 — Capability Routing & Downstream Compatibility
"""

from __future__ import annotations

import hashlib
import io
import logging
import math
import re
import tempfile
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal, Union

import pandera.polars as pa
import polars as pl
from rapidfuzz import fuzz

from backend.config import settings

logger = logging.getLogger(__name__)

ModeType = Literal["interval_3phase", "daily_energy"]
DecisionType = Literal["accept", "confirm_mapping", "reject"]

CANONICAL_COLS = [
    "meter_id",
    "timestamp",
    "voltage_avg",
    "v_r",
    "v_y",
    "v_b",
    "i_phase_avg",
    "i_r",
    "i_y",
    "i_b",
    "i_neutral_avg",
    "energy_kwh",
    "energy_kvah",
    "pf",
]

# Exact aliases per canonical field (lowercased, punctuation-normalized)
_EXACT_ALIASES: dict[str, list[str]] = {
    "meter_id": ["meter_id", "meterno", "meter_no", "meterid", "msn", "serial_no", "consumer_id", "meter_number", "device_id"],
    "timestamp": ["interval_end_time", "end_time", "timestamp", "datetime", "date_time", "reading_time", "date", "time", "read_time", "interval_time"],
    "voltage_avg": ["vavg", "avg_voltage", "voltage", "v_avg", "volt_avg", "mean_voltage", "phase_voltage"],
    "v_r": ["vrn", "v_r", "vr", "v_rn", "voltage_r", "r_voltage", "v1"],
    "v_y": ["vyn", "v_y", "vy", "v_yn", "voltage_y", "y_voltage", "v2"],
    "v_b": ["vbn", "v_b", "vb", "v_bn", "voltage_b", "b_voltage", "v3"],
    "i_phase_avg": ["iavg", "avg_phase_current", "phase_current", "load_current", "i_avg", "avg_current", "current_avg", "current", "iload"],
    "i_r": ["ir", "i_r", "current_r", "r_current", "i1"],
    "i_y": ["iy", "i_y", "current_y", "y_current", "i2"],
    "i_b": ["ib", "i_b", "current_b", "b_current", "i3"],
    "i_neutral_avg": ["avg_neucurr", "avg_neutral_current", "neutral_current", "neut_curr", "i_n", "inutp", "i_neutral", "neutral_curr", "in_avg"],
    "energy_kwh": ["int-kwh-i", "int_kwh_i", "cons_ckwh", "daily_kwh", "kwh", "kwh_i", "energy_kwh", "import_kwh", "active_energy", "consumption_kwh", "kwh_import", "energy", "wh", "import_wh", "consumption"],
    "energy_kvah": ["int-kvah-i", "int_kvah_i", "cons_ckvah", "daily_kvah", "kvah", "kvah_i", "energy_kvah", "import_kvah", "apparent_energy", "consumption_kvah", "kvah_import", "vah"],
    "pf": ["pf", "power_factor", "avg_pf", "powerfactor", "cos_phi"],
}

# Fuzzy matching synonyms (used only on leftover unmatched columns)
_FUZZY_SYNONYMS: dict[str, list[str]] = {
    "meter_id": ["meter id", "meter number", "device serial", "consumer meter"],
    "timestamp": ["interval timestamp", "reading datetime", "billing date", "end datetime"],
    "voltage_avg": ["average voltage", "mean voltage", "line voltage", "supply voltage"],
    "v_r": ["phase r voltage", "voltage r phase", "vrn volts"],
    "v_y": ["phase y voltage", "voltage y phase", "vyn volts"],
    "v_b": ["phase b voltage", "voltage b phase", "vbn volts"],
    "i_phase_avg": ["average phase current", "mean load current", "line current", "phase current"],
    "i_r": ["phase r current", "r phase amps"],
    "i_y": ["phase y current", "y phase amps"],
    "i_b": ["phase b current", "b phase amps"],
    "i_neutral_avg": ["neutral current", "average neutral current", "neutral amps"],
    "energy_kwh": ["active energy import", "interval energy kwh", "consumption kwh", "energy consumption"],
    "energy_kvah": ["apparent energy import", "interval kvah", "consumption kvah"],
    "pf": ["power factor", "average power factor"],
}

_EXPORT_EXCLUSION_TOKENS = {"export", "injected", "solar", "generation", "gen", "reverse"}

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
    "%d-%m-%Y",
    "%d/%m/%Y",
]

_UNIT_PATTERNS = [
    (re.compile(r"(?:\(|\[|_|[\s-])\s*(kwh)\s*(?:\)|\]|$)", re.I), "kwh"),
    (re.compile(r"(?:\(|\[|_|[\s-])\s*(kvah)\s*(?:\)|\]|$)", re.I), "kvah"),
    (re.compile(r"(?:\(|\[|_|[\s-])\s*(wh)\s*(?:\)|\]|$)", re.I), "wh"),
    (re.compile(r"(?:\(|\[|_|[\s-])\s*(ma)\s*(?:\)|\]|$)", re.I), "ma"),
    (re.compile(r"(?:\(|\[|_|[\s-])\s*(kv)\s*(?:\)|\]|$)", re.I), "kv"),
    (re.compile(r"(?:\(|\[|_|[\s-])\s*(amps?|a)\s*(?:\)|\]|$)", re.I), "a"),
    (re.compile(r"(?:\(|\[|_|[\s-])\s*(volts?|v)\s*(?:\)|\]|$)", re.I), "v"),
    (re.compile(r"(?:\(|\[|_|[\s-])\s*(%|pct|percent)\s*(?:\)|\]|$)", re.I), "%"),
]

_INTERVAL_INDICATOR_COLS = {
    "interval_end_time",
    "ir", "iy", "ib", "i_r", "i_y", "i_b",
    "vrn", "vyn", "vbn", "v_r", "v_y", "v_b",
    "avg_neucurr", "avg_neutral_current", "neutral_current", "i_n",
    "int-kwh-i", "int-kvah-i",
    "iavg", "vavg", "avg_phase_current", "avg_voltage", "voltage", "load_current",
}

_DAILY_INDICATOR_COLS = {
    "meterno", "end_time", "cons_ckwh", "cons_ckvah", "daily_kwh", "daily_kvah",
}


# ---------------------------------------------------------------------------
# Header Normalization, Signatures & Unit Hints
# ---------------------------------------------------------------------------
def normalize_header(raw_header: str) -> str:
    """Lowercase, strip punctuation/extra whitespace, and drop trailing parenthetical units."""
    s = str(raw_header).strip().lower()
    # Strip trailing parenthetical/bracketed unit text for matching
    s_no_unit = re.sub(r"\s*[\(\[][^)\]]*[\)\]]\s*", " ", s)
    s_clean = re.sub(r"[^a-z0-9]+", "_", s_no_unit).strip("_")
    return s_clean or re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def extract_unit_hint(raw_header: str) -> str | None:
    """Extract unit hint such as 'wh', 'kwh', 'kvah', 'ma', 'a', 'kv', 'v', '%'."""
    s = str(raw_header).strip().lower()
    for pattern, unit in _UNIT_PATTERNS:
        if pattern.search(s):
            return unit
    return None


def compute_header_signature(headers: list[str]) -> str:
    """Deterministic SHA-256 signature from sorted normalized header names."""
    normed = sorted(normalize_header(h) for h in headers if str(h).strip())
    payload = "|".join(normed).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _normalize_headers(columns: list[str]) -> dict[str, str]:
    """Return mapping of lowercase stripped column name -> original name (legacy helper)."""
    return {str(c).strip().lower(): c for c in columns}


def _find_col(lower_map: dict[str, str], *candidates: str) -> str | None:
    for cand in candidates:
        found = lower_map.get(cand.lower())
        if found is not None:
            return found
    return None


def _is_export_column(raw_header: str) -> bool:
    tokens = set(re.split(r"[^a-z0-9]+", str(raw_header).lower()))
    return bool(tokens & _EXPORT_EXCLUSION_TOKENS)


def _is_kvah_column(raw_header: str) -> bool:
    low = str(raw_header).lower()
    return ("kvah" in low) or bool(re.search(r"\bkva\b", low))


def _is_kwh_column(raw_header: str) -> bool:
    low = str(raw_header).lower()
    return ("kwh" in low) or bool(re.search(r"\bkw\b", low))


# ---------------------------------------------------------------------------
# File Loading (Low-RAM Single-Pass Calamine + Read-Only OpenPyXL Fallback)
# ---------------------------------------------------------------------------
def _deduplicate_headers(raw_headers: list[Any]) -> list[str]:
    """Trim header names, fill blanks, and disambiguate duplicates cleanly."""
    seen: dict[str, int] = {}
    out: list[str] = []
    for i, h in enumerate(raw_headers):
        base = str(h).strip() if h is not None and str(h).strip() != "" else f"col_{i}"
        count = seen.get(base, 0) + 1
        seen[base] = count
        out.append(base if count == 1 else f"{base}_{count}")
    return out


def _score_preview_row(row_vals: list[Any]) -> int:
    """Score a candidate header row by matching known meter schema aliases/tokens."""
    non_empty = [str(v).strip() for v in row_vals if v is not None and str(v).strip() != ""]
    if len(non_empty) < 2:
        return 0
    # Penalize banner rows that have only 1-2 long text cells
    avg_len = sum(len(s) for s in non_empty) / len(non_empty)
    if avg_len > 45:
        return 0

    all_aliases: set[str] = set()
    for aliases in _EXACT_ALIASES.values():
        for a in aliases:
            all_aliases.add(normalize_header(a))

    hits = 0
    for cell in non_empty:
        norm = normalize_header(cell)
        if not norm:
            continue
        if norm in all_aliases:
            hits += 3
        elif any(tok in norm for tok in ("meter", "date", "time", "volt", "curr", "kwh", "kvah", "pf")):
            hits += 1
    return hits


def _detect_best_sheet_and_header_calamine(
    path: Path,
    sheet_names: list[str],
    preview_rows: int,
) -> tuple[str, int]:
    """Preview only the top N rows of candidate sheets to find best sheet & header_row index."""
    best_sheet = sheet_names[0]
    best_header_row = 0
    best_score = -1

    peek_cap = max(1, settings.max_excel_sheets_peek)
    if len(sheet_names) > peek_cap:
        logger.warning(
            "Workbook '%s' has %d sheets; peeking only the first %d.",
            path.name,
            len(sheet_names),
            peek_cap,
        )

    for sheet in sheet_names[:peek_cap]:
        try:
            prev = pl.read_excel(
                path,
                sheet_name=sheet,
                engine="calamine",
                has_header=False,
                read_options={"n_rows": preview_rows},
                infer_schema_length=0,
                drop_empty_rows=False,
                raise_if_empty=False,
            )
        except Exception:
            continue
        if prev.height == 0 or prev.width == 0:
            continue

        for r_idx in range(prev.height):
            vals = list(prev.row(r_idx))
            sc = _score_preview_row(vals)
            if sc > best_score:
                best_score = sc
                best_sheet = sheet
                best_header_row = r_idx

    return best_sheet, best_header_row


def _read_excel_calamine_with_meta(path: Path) -> tuple[pl.DataFrame, str]:
    """Discover sheets, preview top rows, and read ONLY the target sheet once via calamine."""
    import fastexcel

    reader = fastexcel.read_excel(path)
    sheet_names = list(reader.sheet_names)
    if not sheet_names:
        raise ValueError("Excel workbook contains no worksheets.")

    preview_rows = max(5, settings.excel_preview_rows)
    target_sheet, header_row = _detect_best_sheet_and_header_calamine(
        path, sheet_names, preview_rows
    )

    # Single full read of ONLY the target sheet with safe string inference
    df = pl.read_excel(
        path,
        sheet_name=target_sheet,
        engine="calamine",
        has_header=True,
        read_options={"header_row": header_row},
        infer_schema_length=0,
    )
    df = df.rename(dict(zip(df.columns, _deduplicate_headers(df.columns))))
    return df, "calamine"


def _format_excel_cell(val: Any) -> str | None:
    if val is None or val == "":
        return None
    if isinstance(val, datetime):
        return val.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(val, date):
        return datetime(val.year, val.month, val.day).strftime("%Y-%m-%d %H:%M:%S")
    return str(val)


def _read_excel_fallback_openpyxl(source: Union[bytes, Path]) -> pl.DataFrame:
    """Fallback streaming read-only Excel reader using openpyxl."""
    import openpyxl

    if isinstance(source, Path) and source.suffix.lower() == ".xls":
        raise ValueError(
            "Legacy binary .xls format is not supported by the openpyxl fallback. "
            "Please re-save the file as .xlsx or .csv and re-upload."
        )

    wb = openpyxl.load_workbook(
        io.BytesIO(source) if isinstance(source, bytes) else str(source),
        read_only=True,
        data_only=True,
    )
    try:
        peek_cap = max(1, settings.max_excel_sheets_peek)
        all_names = list(wb.sheetnames)
        if len(all_names) > peek_cap:
            logger.warning(
                "openpyxl fallback: workbook has %d sheets; peeking only the first %d.",
                len(all_names),
                peek_cap,
            )

        # Skip non-worksheet tabs (e.g., chartsheets) safely
        worksheet_names = [
            name for name in all_names if hasattr(wb[name], "iter_rows")
        ][:peek_cap]
        if not worksheet_names:
            raise ValueError("Excel workbook contains no readable worksheets.")

        # Preview top rows of each sheet to select target sheet and header row
        preview_rows = max(5, settings.excel_preview_rows)
        best_sheet = worksheet_names[0]
        best_header_row = 0
        best_score = -1

        for sname in worksheet_names:
            ws_prev = wb[sname]
            if hasattr(ws_prev, "reset_dimensions"):
                try:
                    ws_prev.reset_dimensions()
                except Exception:
                    pass
            for r_idx, row in enumerate(ws_prev.iter_rows(values_only=True)):
                if r_idx >= preview_rows:
                    break
                if row is None:
                    continue
                sc = _score_preview_row(list(row))
                if sc > best_score:
                    best_score = sc
                    best_sheet = sname
                    best_header_row = r_idx

        ws = wb[best_sheet]
        if hasattr(ws, "reset_dimensions"):
            try:
                ws.reset_dimensions()
            except Exception:
                pass
        rows_iter = ws.iter_rows(values_only=True)
        header_row = None
        for r_idx, row in enumerate(rows_iter):
            if r_idx == best_header_row:
                header_row = row
                break
        if header_row is None:
            return pl.DataFrame()

        headers = _deduplicate_headers(list(header_row))
        col_data: dict[str, list[str | None]] = {h: [] for h in headers}
        for row in rows_iter:
            if row is None or all(v is None for v in row):
                continue
            for i, col_name in enumerate(headers):
                val = row[i] if i < len(row) else None
                col_data[col_name].append(_format_excel_cell(val))

        if not col_data[headers[0]]:
            return pl.DataFrame(schema={h: pl.Utf8 for h in headers})
        return pl.DataFrame(col_data, schema={h: pl.Utf8 for h in headers})
    finally:
        wb.close()


def load_dataframe_with_meta(
    source: Union[bytes, str, Path],
    filename: str | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Load an .xlsx, .xls, or .csv file into Polars and return (df, loader_meta)."""
    t0 = time.perf_counter()
    tmp_path: Path | None = None

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise ValueError(f"File not found: {path}")
        if path.stat().st_size == 0:
            raise ValueError("Uploaded file is empty.")
        name = filename or path.name
        ext = Path(name).suffix.lower() or path.suffix.lower()
        read_path = path
    elif isinstance(source, bytes):
        if not source or len(source.strip()) == 0:
            raise ValueError("Uploaded file is empty.")
        name = filename or ""
        ext = Path(name).suffix.lower()
        if not ext:
            ext = ".xlsx" if source[:2] == b"PK" else ".csv"
        fd, tmp_name = tempfile.mkstemp(suffix=ext)
        tmp_path = Path(tmp_name)
        with io.open(fd, "wb") as tf:
            tf.write(source)
        read_path = tmp_path
    else:
        raise ValueError("Source must be bytes, str, or Path.")

    engine_used = "csv"
    try:
        if ext in {".xlsx", ".xls"}:
            try:
                df, engine_used = _read_excel_calamine_with_meta(read_path)
            except Exception as exc:
                logger.warning(
                    "fastexcel/calamine failed for '%s' (%s); falling back to read-only openpyxl.",
                    name or read_path.name,
                    exc,
                )
                df = _read_excel_fallback_openpyxl(read_path)
                engine_used = "openpyxl_fallback"
        elif ext == ".csv":
            try:
                try:
                    df = pl.read_csv(read_path, infer_schema_length=0, ignore_errors=True, encoding="utf8")
                except Exception:
                    df = pl.read_csv(read_path, infer_schema_length=0, ignore_errors=True, encoding="utf8-lossy")
                df = df.rename(dict(zip(df.columns, _deduplicate_headers(df.columns))))
                engine_used = "csv"
            except Exception as exc:
                raise ValueError(f"Failed to parse CSV file: {exc}") from exc
        else:
            raise ValueError(f"Unsupported file format '{ext}'. Please upload .xlsx, .xls, or .csv.")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to read file '{name}': {exc}") from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    if df.height == 0 or df.width == 0:
        raise ValueError("Uploaded file contains no data rows.")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        "ingestion_parse engine=%s rows=%d cols=%d duration_ms=%.2f file=%s",
        engine_used,
        df.height,
        df.width,
        elapsed_ms,
        name or read_path.name,
    )
    return df, {"excel_engine_used": engine_used, "parse_duration_ms": elapsed_ms}


def load_dataframe(source: Union[bytes, str, Path], filename: str | None = None) -> pl.DataFrame:
    """Load an .xlsx, .xls, or .csv file into a Polars DataFrame safely."""
    df, _ = load_dataframe_with_meta(source, filename=filename)
    return df


# ---------------------------------------------------------------------------
# Timestamp & Numeric Parsing
# ---------------------------------------------------------------------------
def parse_timestamp_expr(col_name: str, dtype: pl.DataType) -> pl.Expr:
    """Build a Polars expression that parses mixed timestamp formats into Datetime."""
    if isinstance(dtype, pl.Datetime):
        return pl.col(col_name).cast(pl.Datetime("us"))
    if dtype == pl.Date:
        return pl.col(col_name).cast(pl.Datetime("us"))

    s = pl.col(col_name).cast(pl.Utf8, strict=False).str.strip_chars()
    candidates = [s.str.to_datetime(format=fmt, strict=False) for fmt in _TIMESTAMP_FORMATS]
    return pl.coalesce(candidates).cast(pl.Datetime("us"))


def _safe_float_expr(col_name: str) -> pl.Expr:
    return (
        pl.col(col_name)
        .cast(pl.Utf8, strict=False)
        .str.strip_chars()
        .str.replace_all(",", "")
        .cast(pl.Float64, strict=False)
    )


def _safe_float(df: pl.DataFrame, col_name: str | None) -> pl.Expr:
    if col_name is None or col_name not in df.columns:
        return pl.lit(None, dtype=pl.Float64)
    return _safe_float_expr(col_name)


# ---------------------------------------------------------------------------
# Stage 1 — Relevance Gate, Alias/Fuzzy Header Matching & Value Fingerprinting
# ---------------------------------------------------------------------------
def match_headers(
    columns: list[str],
    saved_mapping: dict[str, str] | None = None,
    override_mapping: dict[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, str], bool]:
    """Return (canonical_to_raw, match_types, used_saved_profile).

    Guardrails:
      - Never fuzzy-map export/solar/injected/generation columns into energy_kwh
        unless no other energy_kwh candidate exists.
      - Never confuse kvah/kva with kwh/kw.
    """
    mapping: dict[str, str] = {}
    match_types: dict[str, str] = {}
    used_raw: set[str] = set()

    # Priority 1: Explicit user override mapping
    if override_mapping:
        for canon, raw in override_mapping.items():
            if canon in CANONICAL_COLS and raw in columns and raw not in used_raw:
                mapping[canon] = raw
                match_types[canon] = "user_confirmed"
                used_raw.add(raw)
        return mapping, match_types, False

    # Priority 2: Saved DB mapping profile
    if saved_mapping:
        matched_any = False
        for canon, raw in saved_mapping.items():
            if canon in CANONICAL_COLS and raw in columns and raw not in used_raw:
                mapping[canon] = raw
                match_types[canon] = "saved_profile"
                used_raw.add(raw)
                matched_any = True
        if matched_any:
            return mapping, match_types, True

    # Build normalized lookup for exact alias matching
    raw_info = [(raw, raw.strip().lower(), normalize_header(raw)) for raw in columns]

    # Priority 3: Exact alias matching
    for canon, aliases in _EXACT_ALIASES.items():
        alias_low = {a.lower() for a in aliases}
        alias_norm = {normalize_header(a) for a in aliases}
        for raw, low, norm in raw_info:
            if raw in used_raw:
                continue
            # Guardrail: don't mix kWh and kVAh
            if canon == "energy_kwh" and _is_kvah_column(raw):
                continue
            if canon == "energy_kvah" and _is_kwh_column(raw):
                continue
            # Guardrail: prefer non-export energy columns
            if canon == "energy_kwh" and _is_export_column(raw):
                continue
            if low in alias_low or norm in alias_norm:
                mapping[canon] = raw
                match_types[canon] = "exact"
                used_raw.add(raw)
                break

    # Priority 4: Fuzzy matching (rapidfuzz) on leftover unmatched columns
    remaining_raw = [raw for raw in columns if raw not in used_raw]
    for canon, synonyms in _FUZZY_SYNONYMS.items():
        if canon in mapping:
            continue
        best_raw = None
        best_score = 0.0
        for raw in remaining_raw:
            if raw in used_raw:
                continue
            if canon == "energy_kwh" and (_is_kvah_column(raw) or _is_export_column(raw)):
                continue
            if canon == "energy_kvah" and _is_kwh_column(raw):
                continue
            norm_space = normalize_header(raw).replace("_", " ")
            if not norm_space:
                continue
            for syn in synonyms:
                score = max(
                    fuzz.token_set_ratio(norm_space, syn),
                    fuzz.WRatio(norm_space, syn),
                )
                # Guardrail: require strong match on short names to avoid false positives
                if len(norm_space) <= 3 and score < 95:
                    continue
                if score > best_score:
                    best_score = score
                    best_raw = raw
        if best_raw is not None and best_score >= 72.0:
            mapping[canon] = best_raw
            match_types[canon] = f"fuzzy:{int(best_score)}"
            used_raw.add(best_raw)

    # Fallback: if no import energy_kwh was found at all, check export columns ONLY as last resort?
    # Spec guardrail: never fuzzy-map export/injected/solar/generation into energy_kwh unless no other energy exists
    # Keep export columns excluded unless explicitly overridden by user.
    return mapping, match_types, False


def fingerprint_and_score(
    df: pl.DataFrame,
    mapping: dict[str, str],
    match_types: dict[str, str],
    used_profile: bool = False,
) -> tuple[float, DecisionType, dict[str, Any]]:
    """Score dataset relevance (0–100) using headers + first ~200 non-empty rows."""
    sample = df.head(200)
    score = 0.0
    breakdown: dict[str, float] = {}
    notes: list[str] = []

    if used_profile:
        score = 92.0
        breakdown["saved_profile"] = 92.0
        return score, "accept", {"breakdown": breakdown, "notes": ["Matched saved mapping profile."]}

    # 1. meter_id check (max 20 pts)
    if "meter_id" in mapping:
        col = mapping["meter_id"]
        non_null = sample.get_column(col).drop_nulls().cast(pl.Utf8, strict=False)
        if non_null.len() > 0:
            m_pts = 20.0 if match_types.get("meter_id") == "exact" else 14.0
            score += m_pts
            breakdown["meter_id"] = m_pts
    else:
        notes.append("No meter_id column detected.")

    # 2. timestamp parse rate (max 30 pts)
    ts_rate = 0.0
    if "timestamp" in mapping:
        col = mapping["timestamp"]
        non_null_cnt = int(sample.get_column(col).is_not_null().sum())
        if non_null_cnt > 0:
            parsed_cnt = int(
                sample.select(parse_timestamp_expr(col, sample.schema[col]).alias("_ts"))
                .get_column("_ts")
                .is_not_null()
                .sum()
            )
            ts_rate = parsed_cnt / non_null_cnt
            if ts_rate >= 0.85:
                t_pts = 30.0 if match_types.get("timestamp") == "exact" else 24.0
            elif ts_rate >= 0.50:
                t_pts = 12.0
                notes.append(f"Timestamp column parsed only {ts_rate * 100:.0f}% of sample rows.")
            else:
                t_pts = 0.0
                notes.append(f"Timestamp column failed to parse reliably ({ts_rate * 100:.0f}% valid).")
            score += t_pts
            breakdown["timestamp"] = t_pts
    else:
        notes.append("No timestamp/date column detected.")

    # 3. Electrical / energy signal presence & value plausibility (max 45 pts)
    signal_cols = [
        c for c in ("voltage_avg", "v_r", "v_y", "v_b", "i_phase_avg", "i_r", "i_y", "i_b", "i_neutral_avg", "energy_kwh", "energy_kvah", "pf")
        if c in mapping
    ]
    if not signal_cols:
        notes.append("No recognizable voltage, current, power factor, or energy columns detected.")
    else:
        exact_signals = sum(1 for c in signal_cols if match_types.get(c) in {"exact", "user_confirmed"})
        fuzzy_signals = len(signal_cols) - exact_signals
        sig_pts = min(30.0, exact_signals * 12.0 + fuzzy_signals * 6.0)
        score += sig_pts
        breakdown["signal_headers"] = sig_pts

        # Check numeric parseability & plausible ranges
        valid_value_checks = 0
        passed_value_checks = 0
        for canon in signal_cols:
            raw = mapping[canon]
            vals = sample.select(_safe_float_expr(raw).alias("_v")).get_column("_v").drop_nulls()
            if vals.len() == 0:
                continue
            valid_value_checks += 1
            if canon in {"voltage_avg", "v_r", "v_y", "v_b"}:
                med = float(vals.median() or 0.0)
                if 50.0 <= med <= 500.0 or 0.05 <= med <= 1.0 or (1000.0 <= med <= 50000.0):
                    passed_value_checks += 1
            elif canon == "pf":
                abs_max = float(vals.abs().max() or 0.0)
                if abs_max <= 105.0:
                    passed_value_checks += 1
            else:
                if float(vals.min() or 0.0) >= -0.01:
                    passed_value_checks += 1

        if valid_value_checks > 0:
            val_pts = round(15.0 * (passed_value_checks / valid_value_checks), 1)
            score += val_pts
            breakdown["value_plausibility"] = val_pts

    # 4. Bonus for rich 3-phase coverage
    if sum(1 for c in ("v_r", "v_y", "v_b", "i_r", "i_y", "i_b") if c in mapping) >= 3:
        score = min(100.0, score + 10.0)
        breakdown["three_phase_bonus"] = 10.0

    final_score = round(min(100.0, max(0.0, score)), 1)

    # Hard rejection guard: missing timestamp or zero signal columns
    if "timestamp" not in mapping or not signal_cols or ts_rate < 0.50:
        if final_score >= 45.0:
            final_score = min(final_score, 40.0)

    if final_score >= 75.0:
        decision: DecisionType = "accept"
    elif final_score >= 45.0:
        decision = "confirm_mapping"
    else:
        decision = "reject"

    # If user explicitly confirmed the mapping, accept if timestamp + at least one signal exist
    if any(v == "user_confirmed" for v in match_types.values()) and "timestamp" in mapping and signal_cols:
        decision = "accept"
        final_score = max(final_score, 85.0)

    return final_score, decision, {"breakdown": breakdown, "notes": notes, "timestamp_parse_rate": round(ts_rate, 3)}


# ---------------------------------------------------------------------------
# Stage 2 — Self-Standardization (Canonical Schema, Units, Diffs, Interval)
# ---------------------------------------------------------------------------
def _apply_unit_scaling(
    df: pl.DataFrame,
    canon: str,
    raw_name: str,
    conversions: list[str],
) -> pl.DataFrame:
    unit = extract_unit_hint(raw_name)
    col = df.get_column(canon)
    non_null = col.drop_nulls()
    if non_null.len() == 0:
        return df

    if canon in {"energy_kwh", "energy_kvah"} and unit == "wh":
        df = df.with_columns((pl.col(canon) / 1000.0).alias(canon))
        conversions.append(f"{raw_name} ({canon}): Wh -> kWh (/1000)")
    elif canon in {"i_phase_avg", "i_r", "i_y", "i_b", "i_neutral_avg"} and unit == "ma":
        df = df.with_columns((pl.col(canon) / 1000.0).alias(canon))
        conversions.append(f"{raw_name} ({canon}): mA -> A (/1000)")
    elif canon in {"voltage_avg", "v_r", "v_y", "v_b"} and unit == "kv":
        df = df.with_columns((pl.col(canon) * 1000.0).alias(canon))
        conversions.append(f"{raw_name} ({canon}): kV -> V (*1000)")
    elif canon == "pf":
        abs_max = float(non_null.abs().max() or 0.0)
        unique_abs = set(round(float(v), 6) for v in non_null.abs().unique().to_list())
        is_ambiguous_binary = unique_abs.issubset({0.0, 1.0})
        if (unit == "%" and not is_ambiguous_binary) or (1.5 < abs_max <= 105.0):
            df = df.with_columns((pl.col(canon) / 100.0).alias(canon))
            conversions.append(f"{raw_name} (pf): percentage -> ratio (/100)")

    return df


def _clean_sample_rows(df: pl.DataFrame, limit: int = 5) -> list[dict[str, Any]]:
    """Convert sample rows to strictly JSON-safe primitives (ISO dates, no NaN/Inf)."""
    cleaned: list[dict[str, Any]] = []
    for row in df.head(limit).to_dicts():
        out_row: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, (datetime, date)):
                out_row[k] = v.isoformat()
            elif isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                out_row[k] = None
            else:
                out_row[k] = v
        cleaned.append(out_row)
    return cleaned


def _convert_cumulative_energy(
    df: pl.DataFrame,
    energy_col: str,
    conversions: list[str],
    warnings: list[str],
) -> tuple[pl.DataFrame, int]:
    """Detect cumulative register readings and convert via per-meter diff().

    Hardened against:
      - Tiny files (< 3 rows per meter)
      - Mostly-zero changeover-theft block files (0 -> 0 -> 0 -> spike)
      - Multi-interval gaps (flagged in warnings and nulled to prevent bogus spikes)
    """
    col = df.get_column(energy_col)
    if col.drop_nulls().len() < 4:
        return df, 0

    # Require at least 3 rows in the largest meter series
    max_meter_rows = int(df.group_by("meter_id").agg(pl.len().alias("_n")).get_column("_n").max() or 0)
    if max_meter_rows < 3:
        return df, 0

    diffs_df = df.with_columns(
        (pl.col(energy_col) - pl.col(energy_col).shift(1).over("meter_id")).alias("_diff"),
        (pl.col("timestamp").diff().over("meter_id").dt.total_seconds() / 60.0).alias("_gap_min"),
    )
    valid_diffs = diffs_df.get_column("_diff").drop_nulls()
    if valid_diffs.len() < 3:
        return df, 0

    non_decreasing_ratio = float((valid_diffs >= 0.0).mean() or 0.0)
    strictly_increasing_ratio = float((valid_diffs > 0.0).mean() or 0.0)
    first_vals = (
        df.group_by("meter_id")
        .agg(pl.col(energy_col).drop_nulls().first().alias("_first"))
        .get_column("_first")
        .drop_nulls()
    )
    max_start = float(first_vals.max() or 0.0) if first_vals.len() > 0 else 0.0
    pos_diffs = valid_diffs.filter(valid_diffs > 0.0)
    med_diff = float(pos_diffs.median() or 0.0) if pos_diffs.len() > 0 else 0.0

    # Require meaningful fraction of strictly increasing consecutive pairs AND large start offset
    is_cumulative = (
        strictly_increasing_ratio >= 0.30
        and (non_decreasing_ratio >= 0.98 or (non_decreasing_ratio >= 0.85 and max_start >= 100.0))
        and max_start >= max(50.0, med_diff * 5.0)
    )
    if not is_cumulative:
        return df, 0

    rollovers = int((valid_diffs < 0.0).sum())

    # Detect multi-interval gap-spanning diffs so they don't create bogus spikes
    pos_gaps = diffs_df.get_column("_gap_min").drop_nulls().filter(
        diffs_df.get_column("_gap_min").drop_nulls() > 0.0
    )
    med_gap = float(pos_gaps.median() or 0.0) if pos_gaps.len() > 0 else 0.0
    gap_threshold = med_gap * 1.5 if med_gap > 0.0 else float("inf")

    is_gap_span = (
        pl.col("_gap_min").is_not_null() & (pl.col("_gap_min") > gap_threshold)
        if math.isfinite(gap_threshold)
        else pl.lit(False)
    )
    gap_count = int(diffs_df.select(is_gap_span.alias("_g")).get_column("_g").sum() or 0)
    if gap_count > 0:
        warnings.append(
            f"Cumulative '{energy_col}': nulled {gap_count} diff(s) spanning multi-interval gaps (> {gap_threshold:.0f} min)."
        )

    df = diffs_df.with_columns(
        pl.when(
            (pl.col("_diff").is_not_null() & (pl.col("_diff") < 0.0))
            | is_gap_span
        )
        .then(None)
        .otherwise(pl.col("_diff"))
        .alias(energy_col)
    ).drop(["_diff", "_gap_min"])

    conversions.append(
        f"{energy_col}: cumulative register detected (non-decreasing={non_decreasing_ratio:.2%}, "
        f"strictly-increasing={strictly_increasing_ratio:.2%}, start_offset={max_start:.1f}) "
        "-> converted via per-meter diff()"
    )
    return df, rollovers


def _compute_median_interval_minutes(df: pl.DataFrame) -> float | None:
    """Compute overall median timestamp gap in minutes across meters."""
    if df.height < 2:
        return None
    gaps = (
        df.sort(["meter_id", "timestamp"])
        .with_columns(
            (pl.col("timestamp").diff().over("meter_id").dt.total_seconds() / 60.0).alias("_gap_min")
        )
        .get_column("_gap_min")
        .drop_nulls()
    )
    pos_gaps = gaps.filter(gaps > 0.0)
    if pos_gaps.len() == 0:
        return None
    return round(float(pos_gaps.median()), 2)


# ---------------------------------------------------------------------------
# Stage 3 — Declarative Pandera Validation (Lazy)
# ---------------------------------------------------------------------------
def _validate_canonical_schema(df: pl.DataFrame) -> list[str]:
    """Validate canonical Polars DataFrame lazily without stripping theft signatures."""
    warnings: list[str] = []
    schema = pa.DataFrameSchema(
        {
            "meter_id": pa.Column(pl.Utf8, nullable=False),
            "timestamp": pa.Column(pl.Datetime("us"), nullable=False),
            "voltage_avg": pa.Column(pl.Float64, nullable=True, checks=pa.Check.in_range(-10.0, 1000.0)),
            "i_phase_avg": pa.Column(pl.Float64, nullable=True, checks=pa.Check.ge(-0.01)),
            "i_neutral_avg": pa.Column(pl.Float64, nullable=True, checks=pa.Check.ge(-0.01)),
            "energy_kwh": pa.Column(pl.Float64, nullable=True, checks=pa.Check.ge(-0.01)),
            "energy_kvah": pa.Column(pl.Float64, nullable=True, checks=pa.Check.ge(-0.01)),
            "pf": pa.Column(pl.Float64, nullable=True, checks=pa.Check.in_range(-1.5, 1.5)),
        },
        strict=False,
    )
    try:
        schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        try:
            cases = exc.failure_cases
            if cases is not None and len(cases) > 0:
                for col_name in sorted(set(str(c) for c in cases["column"].to_list() if c is not None)):
                    cnt = int((cases["column"] == col_name).sum())
                    warnings.append(f"Column '{col_name}' had {cnt} value(s) outside nominal bounds.")
        except Exception:
            warnings.append(str(exc)[:200])
    except Exception as exc:
        warnings.append(f"Validation check skipped: {exc}")
    return warnings


# ---------------------------------------------------------------------------
# Full 4-Stage Pipeline Entrypoint
# ---------------------------------------------------------------------------
def run_smart_ingestion(
    source: Union[bytes, str, Path],
    filename: str | None = None,
    saved_mapping: dict[str, str] | None = None,
    override_mapping: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run all 4 stages and return routing decision, standardized DF, and ingestion_report."""
    raw_df, loader_meta = load_dataframe_with_meta(source, filename=filename)
    headers = list(raw_df.columns)
    header_sig = compute_header_signature(headers)

    mapping, match_types, used_profile = match_headers(
        headers,
        saved_mapping=saved_mapping,
        override_mapping=override_mapping,
    )
    rel_score, decision, fp_meta = fingerprint_and_score(
        raw_df, mapping, match_types, used_profile=used_profile
    )

    sample_rows = _clean_sample_rows(raw_df, limit=5)
    base_report: dict[str, Any] = {
        "relevance_score": rel_score,
        "decision": decision,
        "header_signature": header_sig,
        "profile_used": used_profile,
        "excel_engine_used": loader_meta.get("excel_engine_used"),
        "parse_duration_ms": loader_meta.get("parse_duration_ms"),
        "score_breakdown": fp_meta.get("breakdown", {}),
        "notes": fp_meta.get("notes", []),
        "mapped_columns": {raw: canon for canon, raw in mapping.items()},
        "match_types": match_types,
        "conversions_applied": [],
        "duplicates_removed": 0,
        "rollovers_flagged": 0,
        "missing_sensors": [],
        "validation_warnings": [],
        "interval_minutes": None,
        "phase_count": 0,
        "detected_mode": None,
    }

    if decision == "reject":
        reason = " ".join(fp_meta.get("notes", [])) or "File does not appear to contain meter consumption data."
        return {
            "status": "reject",
            "reason": reason,
            "headers": headers,
            "suggested_mapping": mapping,
            "sample_rows": sample_rows,
            "ingestion_report": base_report,
            "df": None,
            "mode": None,
            "meta": {},
        }

    if decision == "confirm_mapping":
        return {
            "status": "needs_mapping",
            "header_signature": header_sig,
            "headers": headers,
            "suggested_mapping": mapping,
            "sample_rows": sample_rows,
            "ingestion_report": base_report,
            "df": None,
            "mode": None,
            "meta": {},
        }

    # --- Stage 2: Self-Standardization ---
    conversions: list[str] = []
    select_exprs: list[pl.Expr] = []

    if "meter_id" in mapping:
        select_exprs.append(
            pl.col(mapping["meter_id"]).cast(pl.Utf8, strict=False).str.strip_chars().alias("meter_id")
        )
    else:
        select_exprs.append(pl.lit("METER-001", dtype=pl.Utf8).alias("meter_id"))
        conversions.append("meter_id missing -> assigned default 'METER-001'")

    ts_raw = mapping["timestamp"]
    select_exprs.append(parse_timestamp_expr(ts_raw, raw_df.schema[ts_raw]).alias("timestamp"))

    for canon in CANONICAL_COLS[2:]:
        if canon in mapping:
            select_exprs.append(_safe_float_expr(mapping[canon]).alias(canon))
        else:
            select_exprs.append(pl.lit(None, dtype=pl.Float64).alias(canon))

    out = raw_df.select(select_exprs)

    # Unit scaling per mapped column
    for canon in CANONICAL_COLS[2:]:
        if canon in mapping:
            out = _apply_unit_scaling(out, canon, mapping[canon], conversions)

    raw_rows = out.height
    out = out.filter(
        pl.col("meter_id").is_not_null()
        & (pl.col("meter_id") != "")
        & pl.col("timestamp").is_not_null()
    )

    if out.height == 0:
        base_report["decision"] = "reject"
        return {
            "status": "reject",
            "reason": "No valid rows remained after parsing meter_id and timestamp.",
            "headers": headers,
            "suggested_mapping": mapping,
            "sample_rows": sample_rows,
            "ingestion_report": base_report,
            "df": None,
            "mode": None,
            "meta": {},
        }

    # Sort deterministically & deduplicate exact (meter_id, timestamp) collisions (keep latest reading)
    out = out.sort(["meter_id", "timestamp"])
    before_dedup = out.height
    out = out.unique(subset=["meter_id", "timestamp"], keep="last", maintain_order=True)
    duplicates_removed = before_dedup - out.height

    # Derived 3-phase averages (keeping missing sensors null!)
    computed_iavg = False
    if out.get_column("i_phase_avg").is_null().all():
        if any(not out.get_column(c).is_null().all() for c in ("i_r", "i_y", "i_b")):
            out = out.with_columns(pl.mean_horizontal(["i_r", "i_y", "i_b"]).alias("i_phase_avg"))
            computed_iavg = True
            conversions.append("Derived i_phase_avg = mean(i_r, i_y, i_b)")
    else:
        out = out.with_columns(
            pl.col("i_phase_avg").fill_null(pl.mean_horizontal(["i_r", "i_y", "i_b"])).alias("i_phase_avg")
        )

    computed_vavg = False
    if out.get_column("voltage_avg").is_null().all():
        if any(not out.get_column(c).is_null().all() for c in ("v_r", "v_y", "v_b")):
            out = out.with_columns(pl.mean_horizontal(["v_r", "v_y", "v_b"]).alias("voltage_avg"))
            computed_vavg = True
            conversions.append("Derived voltage_avg = mean(v_r, v_y, v_b)")
    else:
        out = out.with_columns(
            pl.col("voltage_avg").fill_null(pl.mean_horizontal(["v_r", "v_y", "v_b"])).alias("voltage_avg")
        )

    # Cumulative register detection -> .diff() per meter + rollover & gap handling
    cumulative_warnings: list[str] = []
    rollovers_flagged = 0
    if not out.get_column("energy_kwh").is_null().all():
        out, r_kwh = _convert_cumulative_energy(out, "energy_kwh", conversions, cumulative_warnings)
        rollovers_flagged += r_kwh
    if not out.get_column("energy_kvah").is_null().all():
        out, r_kvah = _convert_cumulative_energy(out, "energy_kvah", conversions, cumulative_warnings)
        rollovers_flagged += r_kvah

    # Compute dynamic median interval_minutes
    interval_minutes = _compute_median_interval_minutes(out)

    # Sensor presence & phase count metadata
    has_voltage = not out.get_column("voltage_avg").is_null().all()
    has_current = not out.get_column("i_phase_avg").is_null().all()
    has_neutral = not out.get_column("i_neutral_avg").is_null().all()
    has_energy = not out.get_column("energy_kwh").is_null().all()
    present_phases = sum(
        1 for c in ("i_r", "i_y", "i_b") if not out.get_column(c).is_null().all()
    ) or sum(1 for c in ("v_r", "v_y", "v_b") if not out.get_column(c).is_null().all())
    phase_count = present_phases if present_phases > 0 else (1 if (has_voltage or has_current) else 0)

    missing_sensors = [
        name
        for name, present in [
            ("voltage_avg", has_voltage),
            ("i_phase_avg", has_current),
            ("i_neutral_avg", has_neutral),
            ("energy_kwh", has_energy),
        ]
        if not present
    ]

    # --- Stage 3: Pandera Lazy Validation ---
    validation_warnings = cumulative_warnings + _validate_canonical_schema(out)

    # --- Stage 4: Jitter-tolerant Capability Routing ---
    if (interval_minutes is not None and 0.0 < interval_minutes < 720.0) and (has_voltage or has_current):
        detected_mode: ModeType = "interval_3phase"
    elif (interval_minutes is not None and interval_minutes >= 1200.0) and has_energy:
        detected_mode = "daily_energy"
    elif has_energy:
        detected_mode = "daily_energy"
    elif has_voltage or has_current:
        detected_mode = "interval_3phase"
    else:
        base_report["decision"] = "reject"
        return {
            "status": "reject",
            "reason": "File contains no usable voltage, current, or energy measurements.",
            "headers": headers,
            "suggested_mapping": mapping,
            "sample_rows": sample_rows,
            "ingestion_report": base_report,
            "df": None,
            "mode": None,
            "meta": {},
        }

    # For daily_energy mode, drop null energy_kwh rows (preserve existing rule)
    dropped_null_kwh = 0
    if detected_mode == "daily_energy":
        dropped_null_kwh = int(out.get_column("energy_kwh").is_null().sum())
        out = out.filter(pl.col("energy_kwh").is_not_null())

    # Add downstream compatibility alias columns for engines & existing Parquet viewers
    out = out.with_columns(
        pl.col("voltage_avg").alias("Vavg"),
        pl.col("v_r").alias("VRN"),
        pl.col("v_y").alias("VYN"),
        pl.col("v_b").alias("VBN"),
        pl.col("i_phase_avg").alias("Iavg"),
        pl.col("i_r").alias("IR"),
        pl.col("i_y").alias("IY"),
        pl.col("i_b").alias("IB"),
        pl.col("i_neutral_avg").alias("Avg_NeuCurr"),
        pl.col("energy_kwh").alias("Int-kWh-I"),
        pl.col("energy_kvah").alias("Int-kVAh-I"),
        pl.col("energy_kwh").alias("daily_kwh"),
        pl.col("energy_kvah").alias("daily_kvah"),
    )

    base_report.update(
        {
            "detected_mode": detected_mode,
            "interval_minutes": interval_minutes,
            "phase_count": phase_count,
            "conversions_applied": conversions,
            "duplicates_removed": duplicates_removed,
            "rollovers_flagged": rollovers_flagged,
            "missing_sensors": missing_sensors,
            "validation_warnings": validation_warnings,
        }
    )

    meta = {
        "raw_rows": raw_rows,
        "clean_rows": out.height,
        "dropped_rows": raw_rows - out.height,
        "dropped_null_kwh_rows": dropped_null_kwh,
        "meter_count": int(out.get_column("meter_id").n_unique()),
        "interval_minutes": interval_minutes,
        "phase_count": phase_count,
        "has_voltage": has_voltage,
        "has_current": has_current,
        "has_neutral": has_neutral,
        "has_energy": has_energy,
        "computed_iavg_fallback": computed_iavg,
        "computed_vavg_fallback": computed_vavg,
        "ingestion_report": base_report,
    }

    return {
        "status": "accept",
        "df": out,
        "mode": detected_mode,
        "meta": meta,
        "ingestion_report": base_report,
    }


# ---------------------------------------------------------------------------
# Backwards-Compatible Helpers (used by existing tests & scripts)
# ---------------------------------------------------------------------------
def detect_mode(df: pl.DataFrame) -> ModeType:
    """Automatically classify a dataframe into interval_3phase or daily_energy."""
    if df.width == 0:
        raise ValueError("Uploaded file contains no columns.")

    lower_cols = set(_normalize_headers(df.columns).keys())
    phase_hits = lower_cols & _INTERVAL_INDICATOR_COLS
    if len(phase_hits) >= 2:
        return "interval_3phase"

    has_voltage_or_current = bool(
        lower_cols & {"ir", "iy", "ib", "vrn", "vyn", "vbn", "iavg", "vavg", "avg_neucurr"}
    )
    daily_hits = lower_cols & _DAILY_INDICATOR_COLS
    if not has_voltage_or_current and ("cons_ckwh" in lower_cols or "daily_kwh" in lower_cols) and len(daily_hits) >= 2:
        return "daily_energy"

    if len(lower_cols & _INTERVAL_INDICATOR_COLS) >= 3:
        return "interval_3phase"

    raise ValueError(
        f"Unable to detect schema mode from columns: {df.columns}. "
        "Expected either 15-minute 3-phase interval headers "
        "(e.g. meter_id, interval_end_time, IR, IY, IB, VRN, VYN, VBN, Int-kWh-I) "
        "or daily energy headers (e.g. MeterNo, End_time, Cons_CkWh, Cons_CkVAh)."
    )


def standardize_interval_3phase(df: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Backwards-compatible wrapper for interval_3phase standardization."""
    buf = io.BytesIO()
    df.write_csv(buf)
    result = run_smart_ingestion(buf.getvalue(), filename="data.csv")
    if result["status"] != "accept":
        raise ValueError(result.get("reason") or "Failed to standardize interval_3phase data.")
    return result["df"], result["meta"]


def standardize_daily_energy(df: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Backwards-compatible wrapper for daily_energy standardization."""
    buf = io.BytesIO()
    df.write_csv(buf)
    result = run_smart_ingestion(buf.getvalue(), filename="data.csv")
    if result["status"] != "accept":
        raise ValueError(result.get("reason") or "Failed to standardize daily_energy data.")
    return result["df"], result["meta"]


def ingest_and_standardize(
    source: Union[bytes, str, Path],
    filename: str | None = None,
) -> tuple[ModeType, pl.DataFrame, dict]:
    """Load file, run smart 4-stage pipeline, and return (mode, clean_df, meta)."""
    result = run_smart_ingestion(source, filename=filename)
    if result["status"] != "accept":
        raise ValueError(result.get("reason") or "File rejected by ingestion gatekeeper.")
    return result["mode"], result["df"], result["meta"]
