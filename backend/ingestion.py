"""Re-export smart ingestion pipeline for convenient top-level imports."""

from backend.core.ingestion import (  # noqa: F401
    CANONICAL_COLS,
    compute_header_signature,
    detect_mode,
    ingest_and_standardize,
    load_dataframe,
    run_smart_ingestion,
    standardize_daily_energy,
    standardize_interval_3phase,
)
