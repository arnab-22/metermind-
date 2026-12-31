"""Parquet storage helper for Cloudflare R2 (S3-compatible) with local fallback."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlparse

import polars as pl

from backend.config import settings


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", value)


def _extract_region(endpoint_url: str) -> str:
    """Extract S3 region from Backblaze B2 endpoint hostname, else default to 'auto'."""
    endpoint = endpoint_url.strip()
    if "backblazeb2.com" in endpoint.lower():
        host = urlparse(endpoint).hostname or endpoint
        match = re.search(r"s3\.([a-z0-9-]+)\.backblazeb2\.com", host.lower())
        if match:
            return match.group(1)
    return "auto"


def _r2_storage_options() -> dict[str, str]:
    endpoint = settings.r2_endpoint_url.strip()
    return {
        "aws_access_key_id": settings.r2_access_key_id.strip(),
        "aws_secret_access_key": settings.r2_secret_access_key.strip(),
        "aws_endpoint_url": endpoint,
        "aws_region": _extract_region(endpoint),
    }


def save_parquet(df: pl.DataFrame, run_id: str, mode: str) -> str:
    """Write standardized/enriched Parquet to R2 or local ./data/parquet/."""
    safe_run = _safe_name(run_id)
    safe_mode = _safe_name(mode)
    rel_key = f"{safe_mode}/{safe_run}.parquet"

    if settings.use_cloud_storage:
        uri = f"s3://{settings.r2_bucket_name.strip()}/{rel_key}"
        df.write_parquet(uri, storage_options=_r2_storage_options())
        return uri

    target = settings.local_parquet_dir / safe_mode / f"{safe_run}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(target)
    return str(target.resolve())


def read_meter_timeseries(storage_path: str, meter_id: str) -> pl.DataFrame:
    """Read Parquet for a given meter_id from R2 or local disk."""
    if storage_path.startswith("s3://"):
        return (
            pl.scan_parquet(storage_path, storage_options=_r2_storage_options())
            .filter(pl.col("meter_id") == str(meter_id))
            .sort("timestamp")
            .collect()
        )

    path = Path(storage_path)
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {storage_path}")

    return (
        pl.scan_parquet(path)
        .filter(pl.col("meter_id") == str(meter_id))
        .sort("timestamp")
        .collect()
    )


def _s3_client():
    import boto3
    from botocore.config import Config

    opts = _r2_storage_options()
    cfg = Config(
        connect_timeout=5,
        read_timeout=15,
        retries={"max_attempts": 2},
        signature_version="s3v4",
    )
    return boto3.client(
        "s3",
        endpoint_url=opts["aws_endpoint_url"],
        aws_access_key_id=opts["aws_access_key_id"],
        aws_secret_access_key=opts["aws_secret_access_key"],
        region_name=opts["aws_region"],
        config=cfg,
    )


def upload_model_bytes(storage_key: str, data: bytes) -> tuple[str, str]:
    """Upload serialized model bytes to S3/Backblaze B2 when configured.

    Returns (storage_backend, storage_key_or_uri).
    Raises RuntimeError if cloud storage is configured and the upload fails.
    """
    if not settings.use_cloud_storage:
        return "local_disk", storage_key

    bucket = settings.r2_bucket_name.strip()
    try:
        client = _s3_client()
        client.put_object(Bucket=bucket, Key=storage_key, Body=data)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to upload model artifact '{storage_key}' to {settings.storage_backend_label}: {exc}"
        ) from exc
    return settings.storage_backend_label, storage_key


def download_model_bytes(storage_key: str, storage_backend: str) -> bytes:
    """Download serialized model bytes from S3/Backblaze B2 or local disk."""
    if storage_backend in {"backblaze_b2", "cloudflare_r2"}:
        bucket = settings.r2_bucket_name.strip()
        try:
            client = _s3_client()
            resp = client.get_object(Bucket=bucket, Key=storage_key)
            return resp["Body"].read()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download model artifact '{storage_key}' from {storage_backend}: {exc}"
            ) from exc

    path = Path(storage_key)
    if not path.exists():
        raise FileNotFoundError(f"Local model artifact not found: {storage_key}")
    return path.read_bytes()


def delete_model_object(storage_key: str, storage_backend: str) -> tuple[bool, str]:
    """Delete a model artifact from S3/Backblaze B2 idempotently.

    Returns (deleted_ok, status_message). Never raises on missing objects.
    """
    if storage_backend not in {"backblaze_b2", "cloudflare_r2"}:
        return True, "not_remote"

    bucket = settings.r2_bucket_name.strip()
    try:
        client = _s3_client()
        client.delete_object(Bucket=bucket, Key=storage_key)
        return True, "deleted_from_remote"
    except Exception as exc:
        err_text = str(exc)
        if "404" in err_text or "NoSuchKey" in err_text or "NotFound" in err_text:
            return True, "already_missing_remote"
        return False, f"remote_delete_failed: {err_text}"
