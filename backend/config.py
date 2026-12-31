"""Application settings loaded from environment / .env."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = ""
    r2_endpoint_url: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: str = ""
    r2_bucket_name: str = "metermind-raw"

    local_data_dir: Path = Path("data")
    local_parquet_dir: Path = Path("data/parquet")
    local_db_path: Path = Path("data/metermind.db")

    min_retrain_false_positives: int = 15
    min_retrain_theft: int = 10

    max_upload_mb: int = 25
    max_excel_sheets_peek: int = 10
    excel_preview_rows: int = 50

    cors_origins: list[str] = ["*"]

    @property
    def use_cloud_db(self) -> bool:
        return bool(self.database_url and self.database_url.strip())

    @property
    def use_cloud_storage(self) -> bool:
        return bool(
            self.r2_endpoint_url.strip()
            and self.r2_access_key_id.strip()
            and self.r2_secret_access_key.strip()
            and self.r2_bucket_name.strip()
        )

    @property
    def storage_backend_label(self) -> str:
        if not self.use_cloud_storage:
            return "local_disk"
        if "backblazeb2.com" in self.r2_endpoint_url.lower():
            return "backblaze_b2"
        return "cloudflare_r2"

    @property
    def effective_database_url(self) -> str:
        if self.use_cloud_db:
            url = self.database_url.strip()
            if url.startswith("postgres://"):
                url = "postgresql+psycopg2://" + url[len("postgres://") :]
            elif url.startswith("postgresql://"):
                url = "postgresql+psycopg2://" + url[len("postgresql://") :]
            return url
        self.local_db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{self.local_db_path.resolve().as_posix()}"


settings = Settings()
