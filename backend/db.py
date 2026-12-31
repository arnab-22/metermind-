"""SQLAlchemy database layer supporting Neon PostgreSQL with local SQLite fallback."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    text,
)
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from backend.config import settings


class Base(DeclarativeBase):
    pass


class AnalysisRun(Base):
    __tablename__ = "analysis_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String(64), unique=True, nullable=False, index=True)
    filename = Column(String(255), nullable=False)
    detected_mode = Column(String(32), nullable=False, index=True)
    meter_count = Column(Integer, nullable=False, default=0)
    high_risk_count = Column(Integer, nullable=False, default=0)
    medium_risk_count = Column(Integer, nullable=False, default=0)
    low_risk_count = Column(Integer, nullable=False, default=0)
    total_rows = Column(Integer, nullable=False, default=0)
    dropped_rows = Column(Integer, nullable=False, default=0)
    storage_path = Column(String(512), nullable=True)
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))


class ConsumerRisk(Base):
    __tablename__ = "consumer_risks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    meter_id = Column(String(128), unique=True, nullable=False, index=True)
    detected_mode = Column(String(32), nullable=False, index=True)
    risk_score = Column(Float, nullable=False, default=0.0, index=True)
    risk_level = Column(String(16), nullable=False, default="Low")
    rule_score = Column(Float, nullable=False, default=0.0)
    ml_score = Column(Float, nullable=False, default=0.0)
    reason_tags = Column(Text, nullable=False, default="")
    metrics_json = Column(JSON, nullable=False, default=dict)
    run_id = Column(String(64), nullable=False, index=True)
    storage_path = Column(String(512), nullable=True)
    updated_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))


class MeterTicketFeedback(Base):
    __tablename__ = "meter_tickets_feedback"

    id = Column(Integer, primary_key=True, autoincrement=True)
    meter_id = Column(String(128), unique=True, nullable=False, index=True)
    run_id = Column(String(64), nullable=False, index=True)
    risk_score = Column(Float, nullable=False, default=0.0)
    ticket_id = Column(String(32), unique=True, nullable=True, index=True)
    inspection_status = Column(String(32), nullable=False, default="Pending")
    feedback_label = Column(String(32), nullable=True)
    notes = Column(Text, nullable=False, default="")
    updated_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))


class MeterFeatureSnapshot(Base):
    __tablename__ = "meter_feature_snapshots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String(64), nullable=False, index=True)
    meter_id = Column(String(128), nullable=False, index=True)
    detected_mode = Column(String(32), nullable=False, index=True)
    features_json = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))


class ModelTrainingRun(Base):
    __tablename__ = "model_training_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_version = Column(String(64), unique=True, nullable=False, index=True)
    artifact_path = Column(String(512), nullable=False)
    feedback_count = Column(Integer, nullable=False, default=0)
    theft_count = Column(Integer, nullable=False, default=0)
    false_positive_count = Column(Integer, nullable=False, default=0)
    metrics_json = Column(JSON, nullable=False, default=dict)
    trained_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))


class MappingProfile(Base):
    __tablename__ = "mapping_profiles"

    id = Column(Integer, primary_key=True, autoincrement=True)
    header_signature = Column(String(64), unique=True, nullable=False, index=True)
    profile_name = Column(String(255), nullable=True)
    mapping_json = Column(Text, nullable=False, default="{}")
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))


class ModelArtifact(Base):
    __tablename__ = "model_artifacts"
    __table_args__ = (
        UniqueConstraint("model_mode", "version", name="uq_model_artifact_mode_version"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_mode = Column(String(32), nullable=False, index=True)
    version = Column(String(64), nullable=False, index=True)
    storage_backend = Column(String(32), nullable=False)
    storage_key = Column(String(512), nullable=False)
    sha256 = Column(String(64), nullable=False)
    is_active = Column(Boolean, nullable=False, default=False, index=True)
    is_original = Column(Boolean, nullable=False, default=False)
    metrics_json = Column(Text, nullable=True)
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))


_connect_args = {}
if not settings.use_cloud_db:
    _connect_args = {"check_same_thread": False}

engine = create_engine(
    settings.effective_database_url,
    connect_args=_connect_args,
    pool_pre_ping=True,
)

if not settings.use_cloud_db:
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.close()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def _migrate_model_artifacts_is_original(target_engine=None) -> None:
    """Idempotently add is_original column to existing SQLite or PostgreSQL tables."""
    eng = target_engine or engine
    dialect = eng.dialect.name
    with eng.begin() as conn:
        if dialect == "sqlite":
            cols = [row[1] for row in conn.execute(text("PRAGMA table_info(model_artifacts)")).fetchall()]
            if "is_original" not in cols:
                conn.execute(
                    text("ALTER TABLE model_artifacts ADD COLUMN is_original BOOLEAN NOT NULL DEFAULT 0")
                )
        else:
            conn.execute(
                text(
                    "ALTER TABLE model_artifacts "
                    "ADD COLUMN IF NOT EXISTS is_original BOOLEAN NOT NULL DEFAULT FALSE"
                )
            )


def init_db() -> None:
    """Create tables if they do not exist and run idempotent column migrations."""
    Base.metadata.create_all(bind=engine)
    _migrate_model_artifacts_is_original(engine)


def get_db():
    """FastAPI dependency yielding a SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
