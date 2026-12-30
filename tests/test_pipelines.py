"""Unit tests for MeterMind core ingestion, detection engines, and ML scoring."""

from __future__ import annotations

import io
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from backend.core.daily_engine import analyze_daily_data
from backend.core.ingestion import (
    detect_mode,
    ingest_and_standardize,
    load_dataframe,
    standardize_daily_energy,
    standardize_interval_3phase,
)
from backend.core.interval_engine import analyze_interval_data
from backend.core.ml_scoring import MODEL_ARTIFACT_PATH, MODEL_VERSION, load_model_artifact, score_meters

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


class TestSchemaDetection:
    def test_detect_interval_3phase_case_insensitive(self):
        df = pl.DataFrame(
            {
                "METER_ID": ["M1"],
                "interval_end_time": ["01-12-2026 00:00:00"],
                "ir": ["1.2"],
                "iy": ["1.1"],
                "ib": ["1.0"],
                "vrn": ["240"],
                "vyn": ["241"],
                "vbn": ["239"],
                "int-kwh-i": ["0.1"],
            }
        )
        assert detect_mode(df) == "interval_3phase"

    def test_detect_daily_energy_case_insensitive(self):
        df = pl.DataFrame(
            {
                "meterno": ["TWSU1"],
                "END_TIME": ["12/22/2026 12:00:00 AM"],
                "cons_ckwh": ["12.5"],
                "cons_ckvah": ["13.0"],
            }
        )
        assert detect_mode(df) == "daily_energy"

    def test_detect_invalid_schema_raises(self):
        df = pl.DataFrame({"foo": ["a"], "bar": ["b"]})
        with pytest.raises(ValueError, match="Unable to detect schema mode"):
            detect_mode(df)


class TestIngestionEdgeCases:
    def test_empty_bytes_raises(self):
        with pytest.raises(ValueError, match="empty"):
            load_dataframe(b"", filename="empty.csv")

    def test_malformed_excel_raises(self):
        with pytest.raises(ValueError):
            load_dataframe(b"not-a-valid-xlsx", filename="bad.xlsx")

    def test_three_phase_fallback_and_date_parsing(self):
        df = pl.DataFrame(
            {
                "meter_id": ["10001", "10001"],
                "interval_end_time": ["01-12-2026 00:15:00", "2026-12-01T00:00:00"],
                "IR": ["3.0", "1.5"],
                "IY": ["6.0", "1.5"],
                "IB": ["9.0", "3.0"],
                "VRN": ["240.0", "230.0"],
                "VYN": ["243.0", "233.0"],
                "VBN": ["246.0", "236.0"],
                "Iavg": [None, None],
                "Vavg": [None, None],
                "Avg_NeuCurr": ["1.0", "1.0"],
                "Int-kWh-I": ["0.5", "0.2"],
                "Int-kVAh-I": ["0.55", "0.22"],
            }
        )
        clean, meta = standardize_interval_3phase(df)
        assert meta["computed_iavg_fallback"] is True
        assert meta["computed_vavg_fallback"] is True
        # Sorted ascending by timestamp
        assert clean["timestamp"][0] == datetime(2026, 12, 1, 0, 0, 0)
        assert clean["Iavg"][0] == pytest.approx(2.0)
        assert clean["Vavg"][0] == pytest.approx(233.0)
        assert clean["Iavg"][1] == pytest.approx(6.0)
        assert clean["Vavg"][1] == pytest.approx(243.0)

    def test_daily_energy_drops_null_kwh_and_parses_ampm(self):
        df = pl.DataFrame(
            {
                "MeterNo": ["M1", "M1", "M1"],
                "End_time": [
                    "12/23/2026 12:00:00 AM",
                    "12/22/2026 12:00:00 AM",
                    "2026-12-21",
                ],
                "Cons_CkWh": [None, "0.0", "5.5"],
                "Cons_CkVAh": [None, "0.0", "6.0"],
            }
        )
        clean, meta = standardize_daily_energy(df)
        assert meta["dropped_null_kwh_rows"] == 1
        assert clean.height == 2
        assert clean["timestamp"][0] == datetime(2026, 12, 21, 0, 0, 0)
        assert clean["daily_kwh"][0] == pytest.approx(5.5)


class TestIntervalEngine:
    def test_outage_filter_excludes_blackout(self):
        base = datetime(2026, 12, 1, 0, 0, 0)
        df = pl.DataFrame(
            {
                "meter_id": ["M1"] * 4,
                "timestamp": [base + timedelta(minutes=15 * i) for i in range(4)],
                "IR": [0.0, 0.0, 2.0, 2.0],
                "IY": [0.0, 0.0, 2.0, 2.0],
                "IB": [0.0, 0.0, 2.0, 2.0],
                "VRN": [100.0, 120.0, 230.0, 230.0],
                "VYN": [100.0, 120.0, 230.0, 230.0],
                "VBN": [100.0, 120.0, 230.0, 230.0],
                "Iavg": [0.0, 0.0, 2.0, 2.0],
                "Vavg": [100.0, 120.0, 230.0, 230.0],
                "Avg_NeuCurr": [0.0, 0.0, 2.0, 2.0],
                "Int-kWh-I": [0.0, 0.0, 0.25, 0.25],
                "Int-kVAh-I": [0.0, 0.0, 0.26, 0.26],
            }
        )
        ts, feat = analyze_interval_data(df)
        assert int(feat["outage_intervals"][0]) == 2
        assert int(feat["zero_load_intervals"][0]) == 0
        assert float(feat["zero_load_ratio"][0]) == 0.0

    def test_flags_zero_load_flatline_and_step_spike(self):
        base = datetime(2026, 12, 1, 0, 0, 0)
        iavg = [0.0, 0.0, 0.0, 0.0, 5.0, 5.0]
        kwh = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5]
        df = pl.DataFrame(
            {
                "meter_id": ["SUSPECT"] * 6,
                "timestamp": [base + timedelta(minutes=15 * i) for i in range(6)],
                "IR": iavg,
                "IY": iavg,
                "IB": iavg,
                "VRN": [230.0] * 6,
                "VYN": [230.0] * 6,
                "VBN": [230.0] * 6,
                "Iavg": iavg,
                "Vavg": [230.0] * 6,
                "Avg_NeuCurr": [0.0, 0.0, 0.0, 0.0, 2.0, 2.0],
                "Int-kWh-I": kwh,
                "Int-kVAh-I": kwh,
            }
        )
        ts, feat = analyze_interval_data(df)
        assert int(feat["zero_load_intervals"][0]) == 4
        assert float(feat["recurring_flatline_hours"][0]) == pytest.approx(1.0)
        assert float(feat["max_step_spike"][0]) == pytest.approx(5.0)
        assert int(feat["step_spike_count"][0]) >= 1

        # Scoring works cleanly for n=1 and attaches supervised_v1 metadata
        scored = score_meters(feat, "interval_3phase", ts_df=df)
        assert scored.height == 1
        assert 0.0 <= float(scored["risk_score"][0]) <= 100.0
        assert scored["risk_level"][0] in {"Low", "Medium", "High"}
        assert scored["model_version"][0] == "supervised_v1"
        assert "zero/baseline load" in scored["reason_tags"][0].lower()


class TestDailyEngine:
    def test_zero_streak_toggle_spike_and_pf_div_zero(self):
        base = datetime(2026, 12, 1, 0, 0, 0)
        df = pl.DataFrame(
            {
                "meter_id": ["T1"] * 6,
                "timestamp": [base + timedelta(days=i) for i in range(6)],
                "daily_kwh": [0.0, 0.0, 0.0, 0.0, 25.0, 10.0],
                "daily_kvah": [0.0, 0.0, 0.0, 0.0, 28.0, 12.0],
            }
        )
        ts, feat = analyze_daily_data(df)
        assert int(feat["zero_days"][0]) == 4
        assert int(feat["max_zero_streak"][0]) == 4
        assert float(feat["max_toggle_spike_kwh"][0]) == pytest.approx(25.0)
        assert float(feat["mean_pf"][0]) > 0.0
        assert float(feat["mean_pf"][0]) <= 1.5

        scored = score_meters(feat, "daily_energy")
        assert 0.0 <= float(scored["risk_score"][0]) <= 100.0
        assert "streak" in scored["reason_tags"][0].lower()
        assert "toggle spike" in scored["reason_tags"][0].lower()

    def test_ml_scoring_with_multiple_meters(self):
        base = datetime(2026, 12, 1, 0, 0, 0)
        rows = []
        for m in ["OK1", "OK2", "OK3", "OK4"]:
            for i in range(10):
                rows.append(
                    {
                        "meter_id": m,
                        "timestamp": base + timedelta(days=i),
                        "daily_kwh": 10.0,
                        "daily_kvah": 10.5,
                    }
                )
        for i in range(10):
            rows.append(
                {
                    "meter_id": "BAD1",
                    "timestamp": base + timedelta(days=i),
                    "daily_kwh": 0.0 if i < 7 else 40.0,
                    "daily_kvah": 0.0 if i < 7 else 45.0,
                }
            )
        df = pl.DataFrame(rows)
        _, feat = analyze_daily_data(df)
        scored = score_meters(feat, "daily_energy")
        assert scored["meter_id"][0] == "BAD1"
        assert float(scored["risk_score"][0]) > float(scored["risk_score"][-1])
        assert scored["risk_level"][0] == "High"


class TestSupervisedModelAndSamples:
    def test_model_artifact_loads_cleanly(self):
        assert MODEL_ARTIFACT_PATH.exists()
        artifact = load_model_artifact(MODEL_ARTIFACT_PATH)
        assert artifact["model_version"] == "supervised_v1"
        assert MODEL_VERSION == "supervised_v1"
        assert len(artifact["feature_cols"]) == 6
        assert hasattr(artifact["model"], "predict_proba")

    def test_ok_meters_score_low_risk(self):
        path = WORKSPACE_ROOT / "ok meters data.xlsx"
        if not path.exists():
            pytest.skip("ok meters data.xlsx not present")
        mode, df, meta = ingest_and_standardize(path)
        assert mode == "interval_3phase"
        assert df.height > 0
        _, feat = analyze_interval_data(df)
        scored = score_meters(feat, mode, ts_df=df)
        assert scored.height == meta["meter_count"]
        assert all(v == "supervised_v1" for v in scored["model_version"].to_list())
        assert all(0.0 <= s < 40.0 for s in scored["risk_score"].to_list())
        assert all(lvl == "Low" for lvl in scored["risk_level"].to_list())

    def test_suspect_meters_score_medium_or_high_risk(self):
        path = WORKSPACE_ROOT / "suspect meter data.xlsx"
        if not path.exists():
            pytest.skip("suspect meter data.xlsx not present")
        mode, df, meta = ingest_and_standardize(path)
        assert mode == "daily_energy"
        assert df.height > 0
        _, feat = analyze_daily_data(df)
        scored = score_meters(feat, mode, ts_df=df)
        assert scored.height == meta["meter_count"]
        assert all(v == "supervised_v1" for v in scored["model_version"].to_list())
        assert all(s >= 40.0 for s in scored["risk_score"].to_list())
        assert all(lvl in {"Medium", "High"} for lvl in scored["risk_level"].to_list())


class TestTicketsAndBatchEndpoints:
    def test_tickets_lifecycle_and_batch_report(self, tmp_path):
        from fastapi.testclient import TestClient
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        from backend.db import AnalysisRun, Base, ConsumerRisk, get_db
        from backend.main import app

        db_file = tmp_path / "test_tickets.db"
        test_engine = create_engine(
            f"sqlite:///{db_file.as_posix()}",
            connect_args={"check_same_thread": False},
        )
        TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
        Base.metadata.create_all(bind=test_engine)

        # Seed a batch run and a high-risk consumer
        seed = TestingSession()
        seed.add(
            AnalysisRun(
                run_id="run_test_001",
                filename="suspect.xlsx",
                detected_mode="daily_energy",
                meter_count=1,
                high_risk_count=1,
                medium_risk_count=0,
                low_risk_count=0,
                total_rows=30,
                dropped_rows=0,
                storage_path="",
            )
        )
        seed.add(
            ConsumerRisk(
                meter_id="MTR-HIGH-01",
                detected_mode="daily_energy",
                risk_score=95.5,
                risk_level="High",
                rule_score=75.0,
                ml_score=95.5,
                reason_tags="Prolonged zero-consumption streak (15 consecutive days)",
                metrics_json={},
                run_id="run_test_001",
                storage_path="",
            )
        )
        seed.commit()
        seed.close()

        def _override_get_db():
            db = TestingSession()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = _override_get_db
        try:
            client = TestClient(app)

            # Batch report endpoint includes human-readable Batch ID
            rep = client.get("/runs/run_test_001")
            assert rep.status_code == 200
            rep_json = rep.json()
            assert rep_json["batch_id"].startswith("BATCH-")
            assert rep_json["consumers"][0]["meter_id"] == "MTR-HIGH-01"

            # Initially no ticket raised yet
            t0 = client.get("/tickets")
            assert t0.status_code == 200
            t0_json = t0.json()
            assert t0_json["count"] == 1
            assert t0_json["tickets"][0]["ticket_id"] is None
            assert t0_json["summary"]["unresolved_tickets"] == 0

            # Raise ticket
            u1 = client.post("/tickets/update", json={"meter_id": "MTR-HIGH-01", "raise_ticket": True})
            assert u1.status_code == 200
            assert u1.json()["ticket_id"] == "TK-1001"

            # Update status and feedback
            u2 = client.post(
                "/tickets/update",
                json={
                    "meter_id": "MTR-HIGH-01",
                    "inspection_status": "Dispatched",
                    "feedback_label": "Booked as Theft",
                    "notes": "Verified bypass on site",
                },
            )
            assert u2.status_code == 200
            assert u2.json()["inspection_status"] == "Dispatched"
            assert u2.json()["feedback_label"] == "Booked as Theft"

            # Summary reflects unresolved ticket & theft confirmed
            t1 = client.get("/tickets")
            assert t1.status_code == 200
            summary = t1.json()["summary"]
            assert summary["unresolved_tickets"] == 1
            assert summary["theft_confirmed"] == 1
            assert summary["false_positives"] == 0

            # Validation rejects invalid feedback label
            bad = client.post(
                "/tickets/update",
                json={"meter_id": "MTR-HIGH-01", "feedback_label": "Invalid"},
            )
            assert bad.status_code == 400
        finally:
            app.dependency_overrides.clear()
            test_engine.dispose()
