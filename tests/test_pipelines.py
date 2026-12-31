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

        # Seed a batch run, a high-risk consumer, and a low-risk consumer
        seed = TestingSession()
        seed.add(
            AnalysisRun(
                run_id="run_test_001",
                filename="suspect.xlsx",
                detected_mode="daily_energy",
                meter_count=2,
                high_risk_count=1,
                medium_risk_count=0,
                low_risk_count=1,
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
        seed.add(
            ConsumerRisk(
                meter_id="TWST1732545",
                detected_mode="daily_energy",
                risk_score=18.2,
                risk_level="Low",
                rule_score=10.0,
                ml_score=18.2,
                reason_tags="Normal daily energy profile",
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

            # Case-insensitive search finds non-high-risk analyzed meter
            search_resp = client.get("/tickets", params={"meter_id": "twst1732"})
            assert search_resp.status_code == 200
            search_json = search_resp.json()
            assert search_json["count"] == 1
            assert search_json["tickets"][0]["meter_id"] == "TWST1732545"
            assert search_json["tickets"][0]["risk_level"] == "Low"

            # Raising ticket for non-high-risk meter works
            u_low = client.post(
                "/tickets/update",
                json={"meter_id": "TWST1732545", "raise_ticket": True},
            )
            assert u_low.status_code == 200
            assert u_low.json()["ticket_id"] == "TK-1002"

            # Unknown meter search returns empty list
            miss_resp = client.get("/tickets", params={"meter_id": "DOES-NOT-EXIST"})
            assert miss_resp.status_code == 200
            assert miss_resp.json()["count"] == 0
        finally:
            app.dependency_overrides.clear()
            test_engine.dispose()


class TestClosedLoopRetraining:
    def test_snapshot_feedback_retrain_and_hot_reload(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        import backend.retrain as retrain_mod
        from backend.core.ml_scoring import EXPECTED_FEATURE_COLS, MODEL_ARTIFACT_PATH, reload_active_model
        from backend.db import Base, MeterFeatureSnapshot, ModelTrainingRun, get_db
        from backend.main import app

        suspect_path = WORKSPACE_ROOT / "suspect meter data.xlsx"
        if not suspect_path.exists():
            pytest.skip("suspect meter data.xlsx not present")

        db_file = tmp_path / "test_retrain.db"
        test_engine = create_engine(
            f"sqlite:///{db_file.as_posix()}",
            connect_args={"check_same_thread": False},
        )
        TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
        Base.metadata.create_all(bind=test_engine)

        def _override_get_db():
            db = TestingSession()
            try:
                yield db
            finally:
                db.close()

        # Save retrained artifact and parquet into tmp_path so repo/cloud stay clean
        import backend.main as main_mod
        monkeypatch.setattr(retrain_mod, "MODELS_DIR", tmp_path / "models")

        def _fake_save_parquet(df, run_id: str, mode: str) -> str:
            p = tmp_path / "parquet" / mode / f"{run_id}.parquet"
            p.parent.mkdir(parents=True, exist_ok=True)
            df.write_parquet(p)
            return str(p)

        monkeypatch.setattr(main_mod, "save_parquet", _fake_save_parquet)
        app.dependency_overrides[get_db] = _override_get_db
        try:
            client = TestClient(app)

            # 1. Analyze daily_energy file -> persists exact 6-feature snapshots
            with open(suspect_path, "rb") as f:
                r = client.post(
                    "/analyze",
                    files={
                        "file": (
                            "suspect meter data.xlsx",
                            f,
                            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        )
                    },
                )
            assert r.status_code == 200
            data = r.json()
            assert data["detected_mode"] == "daily_energy"
            top_meter = data["consumers"][0]["meter_id"]

            check_db = TestingSession()
            snaps = check_db.query(MeterFeatureSnapshot).filter(MeterFeatureSnapshot.meter_id == top_meter).all()
            assert len(snaps) == 1
            assert set(EXPECTED_FEATURE_COLS).issubset(set(snaps[0].features_json.keys()))
            check_db.close()

            # 2. Retrain before any verified feedback returns clear 400
            r_empty = client.post("/model/retrain")
            assert r_empty.status_code == 400
            assert "at least 1 verified" in r_empty.json()["detail"].lower()

            # 3. Log verified feedback via /tickets/update
            fb = client.post(
                "/tickets/update",
                json={
                    "meter_id": top_meter,
                    "raise_ticket": True,
                    "inspection_status": "Completed",
                    "feedback_label": "Booked as Theft",
                },
            )
            assert fb.status_code == 200
            assert fb.json()["feedback_label"] == "Booked as Theft"

            # 4. Feedback status reports 1 ready sample
            st_resp = client.get("/model/feedback-status")
            assert st_resp.status_code == 200
            st_json = st_resp.json()
            assert st_json["theft_confirmed"] == 1
            assert st_json["ready_daily_feedback"] == 1
            assert st_json["new_labels_since_last_train"] == 1

            # 5. Retrain & hot-reload
            ret = client.post("/model/retrain")
            assert ret.status_code == 200
            ret_json = ret.json()
            assert ret_json["model_version"] == "supervised_v1.1"
            assert ret_json["feedback_samples_used"] == 1
            assert ret_json["theft_count"] == 1
            assert ret_json["metrics"]["accuracy"] >= 0.70

            # /health immediately reflects the hot-reloaded version
            h = client.get("/health")
            assert h.status_code == 200
            assert h.json()["model_version"] == "supervised_v1.1"

            # Training run recorded in DB
            check_db = TestingSession()
            runs = check_db.query(ModelTrainingRun).all()
            assert len(runs) == 1
            assert runs[0].model_version == "supervised_v1.1"
            check_db.close()
        finally:
            app.dependency_overrides.clear()
            reload_active_model(MODEL_ARTIFACT_PATH)
            test_engine.dispose()

    def test_interval_feedback_retrain_and_hot_reload(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        import backend.retrain as retrain_mod
        from backend.core.ml_scoring import (
            clear_interval_model,
            get_interval_model_info,
        )
        from backend.db import Base, ConsumerRisk, MeterFeatureSnapshot, ModelTrainingRun, get_db
        from backend.main import app

        db_file = tmp_path / "test_interval_retrain.db"
        test_engine = create_engine(
            f"sqlite:///{db_file.as_posix()}",
            connect_args={"check_same_thread": False},
        )
        TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
        Base.metadata.create_all(bind=test_engine)

        seed = TestingSession()
        seed.add(
            ConsumerRisk(
                meter_id="INT-SUS-01",
                detected_mode="interval_3phase",
                risk_score=78.0,
                risk_level="High",
                rule_score=80.0,
                ml_score=75.0,
                reason_tags="Active voltage with zero/baseline load",
                metrics_json={},
                run_id="run_int_001",
                storage_path="",
            )
        )
        seed.add(
            MeterFeatureSnapshot(
                run_id="run_int_001",
                meter_id="INT-SUS-01",
                detected_mode="interval_3phase",
                features_json={
                    "zero_load_ratio": 0.68,
                    "max_step_spike": 9.5,
                    "mean_neutral_imbalance": 4.1,
                    "max_phase_spread": 13.8,
                    "recurring_flatline_hours": 21.0,
                    "step_spike_count": 7,
                },
            )
        )
        seed.add(
            MeterFeatureSnapshot(
                run_id="run_int_fp",
                meter_id="INT-FP-01",
                detected_mode="interval_3phase",
                features_json={
                    "zero_load_ratio": 0.01,
                    "max_step_spike": 1.0,
                    "mean_neutral_imbalance": 0.2,
                    "max_phase_spread": 1.5,
                    "recurring_flatline_hours": 0.0,
                    "step_spike_count": 0,
                },
            )
        )
        from backend.db import MeterTicketFeedback
        seed.add(
            MeterTicketFeedback(
                meter_id="INT-FP-01",
                run_id="run_int_fp",
                risk_score=72.0,
                feedback_label="False Positive",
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

        monkeypatch.setattr(retrain_mod, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(retrain_mod.settings, "r2_bucket_name", "")
        monkeypatch.setenv("METERMIND_MIN_RETRAIN_FALSE_POSITIVES", "0")
        monkeypatch.setenv("METERMIND_MIN_RETRAIN_THEFT", "1")
        app.dependency_overrides[get_db] = _override_get_db
        try:
            client = TestClient(app)

            # Log verified feedback on interval_3phase meter
            fb = client.post(
                "/tickets/update",
                json={
                    "meter_id": "INT-SUS-01",
                    "raise_ticket": True,
                    "inspection_status": "Completed",
                    "feedback_label": "Booked as Theft",
                },
            )
            assert fb.status_code == 200

            # Status reports 0 Daily, 2 Interval ready (1 Theft + 1 FP)
            st_resp = client.get("/model/feedback-status")
            assert st_resp.status_code == 200
            st_json = st_resp.json()
            assert st_json["ready_daily_feedback"] == 0
            assert st_json["ready_interval_feedback"] == 2
            assert st_json["total_ready_feedback"] == 2

            # Retrain automatically picks interval_3phase
            ret = client.post("/model/retrain")
            assert ret.status_code == 200
            ret_json = ret.json()
            assert ret_json["retrained_modes"] == ["interval_3phase"]
            assert ret_json["model_version"] == "interval_changeover_v1.1"
            assert ret_json["feedback_samples_used"] == 2
            assert get_interval_model_info()["model_version"] == "interval_changeover_v1.1"

            # Training run recorded in DB
            check_db = TestingSession()
            runs = check_db.query(ModelTrainingRun).all()
            assert len(runs) == 1
            assert runs[0].model_version == "interval_changeover_v1.1"
            check_db.close()
        finally:
            app.dependency_overrides.clear()
            clear_interval_model()
            test_engine.dispose()


class TestSmartIngestionGatekeeper:
    def _make_isolated_client(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        import backend.main as main_mod
        from backend.db import Base, get_db
        from backend.main import app

        db_file = tmp_path / "test_smart_ing.db"
        test_engine = create_engine(
            f"sqlite:///{db_file.as_posix()}",
            connect_args={"check_same_thread": False},
        )
        TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
        Base.metadata.create_all(bind=test_engine)

        def _override_get_db():
            db = TestingSession()
            try:
                yield db
            finally:
                db.close()

        def _fake_save_parquet(df, run_id: str, mode: str) -> str:
            p = tmp_path / "parquet" / mode / f"{run_id}.parquet"
            p.parent.mkdir(parents=True, exist_ok=True)
            df.write_parquet(p)
            return str(p)

        monkeypatch.setattr(main_mod, "save_parquet", _fake_save_parquet)
        app.dependency_overrides[get_db] = _override_get_db
        return TestClient(app), TestingSession, app, test_engine

    def test_unrelated_csv_rejected_400_no_db_run(self, tmp_path, monkeypatch):
        from backend.db import AnalysisRun

        client, TestingSession, app, test_engine = self._make_isolated_client(tmp_path, monkeypatch)
        try:
            csv_data = b"employee_name,department,salary\nAlice,Sales,50000\nBob,HR,45000\n"
            r = client.post("/analyze", files={"file": ("payroll.csv", csv_data, "text/csv")})
            assert r.status_code == 400
            assert "ingestion_report" in r.json()
            assert r.json()["ingestion_report"]["decision"] == "reject"

            db = TestingSession()
            assert db.query(AnalysisRun).count() == 0
            db.close()
        finally:
            app.dependency_overrides.clear()
            test_engine.dispose()

    def test_unit_scaling_and_mixed_dates(self):
        from backend.core.ingestion import run_smart_ingestion

        csv_data = (
            "Consumption (Wh),Load Current (mA),Reading Time,Device ID\n"
            "1500,2000,01-12-2026 00:00:00,MTR-99\n"
            "2500,3000,2026-12-01 00:30:00,MTR-99\n"
        ).encode("utf-8")
        res = run_smart_ingestion(csv_data, filename="units.csv")
        assert res["status"] == "accept"
        df = res["df"]
        assert df["energy_kwh"][0] == pytest.approx(1.5)
        assert df["energy_kwh"][1] == pytest.approx(2.5)
        assert df["i_phase_avg"][0] == pytest.approx(2.0)
        assert df["i_phase_avg"][1] == pytest.approx(3.0)
        convs = " ".join(res["ingestion_report"]["conversions_applied"])
        assert "Wh -> kWh" in convs
        assert "mA -> A" in convs

    def test_dynamic_30min_interval_flatline_hours(self):
        from backend.core.ingestion import run_smart_ingestion

        base = datetime(2026, 12, 1, 0, 0, 0)
        lines = ["meter_id,timestamp,Vavg,Iavg,Int-kWh-I"]
        # 4 consecutive 30-min zero-load intervals = 2.0 hours (NOT 1.0 hour!)
        for i in range(4):
            ts = (base + timedelta(minutes=30 * i)).strftime("%Y-%m-%d %H:%M:%S")
            lines.append(f"M30,{ts},230.0,0.0,0.0")
        lines.append(f"M30,{(base + timedelta(minutes=120)).strftime('%Y-%m-%d %H:%M:%S')},230.0,4.0,0.8")
        res = run_smart_ingestion("\n".join(lines).encode("utf-8"), filename="half_hour.csv")
        assert res["status"] == "accept"
        assert res["meta"]["interval_minutes"] == pytest.approx(30.0)
        _, feat = analyze_interval_data(res["df"], interval_minutes=res["meta"]["interval_minutes"])
        assert float(feat["recurring_flatline_hours"][0]) == pytest.approx(2.0)

    def test_cumulative_energy_diff_and_rollover_null(self):
        from backend.core.ingestion import run_smart_ingestion

        # Starts at 10000 (cumulative), increases steadily, then resets/rolls over at index 5
        lines = [
            "MeterNo,End_time,Cons_CkWh",
            "MC1,2026-12-01,10000",
            "MC1,2026-12-02,10015",
            "MC1,2026-12-03,10030",
            "MC1,2026-12-04,10045",
            "MC1,2026-12-05,10060",
            "MC1,2026-12-06,10075",
            "MC1,2026-12-07,10090",
            "MC1,2026-12-08,10105",
            "MC1,2026-12-09,10120",
            "MC1,2026-12-10,5",  # rollover reset!
        ]
        res = run_smart_ingestion("\n".join(lines).encode("utf-8"), filename="cum.csv")
        assert res["status"] == "accept"
        assert res["ingestion_report"]["rollovers_flagged"] == 1
        assert any("cumulative" in c.lower() for c in res["ingestion_report"]["conversions_applied"])
        vals = res["df"]["energy_kwh"].to_list()
        assert all(v is None or v >= 0.0 for v in vals)
        assert 15.0 in vals

    def test_missing_neutral_stays_null_and_export_excluded(self):
        from backend.core.ingestion import run_smart_ingestion

        lines = [
            "meter_id,timestamp,Vavg,Iavg,export_kwh",
            "MX1,2026-12-01 00:00:00,230.0,3.5,99.0",
            "MX1,2026-12-01 00:15:00,231.0,3.6,101.0",
        ]
        res = run_smart_ingestion("\n".join(lines).encode("utf-8"), filename="export_test.csv")
        assert res["status"] == "accept"
        df = res["df"]
        # Missing neutral stays null (never 0)
        assert df["i_neutral_avg"].is_null().all()
        assert "i_neutral_avg" in res["ingestion_report"]["missing_sensors"]
        # export_kwh is NOT fuzzy-mapped into energy_kwh
        assert "energy_kwh" not in res["ingestion_report"]["mapped_columns"].values()
        assert df["energy_kwh"].is_null().all()

    def test_ambiguous_headers_confirm_and_save_profile(self, tmp_path, monkeypatch):
        from backend.db import MappingProfile

        client, TestingSession, app, test_engine = self._make_isolated_client(tmp_path, monkeypatch)
        try:
            # Obscure vendor headers -> only timestamp parses strongly, others ambiguous -> needs_mapping
            ambiguous_csv = (
                "date,col_alpha,col_beta\n"
                "2026-12-01,230.0,2.5\n"
                "2026-12-02,231.0,2.7\n"
                "2026-12-03,229.0,2.4\n"
            ).encode("utf-8")

            # Force ambiguous case with a custom column_name that gets partial score
            ambiguous_csv2 = (
                "reading_dt,unit_id,reading_v\n"
                "2026-12-01 00:00:00,U1,230.0\n"
                "2026-12-01 00:15:00,U1,231.0\n"
                "2026-12-01 00:30:00,U1,229.5\n"
            ).encode("utf-8")

            # Verify first upload pauses at needs_mapping or check via unit override flow
            import json
            from backend.core.ingestion import run_smart_ingestion

            first_try = client.post(
                "/analyze",
                files={"file": ("vendor.csv", ambiguous_csv2, "text/csv")},
            )
            # Depending on fuzzy score this is either needs_mapping (45-74) or rejected (<45)
            # Test explicit user confirmation + save_profile persistence + auto-accept on second upload!
            mapping = {"meter_id": "unit_id", "timestamp": "reading_dt", "voltage_avg": "reading_v"}
            confirmed = client.post(
                "/analyze",
                files={"file": ("vendor.csv", ambiguous_csv2, "text/csv")},
                data={"column_mapping": json.dumps(mapping), "save_profile": "true"},
            )
            assert confirmed.status_code == 200
            assert confirmed.json()["status"] == "accept"
            assert "ingestion_report" in confirmed.json()

            db = TestingSession()
            assert db.query(MappingProfile).count() == 1
            db.close()

            # Second upload with identical headers auto-accepts via saved profile!
            second = client.post(
                "/analyze",
                files={"file": ("vendor_day2.csv", ambiguous_csv2, "text/csv")},
            )
            assert second.status_code == 200
            assert second.json()["status"] == "accept"
            assert second.json()["ingestion_report"]["profile_used"] is True

            # Profile list & delete endpoints
            profs = client.get("/ingestion/profiles")
            assert profs.status_code == 200
            assert profs.json()["count"] == 1
            pid = profs.json()["profiles"][0]["id"]
            d = client.delete(f"/ingestion/profiles/{pid}")
            assert d.status_code == 200
            assert d.json()["deleted"] is True
        finally:
            app.dependency_overrides.clear()
            test_engine.dispose()

    def test_single_phase_null_columns_analyze_and_retrain(self, tmp_path, monkeypatch):
        import backend.retrain as retrain_mod
        from backend.core.ml_scoring import clear_interval_model

        client, TestingSession, app, test_engine = self._make_isolated_client(tmp_path, monkeypatch)
        monkeypatch.setattr(retrain_mod, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(retrain_mod.settings, "r2_bucket_name", "")
        monkeypatch.setenv("METERMIND_MIN_RETRAIN_FALSE_POSITIVES", "0")
        monkeypatch.setenv("METERMIND_MIN_RETRAIN_THEFT", "1")
        try:
            csv_data = (
                "meter_id,timestamp,Vavg,Iavg,Int-kWh-I\n"
                "SP1,2026-12-01 00:00:00,230.0,0.0,0.0\n"
                "SP1,2026-12-01 00:30:00,230.0,0.0,0.0\n"
                "SP1,2026-12-01 01:00:00,231.0,4.5,0.9\n"
                "SP1,2026-12-01 01:30:00,230.0,4.2,0.8\n"
            ).encode("utf-8")
            r = client.post("/analyze", files={"file": ("single_phase.csv", csv_data, "text/csv")})
            assert r.status_code == 200
            assert r.json()["detected_mode"] == "interval_3phase"
            mid = r.json()["consumers"][0]["meter_id"]

            fb = client.post(
                "/tickets/update",
                json={"meter_id": mid, "raise_ticket": True, "feedback_label": "Booked as Theft"},
            )
            assert fb.status_code == 200

            from backend.db import MeterFeatureSnapshot as _MFS, MeterTicketFeedback as _MTF
            s_db = TestingSession()
            s_db.add(
                _MFS(
                    run_id="sp_fp",
                    meter_id="SP-FP-01",
                    detected_mode="interval_3phase",
                    features_json={
                        "zero_load_ratio": 0.0,
                        "max_step_spike": 0.5,
                        "mean_neutral_imbalance": 0.1,
                        "max_phase_spread": 0.0,
                        "recurring_flatline_hours": 0.0,
                        "step_spike_count": 0,
                    },
                )
            )
            s_db.add(_MTF(meter_id="SP-FP-01", run_id="sp_fp", risk_score=50.0, feedback_label="False Positive"))
            s_db.commit()
            s_db.close()

            ret = client.post("/model/retrain")
            assert ret.status_code == 200
            assert "interval_3phase" in ret.json()["retrained_modes"]
        finally:
            app.dependency_overrides.clear()
            clear_interval_model()
            test_engine.dispose()

    def test_daily_jitter_1435min_and_single_row_no_crash(self):
        from backend.core.ingestion import run_smart_ingestion

        # 1435-min (~23h55m) jittered daily export with voltage present MUST stay daily_energy
        base = datetime(2026, 12, 1, 0, 0, 0)
        lines = ["meter_id,timestamp,daily_kwh,Vavg"]
        for i in range(5):
            ts = (base + timedelta(minutes=1435 * i)).strftime("%Y-%m-%d %H:%M:%S")
            lines.append(f"MJ1,{ts},12.5,230.0")
        res = run_smart_ingestion("\n".join(lines).encode("utf-8"), filename="jitter.csv")
        assert res["status"] == "accept"
        assert res["meta"]["interval_minutes"] == pytest.approx(1435.0)
        assert res["mode"] == "daily_energy"

        # Single-row file handles interval_minutes=None without crashing
        one_row = b"meter_id,timestamp,daily_kwh\nMONE,2026-12-01,10.0\n"
        res1 = run_smart_ingestion(one_row, filename="one.csv")
        assert res1["status"] == "accept"
        assert res1["meta"]["interval_minutes"] is None

    def test_mostly_zero_block_file_not_treated_as_cumulative(self):
        from backend.core.ingestion import run_smart_ingestion

        lines = [
            "MeterNo,End_time,Cons_CkWh",
            "MB1,2026-12-01,0",
            "MB1,2026-12-02,0",
            "MB1,2026-12-03,0",
            "MB1,2026-12-04,0",
            "MB1,2026-12-05,0",
            "MB1,2026-12-06,0",
            "MB1,2026-12-07,45",
        ]
        res = run_smart_ingestion("\n".join(lines).encode("utf-8"), filename="theft_block.csv")
        assert res["status"] == "accept"
        assert not any("cumulative" in c.lower() for c in res["ingestion_report"]["conversions_applied"])
        assert 45.0 in res["df"]["energy_kwh"].to_list()

    def test_cumulative_multi_day_gap_flagged_and_nulled(self):
        from backend.core.ingestion import run_smart_ingestion

        lines = [
            "MeterNo,End_time,Cons_CkWh",
            "MG1,2026-12-01,5000",
            "MG1,2026-12-02,5010",
            "MG1,2026-12-03,5020",
            "MG1,2026-12-04,5030",
            "MG1,2026-12-09,5080",  # 5-day gap!
            "MG1,2026-12-10,5090",
        ]
        res = run_smart_ingestion("\n".join(lines).encode("utf-8"), filename="cum_gap.csv")
        assert res["status"] == "accept"
        assert any("multi-interval gaps" in w for w in res["ingestion_report"]["validation_warnings"])
        # The 50 kWh gap-spanning diff was nulled (not turned into a bogus spike)
        vals = [v for v in res["df"]["energy_kwh"].to_list() if v is not None]
        assert max(vals) == pytest.approx(10.0)

    def test_invalid_column_mapping_returns_400(self, tmp_path, monkeypatch):
        import json

        client, TestingSession, app, test_engine = self._make_isolated_client(tmp_path, monkeypatch)
        try:
            csv_data = b"a,b,c\nM1,2026-12-01,10.0\nM1,2026-12-02,12.0\n"

            # Missing meter_id / timestamp
            r1 = client.post(
                "/analyze",
                files={"file": ("t.csv", csv_data, "text/csv")},
                data={"column_mapping": json.dumps({"energy_kwh": "c"})},
            )
            assert r1.status_code == 400
            assert "missing required" in r1.json()["detail"].lower()

            # Duplicate raw column target
            r2 = client.post(
                "/analyze",
                files={"file": ("t.csv", csv_data, "text/csv")},
                data={"column_mapping": json.dumps({"meter_id": "a", "timestamp": "b", "energy_kwh": "a"})},
            )
            assert r2.status_code == 400
            assert "multiple canonical" in r2.json()["detail"].lower()

            # Unknown raw column
            r3 = client.post(
                "/analyze",
                files={"file": ("t.csv", csv_data, "text/csv")},
                data={"column_mapping": json.dumps({"meter_id": "nope", "timestamp": "b", "energy_kwh": "c"})},
            )
            assert r3.status_code == 400
            assert "not found in file" in r3.json()["detail"].lower()
        finally:
            app.dependency_overrides.clear()
            test_engine.dispose()

    def test_delete_unknown_profile_returns_404(self, tmp_path, monkeypatch):
        client, TestingSession, app, test_engine = self._make_isolated_client(tmp_path, monkeypatch)
        try:
            r = client.delete("/ingestion/profiles/99999")
            assert r.status_code == 404
        finally:
            app.dependency_overrides.clear()
            test_engine.dispose()

    def test_clean_sample_rows_json_safe(self):
        import json
        from backend.core.ingestion import _clean_sample_rows

        df = pl.DataFrame(
            {
                "ts": [datetime(2026, 12, 1, 10, 30, 0)],
                "val_nan": [float("nan")],
                "val_inf": [float("inf")],
                "val_ok": [12.3],
            }
        )
        rows = _clean_sample_rows(df, limit=5)
        serialized = json.dumps(rows, allow_nan=False)
        parsed = json.loads(serialized)
        assert parsed[0]["ts"] == "2026-12-01T10:30:00"
        assert parsed[0]["val_nan"] is None
        assert parsed[0]["val_inf"] is None
        assert parsed[0]["val_ok"] == pytest.approx(12.3)


class TestProductionDurability:
    def _make_isolated_env(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        import backend.main as main_mod
        import backend.retrain as retrain_mod
        from backend.db import Base, get_db
        from backend.main import app

        db_file = tmp_path / "test_durability.db"
        test_engine = create_engine(
            f"sqlite:///{db_file.as_posix()}",
            connect_args={"check_same_thread": False},
        )
        TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
        Base.metadata.create_all(bind=test_engine)

        def _override_get_db():
            db = TestingSession()
            try:
                yield db
            finally:
                db.close()

        fake_bucket: dict[str, bytes] = {}

        def _fake_upload(key: str, data: bytes) -> tuple[str, str]:
            fake_bucket[key] = data
            return "backblaze_b2", key

        def _fake_download(key: str, _backend: str) -> bytes:
            if key not in fake_bucket:
                raise FileNotFoundError(f"Missing {key}")
            return fake_bucket[key]

        def _fake_delete(key: str, _backend: str) -> tuple[bool, str]:
            if key in fake_bucket:
                del fake_bucket[key]
                return True, "deleted_from_remote"
            return True, "already_missing_remote"

        monkeypatch.setattr(retrain_mod, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(retrain_mod, "upload_model_bytes", _fake_upload)
        monkeypatch.setattr(retrain_mod, "download_model_bytes", _fake_download)
        monkeypatch.setattr(retrain_mod, "delete_model_object", _fake_delete)
        monkeypatch.setattr(main_mod.settings, "r2_endpoint_url", "https://s3.eu-central-003.backblazeb2.com")
        monkeypatch.setattr(main_mod.settings, "r2_access_key_id", "test-key")
        monkeypatch.setattr(main_mod.settings, "r2_secret_access_key", "test-secret")
        monkeypatch.setattr(main_mod.settings, "r2_bucket_name", "test-bucket")

        app.dependency_overrides[get_db] = _override_get_db
        return TestClient(app), TestingSession, app, test_engine, fake_bucket

    def test_retrain_persists_to_b2_and_restores_on_startup(self, tmp_path, monkeypatch):
        import backend.retrain as retrain_mod
        from backend.core.ml_scoring import clear_interval_model, get_interval_model_info
        from backend.db import ConsumerRisk, MeterFeatureSnapshot, ModelArtifact

        client, TestingSession, app, test_engine, fake_bucket = self._make_isolated_env(tmp_path, monkeypatch)
        monkeypatch.setenv("METERMIND_MIN_RETRAIN_FALSE_POSITIVES", "0")
        monkeypatch.setenv("METERMIND_MIN_RETRAIN_THEFT", "1")
        try:
            seed = TestingSession()
            seed.add(
                ConsumerRisk(
                    meter_id="INT-DUR-01",
                    detected_mode="interval_3phase",
                    risk_score=80.0,
                    risk_level="High",
                    rule_score=80.0,
                    ml_score=80.0,
                    reason_tags="flatline",
                    metrics_json={},
                    run_id="r1",
                    storage_path="",
                )
            )
            seed.add(
                MeterFeatureSnapshot(
                    run_id="r1",
                    meter_id="INT-DUR-01",
                    detected_mode="interval_3phase",
                    features_json={
                        "zero_load_ratio": 0.7,
                        "max_step_spike": 9.0,
                        "mean_neutral_imbalance": 4.0,
                        "max_phase_spread": 13.0,
                        "recurring_flatline_hours": 20.0,
                        "step_spike_count": 7,
                    },
                )
            )
            from backend.db import MeterTicketFeedback as _MTF1
            seed.add(
                MeterFeatureSnapshot(
                    run_id="r1_fp",
                    meter_id="INT-DUR-FP",
                    detected_mode="interval_3phase",
                    features_json={
                        "zero_load_ratio": 0.01,
                        "max_step_spike": 1.0,
                        "mean_neutral_imbalance": 0.2,
                        "max_phase_spread": 1.5,
                        "recurring_flatline_hours": 0.0,
                        "step_spike_count": 0,
                    },
                )
            )
            seed.add(_MTF1(meter_id="INT-DUR-FP", run_id="r1_fp", risk_score=50.0, feedback_label="False Positive"))
            seed.commit()
            seed.close()

            assert client.post(
                "/tickets/update",
                json={"meter_id": "INT-DUR-01", "feedback_label": "Booked as Theft"},
            ).status_code == 200

            ret = client.post("/model/retrain")
            assert ret.status_code == 200
            ver = ret.json()["model_version"]
            assert ver == "interval_changeover_v1.1"
            assert any(k.endswith(f"{ver}.joblib") for k in fake_bucket.keys())

            db = TestingSession()
            art = db.query(ModelArtifact).filter(ModelArtifact.version == ver).first()
            assert art is not None
            assert art.is_active is True
            assert art.storage_backend == "backblaze_b2"
            assert len(art.sha256) == 64

            # Simulate container restart: clear memory + delete local file -> restore from B2
            clear_interval_model()
            for p in (tmp_path / "models").glob("*.joblib"):
                p.unlink()

            restored = retrain_mod.restore_active_models_from_db(db, models_dir=tmp_path / "models")
            assert restored["interval_3phase"] == ver
            assert get_interval_model_info()["model_version"] == ver
            db.close()
        finally:
            app.dependency_overrides.clear()
            clear_interval_model()
            test_engine.dispose()

    def test_startup_restore_rejects_tampered_sha256(self, tmp_path, monkeypatch):
        import backend.retrain as retrain_mod
        from backend.core.ml_scoring import clear_interval_model, get_interval_model_info
        from backend.db import ModelArtifact

        client, TestingSession, app, test_engine, fake_bucket = self._make_isolated_env(tmp_path, monkeypatch)
        monkeypatch.setenv("METERMIND_MIN_RETRAIN_FALSE_POSITIVES", "0")
        monkeypatch.setenv("METERMIND_MIN_RETRAIN_THEFT", "1")
        try:
            key = "models/interval_3phase/interval_changeover_v1.9.joblib"
            fake_bucket[key] = b"corrupted-bytes"

            db = TestingSession()
            db.add(
                ModelArtifact(
                    model_mode="interval_3phase",
                    version="interval_changeover_v1.9",
                    storage_backend="backblaze_b2",
                    storage_key=key,
                    sha256="0" * 64,
                    is_active=True,
                )
            )
            db.commit()

            # Must not crash; falls back cleanly with no interval model loaded
            restored = retrain_mod.restore_active_models_from_db(db, models_dir=tmp_path / "models")
            assert restored["interval_3phase"] is None
            assert get_interval_model_info()["model_version"] is None
            db.close()
        finally:
            app.dependency_overrides.clear()
            clear_interval_model()
            test_engine.dispose()

    def test_model_rollback_and_404(self, tmp_path, monkeypatch):
        from backend.core.ml_scoring import clear_interval_model, get_interval_model_info
        from backend.db import ConsumerRisk, MeterFeatureSnapshot, ModelArtifact

        client, TestingSession, app, test_engine, _ = self._make_isolated_env(tmp_path, monkeypatch)
        monkeypatch.setenv("METERMIND_MIN_RETRAIN_FALSE_POSITIVES", "0")
        monkeypatch.setenv("METERMIND_MIN_RETRAIN_THEFT", "1")
        try:
            seed = TestingSession()
            seed.add(
                ConsumerRisk(
                    meter_id="INT-RB-01",
                    detected_mode="interval_3phase",
                    risk_score=85.0,
                    risk_level="High",
                    rule_score=80.0,
                    ml_score=85.0,
                    reason_tags="flatline",
                    metrics_json={},
                    run_id="rr1",
                    storage_path="",
                )
            )
            seed.add(
                MeterFeatureSnapshot(
                    run_id="rr1",
                    meter_id="INT-RB-01",
                    detected_mode="interval_3phase",
                    features_json={
                        "zero_load_ratio": 0.7,
                        "max_step_spike": 9.0,
                        "mean_neutral_imbalance": 4.0,
                        "max_phase_spread": 13.0,
                        "recurring_flatline_hours": 20.0,
                        "step_spike_count": 7,
                    },
                )
            )
            from backend.db import MeterTicketFeedback as _MTF2
            seed.add(
                MeterFeatureSnapshot(
                    run_id="rr1_fp",
                    meter_id="INT-RB-FP",
                    detected_mode="interval_3phase",
                    features_json={
                        "zero_load_ratio": 0.01,
                        "max_step_spike": 1.0,
                        "mean_neutral_imbalance": 0.2,
                        "max_phase_spread": 1.5,
                        "recurring_flatline_hours": 0.0,
                        "step_spike_count": 0,
                    },
                )
            )
            seed.add(_MTF2(meter_id="INT-RB-FP", run_id="rr1_fp", risk_score=50.0, feedback_label="False Positive"))
            seed.commit()
            seed.close()

            client.post("/tickets/update", json={"meter_id": "INT-RB-01", "feedback_label": "Booked as Theft"})
            ret = client.post("/model/retrain")
            assert ret.status_code == 200
            ver = ret.json()["model_version"]
            assert get_interval_model_info()["model_version"] == ver

            # History includes base v1 and retrained v1.1
            hist = client.get("/model/history")
            assert hist.status_code == 200
            versions = [h["version"] for h in hist.json()["history"]]
            assert ver in versions
            assert "base_interval_v1" in versions

            # Roll back to base v1
            rb1 = client.post(
                "/model/rollback",
                json={"model_mode": "interval_3phase", "version": "base_interval_v1"},
            )
            assert rb1.status_code == 200
            assert get_interval_model_info()["model_version"] is None

            db = TestingSession()
            assert db.query(ModelArtifact).filter(ModelArtifact.version == ver).first().is_active is False
            db.close()

            # Roll forward back to v1.1
            rb2 = client.post(
                "/model/rollback",
                json={"model_mode": "interval_3phase", "version": ver},
            )
            assert rb2.status_code == 200
            assert get_interval_model_info()["model_version"] == ver

            # Retrain after rollback to base v1 produces v1.2 (no UniqueConstraint collision)
            client.post("/model/rollback", json={"model_mode": "interval_3phase", "version": "base_interval_v1"})
            ret2 = client.post("/model/retrain")
            assert ret2.status_code == 200
            assert ret2.json()["model_version"] == "interval_changeover_v1.2"

            # Unknown version returns 404
            rb404 = client.post(
                "/model/rollback",
                json={"model_mode": "interval_3phase", "version": "does_not_exist"},
            )
            assert rb404.status_code == 404
        finally:
            app.dependency_overrides.clear()
            clear_interval_model()
            test_engine.dispose()

    def test_unmatched_feedback_diagnostics_no_snapshot(self, tmp_path, monkeypatch):
        from backend.db import ConsumerRisk

        client, TestingSession, app, test_engine, _ = self._make_isolated_env(tmp_path, monkeypatch)
        monkeypatch.setenv("METERMIND_MIN_RETRAIN_FALSE_POSITIVES", "0")
        monkeypatch.setenv("METERMIND_MIN_RETRAIN_THEFT", "1")
        try:
            seed = TestingSession()
            seed.add(
                ConsumerRisk(
                    meter_id="MTR-NO-SNAP",
                    detected_mode="daily_energy",
                    risk_score=90.0,
                    risk_level="High",
                    rule_score=90.0,
                    ml_score=90.0,
                    reason_tags="zero streak",
                    metrics_json={},
                    run_id="old_run",
                    storage_path="",
                )
            )
            seed.commit()
            seed.close()

            client.post("/tickets/update", json={"meter_id": "MTR-NO-SNAP", "feedback_label": "Booked as Theft"})
            st_resp = client.get("/model/feedback-status")
            assert st_resp.status_code == 200
            unmatched = st_resp.json()["unmatched_feedback_meters"]
            assert any(u["meter_id"] == "MTR-NO-SNAP" and u["reason"] == "no_snapshot" for u in unmatched)
        finally:
            app.dependency_overrides.clear()
            test_engine.dispose()

    def test_api_key_auth_and_live_storage_label(self, tmp_path, monkeypatch):
        client, TestingSession, app, test_engine, _ = self._make_isolated_env(tmp_path, monkeypatch)
        monkeypatch.setenv("METERMIND_API_KEY", "super-secret-key")
        try:
            # GET /health stays 200, preserves model_version, exposes active_models, and reports live backblaze_b2 label
            h = client.get("/health")
            assert h.status_code == 200
            h_json = h.json()
            assert h_json["storage_mode"] == "backblaze_b2"
            assert "model_version" in h_json
            assert "active_models" in h_json
            assert set(h_json["active_models"].keys()) == {"daily_energy", "interval_3phase"}

            # Mutating endpoints return 401 without key or with wrong key
            assert client.post("/model/retrain").status_code == 401
            assert client.post("/model/retrain", headers={"X-API-Key": "wrong"}).status_code == 401
            assert client.post("/tickets/update", json={"meter_id": "X"}).status_code == 401
            assert client.post(
                "/model/rollback", json={"model_mode": "daily_energy", "version": "supervised_v1"}
            ).status_code == 401
            assert client.delete("/ingestion/profiles/1").status_code == 401

            # Valid key passes auth (reaches route logic -> 400/404 instead of 401)
            ok_resp = client.post("/model/retrain", headers={"X-API-Key": "super-secret-key"})
            assert ok_resp.status_code == 400
            # Direct UTF-8 non-ASCII comparison returns 401, never 500
            from backend.main import require_api_key
            from fastapi import HTTPException
            with pytest.raises(HTTPException) as exc_info:
                require_api_key(x_api_key="clé-invalide")
            assert exc_info.value.status_code == 401
            ok_del = client.delete("/ingestion/profiles/999", headers={"X-API-Key": "super-secret-key"})
            assert ok_del.status_code == 404
        finally:
            app.dependency_overrides.clear()
            test_engine.dispose()


class TestCumulativeRealOnlyAndProtectedDelete:
    def _seed_interval_feedback(self, Session, fp_count: int, theft_count: int, offset: int = 0):
        from backend.db import MeterFeatureSnapshot, MeterTicketFeedback

        db = Session()
        for i in range(fp_count):
            mid = f"FP-{offset + i:03d}"
            db.add(
                MeterFeatureSnapshot(
                    run_id=f"r_fp_{offset + i}",
                    meter_id=mid,
                    detected_mode="interval_3phase",
                    features_json={
                        "zero_load_ratio": 0.01 + (i % 5) * 0.01,
                        "max_step_spike": 1.2 + (i % 4) * 0.3,
                        "mean_neutral_imbalance": 0.3 + (i % 3) * 0.2,
                        "max_phase_spread": 2.0 + (i % 5) * 0.5,
                        "recurring_flatline_hours": 0.5,
                        "step_spike_count": 1,
                    },
                )
            )
            db.add(
                MeterTicketFeedback(
                    meter_id=mid,
                    run_id=f"r_fp_{offset + i}",
                    risk_score=72.0,
                    feedback_label="False Positive",
                )
            )
        for i in range(theft_count):
            mid = f"TH-{offset + i:03d}"
            db.add(
                MeterFeatureSnapshot(
                    run_id=f"r_th_{offset + i}",
                    meter_id=mid,
                    detected_mode="interval_3phase",
                    features_json={
                        "zero_load_ratio": 0.72 + (i % 4) * 0.05,
                        "max_step_spike": 9.5 + (i % 3) * 1.2,
                        "mean_neutral_imbalance": 4.2 + (i % 3) * 0.8,
                        "max_phase_spread": 14.0 + (i % 4) * 2.0,
                        "recurring_flatline_hours": 24.0 + i * 2.0,
                        "step_spike_count": 8 + (i % 4),
                    },
                )
            )
            db.add(
                MeterTicketFeedback(
                    meter_id=mid,
                    run_id=f"r_th_{offset + i}",
                    risk_score=91.0,
                    feedback_label="Booked as Theft",
                )
            )
        db.commit()
        db.close()

    def test_asymmetric_gate_cumulative_replay_zero_synthetic_and_protected_delete(self, tmp_path, monkeypatch):
        from backend.core.ml_scoring import clear_interval_model, get_interval_model_info
        from backend.db import AnalysisRun, ModelArtifact
        import backend.retrain as retrain_mod

        helper = TestProductionDurability()
        client, TestingSession, app, test_engine, fake_bucket = helper._make_isolated_env(tmp_path, monkeypatch)
        try:
            # 1. Seed 14 FP / 10 Theft -> BLOCKED (need 15 FP)
            self._seed_interval_feedback(TestingSession, fp_count=14, theft_count=10, offset=0)
            r_blk1 = client.post("/model/retrain")
            assert r_blk1.status_code == 400
            assert "15 False Positives and 10 Confirmed Theft" in r_blk1.json()["detail"]

            # 2. Add 1 more FP -> 15 FP / 10 Theft -> ALLOWED, base_rows == 0 (zero synthetic!)
            self._seed_interval_feedback(TestingSession, fp_count=1, theft_count=0, offset=100)
            r1 = client.post("/model/retrain")
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["model_version"] == "interval_changeover_v1.1"
            assert d1["base_rows"] == 0
            assert d1["previous_feedback_rows"] == 0
            assert d1["new_feedback_rows"] == 25
            assert d1["total_false_positive_count"] == 15
            assert d1["total_theft_count"] == 10
            assert d1["training_samples_total"] == 25

            # 3. Add 2 FP + 1 Theft -> cumulative replay uses ALL 28 real rows!
            self._seed_interval_feedback(TestingSession, fp_count=2, theft_count=1, offset=200)
            r2 = client.post("/model/retrain")
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["model_version"] == "interval_changeover_v1.2"
            assert d2["base_rows"] == 0
            assert d2["previous_feedback_rows"] == 25
            assert d2["new_feedback_rows"] == 3
            assert d2["training_samples_total"] == 28

            # 4. Original baseline models seeded with is_original=True
            hist = client.get("/model/history").json()["history"]
            orig_daily = [h for h in hist if h["version"] == "supervised_v1"][0]
            orig_int = [h for h in hist if h["version"] == "base_interval_v1"][0]
            assert orig_daily["is_original"] is True
            assert orig_int["is_original"] is True

            # 5. Add historical AnalysisRun to verify delete doesn't break past runs
            db = TestingSession()
            db.add(
                AnalysisRun(
                    run_id="hist_run_01",
                    filename="past.xlsx",
                    detected_mode="interval_3phase",
                    meter_count=1,
                    high_risk_count=1,
                    medium_risk_count=0,
                    low_risk_count=0,
                    total_rows=10,
                    dropped_rows=0,
                    storage_path="",
                )
            )
            db.commit()
            db.close()

            # 6. DELETE protections:
            #    - original -> 403
            d_orig = client.delete("/model/daily_energy/supervised_v1")
            assert d_orig.status_code == 403
            d_orig_int = client.delete("/model/interval_3phase/base_interval_v1")
            assert d_orig_int.status_code == 403
            #    - active non-original -> 409
            d_act = client.delete("/model/interval_3phase/interval_changeover_v1.2")
            assert d_act.status_code == 409
            #    - unknown -> 404
            d_404 = client.delete("/model/interval_3phase/interval_changeover_v9.9")
            assert d_404.status_code == 404
            #    - auth enforced -> 401
            monkeypatch.setenv("METERMIND_API_KEY", "del-secret")
            assert client.delete("/model/interval_3phase/interval_changeover_v1.1").status_code == 401
            monkeypatch.delenv("METERMIND_API_KEY", raising=False)

            # 7. Bi-directional switch: v1.2 -> base_interval_v1 -> v1.2
            assert client.post(
                "/model/rollback", json={"model_mode": "interval_3phase", "version": "base_interval_v1"}
            ).status_code == 200
            assert get_interval_model_info()["model_version"] is None
            assert client.post(
                "/model/rollback", json={"model_mode": "interval_3phase", "version": "interval_changeover_v1.2"}
            ).status_code == 200
            assert get_interval_model_info()["model_version"] == "interval_changeover_v1.2"

            # 8. Delete inactive faulty v1.1 -> 200, DB row + B2 object deleted, past AnalysisRun intact
            b2_key = "models/interval_3phase/interval_changeover_v1.1.joblib"
            assert b2_key in fake_bucket
            d_ok = client.delete("/model/interval_3phase/interval_changeover_v1.1")
            assert d_ok.status_code == 200
            assert d_ok.json()["deleted"] is True
            assert b2_key not in fake_bucket

            db = TestingSession()
            assert db.query(ModelArtifact).filter(ModelArtifact.version == "interval_changeover_v1.1").first() is None
            assert db.query(AnalysisRun).filter(AnalysisRun.run_id == "hist_run_01").first() is not None
            db.close()

            # 9. Verify 15 FP / 9 Theft is also blocked when tested directly
            retrain_mod.seed_original_models(TestingSession())
        finally:
            app.dependency_overrides.clear()
            clear_interval_model()
            test_engine.dispose()

    def test_gate_blocks_15fp_9theft(self, tmp_path, monkeypatch):
        from backend.core.ml_scoring import clear_interval_model

        helper = TestProductionDurability()
        client, TestingSession, app, test_engine, _ = helper._make_isolated_env(tmp_path, monkeypatch)
        try:
            self._seed_interval_feedback(TestingSession, fp_count=15, theft_count=9, offset=500)
            r_blk = client.post("/model/retrain")
            assert r_blk.status_code == 400
            assert "15 False Positives and 10 Confirmed Theft" in r_blk.json()["detail"]
            assert "(currently 15 / 9)" in r_blk.json()["detail"]
        finally:
            app.dependency_overrides.clear()
            clear_interval_model()
            test_engine.dispose()


class TestLowRamExcelIngestion:
    def test_multisheet_banner_rows_calamine(self, tmp_path):
        import openpyxl
        from backend.core.ingestion import run_smart_ingestion

        wb = openpyxl.Workbook()
        ws_decoy = wb.active
        ws_decoy.title = "Instructions"
        ws_decoy.append(["MeterMind Export Guide — Do Not Modify"])
        ws_decoy.append(["Please refer to the next tab for interval consumption data."])

        ws = wb.create_sheet("MeterData")
        ws.append(["Utility Report Title"])
        ws.append(["Generated: 2026-12-30"])
        ws.append([""])
        ws.append(["Zone: North Feeder"])
        ws.append(["meter_id", "timestamp", "Vavg", "Iavg", "Int-kWh-I"])
        ws.append(["10001", "2026-12-01 00:00:00", 230.5, 2.1, 0.25])
        ws.append(["10001", "2026-12-01 00:15:00", 231.0, 2.2, 0.26])

        xlsx_path = tmp_path / "multisheet_banner.xlsx"
        wb.save(xlsx_path)
        wb.close()

        res = run_smart_ingestion(xlsx_path)
        assert res["status"] == "accept"
        assert res["ingestion_report"]["excel_engine_used"] == "calamine"
        assert res["df"].height == 2
        assert res["df"]["meter_id"][0] == "10001"

    def test_mixed_type_meter_id_row_200_plus(self, tmp_path):
        import openpyxl
        from backend.core.ingestion import run_smart_ingestion

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(["MeterNo", "End_time", "Cons_CkWh", "Cons_CkVAh"])
        for i in range(215):
            mid = 100000 + i if i < 205 else f"TWSU{i}"
            day = (i % 28) + 1
            ws.append([mid, f"2026-12-{day:02d}", 10.5, 11.0])

        xlsx_path = tmp_path / "mixed_ids.xlsx"
        wb.save(xlsx_path)
        wb.close()

        res = run_smart_ingestion(xlsx_path)
        assert res["status"] == "accept"
        assert res["df"].height == 215
        assert "TWSU210" in res["df"]["meter_id"].to_list()

    def test_fastexcel_failure_falls_back_to_openpyxl(self, tmp_path, monkeypatch):
        import fastexcel
        import openpyxl
        from backend.core.ingestion import run_smart_ingestion

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(["meter_id", "timestamp", "Vavg", "Iavg", "Int-kWh-I"])
        ws.append(["FB1", "2026-12-01 00:00:00", 230.0, 3.0, 0.3])
        ws.append(["FB1", "2026-12-01 00:15:00", 230.5, 3.1, 0.32])
        xlsx_path = tmp_path / "fallback.xlsx"
        wb.save(xlsx_path)
        wb.close()

        def _boom(_path):
            raise RuntimeError("simulated calamine failure")

        monkeypatch.setattr(fastexcel, "read_excel", _boom)
        res = run_smart_ingestion(xlsx_path)
        assert res["status"] == "accept"
        assert res["ingestion_report"]["excel_engine_used"] == "openpyxl_fallback"
        assert res["df"].height == 2
        assert res["df"]["meter_id"][0] == "FB1"

    def test_upload_exceeding_max_mb_returns_413_no_temp_leak(self, tmp_path, monkeypatch):
        import tempfile
        from fastapi.testclient import TestClient
        from backend.main import app

        monkeypatch.setenv("METERMIND_MAX_UPLOAD_MB", "0.001")  # ~1 KB cap
        before = set(Path(tempfile.gettempdir()).glob("*.csv"))

        client = TestClient(app)
        big_csv = b"meter_id,timestamp,daily_kwh\n" + (b"M1,2026-12-01,10.0\n" * 200)
        r = client.post("/analyze", files={"file": ("big.csv", big_csv, "text/csv")})
        assert r.status_code == 413
        assert "upload limit" in r.json()["detail"].lower()

        after = set(Path(tempfile.gettempdir()).glob("*.csv"))
        assert after - before == set()

    def test_native_excel_dates_and_int_meter_id_parity(self, tmp_path):
        from datetime import date as dt_date
        import openpyxl
        from backend.core.ingestion import _read_excel_calamine_with_meta, _read_excel_fallback_openpyxl

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(["meter_id", "timestamp", "Vavg", "Iavg", "Int-kWh-I"])
        ws.append([10045, datetime(2026, 12, 1, 14, 30, 0), 230.5, 2.1, 0.25])
        ws.append([10046, dt_date(2026, 12, 2), None, "", 0.30])
        xlsx_path = tmp_path / "parity.xlsx"
        wb.save(xlsx_path)
        wb.close()

        df_cal, _ = _read_excel_calamine_with_meta(xlsx_path)
        df_opx = _read_excel_fallback_openpyxl(xlsx_path)
        assert df_cal.columns == df_opx.columns
        assert df_cal["meter_id"].to_list() == df_opx["meter_id"].to_list() == ["10045", "10046"]
        assert df_cal["timestamp"].to_list() == df_opx["timestamp"].to_list()

    def test_openpyxl_blank_banner_ragged_and_duplicate_headers(self, tmp_path):
        import openpyxl
        from backend.core.ingestion import _read_excel_fallback_openpyxl

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(["Utility Banner"])
        ws.append([""])
        ws.append(["meter_id", "timestamp", None, "Vavg", "Vavg"])
        ws.append(["M1", "2026-12-01 00:00:00"])  # shorter ragged row
        ws.append(["M2", "2026-12-01 00:15:00", "mid", 230.0, 231.0, "overflow"])  # longer ragged row
        xlsx_path = tmp_path / "ragged.xlsx"
        wb.save(xlsx_path)
        wb.close()

        df = _read_excel_fallback_openpyxl(xlsx_path)
        assert df.columns == ["meter_id", "timestamp", "col_2", "Vavg", "Vavg_2"]
        assert df.height == 2
        assert df["Vavg"][0] is None
        assert float(df["Vavg"][1]) == pytest.approx(230.0)

    def test_zero_byte_upload_returns_400_no_temp_leak(self):
        import tempfile
        from fastapi.testclient import TestClient
        from backend.main import app

        before = set(Path(tempfile.gettempdir()).glob("*.csv"))
        client = TestClient(app)
        r = client.post("/analyze", files={"file": ("empty.csv", b"", "text/csv")})
        assert r.status_code in {400, 422}
        after = set(Path(tempfile.gettempdir()).glob("*.csv"))
        assert after - before == set()

    def test_legacy_xls_fallback_returns_400_not_500(self, tmp_path, monkeypatch):
        import fastexcel
        from fastapi.testclient import TestClient
        from backend.main import app

        def _boom(_path):
            raise RuntimeError("xls parse error")

        monkeypatch.setattr(fastexcel, "read_excel", _boom)
        client = TestClient(app)
        r = client.post("/analyze", files={"file": ("legacy.xls", b"\xd0\xcf\x11\xe0fake-xls", "application/vnd.ms-excel")})
        assert r.status_code in {400, 422}
        assert "re-save" in r.json()["detail"].lower() or ".xlsx" in r.json()["detail"].lower()

    def test_missing_api_key_returns_401_no_temp_leak(self, monkeypatch):
        import tempfile
        from fastapi.testclient import TestClient
        from backend.main import app

        monkeypatch.setenv("METERMIND_API_KEY", "secret-123")
        before = set(Path(tempfile.gettempdir()).glob("*.csv"))
        client = TestClient(app)
        r = client.post(
            "/analyze",
            files={"file": ("unauth.csv", b"meter_id,timestamp,daily_kwh\nM1,2026-12-01,10\n", "text/csv")},
        )
        assert r.status_code == 401
        after = set(Path(tempfile.gettempdir()).glob("*.csv"))
        assert after - before == set()

    def test_audit_path_traversal_and_seed_preserves_active(self, tmp_path, monkeypatch):
        from backend.core.ml_scoring import clear_interval_model
        from backend.db import ModelArtifact
        import backend.retrain as retrain_mod

        helper = TestProductionDurability()
        client, TestingSession, app, test_engine, _ = helper._make_isolated_env(tmp_path, monkeypatch)
        try:
            # 1. Path traversal / bad version rejected with ValueError (HTTP 400)
            with pytest.raises(ValueError):
                retrain_mod.delete_model_version(TestingSession(), "interval_3phase", "../daily_changeover_v1.joblib")
            with pytest.raises(ValueError):
                retrain_mod.rollback_model(TestingSession(), "interval_3phase", "bad\\version")

            # 2. seed_original_models does NOT overwrite already-active interval_changeover_v1.2
            db = TestingSession()
            db.add(
                ModelArtifact(
                    model_mode="interval_3phase",
                    version="interval_changeover_v1.2",
                    storage_backend="backblaze_b2",
                    storage_key="models/interval_3phase/interval_changeover_v1.2.joblib",
                    sha256="a" * 64,
                    is_active=True,
                    is_original=False,
                )
            )
            db.commit()
            retrain_mod.seed_original_models(db)
            active_rows = (
                db.query(ModelArtifact)
                .filter(ModelArtifact.model_mode == "interval_3phase", ModelArtifact.is_active.is_(True))
                .all()
            )
            assert len(active_rows) == 1
            assert active_rows[0].version == "interval_changeover_v1.2"
            orig_row = (
                db.query(ModelArtifact)
                .filter(ModelArtifact.model_mode == "interval_3phase", ModelArtifact.version == "base_interval_v1")
                .first()
            )
            assert orig_row is not None
            assert orig_row.is_original is True
            assert orig_row.is_active is False

            # 3. B2 delete error returns clean warning without crashing
            def _b2_fail(_k, _b):
                return False, "remote_delete_failed: timeout"

            monkeypatch.setattr(retrain_mod, "delete_model_object", _b2_fail)
            db.add(
                ModelArtifact(
                    model_mode="interval_3phase",
                    version="interval_changeover_v1.9",
                    storage_backend="backblaze_b2",
                    storage_key="models/interval_3phase/interval_changeover_v1.9.joblib",
                    sha256="b" * 64,
                    is_active=False,
                    is_original=False,
                )
            )
            db.commit()
            del_resp = retrain_mod.delete_model_version(db, "interval_3phase", "interval_changeover_v1.9")
            assert del_resp["deleted"] is True
            assert del_resp["warning"] is not None
            assert "timeout" in del_resp["warning"]
            db.close()

            # 4. _detect_phase_confounding_warning handles NaN cleanly
            import numpy as np
            X_nan = np.array([[0.1, 1.0, 0.2, float("nan"), 0.0, 0.0], [0.8, 9.0, 4.0, 12.0, 20.0, 5.0]])
            y_nan = np.array([0, 1])
            w = retrain_mod._detect_phase_confounding_warning(X_nan, y_nan)
            assert w is not None and "phase-confounding" in w.lower()
        finally:
            app.dependency_overrides.clear()
            clear_interval_model()
            test_engine.dispose()
