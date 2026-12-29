"""MeterMind — Revenue Protection System (Streamlit Enterprise Dashboard)."""

from __future__ import annotations

import io
import os
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

def _resolve_backend_url() -> str:
    try:
        secret_url = st.secrets.get("BACKEND_URL")
        if secret_url:
            return str(secret_url).rstrip("/")
    except Exception:
        pass
    return os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")


BACKEND_URL = _resolve_backend_url()

st.set_page_config(
    page_title="MeterMind — Revenue Protection System",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Enterprise Utility CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Global canvas */
    .stApp {
        background-color: #F8F9FA;
        color: #1F2937;
    }
    .block-container {
        padding-top: 0.75rem !important;
        padding-bottom: 1.5rem !important;
        max-width: 100% !important;
    }
    header[data-testid="stHeader"] {
        background: transparent;
        height: 0.5rem;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #F1F3F6;
        border-right: 1px solid #D9E2EC;
    }
    section[data-testid="stSidebar"] .stRadio label {
        color: #1E4E79 !important;
        font-weight: 500;
        padding: 0.3rem 0.25rem;
    }

    /* Top brand header */
    .mm-brand-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-bottom: none;
        padding: 0.7rem 1.25rem;
        border-radius: 6px 6px 0 0;
    }
    .mm-brand-left {
        font-size: 1.25rem;
        font-weight: 800;
        color: #1E4E79;
        letter-spacing: -0.02em;
    }
    .mm-brand-center {
        font-size: 1.05rem;
        font-weight: 600;
        color: #374151;
        letter-spacing: 0.02em;
    }
    .mm-brand-right {
        font-size: 0.8rem;
        color: #6B7280;
    }

    /* Navy navigation bar */
    .mm-navy-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background-color: #1E4E79;
        color: #FFFFFF;
        padding: 0.5rem 1.25rem;
        border-radius: 0 0 6px 6px;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
    }
    .mm-nav-links {
        display: flex;
        gap: 1.5rem;
        font-size: 0.9rem;
        font-weight: 500;
    }
    .mm-nav-item {
        color: #DCE7F2;
        padding-bottom: 2px;
    }
    .mm-nav-item.active {
        color: #FFFFFF;
        font-weight: 700;
        border-bottom: 2px solid #D4AF37;
    }
    .mm-meter-badge {
        background-color: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #FFFFFF;
        padding: 0.2rem 0.7rem;
        border-radius: 4px;
        font-size: 0.82rem;
        font-weight: 600;
        font-family: monospace;
    }

    /* KPI Strip */
    .mm-kpi-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-left: 4px solid #1E4E79;
        border-radius: 5px;
        padding: 0.65rem 0.9rem;
        height: 100%;
    }
    .mm-kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        color: #6B7280;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-bottom: 0.2rem;
    }
    .mm-kpi-value {
        font-size: 1.25rem;
        font-weight: 700;
        color: #111827;
        line-height: 1.25;
    }
    .mm-kpi-tags {
        font-size: 0.85rem;
        font-weight: 500;
        color: #374151;
        line-height: 1.3;
    }

    /* Badges */
    .mm-badge {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 4px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .mm-badge-high { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
    .mm-badge-medium { background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }
    .mm-badge-low { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
    .mm-badge-mode { background: #E0EBF5; color: #1E4E79; border: 1px solid #B7CFE5; }
    .mm-badge-model { background: #EEF2FF; color: #3730A3; border: 1px solid #C7D2FE; }

    /* Chart card */
    .mm-section-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #1E4E79;
        margin: 0.4rem 0 0.5rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# API Helpers
# ---------------------------------------------------------------------------
def api_get(path: str, params: dict | None = None) -> tuple[bool, Any]:
    try:
        resp = requests.get(f"{BACKEND_URL}{path}", params=params, timeout=30)
        if resp.ok:
            return True, resp.json()
        return False, resp.json().get("detail", resp.text)
    except Exception as exc:
        return False, f"Backend unreachable ({BACKEND_URL}): {exc}"


def api_upload(filename: str, content: bytes) -> tuple[bool, Any]:
    try:
        files = {"file": (filename, content)}
        resp = requests.post(f"{BACKEND_URL}/analyze", files=files, timeout=120)
        if resp.ok:
            return True, resp.json()
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        return False, detail
    except Exception as exc:
        return False, f"Upload failed ({BACKEND_URL}): {exc}"


def risk_badge_html(level: str) -> str:
    lvl = (level or "Low").lower()
    cls = "mm-badge-high" if lvl == "high" else ("mm-badge-medium" if lvl == "medium" else "mm-badge-low")
    return f'<span class="mm-badge {cls}">{level}</span>'


def mode_label(mode: str | None) -> str:
    if mode == "interval_3phase":
        return "15-Min 3-Phase Interval"
    if mode == "daily_energy":
        return "Daily Energy Register"
    return "—"


def render_top_chrome(active_nav: str, selected_meter: str | None) -> None:
    meter_display = selected_meter if selected_meter else "None"
    tabs_html = []
    for tab in ["Dashboard", "Analysis", "Reports"]:
        cls = "mm-nav-item active" if tab == active_nav else "mm-nav-item"
        tabs_html.append(f'<span class="{cls}">{tab}</span>')

    st.markdown(
        f"""
        <div class="mm-brand-bar">
            <div class="mm-brand-left">MeterMind</div>
            <div class="mm-brand-center">Revenue Protection System</div>
            <div class="mm-brand-right">Changeover Theft Analytics</div>
        </div>
        <div class="mm-navy-bar">
            <div class="mm-nav-links">{''.join(tabs_html)}</div>
            <div class="mm-meter-badge">Meter ID: {meter_display}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_strip(consumer: dict[str, Any]) -> None:
    score = float(consumer.get("risk_score", 0.0))
    level = consumer.get("risk_level", "Low")
    mode = consumer.get("detected_mode", "")
    tags = consumer.get("reason_tags", "") or "—"

    border_color = "#DC2626" if level == "High" else ("#D97706" if level == "Medium" else "#16A34A")

    c1, c2, c3, c4 = st.columns([1.0, 1.0, 1.55, 2.9])
    with c1:
        st.markdown(
            f"""
            <div class="mm-kpi-card" style="border-left-color:{border_color};">
                <div class="mm-kpi-label">Risk Score</div>
                <div class="mm-kpi-value">{score:.1f} <span style="font-size:0.8rem;color:#6B7280;">/ 100</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="mm-kpi-card" style="border-left-color:{border_color};">
                <div class="mm-kpi-label">Risk Level</div>
                <div style="margin-top:0.2rem;">{risk_badge_html(level)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="mm-kpi-card">
                <div class="mm-kpi-label">Detected Mode & Model</div>
                <div style="margin-top:0.2rem;display:flex;flex-direction:column;gap:0.25rem;align-items:flex-start;">
                    <span class="mm-badge mm-badge-mode">{mode_label(mode)}</span>
                    <span class="mm-badge mm-badge-model">Model: Supervised ML (v1)</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="mm-kpi-card">
                <div class="mm-kpi-label">Reason Tags</div>
                <div class="mm-kpi-tags">{tags}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _merge_flagged_bands(df: pd.DataFrame, ts_col: str, flag_col: str) -> list[tuple[Any, Any]]:
    """Collapse consecutive True anomaly rows into (x0, x1) rectangles for clean rendering."""
    if df.empty or flag_col not in df.columns:
        return []
    flags = df[flag_col].fillna(False).astype(bool).tolist()
    times = df[ts_col].tolist()
    bands: list[tuple[Any, Any]] = []
    start = None
    for i, is_flag in enumerate(flags):
        if is_flag and start is None:
            start = times[i]
        elif not is_flag and start is not None:
            end = times[i]
            bands.append((start, end))
            start = None
    if start is not None:
        bands.append((start, times[-1]))
    return bands


def build_interval_chart(ts_records: list[dict[str, Any]]) -> go.Figure:
    """3 vertically stacked synchronized panels: VOLTAGE, CURRENT, ENERGY."""
    df = pd.DataFrame(ts_records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=("VOLTAGE", "CURRENT", "ENERGY"),
    )

    # Panel 1: VOLTAGE
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df.get("Vavg"),
            mode="lines",
            name="Vavg (V)",
            line=dict(color="#D4AF37", width=1.8),
            hovertemplate="%{x}<br>Vavg: %{y:.2f} V<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Panel 2: CURRENT (Iavg + Avg_NeuCurr)
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df.get("Iavg"),
            mode="lines",
            name="Iavg (A)",
            line=dict(color="#2E6B3E", width=1.8),
            hovertemplate="%{x}<br>Iavg: %{y:.3f} A<extra></extra>",
        ),
        row=2,
        col=1,
    )
    if "Avg_NeuCurr" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df["Avg_NeuCurr"],
                mode="lines",
                name="Avg_NeuCurr (A)",
                line=dict(color="#4A6FA5", width=1.5, dash="dot"),
                hovertemplate="%{x}<br>Neutral Curr: %{y:.3f} A<extra></extra>",
            ),
            row=2,
            col=1,
        )

    # Panel 3: ENERGY
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df.get("Int-kWh-I"),
            mode="lines",
            name="Int-kWh-I",
            line=dict(color="#D4AF37", width=1.8),
            hovertemplate="%{x}<br>Energy: %{y:.4f} kWh<extra></extra>",
        ),
        row=3,
        col=1,
    )

    # Overlay translucent red vertical bands across all 3 panels for changeover anomalies
    bands = _merge_flagged_bands(df, "timestamp", "is_anomaly")
    for x0, x1 in bands:
        for r in (1, 2, 3):
            fig.add_vrect(
                x0=x0,
                x1=x1,
                fillcolor="rgba(220, 53, 69, 0.18)",
                line_width=0,
                layer="below",
                row=r,
                col=1,
            )

    fig.update_yaxes(title_text="Vol", row=1, col=1, gridcolor="#E5E7EB", zeroline=False)
    fig.update_yaxes(title_text="Current", row=2, col=1, gridcolor="#E5E7EB", zeroline=False)
    fig.update_yaxes(title_text="Energy", row=3, col=1, gridcolor="#E5E7EB", zeroline=False)
    fig.update_xaxes(showgrid=False, linecolor="#D1D5DB")

    fig.update_layout(
        height=720,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=55, r=25, t=42, b=35),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1.0),
        font=dict(color="#1F2937", size=12),
    )
    return fig


def build_daily_chart(ts_records: list[dict[str, Any]]) -> go.Figure:
    """2 vertically stacked synchronized panels: DAILY ENERGY, POWER FACTOR."""
    df = pd.DataFrame(ts_records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.66, 0.34],
        subplot_titles=("DAILY ENERGY", "POWER FACTOR"),
    )

    # Amber/gold bars for daily_kwh
    fig.add_trace(
        go.Bar(
            x=df["timestamp"],
            y=df.get("daily_kwh"),
            name="daily_kwh",
            marker_color="#D4AF37",
            hovertemplate="%{x|%Y-%m-%d}<br>kWh: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Dark green line for daily_kvah
    if "daily_kvah" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df["daily_kvah"],
                mode="lines+markers",
                name="daily_kvah",
                line=dict(color="#2E6B3E", width=2.0),
                marker=dict(size=4),
                hovertemplate="%{x|%Y-%m-%d}<br>kVAh: %{y:.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # Red markers on zero-day streaks
    if "is_zero_day" in df.columns:
        zero_df = df[df["is_zero_day"].fillna(False).astype(bool)]
        if not zero_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=zero_df["timestamp"],
                    y=[0.0] * len(zero_df),
                    mode="markers",
                    name="Zero-Day Flag",
                    marker=dict(color="#DC2626", size=9, symbol="x"),
                    hovertemplate="%{x|%Y-%m-%d}<br>Zero consumption day<extra></extra>",
                ),
                row=1,
                col=1,
            )

    # Red markers on abrupt 0-to-active toggle spikes
    if "flag_toggle_spike" in df.columns:
        spike_df = df[df["flag_toggle_spike"].fillna(False).astype(bool)]
        if not spike_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=spike_df["timestamp"],
                    y=spike_df["daily_kwh"],
                    mode="markers",
                    name="Toggle Spike",
                    marker=dict(color="#B91C1C", size=11, symbol="diamond", line=dict(color="#FFFFFF", width=1)),
                    hovertemplate="%{x|%Y-%m-%d}<br>0-to-Active Spike: %{y:.2f} kWh<extra></extra>",
                ),
                row=1,
                col=1,
            )

    # Panel 2: POWER FACTOR
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df.get("power_factor"),
            mode="lines+markers",
            name="Power Factor (kWh/kVAh)",
            line=dict(color="#1E4E79", width=2.0),
            marker=dict(size=5),
            hovertemplate="%{x|%Y-%m-%d}<br>PF: %{y:.3f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="Energy", row=1, col=1, gridcolor="#E5E7EB", zeroline=False)
    fig.update_yaxes(title_text="PF", row=2, col=1, gridcolor="#E5E7EB", zeroline=False, range=[0, 1.15])
    fig.update_xaxes(showgrid=False, linecolor="#D1D5DB")

    fig.update_layout(
        height=640,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=55, r=25, t=42, b=35),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1.0),
        font=dict(color="#1F2937", size=12),
    )
    return fig


def consumers_to_excel_bytes(consumers: list[dict[str, Any]]) -> bytes:
    rows = []
    for c in consumers:
        flat = {
            "meter_id": c.get("meter_id"),
            "detected_mode": c.get("detected_mode"),
            "risk_score": c.get("risk_score"),
            "risk_level": c.get("risk_level"),
            "rule_score": c.get("rule_score"),
            "ml_score": c.get("ml_score"),
            "reason_tags": c.get("reason_tags"),
            "updated_at": c.get("updated_at"),
        }
        metrics = c.get("metrics") or {}
        for k, v in metrics.items():
            flat[k] = v
        rows.append(flat)
    df = pd.DataFrame(rows)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Risk_Ranking")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Revenue Protection")
    page = st.radio(
        "Navigation",
        [
            "Upload & Analyze",
            "Interval Data",
            "Register / Daily Data",
            "Risk Ranking & Export",
            "Analysis History",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown('<span class="mm-badge mm-badge-model">Model: Supervised ML (v1)</span>', unsafe_allow_html=True)
    ok_health, health_data = api_get("/health")
    if ok_health:
        st.caption(
            f"API: Online ({health_data.get('db_mode')} / {health_data.get('storage_mode')}) "
            f"· `{health_data.get('model_version', 'supervised_v1')}`"
        )
    else:
        st.error("API Offline")
        st.caption(str(health_data))


nav_map = {
    "Upload & Analyze": "Dashboard",
    "Interval Data": "Analysis",
    "Register / Daily Data": "Analysis",
    "Risk Ranking & Export": "Reports",
    "Analysis History": "Reports",
}

if "selected_meter_id" not in st.session_state:
    st.session_state["selected_meter_id"] = None

# ---------------------------------------------------------------------------
# Page Views
# ---------------------------------------------------------------------------
if page == "Upload & Analyze":
    render_top_chrome(nav_map[page], st.session_state.get("selected_meter_id"))
    st.markdown('<div class="mm-section-title">Upload Meter Dataset (.xlsx / .csv)</div>', unsafe_allow_html=True)
    st.write(
        "Upload either **15-minute 3-phase interval data** or **daily energy register data**. "
        "MeterMind automatically detects the schema, executes changeover rules + IsolationForest scoring, and saves results."
    )

    uploaded = st.file_uploader(
        "Choose Excel or CSV file",
        type=["xlsx", "xls", "csv"],
        label_visibility="collapsed",
    )

    if uploaded is not None:
        if st.button("Analyze Uploaded File", type="primary"):
            with st.spinner("Running auto-schema detection, changeover rules, and ML scoring..."):
                ok, result = api_upload(uploaded.name, uploaded.getvalue())
            if ok:
                st.session_state["last_upload_result"] = result
                consumers = result.get("consumers", [])
                if consumers:
                    st.session_state["selected_meter_id"] = consumers[0]["meter_id"]
                st.success(
                    f"Analysis complete! Detected mode: **{mode_label(result['detected_mode'])}** "
                    f"(`{result['detected_mode']}`)"
                )
            else:
                st.error(f"Analysis failed: {result}")

    last = st.session_state.get("last_upload_result")
    if last:
        kpis = last.get("summary_kpis", {})
        st.markdown(
            f'<div style="margin:0.5rem 0 0.75rem 0;">Auto-detected Schema: '
            f'<span class="mm-badge mm-badge-mode">{last.get("detected_mode")}</span> '
            f'&nbsp;|&nbsp; File: <strong>{last.get("filename")}</strong></div>',
            unsafe_allow_html=True,
        )
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Meters", kpis.get("total_meters", 0))
        c2.metric("High Risk", kpis.get("high_risk_count", 0))
        c3.metric("Medium Risk", kpis.get("medium_risk_count", 0))
        c4.metric("Low Risk", kpis.get("low_risk_count", 0))
        c5.metric("Avg Risk Score", f"{kpis.get('avg_risk_score', 0.0):.1f}")

        if last.get("consumers"):
            st.markdown('<div class="mm-section-title">Top Ranked Consumers</div>', unsafe_allow_html=True)
            preview_df = pd.DataFrame(
                [
                    {
                        "Meter ID": c["meter_id"],
                        "Risk Score": c["risk_score"],
                        "Risk Level": c["risk_level"],
                        "Mode": c["detected_mode"],
                        "Reason Tags": c["reason_tags"],
                    }
                    for c in last["consumers"]
                ]
            )
            st.dataframe(preview_df, use_container_width=True, hide_index=True)

elif page == "Interval Data":
    ok, data = api_get("/consumers", params={"detected_mode": "interval_3phase"})
    consumers = data.get("consumers", []) if ok else []

    if not consumers:
        render_top_chrome(nav_map[page], None)
        st.info("No 15-minute 3-phase interval datasets analyzed yet. Upload one in **Upload & Analyze**.")
    else:
        meter_ids = [c["meter_id"] for c in consumers]
        default_idx = (
            meter_ids.index(st.session_state["selected_meter_id"])
            if st.session_state.get("selected_meter_id") in meter_ids
            else 0
        )
        selected_id = st.sidebar.selectbox("Select Interval Meter", meter_ids, index=default_idx)
        st.session_state["selected_meter_id"] = selected_id
        render_top_chrome(nav_map[page], selected_id)

        consumer = next(c for c in consumers if c["meter_id"] == selected_id)
        render_kpi_strip(consumer)

        ok_ts, ts_data = api_get(f"/consumers/{selected_id}/timeseries")
        if ok_ts and ts_data.get("timeseries"):
            st.markdown(
                '<div class="mm-section-title">Synchronized 3-Phase Interval Signals '
                '<span style="font-weight:400;color:#6B7280;font-size:0.82rem;">'
                '(Red vertical bands highlight flagged changeover anomalies)</span></div>',
                unsafe_allow_html=True,
            )
            fig = build_interval_chart(ts_data["timeseries"])
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning(f"Could not load timeseries for {selected_id}: {ts_data}")

elif page == "Register / Daily Data":
    ok, data = api_get("/consumers", params={"detected_mode": "daily_energy"})
    consumers = data.get("consumers", []) if ok else []

    if not consumers:
        render_top_chrome(nav_map[page], None)
        st.info("No daily energy register datasets analyzed yet. Upload one in **Upload & Analyze**.")
    else:
        meter_ids = [c["meter_id"] for c in consumers]
        default_idx = (
            meter_ids.index(st.session_state["selected_meter_id"])
            if st.session_state.get("selected_meter_id") in meter_ids
            else 0
        )
        selected_id = st.sidebar.selectbox("Select Daily Meter", meter_ids, index=default_idx)
        st.session_state["selected_meter_id"] = selected_id
        render_top_chrome(nav_map[page], selected_id)

        consumer = next(c for c in consumers if c["meter_id"] == selected_id)
        render_kpi_strip(consumer)

        ok_ts, ts_data = api_get(f"/consumers/{selected_id}/timeseries")
        if ok_ts and ts_data.get("timeseries"):
            st.markdown(
                '<div class="mm-section-title">Daily Energy Register & Power Factor '
                '<span style="font-weight:400;color:#6B7280;font-size:0.82rem;">'
                '(Red markers highlight zero-day streaks & abrupt 0-to-active spikes)</span></div>',
                unsafe_allow_html=True,
            )
            fig = build_daily_chart(ts_data["timeseries"])
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning(f"Could not load timeseries for {selected_id}: {ts_data}")

elif page == "Risk Ranking & Export":
    render_top_chrome(nav_map[page], st.session_state.get("selected_meter_id"))
    st.markdown('<div class="mm-section-title">Ranked Meter Risk Table</div>', unsafe_allow_html=True)

    mode_filter = st.selectbox(
        "Filter by Schema Mode",
        ["All Modes", "interval_3phase", "daily_energy"],
        index=0,
    )
    params = None if mode_filter == "All Modes" else {"detected_mode": mode_filter}
    ok, data = api_get("/consumers", params=params)
    consumers = data.get("consumers", []) if ok else []

    if not consumers:
        st.info("No analyzed meters found. Upload a dataset first.")
    else:
        table_df = pd.DataFrame(
            [
                {
                    "Meter ID": c["meter_id"],
                    "Detected Mode": c["detected_mode"],
                    "Risk Score": c["risk_score"],
                    "Risk Level": c["risk_level"],
                    "Rule Score": c["rule_score"],
                    "ML Score": c["ml_score"],
                    "Reason Tags": c["reason_tags"],
                }
                for c in consumers
            ]
        )
        st.dataframe(table_df, use_container_width=True, hide_index=True)

        xlsx_bytes = consumers_to_excel_bytes(consumers)
        st.download_button(
            label="Export Risk Ranking (.xlsx)",
            data=xlsx_bytes,
            file_name="metermind_risk_ranking.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
        )

elif page == "Analysis History":
    render_top_chrome(nav_map[page], st.session_state.get("selected_meter_id"))
    st.markdown('<div class="mm-section-title">Past Analysis Runs</div>', unsafe_allow_html=True)

    ok, data = api_get("/runs")
    runs = data.get("runs", []) if ok else []
    if not runs:
        st.info("No analysis runs recorded yet.")
    else:
        runs_df = pd.DataFrame(
            [
                {
                    "Run ID": r["run_id"],
                    "Filename": r["filename"],
                    "Detected Mode": r["detected_mode"],
                    "Meters": r["meter_count"],
                    "High Risk": r["high_risk_count"],
                    "Medium Risk": r["medium_risk_count"],
                    "Low Risk": r["low_risk_count"],
                    "Clean Rows": r["total_rows"],
                    "Dropped Rows": r["dropped_rows"],
                    "Timestamp (UTC)": r["created_at"],
                }
                for r in runs
            ]
        )
        st.dataframe(runs_df, use_container_width=True, hide_index=True)
