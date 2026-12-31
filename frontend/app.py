"""MeterMind — Revenue Protection System (Adaptive Light/Dark Streamlit UI)."""

from __future__ import annotations

import io
import json
import os
from datetime import timedelta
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


def _resolve_api_key() -> str:
    try:
        secret_key = st.secrets.get("METERMIND_API_KEY")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    return os.getenv("METERMIND_API_KEY", "").strip()


def _auth_headers() -> dict[str, str]:
    key = _resolve_api_key()
    return {"X-API-Key": key} if key else {}


def _format_http_error(resp: requests.Response) -> str:
    if resp.status_code == 401:
        return "Unauthorized (401): Missing or invalid API key. Check METERMIND_API_KEY in Streamlit secrets."
    if resp.status_code == 403:
        try:
            return f"Forbidden (403): {resp.json().get('detail', 'Action is protected.')}"
        except Exception:
            return "Forbidden (403): Action is protected."
    if resp.status_code == 404:
        try:
            return f"Not Found (404): {resp.json().get('detail', 'Resource not found.')}"
        except Exception:
            return "Not Found (404): Resource not found."
    if resp.status_code == 409:
        try:
            return f"Conflict (409): {resp.json().get('detail', 'Cannot delete active model.')}"
        except Exception:
            return "Conflict (409): Cannot delete active model."
    if resp.status_code == 413:
        return "File too large (413): Upload exceeds the server's maximum allowed file size limit."
    try:
        return resp.json().get("detail", resp.text)
    except Exception:
        return resp.text

st.set_page_config(
    page_title="MeterMind — Revenue Protection System",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Compulsory Light Mode CSS (Matches .streamlit/config.toml)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        --mm-bg: #f8fafc;
        --mm-surface: #ffffff;
        --mm-surface-alt: #f1f5f9;
        --mm-text: #0f172a;
        --mm-muted: #475569;
        --mm-border: #cbd5e1;
        --mm-accent: #1e3a8a;
        --mm-accent-soft: #dbeafe;
        --mm-high-bg: #fee2e2;
        --mm-high-fg: #b91c1c;
        --mm-med-bg: #fef3c7;
        --mm-med-fg: #b45309;
        --mm-low-bg: #dcfce7;
        --mm-low-fg: #15803d;
        --mm-model-bg: #e0e7ff;
        --mm-model-fg: #3730a3;
    }

    .stApp {
        background-color: var(--mm-bg);
        color: var(--mm-text);
    }

    /* Generous top padding so Streamlit toolbar never overlaps headers */
    .block-container {
        padding-top: 3.1rem !important;
        padding-bottom: 2.2rem !important;
        max-width: 100% !important;
    }

    /* ---------------------------------------------------------------------
       Minimal Linear-Style Light Mode Sidebar (Streamlit 1.56.0)
       --------------------------------------------------------------------- */
    section[data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e2e8f0 !important;
        box-shadow: none !important;
        min-width: 248px !important;
        width: 252px !important;
    }
    section[data-testid="stSidebar"] > div:first-child {
        background-color: #ffffff !important;
        display: flex !important;
        flex-direction: column !important;
        height: 100vh !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stSidebarContent"] {
        display: flex !important;
        flex-direction: column !important;
        flex: 1 1 auto !important;
        min-height: 0 !important;
        overflow-y: auto !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {
        display: flex !important;
        flex-direction: column !important;
        flex: 1 1 auto !important;
        padding: 0.75rem 1rem 0 1rem !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] > div[data-testid="stVerticalBlock"] {
        display: flex !important;
        flex-direction: column !important;
        flex: 1 1 auto !important;
        gap: 0.25rem !important;
    }
    /* Push the last block (system footer wrapper) to bottom edge */
    section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] > div[data-testid="stVerticalBlock"] > div.stElementContainer:has(.mm-sidebar-footer) {
        margin-top: auto !important;
        margin-left: -1rem !important;
        margin-right: -1rem !important;
        width: calc(100% + 2rem) !important;
    }

    /* Borderless top brand lockup */
    .mm-side-brand {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 0.25rem 0.15rem 0 0.15rem;
        margin: 0;
        border: none;
        background: transparent;
    }
    .mm-side-logo-box {
        width: 32px;
        height: 32px;
        border-radius: 8px;
        background: #1e3a8a;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .mm-side-title {
        font-size: 18.5px;
        font-weight: 700;
        color: #0f172a;
        letter-spacing: -0.02em;
        line-height: 1.1;
    }

    /* Section eyebrow */
    .mm-side-eyebrow {
        margin-top: 26px;
        margin-bottom: 6px;
        padding-left: 8px;
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #64748b;
    }

    /* Navigation buttons (scoped via Streamlit 1.56 .st-key-* wrappers) */
    section[data-testid="stSidebar"] .st-key-nav_dashboard,
    section[data-testid="stSidebar"] .st-key-nav_analysis,
    section[data-testid="stSidebar"] .st-key-nav_batch_history,
    section[data-testid="stSidebar"] .st-key-nav_tickets_feedback {
        margin-bottom: 2px !important;
    }
    section[data-testid="stSidebar"] .st-key-nav_dashboard button,
    section[data-testid="stSidebar"] .st-key-nav_analysis button,
    section[data-testid="stSidebar"] .st-key-nav_batch_history button,
    section[data-testid="stSidebar"] .st-key-nav_tickets_feedback button {
        width: 100% !important;
        height: 38px !important;
        min-height: 38px !important;
        padding: 0 10px !important;
        border: none !important;
        border-radius: 8px !important;
        box-shadow: none !important;
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        gap: 10px !important;
        text-align: left !important;
        font-size: 14px !important;
        line-height: 1 !important;
        transition: background-color 0.14s ease, color 0.14s ease !important;
    }
    section[data-testid="stSidebar"] .st-key-nav_dashboard button > div,
    section[data-testid="stSidebar"] .st-key-nav_analysis button > div,
    section[data-testid="stSidebar"] .st-key-nav_batch_history button > div,
    section[data-testid="stSidebar"] .st-key-nav_tickets_feedback button > div {
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        margin: 0 !important;
    }
    section[data-testid="stSidebar"] .st-key-nav_dashboard button p,
    section[data-testid="stSidebar"] .st-key-nav_analysis button p,
    section[data-testid="stSidebar"] .st-key-nav_batch_history button p,
    section[data-testid="stSidebar"] .st-key-nav_tickets_feedback button p {
        font-size: 14px !important;
        margin: 0 !important;
        white-space: nowrap !important;
    }

    /* Inactive state */
    section[data-testid="stSidebar"] .st-key-nav_dashboard button[kind="secondary"],
    section[data-testid="stSidebar"] .st-key-nav_analysis button[kind="secondary"],
    section[data-testid="stSidebar"] .st-key-nav_batch_history button[kind="secondary"],
    section[data-testid="stSidebar"] .st-key-nav_tickets_feedback button[kind="secondary"] {
        background: transparent !important;
        color: #334155 !important;
        font-weight: 500 !important;
    }
    section[data-testid="stSidebar"] .st-key-nav_dashboard button[kind="secondary"]:hover,
    section[data-testid="stSidebar"] .st-key-nav_analysis button[kind="secondary"]:hover,
    section[data-testid="stSidebar"] .st-key-nav_batch_history button[kind="secondary"]:hover,
    section[data-testid="stSidebar"] .st-key-nav_tickets_feedback button[kind="secondary"]:hover {
        background: #f8fafc !important;
        color: #0f172a !important;
    }

    /* Active state */
    section[data-testid="stSidebar"] .st-key-nav_dashboard button[kind="primary"],
    section[data-testid="stSidebar"] .st-key-nav_analysis button[kind="primary"],
    section[data-testid="stSidebar"] .st-key-nav_batch_history button[kind="primary"],
    section[data-testid="stSidebar"] .st-key-nav_tickets_feedback button[kind="primary"] {
        background: #f1f5f9 !important;
        color: #0f172a !important;
        font-weight: 600 !important;
    }
    section[data-testid="stSidebar"] .st-key-nav_dashboard button[kind="primary"] p,
    section[data-testid="stSidebar"] .st-key-nav_analysis button[kind="primary"] p,
    section[data-testid="stSidebar"] .st-key-nav_batch_history button[kind="primary"] p,
    section[data-testid="stSidebar"] .st-key-nav_tickets_feedback button[kind="primary"] p {
        font-weight: 600 !important;
        color: #0f172a !important;
    }

    /* Keyboard focus only */
    section[data-testid="stSidebar"] button:focus:not(:focus-visible) {
        outline: none !important;
        box-shadow: none !important;
    }

    /* Monochrome outline SVG icons via CSS mask-image */
    section[data-testid="stSidebar"] .st-key-nav_dashboard button::before,
    section[data-testid="stSidebar"] .st-key-nav_analysis button::before,
    section[data-testid="stSidebar"] .st-key-nav_batch_history button::before,
    section[data-testid="stSidebar"] .st-key-nav_tickets_feedback button::before {
        content: "";
        width: 17px;
        height: 17px;
        flex-shrink: 0;
        display: inline-block;
        background-color: #94a3b8;
        -webkit-mask-repeat: no-repeat;
        mask-repeat: no-repeat;
        -webkit-mask-position: center;
        mask-position: center;
        -webkit-mask-size: contain;
        mask-size: contain;
        transition: background-color 0.14s ease;
    }
    section[data-testid="stSidebar"] .st-key-nav_dashboard button[kind="secondary"]:hover::before,
    section[data-testid="stSidebar"] .st-key-nav_analysis button[kind="secondary"]:hover::before,
    section[data-testid="stSidebar"] .st-key-nav_batch_history button[kind="secondary"]:hover::before,
    section[data-testid="stSidebar"] .st-key-nav_tickets_feedback button[kind="secondary"]:hover::before {
        background-color: #475569;
    }
    section[data-testid="stSidebar"] .st-key-nav_dashboard button[kind="primary"]::before,
    section[data-testid="stSidebar"] .st-key-nav_analysis button[kind="primary"]::before,
    section[data-testid="stSidebar"] .st-key-nav_batch_history button[kind="primary"]::before,
    section[data-testid="stSidebar"] .st-key-nav_tickets_feedback button[kind="primary"]::before {
        background-color: #0f172a;
    }

    /* LayoutGrid icon */
    section[data-testid="stSidebar"] .st-key-nav_dashboard button::before {
        -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect width='7' height='7' x='3' y='3' rx='1'/%3E%3Crect width='7' height='7' x='14' y='3' rx='1'/%3E%3Crect width='7' height='7' x='14' y='14' rx='1'/%3E%3Crect width='7' height='7' x='3' y='14' rx='1'/%3E%3C/svg%3E");
        mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect width='7' height='7' x='3' y='3' rx='1'/%3E%3Crect width='7' height='7' x='14' y='3' rx='1'/%3E%3Crect width='7' height='7' x='14' y='14' rx='1'/%3E%3Crect width='7' height='7' x='3' y='14' rx='1'/%3E%3C/svg%3E");
    }
    /* Microscope icon */
    section[data-testid="stSidebar"] .st-key-nav_analysis button::before {
        -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M6 18h8'/%3E%3Cpath d='M3 22h18'/%3E%3Cpath d='M14 22a7 7 0 1 0 0-14h-1'/%3E%3Cpath d='M9 14h2'/%3E%3Cpath d='M9 12a2 2 0 0 1-2-2V6h6v4a2 2 0 0 1-2 2Z'/%3E%3Cpath d='M12 6V3a1 1 0 0 0-1-1H9a1 1 0 0 0-1 1v3'/%3E%3C/svg%3E");
        mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M6 18h8'/%3E%3Cpath d='M3 22h18'/%3E%3Cpath d='M14 22a7 7 0 1 0 0-14h-1'/%3E%3Cpath d='M9 14h2'/%3E%3Cpath d='M9 12a2 2 0 0 1-2-2V6h6v4a2 2 0 0 1-2 2Z'/%3E%3Cpath d='M12 6V3a1 1 0 0 0-1-1H9a1 1 0 0 0-1 1v3'/%3E%3C/svg%3E");
    }
    /* Archive-box icon */
    section[data-testid="stSidebar"] .st-key-nav_batch_history button::before {
        -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect width='20' height='5' x='2' y='3' rx='1'/%3E%3Cpath d='M4 8v11a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8'/%3E%3Cpath d='M10 12h4'/%3E%3C/svg%3E");
        mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect width='20' height='5' x='2' y='3' rx='1'/%3E%3Cpath d='M4 8v11a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8'/%3E%3Cpath d='M10 12h4'/%3E%3C/svg%3E");
    }
    /* Ticket icon */
    section[data-testid="stSidebar"] .st-key-nav_tickets_feedback button::before {
        -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M2 9a3 3 0 0 1 0 6v2a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-2a3 3 0 0 1 0-6V7a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2Z'/%3E%3Cpath d='M13 5v2'/%3E%3Cpath d='M13 17v2'/%3E%3Cpath d='M13 11v2'/%3E%3C/svg%3E");
        mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M2 9a3 3 0 0 1 0 6v2a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-2a3 3 0 0 1 0-6V7a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2Z'/%3E%3Cpath d='M13 5v2'/%3E%3Cpath d='M13 17v2'/%3E%3Cpath d='M13 11v2'/%3E%3C/svg%3E");
    }

    /* Full-bleed flat bottom system footer */
    .mm-sidebar-footer {
        background: #f8fafc;
        border-top: 1px solid #e2e8f0;
        border-left: none;
        border-right: none;
        border-bottom: none;
        border-radius: 0;
        padding: 12px 16px;
    }
    .mm-footer-status {
        display: flex;
        align-items: center;
        gap: 7px;
        font-size: 12px;
        font-weight: 600;
        color: #0f172a;
        line-height: 1.3;
    }
    .mm-footer-models {
        margin-top: 4px;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 11px;
        color: #64748b;
        line-height: 1.35;
        word-break: break-word;
    }
    .mm-dot-online {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #22c55e;
        display: inline-block;
        flex-shrink: 0;
    }
    .mm-dot-offline {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #EF4444;
        display: inline-block;
        flex-shrink: 0;
    }

    /* Page header */
    .mm-page-title {
        font-size: 1.65rem;
        font-weight: 800;
        color: var(--mm-text);
        margin-bottom: 0.15rem;
        letter-spacing: -0.02em;
    }
    .mm-page-desc {
        font-size: 0.9rem;
        color: var(--mm-muted);
        margin-bottom: 1.0rem;
    }

    /* Adaptive cards */
    .mm-card {
        background: var(--mm-surface);
        border: 1px solid var(--mm-border);
        border-radius: 10px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 0.75rem;
    }
    .mm-kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
        color: var(--mm-muted);
        margin-bottom: 0.2rem;
    }
    .mm-kpi-value {
        font-size: 1.45rem;
        font-weight: 800;
        color: var(--mm-text);
        line-height: 1.2;
    }
    .mm-section-title {
        font-size: 1.0rem;
        font-weight: 700;
        color: var(--mm-text);
        margin: 0.75rem 0 0.45rem 0;
    }

    /* Badges */
    .mm-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.01em;
    }
    .mm-badge-high { background: var(--mm-high-bg); color: var(--mm-high-fg); }
    .mm-badge-medium { background: var(--mm-med-bg); color: var(--mm-med-fg); }
    .mm-badge-low { background: var(--mm-low-bg); color: var(--mm-low-fg); }
    .mm-badge-mode { background: var(--mm-accent-soft); color: var(--mm-accent); }
    .mm-badge-model { background: var(--mm-model-bg); color: var(--mm-model-fg); }

    /* Subtle animated loader bar */
    @keyframes mm-pulse {
        0% { background-position: 200% 0; }
        100% { background-position: -200% 0; }
    }
    .mm-loader {
        height: 4px;
        border-radius: 999px;
        background: linear-gradient(90deg, rgba(96,165,250,0.15) 25%, var(--mm-accent) 50%, rgba(96,165,250,0.15) 75%);
        background-size: 200% 100%;
        animation: mm-pulse 1.4s linear infinite;
        margin: 0.35rem 0 0.65rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# API Helpers
# ---------------------------------------------------------------------------
def api_get(path: str, params: dict | None = None, timeout: int = 35) -> tuple[bool, Any]:
    try:
        resp = requests.get(f"{BACKEND_URL}{path}", params=params, headers=_auth_headers(), timeout=timeout)
        if resp.ok:
            return True, resp.json()
        return False, _format_http_error(resp)
    except requests.exceptions.Timeout:
        return False, "Backend request timed out (server may be cold-starting on Render)."
    except Exception as exc:
        return False, f"Backend unreachable ({BACKEND_URL}): {exc}"


def api_post_json(path: str, payload: dict[str, Any], timeout: int = 30) -> tuple[bool, Any]:
    try:
        resp = requests.post(f"{BACKEND_URL}{path}", json=payload, headers=_auth_headers(), timeout=timeout)
        if resp.ok:
            return True, resp.json()
        return False, _format_http_error(resp)
    except Exception as exc:
        return False, f"Request failed ({BACKEND_URL}): {exc}"


def api_upload(
    filename: str,
    content: bytes,
    column_mapping: dict[str, str] | None = None,
    save_profile: bool = True,
) -> tuple[bool, Any]:
    try:
        files = {"file": (filename, content)}
        data: dict[str, str] = {}
        if column_mapping is not None:
            data["column_mapping"] = json.dumps(column_mapping)
            data["save_profile"] = "true" if save_profile else "false"
        resp = requests.post(
            f"{BACKEND_URL}/analyze",
            files=files,
            data=data,
            headers=_auth_headers(),
            timeout=180,
        )
        if resp.ok:
            return True, resp.json()
        return False, _format_http_error(resp)
    except Exception as exc:
        return False, f"Upload failed ({BACKEND_URL}): {exc}"


def api_delete(path: str, timeout: int = 20) -> tuple[bool, Any]:
    try:
        resp = requests.delete(f"{BACKEND_URL}{path}", headers=_auth_headers(), timeout=timeout)
        if resp.ok:
            return True, resp.json()
        return False, _format_http_error(resp)
    except Exception as exc:
        return False, f"Delete failed ({BACKEND_URL}): {exc}"


# ---------------------------------------------------------------------------
# UI Helpers
# ---------------------------------------------------------------------------
def risk_badge_html(level: str) -> str:
    lvl = (level or "Low").lower()
    cls = "mm-badge-high" if lvl == "high" else ("mm-badge-medium" if lvl == "medium" else "mm-badge-low")
    return f'<span class="mm-badge {cls}">{level}</span>'


def mode_label(mode: str | None) -> str:
    if mode == "interval_3phase":
        return "15-Min 3-Phase Interval"
    if mode == "daily_energy":
        return "Daily Energy Register"
    return mode or "—"


def format_consumers_df(consumers: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for c in consumers:
        level = c.get("risk_level", "Low")
        icon = "🔴" if level == "High" else ("🟡" if level == "Medium" else "🟢")
        rows.append(
            {
                "Meter ID": c.get("meter_id"),
                "Risk Score": float(c.get("risk_score", 0.0)),
                "Risk Level": f"{icon} {level}",
                "Detected Mode": c.get("detected_mode", ""),
                "Reason Tags": c.get("reason_tags", ""),
            }
        )
    return pd.DataFrame(rows)


def render_risk_table(consumers: list[dict[str, Any]], key_prefix: str = "dash") -> None:
    if not consumers:
        st.info("No analyzed meters available yet. Upload a dataset above to run Supervised ML (v1) scoring.")
        return

    c_exp1, c_exp2, _ = st.columns([1.2, 1.3, 4.5])
    with c_exp1:
        export_fmt = st.selectbox(
            "Export format",
            [".xlsx", ".csv"],
            index=0,
            key=f"{key_prefix}_fmt",
            label_visibility="collapsed",
        )
    with c_exp2:
        if export_fmt == ".xlsx":
            data_bytes = consumers_to_excel_bytes(consumers)
            mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            fname = f"metermind_risk_ranking_{key_prefix}.xlsx"
        else:
            data_bytes = consumers_to_csv_bytes(consumers)
            mime = "text/csv"
            fname = f"metermind_risk_ranking_{key_prefix}.csv"

        st.download_button(
            label=f"Export ({export_fmt})",
            data=data_bytes,
            file_name=fname,
            mime=mime,
            use_container_width=True,
            key=f"{key_prefix}_download",
        )

    df = format_consumers_df(consumers)
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Meter ID": st.column_config.TextColumn("Meter ID", width="medium"),
            "Risk Score": st.column_config.ProgressColumn(
                "Risk Score",
                help="Calibrated Supervised ML (v1) probability score (0–100)",
                format="%.1f",
                min_value=0.0,
                max_value=100.0,
                width="medium",
            ),
            "Risk Level": st.column_config.TextColumn("Risk Level", width="small"),
            "Detected Mode": st.column_config.TextColumn("Detected Mode", width="medium"),
            "Reason Tags": st.column_config.TextColumn("Reason Tags", width="large"),
        },
    )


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
        for k, v in (c.get("metrics") or {}).items():
            flat[k] = v
        rows.append(flat)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame(rows).to_excel(writer, index=False, sheet_name="Risk_Ranking")
    return buf.getvalue()


def consumers_to_csv_bytes(consumers: list[dict[str, Any]]) -> bytes:
    return format_consumers_df(consumers).to_csv(index=False).encode("utf-8")


def _filter_by_timescale(df: pd.DataFrame, timescale: str) -> pd.DataFrame:
    if df.empty or timescale == "All":
        return df
    max_ts = df["timestamp"].max()
    days_map = {"1D": 1, "7D": 7, "30D": 30}
    days = days_map.get(timescale)
    if days is None:
        return df
    cutoff = max_ts - timedelta(days=days)
    filtered = df[df["timestamp"] >= cutoff]
    return filtered if not filtered.empty else df


def _merge_flagged_bands(df: pd.DataFrame, ts_col: str, flag_col: str) -> list[tuple[Any, Any]]:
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
            bands.append((start, times[i]))
            start = None
    if start is not None:
        bands.append((start, times[-1]))
    return bands


def _apply_adaptive_plotly_theme(fig: go.Figure, height: int) -> go.Figure:
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#e2e8f0",
        linecolor="#cbd5e1",
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#e2e8f0",
        zeroline=False,
        linecolor="#cbd5e1",
    )
    fig.update_layout(
        height=height,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#0f172a", size=12),
        margin=dict(l=55, r=20, t=46, b=36),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1.0),
    )
    return fig


_VOLTAGE_CANDIDATES = ("voltage_avg", "Vavg", "avg_voltage", "voltage", "v_avg")
_PHASE_CURR_CANDIDATES = ("i_phase_avg", "Iavg", "avg_phase_current", "phase_current", "load_current", "i_avg")
_NEUTRAL_CURR_CANDIDATES = ("i_neutral_avg", "Avg_NeuCurr", "avg_neutral_current", "neutral_current", "neut_curr", "i_n")


def _resolve_series(df: pd.DataFrame, candidates: tuple[str, ...]) -> pd.Series | None:
    lower_cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        col = lower_cols.get(cand.lower())
        if col is not None and df[col].notna().any():
            return pd.to_numeric(df[col], errors="coerce")
    return None


def _has_electrical_columns(ts_records: list[dict[str, Any]]) -> bool:
    if not ts_records:
        return False
    df = pd.DataFrame(ts_records)
    return any(
        _resolve_series(df, cands) is not None
        for cands in (_VOLTAGE_CANDIDATES, _PHASE_CURR_CANDIDATES, _NEUTRAL_CURR_CANDIDATES)
    )


def build_interval_chart(ts_records: list[dict[str, Any]], timescale: str) -> go.Figure:
    """3 synchronized stacked panels: Voltage vs Time, Avg Phase Current vs Time, Avg Neutral Current vs Time."""
    df = pd.DataFrame(ts_records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = _filter_by_timescale(df.sort_values("timestamp"), timescale)

    v_series = _resolve_series(df, _VOLTAGE_CANDIDATES)
    i_series = _resolve_series(df, _PHASE_CURR_CANDIDATES)
    n_series = _resolve_series(df, _NEUTRAL_CURR_CANDIDATES)

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(
            "Voltage vs Time",
            "Avg Phase Current vs Time",
            "Avg Neutral Current vs Time",
        ),
    )

    if v_series is not None:
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=v_series,
                mode="lines",
                name="Voltage",
                line=dict(color="#D4AF37", width=1.9),
                hovertemplate="%{x}<br>Voltage: %{y:.2f} V<extra></extra>",
            ),
            row=1,
            col=1,
        )
    if i_series is not None:
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=i_series,
                mode="lines",
                name="Avg Phase Current",
                line=dict(color="#22C55E", width=1.9),
                hovertemplate="%{x}<br>Avg Phase Current: %{y:.3f} A<extra></extra>",
            ),
            row=2,
            col=1,
        )
    if n_series is not None:
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=n_series,
                mode="lines",
                name="Avg Neutral Current",
                line=dict(color="#3B82F6", width=1.9),
                hovertemplate="%{x}<br>Avg Neutral Current: %{y:.3f} A<extra></extra>",
            ),
            row=3,
            col=1,
        )

    for x0, x1 in _merge_flagged_bands(df, "timestamp", "is_anomaly"):
        for r in (1, 2, 3):
            fig.add_vrect(
                x0=x0,
                x1=x1,
                fillcolor="rgba(220, 53, 69, 0.20)",
                line_width=0,
                layer="below",
                row=r,
                col=1,
            )

    fig.update_yaxes(title_text="Volts (V)", row=1, col=1)
    fig.update_yaxes(title_text="Amps (A)", row=2, col=1)
    fig.update_yaxes(title_text="Amps (A)", row=3, col=1)
    return _apply_adaptive_plotly_theme(fig, height=740)


def build_daily_chart(ts_records: list[dict[str, Any]], timescale: str) -> go.Figure:
    """2 synchronized stacked panels: Daily Energy (kWh/kVAh) vs Time & Power Factor vs Time."""
    df = pd.DataFrame(ts_records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = _filter_by_timescale(df.sort_values("timestamp"), timescale)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.11,
        row_heights=[0.65, 0.35],
        subplot_titles=(
            "Daily Energy (kWh / kVAh) vs Time",
            "Power Factor vs Time",
        ),
    )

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
    if "daily_kvah" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df["daily_kvah"],
                mode="lines+markers",
                name="daily_kvah",
                line=dict(color="#22C55E", width=2.0),
                marker=dict(size=4),
                hovertemplate="%{x|%Y-%m-%d}<br>kVAh: %{y:.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if "is_zero_day" in df.columns:
        zero_df = df[df["is_zero_day"].fillna(False).astype(bool)]
        if not zero_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=zero_df["timestamp"],
                    y=[0.0] * len(zero_df),
                    mode="markers",
                    name="Zero-Day Flag",
                    marker=dict(color="#EF4444", size=9, symbol="x"),
                    hovertemplate="%{x|%Y-%m-%d}<br>Zero consumption day<extra></extra>",
                ),
                row=1,
                col=1,
            )

    if "flag_toggle_spike" in df.columns:
        spike_df = df[df["flag_toggle_spike"].fillna(False).astype(bool)]
        if not spike_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=spike_df["timestamp"],
                    y=spike_df["daily_kwh"],
                    mode="markers",
                    name="Toggle Spike",
                    marker=dict(color="#DC2626", size=11, symbol="diamond"),
                    hovertemplate="%{x|%Y-%m-%d}<br>0-to-Active Spike: %{y:.2f} kWh<extra></extra>",
                ),
                row=1,
                col=1,
            )

    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df.get("power_factor"),
            mode="lines+markers",
            name="Power Factor (kWh/kVAh)",
            line=dict(color="#3B82F6", width=2.0),
            marker=dict(size=5),
            hovertemplate="%{x|%Y-%m-%d}<br>PF: %{y:.3f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="Energy", row=1, col=1)
    fig.update_yaxes(title_text="PF", row=2, col=1, range=[0, 1.15])
    return _apply_adaptive_plotly_theme(fig, height=620)


# ---------------------------------------------------------------------------
# Initial Boot Health Check (with Cold-Start Buffering Notice)
# ---------------------------------------------------------------------------
if "health_cache" not in st.session_state:
    boot_placeholder = st.empty()
    with boot_placeholder.container():
        st.markdown('<div class="mm-loader"></div>', unsafe_allow_html=True)
        st.caption("Connecting to MeterMind API… Waking up backend server if Render is cold-starting.")
        ok_h, h_data = api_get("/health", timeout=45)
    boot_placeholder.empty()
    st.session_state["health_cache"] = (ok_h, h_data)

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Dashboard"
if "selected_meter_id" not in st.session_state:
    st.session_state["selected_meter_id"] = None
if "timescale" not in st.session_state:
    st.session_state["timescale"] = "All"

# ---------------------------------------------------------------------------
# Left Sidebar Branding & Minimal Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="mm-side-brand">
            <div class="mm-side-logo-box">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z"/>
                </svg>
            </div>
            <div class="mm-side-title">MeterMind</div>
        </div>
        <div class="mm-side-eyebrow">WORKSPACE</div>
        """,
        unsafe_allow_html=True,
    )

    nav_items = [
        ("Dashboard", "Dashboard", "nav_dashboard"),
        ("Analysis", "Analysis", "nav_analysis"),
        ("Batch History", "Batch History", "nav_batch_history"),
        ("Tickets & Feedback", "Tickets & Feedback", "nav_tickets_feedback"),
    ]
    for page_key, label, btn_key in nav_items:
        is_active = st.session_state["active_page"] == page_key
        if st.button(
            label,
            key=btn_key,
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_page"] = page_key
            st.rerun()

    ok_health, health_data = st.session_state["health_cache"]
    if ok_health:
        raw_db = health_data.get("db_mode", "local_sqlite")
        raw_storage = health_data.get("storage_mode", "local_disk")
        db_short = "Postgres" if raw_db == "cloud_postgres" else ("SQLite" if raw_db == "local_sqlite" else raw_db)
        st_short = (
            "B2"
            if raw_storage == "backblaze_b2"
            else ("R2" if raw_storage == "cloudflare_r2" else ("Local" if raw_storage == "local_disk" else raw_storage))
        )
        active_models = health_data.get("active_models") or {}
        daily_ver = active_models.get("daily_energy") or health_data.get("model_version", "supervised_v1")
        interval_ver = active_models.get("interval_3phase") or "base_interval_v1"
        st.markdown(
            f"""
            <div class="mm-sidebar-footer">
                <div class="mm-footer-status">
                    <span class="mm-dot-online"></span>
                    <span>API Online · {db_short} / {st_short}</span>
                </div>
                <div class="mm-footer-models">{daily_ver} · {interval_ver}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="mm-sidebar-footer">
                <div class="mm-footer-status">
                    <span class="mm-dot-offline"></span>
                    <span>API Offline</span>
                </div>
                <div class="mm-footer-models">Waking up backend…</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Retry Connection", key="retry_health", use_container_width=True):
            del st.session_state["health_cache"]
            st.rerun()

active_page = st.session_state["active_page"]

# ---------------------------------------------------------------------------
# A. DASHBOARD
# ---------------------------------------------------------------------------
if active_page == "Dashboard":
    st.markdown('<div class="mm-page-title">Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="mm-page-desc">Upload 15-minute 3-phase interval or daily energy files for automatic schema detection and calibrated <strong>Supervised ML (v1)</strong> scoring.</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown('<div class="mm-section-title" style="margin-top:0;">Upload & Analyze</div>', unsafe_allow_html=True)
        u_col, btn_col = st.columns([4.0, 1.3])
        with u_col:
            uploaded = st.file_uploader(
                "Upload Excel (.xlsx/.xls) or CSV (.csv)",
                type=["xlsx", "xls", "csv"],
                label_visibility="collapsed",
            )
        with btn_col:
            analyze_clicked = st.button(
                "Upload & Analyze",
                type="primary",
                disabled=uploaded is None,
                use_container_width=True,
            )

        if analyze_clicked and uploaded is not None:
            raw_bytes = uploaded.getvalue()
            with st.status("Running 4-stage smart ingestion & Supervised ML scoring…", expanded=True) as status:
                st.write("Checking relevance, headers, units, cumulative registers & schema…")
                ok, result = api_upload(uploaded.name, raw_bytes)
                if ok and result.get("status") == "needs_mapping":
                    st.session_state["pending_mapping"] = {
                        "filename": uploaded.name,
                        "bytes": raw_bytes,
                        "payload": result,
                    }
                    status.update(
                        label="Column mapping confirmation required",
                        state="complete",
                        expanded=False,
                    )
                    st.rerun()
                elif ok:
                    st.session_state.pop("pending_mapping", None)
                    st.session_state["last_upload_result"] = result
                    consumers = result.get("consumers", [])
                    if consumers:
                        st.session_state["selected_meter_id"] = consumers[0]["meter_id"]
                    status.update(
                        label=f"Complete! {result.get('batch_id', '')} — {mode_label(result.get('detected_mode'))}",
                        state="complete",
                        expanded=False,
                    )
                    st.success(
                        f"Analyzed **{result.get('filename')}** → `{result.get('batch_id', result.get('run_id'))}` "
                        f"(`{result.get('detected_mode')}`, model `{result.get('model_version', 'supervised_v1')}`)"
                    )
                else:
                    st.session_state.pop("pending_mapping", None)
                    status.update(label="File rejected / analysis failed", state="error", expanded=True)
                    st.error(f"Rejected: {result}")

    # Ambiguous Header Mapping Confirmation UI
    pending = st.session_state.get("pending_mapping")
    if pending:
        payload = pending["payload"]
        report = payload.get("ingestion_report", {})
        headers = payload.get("headers", [])
        suggested = payload.get("suggested_mapping", {})
        sample_rows = payload.get("sample_rows", [])

        with st.container(border=True):
            st.markdown(
                f'<div class="mm-section-title" style="margin-top:0;">Confirm Column Mapping '
                f'<span class="mm-badge mm-badge-medium">Relevance Score: {report.get("relevance_score", 0):.1f}/100</span></div>',
                unsafe_allow_html=True,
            )
            st.caption(
                f"File **{pending['filename']}** has ambiguous column headers. "
                "Please confirm the mapping below before writing to the database or storage. "
                "Note: adding or removing extra metadata columns generates a new header signature that only needs confirming once."
            )
            if sample_rows:
                st.dataframe(pd.DataFrame(sample_rows), use_container_width=True, hide_index=True)

            field_specs = [
                ("meter_id", "Meter ID"),
                ("timestamp", "Timestamp"),
                ("voltage_avg", "Voltage"),
                ("i_phase_avg", "Avg Phase Current"),
                ("i_neutral_avg", "Neutral Current"),
                ("i_r", "Phase R Current"),
                ("i_y", "Phase Y Current"),
                ("i_b", "Phase B Current"),
                ("energy_kwh", "Energy kWh"),
                ("energy_kvah", "Energy kVAh"),
                ("pf", "Power Factor"),
            ]
            options = ["— None —"] + headers
            chosen_mapping: dict[str, str] = {}
            cols_grid = st.columns(3)
            for idx, (canon, label) in enumerate(field_specs):
                default_raw = suggested.get(canon)
                default_idx = options.index(default_raw) if default_raw in options else 0
                with cols_grid[idx % 3]:
                    sel = st.selectbox(label, options, index=default_idx, key=f"map_{canon}")
                    if sel != "— None —":
                        chosen_mapping[canon] = sel

            remember = st.checkbox(
                "Remember this column mapping for future uploads",
                value=True,
                key="remember_mapping_chk",
            )
            mc1, mc2, _ = st.columns([1.4, 1.0, 3.0])
            with mc1:
                if st.button("Confirm & Analyze", type="primary", key="confirm_map_btn", use_container_width=True):
                    with st.spinner("Standardizing and analyzing with confirmed mapping…"):
                        ok2, res2 = api_upload(
                            pending["filename"],
                            pending["bytes"],
                            column_mapping=chosen_mapping,
                            save_profile=remember,
                        )
                    if ok2 and res2.get("status") != "needs_mapping":
                        st.session_state.pop("pending_mapping", None)
                        st.session_state["last_upload_result"] = res2
                        if res2.get("consumers"):
                            st.session_state["selected_meter_id"] = res2["consumers"][0]["meter_id"]
                        st.rerun()
                    else:
                        st.error(f"Confirmed mapping failed: {res2}")
            with mc2:
                if st.button("Cancel", key="cancel_map_btn", use_container_width=True):
                    st.session_state.pop("pending_mapping", None)
                    st.rerun()

    # Show only the analysis executed in the current session (past batches live in Batch History)
    last = st.session_state.get("last_upload_result")
    if last and last.get("consumers"):
        consumers_to_show = last["consumers"]
        kpis = last.get("summary_kpis", {})
        batch_badge = last.get("batch_id") or last.get("run_id")

        k1, k2, k3, k4, k5 = st.columns(5)
        for col, lbl, val in [
            (k1, "Total Meters", kpis.get("total_meters", 0)),
            (k2, "High Risk", kpis.get("high_risk_count", 0)),
            (k3, "Medium Risk", kpis.get("medium_risk_count", 0)),
            (k4, "Low Risk", kpis.get("low_risk_count", 0)),
            (k5, "Avg Risk Score", f"{float(kpis.get('avg_risk_score', 0.0)):.1f}"),
        ]:
            with col:
                st.markdown(
                    f"""
                    <div class="mm-card">
                        <div class="mm-kpi-label">{lbl}</div>
                        <div class="mm-kpi-value">{val}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        hdr_l, hdr_r = st.columns([4.5, 1.1])
        with hdr_l:
            st.markdown(
                f'<div class="mm-section-title">Risk Ranking Table '
                f'<span class="mm-badge mm-badge-mode">{batch_badge}</span></div>',
                unsafe_allow_html=True,
            )
        with hdr_r:
            if st.button("Clear Results", key="dashboard_clear_btn", use_container_width=True):
                st.session_state.pop("last_upload_result", None)
                st.rerun()

        # Collapsible Ingestion & Standardization Report
        ing_rep = last.get("ingestion_report")
        if ing_rep:
            with st.expander("Ingestion & Standardization Report", expanded=False):
                ir1, ir2, ir3, ir4 = st.columns(4)
                ir1.metric("Relevance Score", f"{float(ing_rep.get('relevance_score', 0.0)):.1f} / 100")
                iv_min = ing_rep.get("interval_minutes")
                ir2.metric("Granularity", f"{iv_min:.0f} min" if iv_min is not None else "—")
                ir3.metric("Detected Mode", str(ing_rep.get("detected_mode", "—")))
                ir4.metric("Phase Count", int(ing_rep.get("phase_count", 0)))

                st.write(
                    f"**Duplicates Removed:** {ing_rep.get('duplicates_removed', 0)} · "
                    f"**Rollovers Flagged:** {ing_rep.get('rollovers_flagged', 0)} · "
                    f"**Profile Used:** {'Yes' if ing_rep.get('profile_used') else 'No'}"
                )
                if ing_rep.get("conversions_applied"):
                    st.write("**Conversions Applied:** " + "; ".join(ing_rep["conversions_applied"]))
                if ing_rep.get("missing_sensors"):
                    st.write("**Missing Sensors (kept null):** " + ", ".join(ing_rep["missing_sensors"]))
                if ing_rep.get("validation_warnings"):
                    st.warning("Validation warnings: " + "; ".join(ing_rep["validation_warnings"]))
                if ing_rep.get("mapped_columns"):
                    map_df = pd.DataFrame(
                        [{"Raw Column": k, "Canonical Field": v} for k, v in ing_rep["mapped_columns"].items()]
                    )
                    st.dataframe(map_df, use_container_width=True, hide_index=True)

        render_risk_table(consumers_to_show, key_prefix="dashboard")
    else:
        st.caption("Upload an Excel or CSV file above to run a new analysis. Past batches are available in **Batch History**.")

# ---------------------------------------------------------------------------
# B. ANALYSIS (Unique Meter Forensic View)
# ---------------------------------------------------------------------------
elif active_page == "Analysis":
    st.markdown('<div class="mm-page-title">Forensic Meter Analysis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="mm-page-desc">Search any unique Meter ID across analyzed runs and inspect synchronized time-series signatures with flagged anomaly bands.</div>',
        unsafe_allow_html=True,
    )

    with st.spinner("Loading meter directory…"):
        ok_c, c_data = api_get("/consumers")
    consumers = c_data.get("consumers", []) if ok_c else []

    if not consumers:
        st.info("No analyzed meters found yet. Upload a dataset in **Dashboard** first.")
    else:
        meter_ids = [c["meter_id"] for c in consumers]
        default_idx = (
            meter_ids.index(st.session_state["selected_meter_id"])
            if st.session_state.get("selected_meter_id") in meter_ids
            else 0
        )

        s_col, ts_col = st.columns([2.6, 2.2])
        with s_col:
            selected_id = st.selectbox(
                "Search Meter ID",
                meter_ids,
                index=default_idx,
                placeholder="Type or select a Meter ID…",
            )
            st.session_state["selected_meter_id"] = selected_id

        with ts_col:
            st.caption("Time-Scale Window")
            t_cols = st.columns(4)
            for idx, scale in enumerate(["1D", "7D", "30D", "All"]):
                with t_cols[idx]:
                    if st.button(
                        scale,
                        key=f"ts_{scale}",
                        type="primary" if st.session_state["timescale"] == scale else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["timescale"] = scale
                        st.rerun()

        consumer = next(c for c in consumers if c["meter_id"] == selected_id)
        score = float(consumer.get("risk_score", 0.0))
        level = consumer.get("risk_level", "Low")
        mode = consumer.get("detected_mode", "")
        reason_tags = consumer.get("reason_tags", "") or "No anomalies flagged."
        metrics = consumer.get("metrics") or {}

        # Concise forensic justification brief
        brief_parts = [f"Scored **{score:.1f}/100** ({level}) by Supervised ML (v1) in `{mode}` mode."]
        if mode == "interval_3phase":
            if metrics.get("zero_load_ratio") is not None:
                brief_parts.append(
                    f"Zero/baseline load ratio: **{float(metrics['zero_load_ratio']) * 100:.1f}%** "
                    f"({float(metrics.get('recurring_flatline_hours', 0.0)):.1f} flatline hrs)."
                )
        elif mode == "daily_energy":
            if metrics.get("max_zero_streak") is not None:
                brief_parts.append(
                    f"Max zero-day streak: **{int(metrics['max_zero_streak'])} days**, "
                    f"mean daily kWh: **{float(metrics.get('mean_daily_kwh', 0.0)):.2f}**."
                )

        st.markdown(
            f"""
            <div class="mm-card">
                <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:0.75rem;">
                    <div>
                        <div class="mm-kpi-label">Selected Meter</div>
                        <div class="mm-kpi-value" style="font-family:monospace;">{selected_id}</div>
                    </div>
                    <div style="display:flex;align-items:center;gap:0.6rem;flex-wrap:wrap;">
                        <span class="mm-badge mm-badge-mode">{mode_label(mode)}</span>
                        <span class="mm-badge mm-badge-model">Supervised ML (v1)</span>
                        {risk_badge_html(level)}
                        <span class="mm-kpi-value" style="font-size:1.3rem;">{score:.1f} / 100</span>
                    </div>
                </div>
                <div style="margin-top:0.6rem;font-size:0.88rem;color:var(--mm-text);">
                    <strong>Forensic Summary:</strong> {' '.join(brief_parts).replace('**', '').replace('`', '')}<br/>
                    <strong>Reason Tags:</strong> {reason_tags}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.spinner(f"Fetching time-series signals for {selected_id}…"):
            ok_ts, ts_data = api_get(f"/consumers/{selected_id}/timeseries")

        if ok_ts and ts_data.get("timeseries"):
            active_scale = st.session_state["timescale"]
            if _has_electrical_columns(ts_data["timeseries"]):
                fig = build_interval_chart(ts_data["timeseries"], active_scale)
            else:
                st.info(
                    "Voltage and current columns were not present in the source file — "
                    "displaying Daily Energy (kWh/kVAh) and Power Factor instead."
                )
                fig = build_daily_chart(ts_data["timeseries"], active_scale)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning(f"Could not load time-series for `{selected_id}`: {ts_data}")

# ---------------------------------------------------------------------------
# C. BATCH HISTORY
# ---------------------------------------------------------------------------
elif active_page == "Batch History":
    st.markdown('<div class="mm-page-title">Batch History</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="mm-page-desc">Browse past analysis runs by Batch ID, inspect full risk rankings, and jump directly into forensic meter views.</div>',
        unsafe_allow_html=True,
    )

    with st.spinner("Loading batch history…"):
        ok_r, r_data = api_get("/runs")
    runs = r_data.get("runs", []) if ok_r else []

    if not runs:
        st.info("No analysis runs recorded yet. Upload a dataset in **Dashboard** to create your first batch.")
    else:
        runs_df = pd.DataFrame(
            [
                {
                    "Batch ID": r.get("batch_id") or r.get("run_id"),
                    "Filename": r.get("filename"),
                    "Detected Mode": r.get("detected_mode"),
                    "Date & Time": (r.get("created_at") or "")[:19].replace("T", " "),
                    "Total Meters": r.get("meter_count", 0),
                    "High Risk Count": r.get("high_risk_count", 0),
                }
                for r in runs
            ]
        )
        st.dataframe(runs_df, use_container_width=True, hide_index=True)

        st.markdown('<div class="mm-section-title">Inspect Past Batch Report</div>', unsafe_allow_html=True)
        batch_map = {f"{r.get('batch_id', r['run_id'])} — {r['filename']}": r["run_id"] for r in runs}
        b_col1, b_col2 = st.columns([3.5, 1.2])
        with b_col1:
            selected_label = st.selectbox("Select Batch", list(batch_map.keys()), label_visibility="collapsed")
        with b_col2:
            if st.button("View Report", type="primary", use_container_width=True):
                st.session_state["inspected_run_id"] = batch_map[selected_label]

        inspected_run_id = st.session_state.get("inspected_run_id")
        if inspected_run_id:
            with st.spinner("Loading batch report…"):
                ok_rep, rep = api_get(f"/runs/{inspected_run_id}")
            if ok_rep:
                batch_consumers = rep.get("consumers", [])
                st.markdown(
                    f'<div class="mm-card">'
                    f'<strong>{rep.get("batch_id")}</strong> · {rep.get("filename")} · '
                    f'<span class="mm-badge mm-badge-mode">{rep.get("detected_mode")}</span> · '
                    f'Meters: <strong>{rep.get("meter_count")}</strong> · '
                    f'High Risk: <strong>{rep.get("high_risk_count")}</strong>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                render_risk_table(batch_consumers, key_prefix=inspected_run_id)
                if batch_consumers:
                    j1, j2 = st.columns([3.0, 1.5])
                    with j1:
                        jump_meter = st.selectbox(
                            "Jump to meter in Analysis",
                            [c["meter_id"] for c in batch_consumers],
                            key=f"jump_sel_{inspected_run_id}",
                        )
                    with j2:
                        st.write("")
                        if st.button("Open in Analysis", key=f"jump_btn_{inspected_run_id}", use_container_width=True):
                            st.session_state["selected_meter_id"] = jump_meter
                            st.session_state["active_page"] = "Analysis"
                            st.rerun()
            else:
                st.error(f"Could not load batch report: {rep}")

    # Saved vendor mapping profiles management
    with st.expander("Saved Mapping Profiles", expanded=False):
        ok_p, p_data = api_get("/ingestion/profiles")
        profiles = p_data.get("profiles", []) if ok_p else []
        if not profiles:
            st.caption("No saved mapping profiles yet. Confirming an ambiguous file saves one automatically.")
        else:
            for prof in profiles:
                pc1, pc2 = st.columns([4.5, 1.0])
                with pc1:
                    st.write(
                        f"**{prof.get('profile_name') or 'Profile'}** · "
                        f"`{prof['header_signature'][:12]}…` · "
                        f"{len(prof.get('mapping', {}))} mapped columns"
                    )
                with pc2:
                    if st.button("Delete", key=f"del_prof_{prof['id']}", use_container_width=True):
                        ok_d, d_res = api_delete(f"/ingestion/profiles/{prof['id']}")
                        if ok_d:
                            st.rerun()
                        else:
                            st.error(str(d_res))

# ---------------------------------------------------------------------------
# D. TICKETS & FEEDBACK
# ---------------------------------------------------------------------------
elif active_page == "Tickets & Feedback":
    st.markdown('<div class="mm-page-title">Tickets & Feedback</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="mm-page-desc">Manage field inspection tickets for high-risk meters and log ground-truth theft feedback directly to PostgreSQL.</div>',
        unsafe_allow_html=True,
    )

    active_search = (st.session_state.get("ticket_search_query") or "").strip()
    ticket_params = {"meter_id": active_search} if active_search else None

    with st.spinner("Loading model feedback loop & tickets…"):
        ok_m, m_data = api_get("/model/feedback-status")
        ok_t, t_data = api_get("/tickets", params=ticket_params)

    if ok_m:
        with st.container(border=True):
            st.markdown('<div class="mm-section-title" style="margin-top:0;">Model Feedback Loop</div>', unsafe_allow_html=True)

            # Display one-shot persisted feedback/warning banners from prior rerun
            flash = st.session_state.pop("ml_flash_message", None)
            if flash:
                kind, text = flash
                if kind == "success":
                    st.success(text)
                elif kind == "warning":
                    st.warning(text)
                elif kind == "error":
                    st.error(text)
                else:
                    st.info(text)
            flash_warn = st.session_state.pop("ml_flash_warning", None)
            if flash_warn:
                st.warning(flash_warn)

            min_fp = int(m_data.get("min_retrain_false_positives", 15))
            min_th = int(m_data.get("min_retrain_theft", 10))
            int_fp = int(m_data.get("ready_interval_false_positive", 0))
            int_th = int(m_data.get("ready_interval_theft", 0))
            ready_daily = int(m_data.get("ready_daily_feedback", 0))

            mf1, mf2, mf3, mf4 = st.columns([1.4, 2.0, 1.8, 1.3])
            with mf1:
                int_ver = m_data.get("active_interval_model_version") or "base_interval_v1"
                st.markdown(
                    f'<div class="mm-kpi-label">Active Models</div>'
                    f'<div style="margin-top:0.2rem;display:flex;gap:0.3rem;flex-wrap:wrap;">'
                    f'<span class="mm-badge mm-badge-model" style="white-space:nowrap;">{m_data.get("active_model_version", "supervised_v1")}</span>'
                    f'<span class="mm-badge mm-badge-mode" style="white-space:nowrap;">{int_ver}</span></div>',
                    unsafe_allow_html=True,
                )
            with mf2:
                st.markdown(
                    f'<div class="mm-kpi-label">Interval Retrain Gate</div>'
                    f'<div style="font-size:0.9rem;font-weight:700;margin-top:0.15rem;">'
                    f'False Positives: {int_fp} / {min_fp} · Confirmed Theft: {int_th} / {min_th}</div>',
                    unsafe_allow_html=True,
                )
            with mf3:
                st.markdown(
                    f'<div class="mm-kpi-label">Total Verified Labels</div>'
                    f'<div style="font-size:0.9rem;font-weight:700;margin-top:0.15rem;">'
                    f'{ready_daily} Daily · {int_fp + int_th} Interval ready</div>',
                    unsafe_allow_html=True,
                )
            with mf4:
                if st.button(
                    "Retrain Model Now",
                    key="retrain_model_btn",
                    type="primary",
                    use_container_width=True,
                ):
                    with st.spinner("Retraining supervised model with cumulative real feedback..."):
                        ok_ret, ret_res = api_post_json("/model/retrain", {}, timeout=90)
                    if ok_ret:
                        modes_str = ", ".join(ret_res.get("retrained_modes", []))
                        metrics = ret_res.get("metrics", {})
                        base_r = ret_res.get("base_rows", 0)
                        prev_r = ret_res.get("previous_feedback_rows", 0)
                        new_r = ret_res.get("new_feedback_rows", 0)
                        tot_r = ret_res.get("training_samples_total", ret_res.get("feedback_samples_used", 0))
                        st.session_state["ml_flash_message"] = (
                            "success",
                            f"Hot-reloaded **{ret_res['model_version']}** ({modes_str}) — "
                            f"Lineage: Base `{base_r}` + Previous `{prev_r}` + New `{new_r}` = Total `{tot_r}` "
                            f"(Train Acc: `{metrics.get('accuracy')}`, Recall: `{metrics.get('recall')}`).",
                        )
                        if ret_res.get("warning"):
                            st.session_state["ml_flash_warning"] = ret_res["warning"]
                        st.session_state["health_cache"] = api_get("/health", timeout=20)
                        st.rerun()
                    else:
                        st.session_state["ml_flash_message"] = ("warning", f"Retraining skipped: {ret_res}")
                        st.rerun()

            # Unmatched feedback diagnostic hint when labeled rows lack snapshots
            unmatched_list = m_data.get("unmatched_feedback_meters") or []
            if (
                int(m_data.get("total_ready_feedback", 0)) == 0
                and int(m_data.get("total_verified_labels", 0)) > 0
                and unmatched_list
            ):
                sample_ids = ", ".join(f"{u['meter_id']} ({u['reason']})" for u in unmatched_list[:3])
                st.warning(
                    f"Labeled feedback exists but cannot be matched to saved feature snapshots yet: "
                    f"{sample_ids}. Re-upload the source file to capture snapshots for retraining."
                )

            with st.expander("Model Version History & Rollback", expanded=False):
                ok_mh, mh_data = api_get("/model/history")
                hist_items = mh_data.get("history", []) if ok_mh else []
                if not hist_items:
                    st.caption("No model history entries found.")
                else:
                    confirm_del_key = st.session_state.get("confirm_delete_model")
                    for entry in hist_items:
                        m_mode = entry["model_mode"]
                        m_ver = entry["version"]
                        entry_key = f"{m_mode}::{m_ver}"
                        is_act = bool(entry.get("is_active"))
                        is_orig = bool(entry.get("is_original"))

                        hc1, hc2, hc3, hc4 = st.columns([3.0, 1.0, 2.2, 1.5])
                        status_pill = (
                            '<span class="mm-badge mm-badge-low" style="white-space:nowrap;">Active</span>'
                            if is_act
                            else '<span class="mm-badge mm-badge-mode" style="white-space:nowrap;">Inactive</span>'
                        )
                        orig_pill = (
                            ' <span class="mm-badge mm-badge-model" style="white-space:nowrap;">Original · Protected</span>'
                            if is_orig
                            else ""
                        )
                        metrics_e = entry.get("metrics") or {}
                        if "accuracy" in metrics_e:
                            n_tot = metrics_e.get("training_samples_total")
                            if n_tot is not None:
                                desc = f"Train Acc: {metrics_e['accuracy']:.2f} (n={int(n_tot)})"
                            else:
                                desc = f"Train Acc: {metrics_e['accuracy']:.2f}"
                        else:
                            desc = str(metrics_e.get("note") or "").strip()

                        raw_ts = (entry.get("created_at") or "").strip()
                        ts_label = f"{raw_ts[:19].replace('T', ' ')} UTC" if raw_ts else ""
                        meta_line = " · ".join(part for part in [desc, ts_label] if part)

                        with hc1:
                            st.markdown(
                                f'<div style="display:flex;align-items:center;gap:0.35rem;white-space:nowrap;flex-wrap:wrap;">'
                                f'<strong>{m_ver}</strong> · <code>{m_mode}</code> {status_pill}{orig_pill}'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                        with hc2:
                            st.caption(f"{entry.get('storage_backend', '—')}")
                        with hc3:
                            st.caption(meta_line or "—")
                        with hc4:
                            if is_act and not is_orig:
                                st.caption("Switch away to delete")
                            elif not is_act:
                                b_act, b_del = st.columns([1.2, 1.0])
                                with b_act:
                                    if st.button("Activate", key=f"rb_{m_mode}_{m_ver}", use_container_width=True):
                                        with st.spinner(f"Switching {m_mode} to {m_ver}…"):
                                            ok_rb, rb_res = api_post_json(
                                                "/model/rollback",
                                                {"model_mode": m_mode, "version": m_ver},
                                            )
                                        if ok_rb:
                                            st.session_state["ml_flash_message"] = (
                                                "success",
                                                f"Activated **{m_mode}** → **{m_ver}**.",
                                            )
                                            st.session_state["health_cache"] = api_get("/health", timeout=20)
                                            st.rerun()
                                        else:
                                            st.session_state["ml_flash_message"] = ("error", str(rb_res))
                                            st.rerun()
                                with b_del:
                                    if not is_orig:
                                        if confirm_del_key == entry_key:
                                            if st.button("Confirm", key=f"cdel_{m_mode}_{m_ver}", type="primary", use_container_width=True):
                                                ok_d, d_res = api_delete(f"/model/{m_mode}/{m_ver}")
                                                st.session_state.pop("confirm_delete_model", None)
                                                if ok_d:
                                                    st.session_state["ml_flash_message"] = (
                                                        "success",
                                                        f"Deleted **{m_mode}/{m_ver}** ({d_res.get('remote_cleanup_status', 'ok')}).",
                                                    )
                                                    if d_res.get("warning"):
                                                        st.session_state["ml_flash_warning"] = d_res["warning"]
                                                else:
                                                    st.session_state["ml_flash_message"] = ("error", str(d_res))
                                                st.rerun()
                                        else:
                                            if st.button("Delete", key=f"del_{m_mode}_{m_ver}", use_container_width=True):
                                                st.session_state["confirm_delete_model"] = entry_key
                                                st.rerun()
                        if confirm_del_key == entry_key and not is_act and not is_orig:
                            c_warn, c_cancel = st.columns([4.5, 1.0])
                            with c_warn:
                                st.caption(f"Confirm permanent deletion of **{m_mode}/{m_ver}** from database & storage?")
                            with c_cancel:
                                if st.button("Cancel", key=f"xdel_{m_mode}_{m_ver}", use_container_width=True):
                                    st.session_state.pop("confirm_delete_model", None)
                                    st.rerun()

    if not ok_t:
        st.error(f"Failed to load tickets: {t_data}")
    else:
        summary = t_data.get("summary", {})
        tickets = t_data.get("tickets", [])

        c1, c2, c3 = st.columns(3)
        for col, lbl, val in [
            (c1, "Unresolved Tickets", summary.get("unresolved_tickets", 0)),
            (c2, "Theft Confirmed", summary.get("theft_confirmed", 0)),
            (c3, "False Positives", summary.get("false_positives", 0)),
        ]:
            with col:
                st.markdown(
                    f"""
                    <div class="mm-card">
                        <div class="mm-kpi-label">{lbl}</div>
                        <div class="mm-kpi-value">{val}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Compact Meter ID search bar
        s_in, s_btn, c_btn = st.columns([3.8, 1.0, 0.9])
        with s_in:
            search_text = st.text_input(
                "Search by Meter ID",
                value=active_search,
                placeholder="Search by Meter ID (e.g., TWST1732545)...",
                label_visibility="collapsed",
                key="ticket_search_input",
            )
        with s_btn:
            if st.button("Search", key="ticket_search_btn", type="primary", use_container_width=True):
                st.session_state["ticket_search_query"] = search_text.strip()
                st.rerun()
        with c_btn:
            if st.button("Clear", key="ticket_clear_btn", use_container_width=True):
                st.session_state["ticket_search_query"] = ""
                st.rerun()

        if not tickets:
            if active_search:
                st.info(f"No analyzed meter found matching '{active_search}'.")
            else:
                st.info("No high-risk meters (Risk Score >= 70) currently require tickets.")
        else:
            queue_title = (
                f"Search Results for '{active_search}' ({len(tickets)})"
                if active_search
                else "High-Risk Meters Queue"
            )
            st.markdown(f'<div class="mm-section-title">{queue_title}</div>', unsafe_allow_html=True)
            for item in tickets:
                mid = item["meter_id"]
                tid = item.get("ticket_id")
                status_val = item.get("inspection_status") or "Pending"
                fb_val = item.get("feedback_label") or ""
                notes_val = item.get("notes") or ""

                with st.container(border=True):
                    top_l, top_r = st.columns([3.5, 1.5])
                    with top_l:
                        ticket_chip = (
                            f'<span class="mm-badge mm-badge-mode">{tid}</span>'
                            if tid
                            else '<span class="mm-badge mm-badge-medium">No Ticket</span>'
                        )
                        st.markdown(
                            f'<div style="display:flex;align-items:center;gap:0.6rem;flex-wrap:wrap;">'
                            f'<strong style="font-family:monospace;font-size:1.05rem;">{mid}</strong>'
                            f'{risk_badge_html(item.get("risk_level", "High"))}'
                            f'<span style="font-weight:700;">{float(item["risk_score"]):.1f}/100</span>'
                            f'{ticket_chip}'
                            f'</div>'
                            f'<div style="font-size:0.82rem;color:var(--mm-muted);margin-top:0.25rem;">'
                            f'{item.get("reason_tags") or "Flagged high-risk meter"}</div>',
                            unsafe_allow_html=True,
                        )
                    with top_r:
                        if not tid:
                            if st.button("Raise Ticket", key=f"raise_{mid}", type="primary", use_container_width=True):
                                ok_u, res = api_post_json("/tickets/update", {"meter_id": mid, "raise_ticket": True})
                                if ok_u:
                                    st.success(f"Raised ticket **{res['ticket_id']}** for `{mid}`")
                                    st.rerun()
                                else:
                                    st.error(str(res))
                        else:
                            if st.button("Inspect Meter", key=f"insp_{mid}", use_container_width=True):
                                st.session_state["selected_meter_id"] = mid
                                st.session_state["active_page"] = "Analysis"
                                st.rerun()

                    f1, f2, f3, f4 = st.columns([1.3, 1.5, 2.2, 1.0])
                    status_options = ["Pending", "Dispatched", "Completed"]
                    fb_options = ["", "Booked as Theft", "False Positive"]

                    with f1:
                        new_status = st.selectbox(
                            "Inspection Status",
                            status_options,
                            index=status_options.index(status_val) if status_val in status_options else 0,
                            key=f"status_{mid}",
                        )
                    with f2:
                        new_fb = st.selectbox(
                            "Field Feedback",
                            fb_options,
                            index=fb_options.index(fb_val) if fb_val in fb_options else 0,
                            format_func=lambda x: "— Select —" if x == "" else x,
                            key=f"fb_{mid}",
                        )
                    with f3:
                        new_notes = st.text_input(
                            "Notes",
                            value=notes_val,
                            placeholder="Optional field notes…",
                            key=f"notes_{mid}",
                        )
                    with f4:
                        st.write("")
                        if st.button("Save", key=f"save_{mid}", use_container_width=True):
                            ok_u, res = api_post_json(
                                "/tickets/update",
                                {
                                    "meter_id": mid,
                                    "inspection_status": new_status,
                                    "feedback_label": new_fb,
                                    "notes": new_notes,
                                },
                            )
                            if ok_u:
                                st.success(f"Saved feedback for `{mid}`")
                                st.rerun()
                            else:
                                st.error(str(res))
