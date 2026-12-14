"""Grouped SaaS sidebar navigation, session state, and cached OpenVINO engine loader."""

from typing import Dict, List, Optional, Tuple
import pandas as pd
import streamlit as st

from backend.config import DEFAULT_WRR_WEIGHTS, PROJECT_INFO, RESULTS_DIR
from backend.inference.engine import OpenVINOInferenceEngine
from backend.queue.request_manager import RequestManager
from dashboard.components.styling import badge_html


APP_VERSION = "v2.0.0"

NAV_GROUPS: List[Tuple[str, List[Tuple[str, str]]]] = [
    ("OVERVIEW", [("Dashboard", "nav_dashboard"), ("Project Demo", "nav_project_demo")]),
    ("INFERENCE", [("Model Explorer", "nav_model_explorer"), ("Live Monitor", "nav_live_monitor")]),
    ("SCHEDULING", [("Scheduler Configuration", "nav_scheduler_configuration"), ("Queue Management", "nav_queue_management")]),
    (
        "ANALYTICS",
        [
            ("Performance Analysis", "nav_performance_analysis"),
            ("Fairness Analysis", "nav_fairness_analysis"),
            ("Experiment History", "nav_experiment_history"),
        ],
    ),
    (
        "SYSTEM",
        [
            ("Hardware Information", "nav_hardware_information"),
            ("Review Preparation", "nav_review_prep"),
            ("About Project", "nav_about_project"),
        ],
    ),
]

NAV_SECTIONS: List[str] = [label for _, items in NAV_GROUPS for label, _ in items]


@st.cache_resource(show_spinner="Initializing OpenVINO & compiling models...")
def get_cached_engine(preferred_device: str = "AUTO") -> OpenVINOInferenceEngine:
    """Initialize and cache the OpenVINO inference engine per preferred device."""
    return OpenVINOInferenceEngine(preferred_device=preferred_device, warmup_requests=5)


def init_session_state() -> None:
    """Initialize Streamlit session state keys."""
    if "preferred_device" not in st.session_state:
        st.session_state["preferred_device"] = "AUTO"
    if "active_scheduler" not in st.session_state:
        st.session_state["active_scheduler"] = "Weighted Round Robin"
    if "wrr_weights" not in st.session_state:
        st.session_state["wrr_weights"] = dict(DEFAULT_WRR_WEIGHTS)
    if "live_run_history" not in st.session_state:
        st.session_state["live_run_history"] = []
    if "last_live_metrics" not in st.session_state:
        st.session_state["last_live_metrics"] = None
    if "last_live_requests" not in st.session_state:
        st.session_state["last_live_requests"] = None
    if "last_live_dispatches" not in st.session_state:
        st.session_state["last_live_dispatches"] = None
    if "session_qm" not in st.session_state:
        st.session_state["session_qm"] = RequestManager()
    if "session_dispatch_log" not in st.session_state:
        st.session_state["session_dispatch_log"] = []
    if "exp_job" not in st.session_state:
        st.session_state["exp_job"] = None
    if "nav_section" not in st.session_state:
        query_section = st.query_params.get("section")
        st.session_state["nav_section"] = query_section if query_section in NAV_SECTIONS else NAV_SECTIONS[0]


def load_csv_if_exists(filename: str) -> Optional[pd.DataFrame]:
    """Load an experiment CSV from results/ if present."""
    path = RESULTS_DIR / filename
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


def _brand_logo_svg() -> str:
    return (
        '<svg width="30" height="30" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<rect x="1" y="1" width="30" height="30" rx="8" fill="#1B202B" stroke="#272D39" stroke-width="1.5"/>'
        '<rect x="7" y="8" width="18" height="4" rx="2" fill="#8B7CFF"/>'
        '<rect x="7" y="14" width="12" height="4" rx="2" fill="#39C6A5"/>'
        '<rect x="7" y="20" width="15" height="4" rx="2" fill="#8B7CFF" fill-opacity="0.7"/>'
        "</svg>"
    )


def render_sidebar(engine: OpenVINOInferenceEngine) -> str:
    """Render the grouped SaaS sidebar navigation and return active page name."""
    with st.sidebar:
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; gap:0.65rem; padding:0.15rem 0.2rem 0.75rem 0.2rem; border-bottom:1px solid #272D39;">
                {_brand_logo_svg()}
                <div>
                    <div style="font-size:0.84rem; font-weight:700; letter-spacing:0.04em; color:#F1F3F8; line-height:1.15;">GPU FAIR SCHEDULER</div>
                    <div style="font-size:0.74rem; color:#929AAA; margin-top:2px;">Multi-Model Inference</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        current = st.session_state["nav_section"]

        for group_title, items in NAV_GROUPS:
            st.markdown(f'<div class="nav-group-label">{group_title}</div>', unsafe_allow_html=True)
            for label, key in items:
                is_active = current == label
                if st.button(
                    label,
                    key=key,
                    type="primary" if is_active else "secondary",
                    width="stretch",
                ):
                    if not is_active:
                        st.session_state["nav_section"] = label
                        st.rerun()

        # Bottom system status footer (reflects actual compiled EXECUTION_DEVICES, not assumption)
        report = engine.get_device_report()
        actual_devs = list(report.actual_execution_devices.values())
        is_gpu_active = bool(actual_devs) and any("GPU" in d for d in actual_devs)
        dev_badge = badge_html(
            f"{report.selected_device} Active" if is_gpu_active else f"{report.selected_device} Active",
            variant="green" if is_gpu_active else "amber",
            dot=True,
        )
        active_sched = st.session_state["active_scheduler"]
        w: Dict[str, int] = st.session_state["wrr_weights"]
        sched_note = (
            f"WRR ({w['Model A']}:{w['Model B']}:{w['Model C']})"
            if active_sched == "Weighted Round Robin"
            else active_sched
        )

        st.markdown(
            f"""
            <div style="margin-top:1.15rem; padding:0.75rem 0.75rem; background:#151922; border:1px solid #272D39; border-radius:9px;">
                <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:0.45rem;">
                    {dev_badge}
                    <span style="font-size:0.72rem; color:#929AAA; font-variant-numeric:tabular-nums;">{APP_VERSION}</span>
                </div>
                <div style="font-size:0.76rem; color:#929AAA; line-height:1.45;">
                    <div><span style="color:#F1F3F8;">Scheduler:</span> {sched_note}</div>
                    <div><span style="color:#F1F3F8;">Project:</span> {PROJECT_INFO['course']} • KLE Tech</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        return str(st.session_state["nav_section"])
