"""Main entry point for the GPU Fair Scheduler Streamlit application."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

st.set_page_config(
    page_title="GPU Fair Scheduler — Multi-Model Inference",
    layout="wide",
    initial_sidebar_state="expanded",
)

from backend.config import MODEL_NAMES  # noqa: E402
from dashboard.components.sidebar import (  # noqa: E402
    get_cached_engine,
    init_session_state,
    render_sidebar,
)
from dashboard.components.styling import inject_custom_css, render_page_header  # noqa: E402
from dashboard.sections import (  # noqa: E402
    view_about_project,
    view_dashboard,
    view_experiment_history,
    view_fairness_analysis,
    view_hardware_info,
    view_live_monitor,
    view_model_explorer,
    view_performance_analysis,
    view_project_demo,
    view_queue_management,
    view_review_prep,
    view_scheduler_config,
)


SECTION_MAP = {
    "Dashboard": view_dashboard.render,
    "Project Demo": view_project_demo.render,
    "Model Explorer": view_model_explorer.render,
    "Live Monitor": view_live_monitor.render,
    "Scheduler Configuration": view_scheduler_config.render,
    "Queue Management": view_queue_management.render,
    "Performance Analysis": view_performance_analysis.render,
    "Fairness Analysis": view_fairness_analysis.render,
    "Experiment History": view_experiment_history.render,
    "Hardware Information": view_hardware_info.render,
    "Review Preparation": view_review_prep.render,
    "About Project": view_about_project.render,
}


def main() -> None:
    inject_custom_css()
    init_session_state()

    preferred = st.session_state["preferred_device"]
    try:
        engine = get_cached_engine(preferred)
    except Exception as exc:
        render_page_header(
            "Engine Initialization Error",
            "OpenVINO failed to initialize or compile models on the requested device.",
        )
        st.error(f"Device initialization failed for '{preferred}': {exc}")
        if preferred != "CPU":
            if st.button("Switch to CPU Fallback", type="primary"):
                st.session_state["preferred_device"] = "CPU"
                st.rerun()
        return

    if len(engine.compiled_models) < len(MODEL_NAMES):
        missing = [m for m in MODEL_NAMES if m not in engine.compiled_models]
        st.warning(f"Incomplete model compilation detected. Missing compiled models: {', '.join(missing)}")

    selected_section = render_sidebar(engine)
    render_fn = SECTION_MAP.get(selected_section, view_dashboard.render)
    render_fn(engine)


if __name__ == "__main__":
    main()
