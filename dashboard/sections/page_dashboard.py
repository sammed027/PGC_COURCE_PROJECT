"""Dashboard Home Page: high-level status cards and end-to-end system workflow."""

import streamlit as st

from backend.config import MODEL_NAMES
from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.sidebar import get_saved_completed_requests
from dashboard.components.styling import (
    render_callout,
    render_info_card,
    render_page_header,
    render_workflow_diagram,
)


def render(engine: OpenVINOInferenceEngine) -> None:
    """Render the clean Dashboard home page."""
    render_page_header(
        "Multi-Model GPU Inference with Fair Scheduling",
        "Comparing FCFS, Round Robin and Weighted Round Robin scheduling for multi-model inference.",
    )

    report = engine.get_device_report()
    device_label = engine.get_primary_execution_device_label()
    saved_completed = get_saved_completed_requests()
    session_completed = int(st.session_state.get("session_completed_requests", 0))
    active_scheduler = str(st.session_state.get("active_scheduler", "Weighted Round Robin"))
    weights = st.session_state["wrr_weights"]

    if active_scheduler == "Weighted Round Robin":
        sched_sub = f"Weights (A:B:C) = {weights['Model A']}:{weights['Model B']}:{weights['Model C']}"
    elif active_scheduler == "Round Robin":
        sched_sub = "Equal turns across waiting queues"
    else:
        sched_sub = "Processes requests in arrival order"

    models_ready = len(engine.compiled_models) == len(MODEL_NAMES)
    if models_ready and engine.warmup_completed:
        status_value = "Ready"
        status_sub = (
            f"{len(engine.compiled_models)}/{len(MODEL_NAMES)} models compiled & warmed up"
            if not report.fallback_used
            else "CPU fallback active (GPU unavailable)"
        )
    else:
        status_value = "Initializing"
        status_sub = f"{len(engine.compiled_models)}/{len(MODEL_NAMES)} models compiled"

    if session_completed > 0:
        req_sub = f"{session_completed:,} run in this session ({saved_completed:,} total saved)"
        req_display = f"{saved_completed:,}"
    elif saved_completed > 0:
        req_sub = "Across saved benchmark CSV files"
        req_display = f"{saved_completed:,}"
    else:
        req_sub = "Run an experiment to record inferences"
        req_display = "0"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_info_card(
            "Selected Execution Device",
            report.selected_device,
            device_label,
        )
    with c2:
        render_info_card(
            "Total Requests Completed",
            req_display,
            req_sub,
        )
    with c3:
        render_info_card(
            "Current Scheduling Algorithm",
            active_scheduler,
            sched_sub,
        )
    with c4:
        render_info_card(
            "System Status",
            status_value,
            status_sub,
        )

    st.subheader("System Workflow")
    workflow_steps = [
        ("Models", "Models A, B, and C create inference requests"),
        ("Request Queues", "Separate waiting queue for each model"),
        ("Scheduler", "Picks next request (FCFS, RR, or WRR)"),
        ("OpenVINO", "Prepares and submits model inference"),
        ("GPU", f"Runs on {report.selected_device} hardware"),
        ("Results", "Records speed, wait time, and fairness"),
    ]
    render_workflow_diagram(workflow_steps)

    render_callout(
        "How the system works:",
        "Requests from three neural network models (Model A, Model B, and Model C) enter separate waiting queues so no request is lost. "
        "The selected scheduler decides which model gets the next turn and sends that request through OpenVINO to the GPU (or CPU fallback). "
        "Timing and fairness measurements are saved after each run so you can compare the three scheduling algorithms on the Results page.",
    )
