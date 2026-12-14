"""Section 1: Overview — System status, hardware specs, OpenVINO device, models, and scheduler."""

import pandas as pd
import streamlit as st

from backend.config import MODEL_NAMES, PROJECT_INFO
from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.sidebar import load_csv_if_exists
from dashboard.components.styling import (
    render_info_panel,
    render_kpi_card,
    render_section_header,
)


def render(engine: OpenVINOInferenceEngine) -> None:
    render_section_header(
        "Multi-Model GPU Inference with Fair Scheduling",
        f"{PROJECT_INFO['institution']} | Course: {PROJECT_INFO['course']} | Guide: {PROJECT_INFO['project_guide']}",
    )

    report = engine.get_device_report()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Execution Device",
            report.selected_device,
            engine.get_primary_execution_device_label(),
        )
    with c2:
        render_kpi_card(
            "Compiled Models",
            f"{len(engine.compiled_models)} / {len(MODEL_NAMES)}",
            "Warm-up Complete" if engine.warmup_completed else "Pending Warm-up",
        )
    with c3:
        render_kpi_card(
            "Active Scheduler",
            st.session_state["active_scheduler"],
            f"WRR Weights: {st.session_state['wrr_weights']['Model A']}:{st.session_state['wrr_weights']['Model B']}:{st.session_state['wrr_weights']['Model C']}",
        )
    with c4:
        render_kpi_card(
            "Detected Devices",
            ", ".join(report.available_devices),
            f"OpenVINO {report.openvino_version.split('-')[0]}",
        )

    if report.fallback_used:
        st.warning(f"Device Fallback Active: {report.fallback_reason}")

    st.subheader("Project & Team Information")
    team_rows = [
        {"Role": "Project Title", "Details": PROJECT_INFO["title"]},
        {"Role": "Institution", "Details": PROJECT_INFO["institution"]},
        {"Role": "Course", "Details": PROJECT_INFO["course"]},
        {"Role": "Project Guide", "Details": PROJECT_INFO["project_guide"]},
        {"Role": "Team Members", "Details": ", ".join(PROJECT_INFO["team_members"])},
    ]
    st.dataframe(pd.DataFrame(team_rows), use_container_width=True, hide_index=True)

    st.subheader("Model Compilation & Execution Device Status")
    model_status_rows = [
        {
            "Model": name,
            "Compilation Status": "Compiled & Ready" if name in engine.compiled_models else "Not Compiled",
            "Requested Device": report.requested_device,
            "Actual Execution Device": report.actual_execution_devices.get(name, "Unknown"),
            "Full Hardware Name": report.device_full_names.get(
                report.actual_execution_devices.get(name, "").split(".")[0],
                report.device_full_names.get(report.selected_device, "Unknown"),
            ),
        }
        for name in MODEL_NAMES
    ]
    st.dataframe(pd.DataFrame(model_status_rows), use_container_width=True, hide_index=True)

    render_info_panel(
        "<strong>Technical Scope Note:</strong> This system executes three deterministic synthetic OpenVINO MLP models "
        "through thread-safe per-model queues. Sequential scheduling executes one inference call at a time on the host "
        "scheduler thread (no concurrent GPU kernel claims), while <code>AsyncInferQueue</code> demonstrates pipelined "
        "asynchronous submission-to-callback execution."
    )

    exp_d = load_csv_if_exists("exp_d_high_contention_summary.csv")
    if exp_d is not None and not exp_d.empty:
        st.subheader("Latest High-Contention Benchmark Snapshot (Experiment D)")
        st.dataframe(
            exp_d[
                [
                    "scheduler_name",
                    "execution_device",
                    "num_trials",
                    "requests_per_trial",
                    "throughput_mean",
                    "throughput_std",
                    "waiting_ms_mean",
                    "jains_fairness_mean",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
