"""Page 9: Hardware Information — Live detected OpenVINO devices, runtime versions, and compilation state."""

import os
import platform
import pandas as pd
import streamlit as st

from backend.config import MODEL_NAMES
from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.styling import (
    badge_html,
    render_clean_table,
    render_kpi_card,
    render_note,
    render_page_header,
)


def render(engine: OpenVINOInferenceEngine) -> None:
    """Render Hardware Information using real OpenVINO & Python runtime queries."""
    report = engine.get_device_report()

    gpu_keys = [d for d in report.available_devices if d == "GPU" or d.startswith("GPU.")]
    cpu_name = report.device_full_names.get("CPU") or platform.processor() or "Unavailable"
    gpu_name = (
        report.device_full_names.get(gpu_keys[0], gpu_keys[0])
        if gpu_keys
        else "Not detected by OpenVINO"
    )
    actual_devs = sorted(set(report.actual_execution_devices.values()))
    actual_dev_summary = ", ".join(actual_devs) if actual_devs else report.selected_device
    is_gpu_actually_active = any("GPU" in d for d in actual_devs)
    logical_cores = os.cpu_count()

    render_page_header(
        "Hardware Information",
        "Detected OpenVINO devices, runtime software versions, and per-model compilation status.",
        right_html=badge_html(
            f"Compiled Execution: {actual_dev_summary}",
            "green" if is_gpu_actually_active else "amber",
            dot=True,
        ),
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Actual Compiled Device",
            actual_dev_summary,
            engine.get_primary_execution_device_label(),
            icon="cpu",
            accent_color="#39C6A5" if is_gpu_actually_active else "#F59E0B",
        )
    with k2:
        render_kpi_card("Available Devices", ", ".join(report.available_devices), f"{len(report.available_devices)} OpenVINO plugin(s)", icon="server")
    with k3:
        render_kpi_card("OpenVINO Version", report.openvino_version.split("-")[0], report.openvino_version, icon="zap")
    with k4:
        render_kpi_card("Python Version", platform.python_version(), f"{platform.system()} {platform.release()}", icon="hard-drive")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-kicker">Detected Runtime Hardware</div>', unsafe_allow_html=True)
        hw_df = pd.DataFrame(
            [
                {"Property": "CPU (OpenVINO / OS)", "Detected Value": cpu_name},
                {"Property": "Logical CPU Cores", "Detected Value": str(logical_cores) if logical_cores else "Unavailable"},
                {"Property": "GPU (OpenVINO)", "Detected Value": gpu_name},
                {"Property": "Available OpenVINO Devices", "Detected Value": ", ".join(report.available_devices)},
                {"Property": "Requested Device Policy", "Detected Value": report.requested_device},
                {"Property": "Selected Inference Device", "Detected Value": engine.get_primary_execution_device_label()},
                {"Property": "CPU Fallback Triggered", "Detected Value": f"Yes ({report.fallback_reason})" if report.fallback_used else "No"},
            ]
        )
        render_clean_table(hw_df)

    with c2:
        st.markdown('<div class="section-kicker">Unavailable Telemetry (Not Exposed)</div>', unsafe_allow_html=True)
        unavail_df = pd.DataFrame(
            [
                {"Metric": "Live GPU Utilization (%)", "Availability": "Unavailable via OpenVINO Python runtime (not fabricated)"},
                {"Metric": "GPU VRAM / Shared Memory Usage", "Availability": "Unavailable via OpenVINO Python plugin"},
                {"Metric": "GPU Core Clock / Power Draw", "Availability": "Unavailable without vendor OS telemetry"},
                {"Metric": "Isolated Hardware Kernel Time", "Availability": "Unavailable (host execution-call duration is measured instead)"},
            ]
        )
        render_clean_table(unavail_df)

    st.markdown('<div class="section-kicker">Model Compilation Status</div>', unsafe_allow_html=True)
    comp_rows = [
        {
            "Model": m_name,
            "Status": "Compiled" if m_name in engine.compiled_models else "Not Compiled",
            "Warm-up": "Completed" if engine.warmup_completed else "Pending",
            "Execution Device": report.actual_execution_devices.get(m_name, "Unavailable"),
        }
        for m_name in MODEL_NAMES
    ]
    render_clean_table(pd.DataFrame(comp_rows))

    render_note(
        "Measurement Integrity:",
        "Only properties directly verified from OpenVINO Core, CompiledModel.get_property('EXECUTION_DEVICES'), and Python platform APIs are shown as detected.",
    )
