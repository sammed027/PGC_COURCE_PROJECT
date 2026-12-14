"""About Project Page: problem statement, objectives, stack, hardware, team, guide, and limitations."""

import pandas as pd
import streamlit as st

from backend.config import PROJECT_INFO
from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.styling import (
    render_callout,
    render_clean_table,
    render_page_header,
)


def render(engine: OpenVINOInferenceEngine) -> None:
    """Render the About Project page in clear, presentation-friendly English."""
    render_page_header(
        "About Project",
        f"{PROJECT_INFO['title']} — {PROJECT_INFO['institution']} ({PROJECT_INFO['course']})",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Problem Statement")
        st.write(
            "When multiple AI models share one GPU, processing requests strictly in arrival order (FCFS) lets a burst "
            "from one model block all other models from running. On the other hand, strict equal sharing ignores priority "
            "differences when lighter or higher-priority models need faster service. This project compares FCFS, Round Robin, "
            "and Weighted Round Robin scheduling on an Intel integrated GPU using OpenVINO."
        )

        st.subheader("2. Project Objectives")
        st.markdown(
            """
            - Run three neural network models (Model A, Model B, and Model C) on one shared OpenVINO inference engine.
            - Store incoming requests in separate waiting queues per model so no request is ever lost.
            - Implement and compare **FCFS**, **Round Robin**, and **Weighted Round Robin** (default weights 2:1:1).
            - Measure throughput, average waiting time, execution-call time, queue length, and Jain's Fairness Index across repeatable experiments.
            - Compare one-by-one sequential inference against pipelined asynchronous inference (`AsyncInferQueue`).
            """
        )

        st.subheader("3. Limitations")
        st.markdown(
            """
            - **Synthetic test models:** Models A, B, and C are small test networks built to measure scheduling speed and fairness, not real-world accuracy.
            - **Sequential scheduler loop:** The main scheduler runs one request at a time on a single host thread, so it does not run multiple GPU kernels simultaneously in those tests (pipelined `AsyncInferQueue` is tested separately).
            - **Host-side timing:** Recorded execution-call time includes Python and OpenVINO driver overhead along with device execution, not isolated GPU hardware-only kernel timing.
            - **Single integrated GPU:** All results were measured on one laptop integrated GPU (`Intel Iris Xe Graphics`); dedicated server GPUs will have different absolute speeds.
            """
        )

    with c2:
        st.subheader("4. Technologies Used")
        sw = PROJECT_INFO["software"]
        tech_df = pd.DataFrame(
            [
                {"Component": "Inference Runtime", "Technology": f"Intel {sw['inference_runtime']} (GPU & CPU plugins)"},
                {"Component": "Programming Language", "Technology": f"{sw['python']} (threading, collections.deque)"},
                {"Component": "Data Processing", "Technology": "NumPy and Pandas"},
                {"Component": "Dashboard & Charts", "Technology": f"{sw['ui_framework']} and Plotly"},
                {"Component": "Automated Testing", "Technology": "Pytest (unit and OpenVINO integration tests)"},
                {"Component": "Operating System", "Technology": sw["os"]},
            ]
        )
        render_clean_table(tech_df)

        st.subheader("5. Hardware Configuration")
        hw = PROJECT_INFO["hardware"]
        report = engine.get_device_report()
        hw_df = pd.DataFrame(
            [
                {"Item": "System", "Specification": hw["laptop"]},
                {"Item": "Processor (CPU)", "Specification": hw["processor"]},
                {"Item": "Memory (RAM)", "Specification": hw["ram"]},
                {"Item": "Graphics (GPU)", "Specification": hw["gpu"]},
                {"Item": "Active OpenVINO Device", "Specification": engine.get_primary_execution_device_label()},
                {"Item": "Detected Devices", "Specification": ", ".join(report.available_devices)},
            ]
        )
        render_clean_table(hw_df)

        st.subheader("6. Team Members & Project Guide")
        team_df = pd.DataFrame(
            [{"Role": f"Team Member {i}", "Name": name} for i, name in enumerate(PROJECT_INFO["team_members"], start=1)]
            + [
                {"Role": "Project Guide", "Name": str(PROJECT_INFO["project_guide"])},
                {"Role": "Course & Institution", "Name": f"{PROJECT_INFO['course']} — {PROJECT_INFO['institution']}"},
            ]
        )
        render_clean_table(team_df)

    render_callout(
        "30-Second Viva Summary:",
        "Our project solves GPU starvation when multiple AI models share one GPU. Using OpenVINO and separate per-model queues, "
        "we prove that Round Robin prevents starvation, Weighted Round Robin respects 2:1:1 priority weights, and AsyncInferQueue "
        "improves overall throughput compared to blocking sequential calls.",
    )
