"""Page 5: Downloads & About — Report, PPTX, CSV exports, and project summary."""

from pathlib import Path
import pandas as pd
import streamlit as st

from backend.config import PRESENTATION_DIR, PROJECT_INFO, REPORT_DIR, RESULTS_DIR
from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.styling import (
    render_clean_table,
    render_section_header,
)


def _download_button(path: Path, label: str, mime: str) -> None:
    if path.exists():
        st.download_button(
            label=label,
            data=path.read_bytes(),
            file_name=path.name,
            mime=mime,
            use_container_width=True,
        )
    else:
        st.caption(f"{path.name} not found.")


def render(engine: OpenVINOInferenceEngine) -> None:
    render_section_header(
        "Downloads & Project Summary",
        "Download the academic report, 15-slide presentation, and all raw experiment CSVs",
    )

    st.subheader("1. Project Report & Presentation")
    d1, d2, d3 = st.columns(3)
    with d1:
        _download_button(
            REPORT_DIR / "Multi_Model_GPU_Inference_Fair_Scheduling_Report.pdf",
            "Download Report (PDF)",
            "application/pdf",
        )
    with d2:
        _download_button(
            REPORT_DIR / "Multi_Model_GPU_Inference_Fair_Scheduling_Report.docx",
            "Download Report (Word DOCX)",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
    with d3:
        _download_button(
            PRESENTATION_DIR / "Multi_Model_GPU_Inference_Fair_Scheduling.pptx",
            "Download 15-Slide PPTX",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        )

    st.subheader("2. Experiment CSV Files")
    csv_files = sorted(RESULTS_DIR.glob("*.csv"))
    if csv_files:
        col_a, col_b = st.columns(2)
        for idx, csv_path in enumerate(csv_files):
            target = col_a if idx % 2 == 0 else col_b
            with target:
                size_kb = csv_path.stat().st_size / 1024.0
                _download_button(csv_path, f"{csv_path.name} ({size_kb:.1f} KB)", "text/csv")

    st.subheader("3. About the Project")
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown(
            f"""
            **Problem:** When multiple AI models share one GPU, simple FCFS lets one bursty model starve the others.  
            **Solution:** Separate thread-safe model queues + Fair Scheduling (**Round Robin** & **Weighted Round Robin**) on **Intel OpenVINO**.  
            **Course:** {PROJECT_INFO['course']} | **Institution:** {PROJECT_INFO['institution']} | **Guide:** {PROJECT_INFO['project_guide']}
            """
        )
    with c_right:
        team_df = pd.DataFrame(
            [{"#": i, "Team Member": name} for i, name in enumerate(PROJECT_INFO["team_members"], start=1)]
        )
        render_clean_table(team_df)
