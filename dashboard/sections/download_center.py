"""Section 11: Download Center — Export CSV results, experiment summaries, report, and slides."""

from pathlib import Path
import streamlit as st

from backend.config import PRESENTATION_DIR, REPORT_DIR, RESULTS_DIR
from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.styling import render_info_panel, render_section_header


def _download_button_for_file(file_path: Path, label: str, mime: str) -> None:
    if file_path.exists():
        data = file_path.read_bytes()
        st.download_button(
            label=f"Download {label} ({file_path.name})",
            data=data,
            file_name=file_path.name,
            mime=mime,
            use_container_width=True,
        )
    else:
        st.caption(f"{file_path.name} — not yet generated.")


def render(engine: OpenVINOInferenceEngine) -> None:
    render_section_header(
        "Download Center",
        "Download raw experiment CSVs, aggregated summary tables, academic report (DOCX/PDF), and presentation (PPTX)",
    )

    col_csv, col_docs = st.columns(2)

    with col_csv:
        st.subheader("Experiment CSV Summaries & Raw Data")
        csv_files = sorted(RESULTS_DIR.glob("*.csv"))
        if not csv_files:
            render_info_panel("No CSV files found in <code>results/</code>.")
        else:
            for csv_path in csv_files:
                size_kb = csv_path.stat().st_size / 1024.0
                _download_button_for_file(
                    csv_path,
                    f"{csv_path.stem} ({size_kb:.1f} KB)",
                    "text/csv",
                )

    with col_docs:
        st.subheader("Project Report & Presentation Deliverables")
        _download_button_for_file(
            REPORT_DIR / "Multi_Model_GPU_Inference_Fair_Scheduling_Report.docx",
            "Academic Report (DOCX)",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
        _download_button_for_file(
            REPORT_DIR / "Multi_Model_GPU_Inference_Fair_Scheduling_Report.pdf",
            "Academic Report (PDF)",
            "application/pdf",
        )
        _download_button_for_file(
            PRESENTATION_DIR / "Multi_Model_GPU_Inference_Fair_Scheduling.pptx",
            "15-Slide Presentation (PPTX)",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        )
