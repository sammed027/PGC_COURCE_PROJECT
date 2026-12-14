"""Page: Review Preparation — Academic Review 1 & 2 materials and report/presentation exports."""

import io
from pathlib import Path
import zipfile
import pandas as pd
import streamlit as st

from backend.config import (
    ARCH_DOCS_DIR,
    PRESENTATION_DIR,
    PROJECT_INFO,
    REPORT_DIR,
    RESULTS_DIR,
)
from backend.inference.engine import OpenVINOInferenceEngine
from backend.models.synthetic_models import get_all_model_architectures
from dashboard.components.data_loader import load_validated_csv
from dashboard.components.styling import (
    badge_html,
    render_clean_table,
    render_empty_state,
    render_note,
    render_page_header,
)


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join([header, sep, *body])


def _build_markdown_report_summary() -> str:
    """Compile verified project information and actual CSV results into Markdown for report writing."""
    hw = PROJECT_INFO["hardware"]
    sw = PROJECT_INFO["software"]
    lines = [
        f"# {PROJECT_INFO['title']}",
        f"**Institution:** {PROJECT_INFO['institution']}  ",
        f"**Course:** {PROJECT_INFO['course']}  ",
        f"**Team Members:** {', '.join(PROJECT_INFO['team_members'])}  ",
        f"**Project Guide:** {PROJECT_INFO['project_guide']}",
        "",
        "## 1. Problem Statement",
        "When multiple neural network models share a single integrated GPU inference runtime, arrival-order scheduling (FCFS) lets a burst from an early-arriving model monopolize execution and starve other models. Conversely, strict equal Round Robin ignores model priority differences. This project evaluates FCFS, Round Robin, and Weighted Round Robin on OpenVINO.",
        "",
        "## 2. Project Objectives",
        "- Detect OpenVINO execution devices automatically (GPU primary with CPU fallback).",
        "- Build deterministic synthetic MLP models (Model A, Model B, Model C) with input validation.",
        "- Manage requests in thread-safe per-model FIFO queues with zero silent request loss.",
        "- Implement and benchmark FCFS, Round Robin, and Weighted Round Robin (2:1:1 default).",
        "- Compare sequential InferRequest.infer() against pipelined AsyncInferQueue execution.",
        "",
        "## 3. Model Specifications",
        "| Model | Architecture | Input Size | Hidden Layers | Parameters |",
        "|---|---|---:|---|---:|",
    ]
    for info in get_all_model_architectures():
        lines.append(
            f"| {info['model_name']} | {info['layer_flow']} | {info['input_size']} | {info['hidden_layers_str']} | {info['total_parameters']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Hardware & Software Configuration",
            f"- **System:** {hw['laptop']} ({hw['processor']}, {hw['ram']}, {hw['gpu']})",
            f"- **Software:** {sw['os']}, {sw['python']}, {sw['inference_runtime']}, {sw['ui_framework']}",
            "",
            "## 5. Recorded Experimental Results (From results/*.csv)",
        ]
    )

    for title, key in (
        ("Experiment A — Fairness Stress Test", "exp_a_summary"),
        ("Experiment B — Realistic Arrivals", "exp_b_summary"),
        ("Experiment C — Sustained Load", "exp_c_summary"),
        ("Experiment D — High-Contention Repeated Trials", "exp_d_summary"),
        ("Experiment E — Sequential vs. AsyncInferQueue", "exp_e_summary"),
    ):
        res = load_validated_csv(key)
        lines.append(f"\n### {title}")
        if res.ok and res.df is not None:
            lines.append(_df_to_markdown(res.df))
        else:
            lines.append(f"_(Not available: {res.error})_")

    return "\n".join(lines)


def _build_report_assets_zip() -> bytes:
    """Create an in-memory ZIP containing genuine CSVs, chart PNGs, and Markdown summary."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("project_report_summary.md", _build_markdown_report_summary())
        for csv_path in sorted(RESULTS_DIR.glob("*.csv")):
            zf.write(csv_path, arcname=f"results/{csv_path.name}")
        for png_path in sorted(ARCH_DOCS_DIR.rglob("*.png")):
            rel = png_path.relative_to(ARCH_DOCS_DIR)
            zf.write(png_path, arcname=f"diagrams_and_charts/{rel.as_posix()}")
    buf.seek(0)
    return buf.read()


def render(engine: OpenVINOInferenceEngine) -> None:
    """Render the Review Preparation and Report Support page."""
    render_page_header(
        "Review Preparation & Report Support",
        "Structured Review 1 & Review 2 material and verified exports for the 5–10 page academic report.",
        right_html=badge_html(f"{PROJECT_INFO['course']} Evaluation Ready", "purple", dot=True),
    )

    tab_r1, tab_r2, tab_results, tab_export = st.tabs(
        [
            "Review 1: Problem & Design",
            "Review 2: Implementation & Setup",
            "Result Analysis (Live CSVs)",
            "Report & Presentation Exports",
        ]
    )

    # TAB 1: Problem statement, Objectives, Literature Survey, System Architecture
    with tab_r1:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                """
                <div class="saas-card">
                    <div style="font-weight:650; color:#F1F3F8; margin-bottom:0.4rem;">1. Problem Statement</div>
                    <div style="font-size:0.86rem; color:#929AAA; line-height:1.55;">
                        When multiple neural network models share a single integrated GPU inference runtime, arrival-order
                        scheduling (FCFS) lets bursts from an early-arriving model monopolize execution slots and temporarily
                        starve other models. Conversely, strict equal sharing (Round Robin) ignores priority differences.
                        There is a need for a measurable multi-model scheduling framework that quantifies performance and
                        fairness trade-offs on real GPU hardware without silent request loss.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                <div class="saas-card">
                    <div style="font-weight:650; color:#F1F3F8; margin-bottom:0.4rem;">2. Project Objectives</div>
                    <ul style="margin:0; padding-left:1.15rem; font-size:0.86rem; color:#929AAA; line-height:1.6;">
                        <li>Detect OpenVINO devices automatically (Intel GPU primary with CPU fallback).</li>
                        <li>Build three deterministic synthetic MLP models (Model A, Model B, Model C) with input validation.</li>
                        <li>Implement thread-safe per-model queues enforcing zero silent request drops and full accounting.</li>
                        <li>Implement and compare FCFS, Round Robin, and configurable Weighted Round Robin (2:1:1 default).</li>
                        <li>Benchmark sequential <code>InferRequest.infer()</code> against pipelined <code>AsyncInferQueue</code> execution.</li>
                        <li>Deliver an interactive Streamlit dashboard, automated Pytest suite, and academic report/slides.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with c2:
            st.markdown('<div class="section-kicker">3. Literature Survey (Verified References)</div>', unsafe_allow_html=True)
            lit_df = pd.DataFrame(
                [
                    {"Reference": "Jain, Chiu, & Hawe (1984)", "Contribution": "Introduced Jain's Fairness Index J(x) = (sum x_i)^2 / (n * sum x_i^2) mapping allocation fairness onto [1/n, 1.0]."},
                    {"Reference": "Demers, Keshav, & Shenker (1989)", "Contribution": "Analyzed Fair Queueing and weighted proportional-share scheduling to prevent queue starvation under bursty traffic."},
                    {"Reference": "Intel OpenVINO Toolkit Docs (2026.x)", "Contribution": "Documents OpenVINO Core device plugins (GPU/CPU), InferRequest synchronous calls, and AsyncInferQueue pipelining."},
                    {"Reference": "Harris et al. (2020)", "Contribution": "NumPy array programming foundation used for deterministic synthetic weight initialization and tensor validation."},
                    {"Reference": "Streamlit Documentation", "Contribution": "Interactive Python web application framework powering the multi-page monitoring and analytics UI."},
                ]
            )
            render_clean_table(lit_df)

        st.markdown('<div class="section-kicker">4. System Architecture</div>', unsafe_allow_html=True)
        a_col1, a_col2 = st.columns(2)
        with a_col1:
            sys_img = ARCH_DOCS_DIR / "system_architecture.png"
            if sys_img.exists():
                st.image(str(sys_img), caption="System Architecture Diagram", width="stretch")
        with a_col2:
            wf_img = ARCH_DOCS_DIR / "experiment_workflow.png"
            if wf_img.exists():
                st.image(str(wf_img), caption="Experiment Execution Workflow", width="stretch")

    # TAB 2: System Modules, Tools & Tech, Implementation Status, Experimental Setup
    with tab_r2:
        st.markdown('<div class="section-kicker">5. System Modules & Implementation Status</div>', unsafe_allow_html=True)
        modules_df = pd.DataFrame(
            [
                {"Module": "backend/models/synthetic_models.py", "Responsibility": "Deterministic OpenVINO opset13 MLP builders & tensor validators", "Status": "Completed"},
                {"Module": "backend/queue/request_manager.py", "Responsibility": "Thread-safe per-model FIFO queues & conservation accounting", "Status": "Completed"},
                {"Module": "backend/scheduler/{fcfs,round_robin,weighted_round_robin}.py", "Responsibility": "FCFS, Round Robin, and configurable WRR scheduling algorithms", "Status": "Completed"},
                {"Module": "backend/inference/engine.py", "Responsibility": "OpenVINO Core GPU/CPU compilation, sequential & AsyncInferQueue paths", "Status": "Completed"},
                {"Module": "backend/metrics/{fairness,calculator}.py", "Responsibility": "Throughput, latency, queue depth, Jain's & Weighted Fairness Index", "Status": "Completed"},
                {"Module": "backend/experiments/runner.py", "Responsibility": "Reproducible Experiments A–E & CSV artifact generation", "Status": "Completed"},
                {"Module": "dashboard/ + tests/", "Responsibility": "Interactive Streamlit UI & Pytest unit/OpenVINO integration tests", "Status": "Completed"},
            ]
        )
        render_clean_table(modules_df)

        c_t, c_e = st.columns(2)
        with c_t:
            st.markdown('<div class="section-kicker">6. Tools & Technologies</div>', unsafe_allow_html=True)
            hw = PROJECT_INFO["hardware"]
            sw = PROJECT_INFO["software"]
            tech_df = pd.DataFrame(
                [
                    {"Category": "Inference Runtime", "Details": f"Intel {sw['inference_runtime']}"},
                    {"Category": "Language & Concurrency", "Details": f"{sw['python']} (threading, collections.deque)"},
                    {"Category": "Data & Analytics", "Details": "NumPy, Pandas, Plotly, Matplotlib"},
                    {"Category": "Dashboard & Testing", "Details": f"{sw['ui_framework']}, Pytest"},
                    {"Category": "Report Generation", "Details": "python-docx, python-pptx, fpdf2"},
                    {"Category": "Tested Hardware", "Details": f"{hw['laptop']} • {hw['processor']} • {hw['ram']} • {hw['gpu']}"},
                ]
            )
            render_clean_table(tech_df)

        with c_e:
            st.markdown('<div class="section-kicker">7. Experimental Setup (Experiments A–E)</div>', unsafe_allow_html=True)
            setup_df = pd.DataFrame(
                [
                    {"Experiment": "Exp A: Fairness Stress", "Workload": "40 reqs/model queued at t=0 (120 total/scheduler); first 40 turns analyzed"},
                    {"Experiment": "Exp B: Realistic Arrivals", "Workload": "240 requests arriving in timed micro-bursts over 2.0 s per scheduler"},
                    {"Experiment": "Exp C: Sustained Load", "Workload": "450 requests/scheduler in interleaved 50-request bursts"},
                    {"Experiment": "Exp D: High-Contention", "Workload": "5 independent trials x 1,500 requests x 3 schedulers (22,500 inferences)"},
                    {"Experiment": "Exp E: Seq vs. Async", "Workload": "600 requests comparing InferRequest.infer() vs. AsyncInferQueue(jobs=4)"},
                ]
            )
            render_clean_table(setup_df)

    # TAB 3: Result Analysis, Conclusion & Future Scope
    with tab_results:
        st.markdown('<div class="section-kicker">8. Result Analysis (Computed from Recorded CSVs)</div>', unsafe_allow_html=True)
        res_a = load_validated_csv("exp_a_summary")
        res_d = load_validated_csv("exp_d_summary")
        res_e = load_validated_csv("exp_e_summary")

        if res_a.ok and res_a.df is not None:
            st.caption("Experiment A — Fairness Stress Test (First 40 Contended Decisions):")
            render_clean_table(
                res_a.df[
                    ["scheduler_name", "window_model_a_dispatches", "window_model_b_dispatches", "window_model_c_dispatches", "jains_fairness_index", "weighted_fairness_index"]
                ].rename(
                    columns={
                        "scheduler_name": "Scheduler",
                        "window_model_a_dispatches": "Model A",
                        "window_model_b_dispatches": "Model B",
                        "window_model_c_dispatches": "Model C",
                        "jains_fairness_index": "Equal Fairness",
                        "weighted_fairness_index": "Weighted Fairness",
                    }
                )
            )
        else:
            render_empty_state("Experiment A summary unavailable", res_a.error)

        if res_d.ok and res_d.df is not None:
            st.caption("Experiment D — Repeated High-Contention Trials (5 Trials × 1,500 Requests):")
            render_clean_table(
                res_d.df[
                    ["scheduler_name", "num_trials", "total_completed", "total_failed", "throughput_mean", "throughput_std", "waiting_ms_mean", "waiting_ms_std"]
                ].rename(
                    columns={
                        "scheduler_name": "Scheduler",
                        "num_trials": "Trials",
                        "total_completed": "Completed",
                        "total_failed": "Failed",
                        "throughput_mean": "Mean Throughput (req/s)",
                        "throughput_std": "Throughput SD",
                        "waiting_ms_mean": "Mean Wait (ms)",
                        "waiting_ms_std": "Wait SD",
                    }
                )
            )
        else:
            render_empty_state("Experiment D summary unavailable", res_d.error)

        if res_e.ok and res_e.df is not None:
            st.caption("Experiment E — Sequential InferRequest vs. AsyncInferQueue:")
            render_clean_table(
                res_e.df[["mode", "completed_requests", "failed_requests", "completion_time_sec", "throughput_req_per_sec"]].rename(
                    columns={
                        "mode": "Execution Mode",
                        "completed_requests": "Completed",
                        "failed_requests": "Failed",
                        "completion_time_sec": "Completion Time (s)",
                        "throughput_req_per_sec": "Throughput (req/s)",
                    }
                )
            )

        st.markdown('<div class="section-kicker">9. Conclusion & Future Scope</div>', unsafe_allow_html=True)
        c_con, c_fut = st.columns(2)
        with c_con:
            render_note(
                "Conclusion:",
                "The implemented system demonstrates on real OpenVINO hardware that FCFS can starve competing models during bursts, "
                "Round Robin achieves near-ideal equal fairness, Weighted Round Robin enforces configurable 2:1:1 priority shares with zero request loss, "
                "and AsyncInferQueue pipelining significantly improves batch throughput over blocking sequential calls.",
            )
        with c_fut:
            render_note(
                "Future Scope:",
                "Combine priority scheduling directly with AsyncInferQueue multi-stream execution, benchmark pretrained vision/NLP models "
                "(e.g., MobileNetV3, ResNet-18, TinyBERT), and implement Deficit Weighted Round Robin normalized by per-model execution cost.",
            )

    # TAB 4: Report & Presentation Export Support (5-10 Page Report Requirement)
    with tab_export:
        st.markdown('<div class="section-kicker">Academic Report, Presentation & Chart Bundle Exports</div>', unsafe_allow_html=True)
        d1, d2, d3 = st.columns(3)
        report_pdf = REPORT_DIR / "Multi_Model_GPU_Inference_Fair_Scheduling_Report.pdf"
        report_docx = REPORT_DIR / "Multi_Model_GPU_Inference_Fair_Scheduling_Report.docx"
        pres_pptx = PRESENTATION_DIR / "Multi_Model_GPU_Inference_Fair_Scheduling.pptx"

        with d1:
            if report_pdf.exists():
                st.download_button("Download Academic Report (PDF)", data=report_pdf.read_bytes(), file_name=report_pdf.name, mime="application/pdf", width="stretch")
            else:
                st.caption("PDF report not found in docs/report/.")
        with d2:
            if report_docx.exists():
                st.download_button(
                    "Download Academic Report (DOCX)",
                    data=report_docx.read_bytes(),
                    file_name=report_docx.name,
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    width="stretch",
                )
            else:
                st.caption("DOCX report not found in docs/report/.")
        with d3:
            if pres_pptx.exists():
                st.download_button(
                    "Download Presentation (PPTX)",
                    data=pres_pptx.read_bytes(),
                    file_name=pres_pptx.name,
                    mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                    width="stretch",
                )
            else:
                st.caption("PPTX presentation not found in docs/presentation/.")

        st.markdown("---")
        e1, e2 = st.columns(2)
        with e1:
            md_text = _build_markdown_report_summary()
            st.download_button(
                "Export Live Markdown Report Summary (.md)",
                data=md_text.encode("utf-8"),
                file_name="Multi_Model_GPU_Scheduling_Report_Summary.md",
                mime="text/markdown",
                type="primary",
                width="stretch",
            )
            st.caption("Generates an up-to-date Markdown summary containing verified project metadata and current results/*.csv tables.")
        with e2:
            zip_bytes = _build_report_assets_zip()
            st.download_button(
                "Export Report Assets Bundle (.zip: CSVs + Charts + Summary)",
                data=zip_bytes,
                file_name="project_report_assets_bundle.zip",
                mime="application/zip",
                width="stretch",
            )
            st.caption("Packages all recorded CSVs, architecture diagrams, and matplotlib report charts for your 5–10 page report.")
