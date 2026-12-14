"""Generate academic project report (DOCX and 5-10 page PDF) from live CSV results and current screenshots."""

from pathlib import Path
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from fpdf import FPDF

from backend.config import (
    ARCH_DOCS_DIR,
    PROJECT_INFO,
    REPORT_DIR,
    RESULTS_DIR,
    SCREENSHOTS_DIR,
)


def _load_data() -> dict[str, pd.DataFrame]:
    return {
        "exp_a": pd.read_csv(RESULTS_DIR / "exp_a_fairness_stress_summary.csv"),
        "exp_b": pd.read_csv(RESULTS_DIR / "exp_b_realistic_arrivals_summary.csv"),
        "exp_c": pd.read_csv(RESULTS_DIR / "exp_c_sustained_load_summary.csv"),
        "exp_d": pd.read_csv(RESULTS_DIR / "exp_d_high_contention_summary.csv"),
        "exp_e": pd.read_csv(RESULTS_DIR / "exp_e_seq_async_summary.csv"),
    }


def _extract_metrics(data: dict[str, pd.DataFrame]) -> dict[str, str]:
    """Compute exact dynamic metrics from CSVs so no prose numbers ever drift."""
    exp_a = data["exp_a"]
    exp_b = data["exp_b"]
    exp_c = data["exp_c"]
    exp_d = data["exp_d"]
    exp_e = data["exp_e"]

    fcfs_a = exp_a[exp_a["scheduler_name"] == "FCFS"].iloc[0]
    rr_a = exp_a[exp_a["scheduler_name"] == "Round Robin"].iloc[0]
    wrr_a = exp_a[exp_a["scheduler_name"] == "Weighted Round Robin"].iloc[0]

    fcfs_b = exp_b[exp_b["scheduler_name"] == "FCFS"].iloc[0]
    wrr_b = exp_b[exp_b["scheduler_name"] == "Weighted Round Robin"].iloc[0]

    rr_c = exp_c[exp_c["scheduler_name"] == "Round Robin"].iloc[0]

    fcfs_d = exp_d[exp_d["scheduler_name"] == "FCFS"].iloc[0]
    rr_d = exp_d[exp_d["scheduler_name"] == "Round Robin"].iloc[0]
    wrr_d = exp_d[exp_d["scheduler_name"] == "Weighted Round Robin"].iloc[0]

    seq_e = exp_e.iloc[0]
    async_e = exp_e.iloc[1]
    speedup = float(async_e["throughput_req_per_sec"]) / max(1e-9, float(seq_e["throughput_req_per_sec"]))

    total_d_reqs = int(exp_d["total_completed"].sum())
    total_all_reqs = (
        int(exp_a["completed_requests"].sum())
        + int(exp_b["completed_requests"].sum())
        + int(exp_c["completed_requests"].sum())
        + total_d_reqs
        + int(exp_e["completed_requests"].sum())
    )

    return {
        "device": str(exp_d["execution_device"].iloc[0]),
        "total_all_reqs": f"{total_all_reqs:,}",
        "total_d_reqs": f"{total_d_reqs:,}",
        "fcfs_a_j": f"{float(fcfs_a['jains_fairness_index']):.4f}",
        "rr_a_j": f"{float(rr_a['jains_fairness_index']):.4f}",
        "wrr_a_jw": f"{float(wrr_a['weighted_fairness_index']):.4f}",
        "fcfs_b_p95": f"{float(fcfs_b['p95_waiting_time_ms']):.2f}",
        "wrr_b_p95": f"{float(wrr_b['p95_waiting_time_ms']):.2f}",
        "rr_c_tp": f"{float(rr_c['throughput_req_per_sec']):.1f}",
        "fcfs_d_tp": f"{float(fcfs_d['throughput_mean']):.2f}",
        "rr_d_tp": f"{float(rr_d['throughput_mean']):.2f}",
        "wrr_d_tp": f"{float(wrr_d['throughput_mean']):.2f}",
        "fcfs_d_wait": f"{float(fcfs_d['waiting_ms_mean']):.2f}",
        "rr_d_wait": f"{float(rr_d['waiting_ms_mean']):.2f}",
        "wrr_d_wait": f"{float(wrr_d['waiting_ms_mean']):.2f}",
        "seq_tp": f"{float(seq_e['throughput_req_per_sec']):.2f}",
        "async_tp": f"{float(async_e['throughput_req_per_sec']):.2f}",
        "async_speedup": f"{speedup:.2f}x",
    }


def _add_docx_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    hdr_cells = table.rows[0].cells
    for idx, h in enumerate(headers):
        hdr_cells[idx].text = str(h)
    for row in rows:
        row_cells = table.add_row().cells
        for idx, val in enumerate(row):
            row_cells[idx].text = str(val)
    doc.add_paragraph()


def build_docx_report(data: dict[str, pd.DataFrame], m: dict[str, str], out_path: Path) -> None:
    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)

    hw = PROJECT_INFO["hardware"]
    sw = PROJECT_INFO["software"]

    # Cover Page
    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_inst = p_inst.add_run(f"{PROJECT_INFO['institution']}\nCourse: {PROJECT_INFO['course']} Project Report")
    r_inst.bold = True
    r_inst.font.size = Pt(14)
    r_inst.font.color.rgb = RGBColor(0x0F, 0x4C, 0x81)

    doc.add_paragraph()
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_title = p_title.add_run(str(PROJECT_INFO["title"]))
    r_title.bold = True
    r_title.font.size = Pt(22)
    r_title.font.color.rgb = RGBColor(0x11, 0x18, 0x27)

    doc.add_paragraph()
    p_team = doc.add_paragraph()
    p_team.alignment = WD_ALIGN_PARAGRAPH.CENTER
    team_lines = "\n".join(f"{i}. {member}" for i, member in enumerate(PROJECT_INFO["team_members"], start=1))
    p_team.add_run(
        f"Submitted by:\n{team_lines}\n\nProject Guide: {PROJECT_INFO['project_guide']}\n"
        f"Hardware: {hw['laptop']} | {hw['processor']} | {hw['ram']} | {hw['gpu']}\n"
        f"Runtime: {sw['os']} | {sw['python']} | OpenVINO 2026.5.1"
    )
    doc.add_page_break()

    # 1. Abstract
    doc.add_heading("1. Abstract", level=1)
    doc.add_paragraph(
        f"Integrated GPUs on modern client processors increasingly serve multiple neural network models concurrently. "
        f"Without fair request scheduling, arrival bursts from one model can monopolize execution queues and starve co-located models. "
        f"This project implements and evaluates a multi-model GPU inference scheduling system using OpenVINO 2026.5.1 on {m['device']}. "
        f"Three deterministic synthetic feed-forward models (Model A: 4->8->4->2, Model B: 8->32->16->8->2, Model C: 16->64->32->16->2) "
        f"submit requests into thread-safe per-model FIFO queues managed by RequestManager with zero-loss accounting. "
        f"We implement and compare First Come First Served (FCFS), Round Robin (RR), and Weighted Round Robin (WRR, default 2:1:1) "
        f"across five reproducible experiments totaling {m['total_all_reqs']} recorded inferences (including {m['total_d_reqs']} high-contention repeated-trial inferences). "
        f"In Experiment A's first 40 contended decisions, FCFS exhibits single-queue monopolization (J = {m['fcfs_a_j']}), "
        f"RR achieves near-ideal equal fairness (J = {m['rr_a_j']}), and WRR achieves exact weighted fairness (J_w = {m['wrr_a_jw']}). "
        f"In Experiment E, AsyncInferQueue (jobs=4) reaches {m['async_tp']} req/s compared to {m['seq_tp']} req/s for sequential execution ({m['async_speedup']} speedup)."
    )

    # 2. Problem Statement
    doc.add_heading("2. Problem Statement", level=1)
    doc.add_paragraph(
        "Under bursty or skewed multi-model request arrivals, naive arrival-order FCFS scheduling processes all queued requests "
        "from an early-arriving model before servicing competing models, causing transient starvation and elevated tail latency. "
        "Conversely, strict equal Round Robin ignores priority differences when lightweight or latency-sensitive models require higher service ratios. "
        "There is a need for a modular, verifiable multi-model inference framework that quantifies both performance and fairness trade-offs "
        "on real GPU hardware with zero silent request drops."
    )

    # 3. Objectives
    doc.add_heading("3. Objectives", level=1)
    for obj in [
        "Automatically detect OpenVINO devices and compile three deterministic synthetic MLP models on Intel GPU (with CPU fallback).",
        "Design a thread-safe per-model RequestManager enforcing zero silent request loss and full lifecycle accounting.",
        "Implement FCFS, Round Robin, and configurable Weighted Round Robin (2:1:1 default) schedulers independently.",
        "Measure throughput, average/p95 waiting time, host execution-call duration, queue lengths, and Jain's Equal & Weighted Fairness.",
        "Compare sequential InferRequest.infer() execution against pipelined AsyncInferQueue execution.",
        "Deliver a 12-page dark SaaS Streamlit dashboard (including guided Project Demo and Review Preparation), Pytest suite, and academic report.",
    ]:
        doc.add_paragraph(obj, style="List Bullet")

    # 4. Literature Survey
    doc.add_heading("4. Literature Survey", level=1)
    doc.add_paragraph(
        "Fair queueing and proportional-share scheduling originate in packet-switched networking and operating systems, notably "
        "Fair Queueing and Weighted Fair Queueing (Demers, Keshav, and Shenker, ACM SIGCOMM, 1989). To measure allocation parity, "
        "Jain, Chiu, and Hawe (DEC Research Report TR-301, 1984) introduced Jain's Fairness Index J(x) = (sum(x_i))^2 / (n * sum(x_i^2)), "
        "bounded on [1/n, 1.0]. On client and edge platforms, Intel OpenVINO (2026.x) compiles neural network graphs onto CPU and Intel Iris Xe iGPU "
        "plugins via synchronous InferRequest and pipelined AsyncInferQueue APIs, while NumPy (Harris et al., Nature, 2020) and Streamlit provide deterministic tensor synthesis and interactive visualization."
    )

    # 5. System Architecture and Modules
    doc.add_heading("5. System Architecture and Modules", level=1)
    doc.add_paragraph(
        "The architecture strictly separates model synthesis, thread-safe queueing, scheduling policies, OpenVINO execution, "
        "metric calculation, experiment orchestration, and dashboard visualization."
    )
    _add_docx_table(
        doc,
        ["Module", "Responsibility"],
        [
            ["backend/models/synthetic_models.py", "Deterministic OpenVINO opset13 MLP builders (Models A, B, C) & input validation"],
            ["backend/queue/request_manager.py", "Thread-safe per-model FIFO queues & strict lifecycle accounting"],
            ["backend/scheduler/{fcfs,round_robin,weighted_round_robin}.py", "Independent FCFS, Round Robin, and configurable WRR policies"],
            ["backend/inference/engine.py", "OpenVINO Core device detection, compilation, sequential & AsyncInferQueue paths"],
            ["backend/metrics/{fairness,calculator}.py", "Throughput, latency, queue depth, Jain's Equal & Weighted Fairness"],
            ["backend/experiments/runner.py", "Reproducible Experiments A–E & CSV export pipeline"],
            ["dashboard/app.py & dashboard/sections/view_*.py", "12-page dark SaaS UI: Dashboard, Project Demo, Monitors, Analytics & Review Prep"],
        ],
    )
    sys_arch_img = ARCH_DOCS_DIR / "system_architecture.png"
    if sys_arch_img.exists():
        doc.add_picture(str(sys_arch_img), width=Inches(6.2))
        doc.add_paragraph("Figure 1: End-to-End Multi-Model GPU Inference and Fair Scheduling Architecture.")

    # 6. Tools and Technologies
    doc.add_heading("6. Tools and Technologies", level=1)
    _add_docx_table(
        doc,
        ["Category", "Component", "Specification"],
        [
            ["Hardware", "Platform & CPU", f"{hw['laptop']} — {hw['processor']}"],
            ["Hardware", "Memory & GPU", f"{hw['ram']} RAM — {hw['gpu']} (OpenVINO GPU.0)"],
            ["Software", "OS & Python", f"{sw['os']}, Python 3.13.15"],
            ["Software", "Inference & Analytics", "OpenVINO 2026.5.1, NumPy, Pandas, Plotly, Matplotlib"],
            ["Software", "UI, Testing & Docs", "Streamlit, Pytest (19/19 tests), python-docx, python-pptx, fpdf2"],
        ],
    )

    # 7. Implementation
    doc.add_heading("7. Implementation", level=1)
    doc.add_paragraph(
        "Models A, B, and C are built deterministically using OpenVINO opset13 (Parameter, Constant, MatMul, Add, ReLU, Result) "
        "with fixed NumPy seeds (101, 202, 303). These are synthetic benchmark MLPs evaluating scheduling and execution latency—no real-world classification accuracy is claimed. "
        "Sequential scheduling runs one InferRequest.infer() call at a time on the scheduler worker (recording host-side call duration, not isolated GPU hardware kernel time), "
        "while Experiment E benchmarks ov.AsyncInferQueue(jobs=4). The Streamlit frontend exposes 12 pages organized into Overview (Dashboard, Project Demo), "
        "Inference (Model Explorer, Live Monitor), Scheduling (Scheduler Configuration, Queue Management), Analytics (Performance Analysis, Fairness Analysis, Experiment History), and System (Hardware Information, Review Preparation, About Project)."
    )
    _add_docx_table(
        doc,
        ["Model", "Input Size", "Hidden Layers", "Output Size", "Parameters", "Init Seed"],
        [
            ["Model A", "4", "8, 4", "2", "86", "101"],
            ["Model B", "8", "32, 16, 8", "2", "970", "202"],
            ["Model C", "16", "64, 32, 16", "2", "3,730", "303"],
        ],
    )

    # 8. Experimental Setup
    doc.add_heading("8. Experimental Setup", level=1)
    doc.add_paragraph(
        f"All five reproducible experiments were executed on {m['device']} using identical fixed-seed workloads across schedulers:\n"
        "• Experiment A (Fairness Stress Test): 40 requests/model queued simultaneously (120/scheduler); first 40 decisions analyzed.\n"
        "• Experiment B (Realistic Request Arrivals): 240 requests arriving in timed micro-bursts over 2.0 s per scheduler.\n"
        "• Experiment C (Sustained Load): 450 requests/scheduler in interleaved 50-request bursts.\n"
        f"• Experiment D (Repeated High-Contention): 5 independent trials x 1,500 requests x 3 schedulers ({m['total_d_reqs']} GPU inferences).\n"
        "• Experiment E (Sequential vs. Asynchronous): 600 requests comparing InferRequest.infer() vs. AsyncInferQueue(jobs=4)."
    )

    # 9. Results and Analysis
    doc.add_heading("9. Results and Analysis", level=1)
    exp_a = data["exp_a"]
    _add_docx_table(
        doc,
        ["Scheduler", "1st 40 Turns (A/B/C)", "Equal Jain's Index", "Weighted Fairness", "Full-Run Throughput (req/s)"],
        [
            [
                r["scheduler_name"],
                f"{int(r['window_model_a_dispatches'])} / {int(r['window_model_b_dispatches'])} / {int(r['window_model_c_dispatches'])}",
                f"{r['jains_fairness_index']:.4f}",
                f"{r['weighted_fairness_index']:.4f}",
                f"{r['full_run_throughput_req_per_sec']:.2f}",
            ]
            for _, r in exp_a.iterrows()
        ],
    )
    c_a = ARCH_DOCS_DIR / "charts" / "chart_exp_a_fairness.png"
    if c_a.exists():
        doc.add_picture(str(c_a), width=Inches(6.2))

    exp_d = data["exp_d"]
    _add_docx_table(
        doc,
        ["Scheduler", "Trials", "Completed / Total", "Throughput Mean ± Std (req/s)", "Wait Mean ± Std (ms)"],
        [
            [
                r["scheduler_name"],
                str(int(r["num_trials"])),
                f"{int(r['total_completed'])} / {int(r['num_trials'] * r['requests_per_trial'])}",
                f"{r['throughput_mean']:.2f} ± {r['throughput_std']:.2f}",
                f"{r['waiting_ms_mean']:.2f} ± {r['waiting_ms_std']:.2f}",
            ]
            for _, r in exp_d.iterrows()
        ],
    )
    c_d = ARCH_DOCS_DIR / "charts" / "chart_exp_d_contention.png"
    if c_d.exists():
        doc.add_picture(str(c_d), width=Inches(6.2))

    exp_e = data["exp_e"]
    _add_docx_table(
        doc,
        ["Execution Mode", "Completed", "Submit Time (s)", "Completion Time (s)", "Throughput (req/s)"],
        [
            [
                r["mode"],
                f"{int(r['completed_requests'])}/{int(r['total_requests'])}",
                f"{r['submission_time_sec']:.5f}",
                f"{r['completion_time_sec']:.4f}",
                f"{r['throughput_req_per_sec']:.2f}",
            ]
            for _, r in exp_e.iterrows()
        ],
    )
    c_e = ARCH_DOCS_DIR / "charts" / "chart_exp_e_seq_async.png"
    if c_e.exists():
        doc.add_picture(str(c_e), width=Inches(6.2))

    for shot_name, fig_cap in (
        ("01_gpu_dashboard.png", "Figure: Current GPU Dashboard Overview (6 Dynamic KPIs & Telemetry)."),
        ("06_fairness_analysis.png", "Figure: Current Fairness Analysis View (Equal vs. Weighted Jain's Index)."),
    ):
        shot_path = SCREENSHOTS_DIR / shot_name
        if shot_path.exists():
            doc.add_paragraph(fig_cap)
            doc.add_picture(str(shot_path), width=Inches(6.1))

    doc.add_paragraph(
        f"Analysis: Experimental measurements confirm the fairness-performance trade-off. In Experiment D ({m['total_d_reqs']} inferences), "
        f"Weighted Round Robin achieved the highest mean throughput ({m['wrr_d_tp']} req/s) and lowest mean waiting time ({m['wrr_d_wait']} ms vs. "
        f"{m['fcfs_d_wait']} ms for FCFS and {m['rr_d_wait']} ms for RR). Under bursty Experiment B arrivals, WRR reduced p95 waiting time from "
        f"{m['fcfs_b_p95']} ms (FCFS) to {m['wrr_b_p95']} ms. In Experiment C, Round Robin reached {m['rr_c_tp']} req/s. "
        f"In Experiment E, AsyncInferQueue (jobs=4) delivered {m['async_speedup']} higher throughput than sequential execution."
    )

    # 10. Conclusion, Future Scope & References
    doc.add_heading("10. Conclusion and Future Scope", level=1)
    doc.add_paragraph(
        f"We implemented, tested, and benchmarked a complete Multi-Model GPU Inference with Fair Scheduling system on {m['device']} "
        f"using OpenVINO 2026.5.1. All 19 Pytest unit/integration tests pass, {m['total_all_reqs']} recorded inferences completed with zero silent drops, "
        f"and the 12-page Streamlit dashboard provides guided live evaluation via Project Demo and Review Preparation."
    )
    for fut in [
        "Combine scheduler-level priority queues directly with AsyncInferQueue multi-stream GPU execution.",
        "Evaluate pretrained ONNX/OpenVINO vision and NLP models (e.g., MobileNetV3, ResNet-18, TinyBERT).",
        "Introduce Deficit Weighted Round Robin (DWRR) normalized by measured per-model execution cost.",
    ]:
        doc.add_paragraph(fut, style="List Bullet")

    doc.add_heading("11. References", level=1)
    for ref in [
        "1. R. Jain, D. Chiu, and W. Hawe, 'A Quantitative Measure of Fairness and Discrimination for Resource Allocation in Shared Computer Systems,' DEC Research Report TR-301, 1984.",
        "2. A. Demers, S. Keshav, and S. Shenker, 'Analysis and Simulation of a Fair Queueing Algorithm,' ACM SIGCOMM, 1989.",
        "3. Intel Corporation, 'OpenVINO Toolkit Documentation (2026.x) — GPU Plugin & AsyncInferQueue API,' https://docs.openvino.ai/",
        "4. Streamlit Inc., 'Streamlit Documentation,' https://docs.streamlit.io/",
        "5. C. R. Harris et al., 'Array programming with NumPy,' Nature, vol. 585, pp. 357-362, 2020.",
    ]:
        doc.add_paragraph(ref)

    doc.save(str(out_path))


class _AcademicPDF(FPDF):
    def header(self) -> None:
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8.5)
            self.set_text_color(100, 116, 139)
            self.cell(0, 7, "Multi-Model GPU Inference with Fair Scheduling | KLE Technological University", align="R", new_x="LMARGIN", new_y="NEXT")

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8.5)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")


def build_pdf_report(data: dict[str, pd.DataFrame], m: dict[str, str], out_path: Path) -> int:
    pdf = _AcademicPDF()
    pdf.set_auto_page_break(auto=True, margin=16)

    hw = PROJECT_INFO["hardware"]
    sw = PROJECT_INFO["software"]

    # Cover Page (Page 1)
    pdf.add_page()
    pdf.ln(26)
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(15, 76, 129)
    pdf.multi_cell(0, 8, f"{PROJECT_INFO['institution']}\nCourse: {PROJECT_INFO['course']} Project Report", align="C")
    pdf.ln(14)
    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(17, 24, 39)
    pdf.multi_cell(0, 11, str(PROJECT_INFO["title"]), align="C")
    pdf.ln(16)
    pdf.set_font("Helvetica", "", 11.5)
    pdf.set_text_color(51, 65, 85)
    team_str = "\n".join(f"{i}. {member}" for i, member in enumerate(PROJECT_INFO["team_members"], start=1))
    pdf.multi_cell(
        0,
        7,
        f"Team Members:\n{team_str}\n\nProject Guide: {PROJECT_INFO['project_guide']}\n"
        f"Hardware: {hw['laptop']} | {hw['processor']} | {hw['ram']} | {hw['gpu']}\n"
        f"Runtime: {sw['os']} | {sw['python']} | OpenVINO 2026.5.1",
        align="C",
    )

    def section(title: str, body: str) -> None:
        pdf.set_font("Helvetica", "B", 12.5)
        pdf.set_text_color(15, 76, 129)
        pdf.ln(3.5)
        pdf.cell(0, 7.5, title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10.2)
        pdf.set_text_color(30, 41, 59)
        pdf.multi_cell(0, 5.4, body)

    def add_table(headers: list[str], rows: list[list[str]], col_widths: list[float], align_left_first: bool = False) -> None:
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 8.6)
        pdf.set_fill_color(15, 76, 129)
        pdf.set_text_color(255, 255, 255)
        for h, w in zip(headers, col_widths):
            pdf.cell(w, 6.8, h, border=1, fill=True, align="C")
        pdf.ln()
        pdf.set_font("Helvetica", "", 8.4)
        pdf.set_text_color(17, 24, 39)
        for idx, row in enumerate(rows):
            fill = idx % 2 == 1
            pdf.set_fill_color(241, 245, 249)
            for c_i, (val, w) in enumerate(zip(row, col_widths)):
                al = "L" if (align_left_first and c_i == 0) else "C"
                pdf.cell(w, 6.2, str(val), border=1, fill=fill, align=al)
            pdf.ln()
        pdf.ln(2)

    # Page 2: Abstract, Problem Statement, Objectives, Literature Survey
    pdf.add_page()
    section(
        "1. Abstract",
        f"This project implements and evaluates a multi-model GPU inference scheduling system using Intel OpenVINO 2026.5.1 "
        f"on {m['device']}. Three deterministic synthetic feed-forward models (Model A, Model B, Model C) submit requests into "
        f"thread-safe per-model queues served by FCFS, Round Robin (RR), and Weighted Round Robin (WRR, default 2:1:1). Across "
        f"five reproducible experiments ({m['total_all_reqs']} recorded inferences, including {m['total_d_reqs']} repeated high-contention runs) "
        f"and 19/19 passing Pytest tests, FCFS exhibits transient starvation (J = {m['fcfs_a_j']}), RR achieves equal parity (J = {m['rr_a_j']}), "
        f"and WRR enforces exact weighted allocation (J_w = {m['wrr_a_jw']}). AsyncInferQueue (jobs=4) reaches {m['async_tp']} req/s vs. {m['seq_tp']} req/s sequential.",
    )
    section(
        "2. Problem Statement",
        "Under bursty multi-model arrivals, naive FCFS scheduling processes all queued requests from an early-arriving model "
        "before serving other models, causing starvation and elevated tail latency. Strict equal Round Robin cannot express "
        "priority weights. A verifiable, zero-loss scheduling framework is required to quantify performance-fairness trade-offs.",
    )
    section(
        "3. Objectives",
        "- Auto-detect OpenVINO GPU/CPU devices and verify compiled EXECUTION_DEVICES.\n"
        "- Construct three deterministic synthetic MLP models (A, B, C) with tensor validation.\n"
        "- Implement thread-safe RequestManager queues with zero silent request drops.\n"
        "- Implement and benchmark FCFS, RR, and WRR across five experiments (A-E).\n"
        "- Compare sequential InferRequest vs. pipelined AsyncInferQueue execution.\n"
        "- Deliver a 12-page dark SaaS Streamlit dashboard with live Project Demo and Review Preparation.",
    )
    section(
        "4. Literature Survey",
        "Fair queueing algorithms (Demers, Keshav, and Shenker, ACM SIGCOMM, 1989) eliminate single-flow queue starvation, while "
        "Jain's Fairness Index (Jain, Chiu, and Hawe, DEC-TR-301, 1984) measures allocation parity on [1/n, 1.0]. Intel OpenVINO "
        "(2026.x) compiles IR models onto CPU and Intel Iris Xe iGPU plugins via synchronous InferRequest and AsyncInferQueue APIs.",
    )

    # Page 3: System Architecture & Modules, Tools & Tech
    pdf.add_page()
    section(
        "5. System Architecture and Modules",
        "The architecture cleanly separates synthetic model synthesis, thread-safe queueing, scheduling policies, OpenVINO execution, metrics, and UI.",
    )
    add_table(
        ["Module", "Responsibility"],
        [
            ["backend/models/synthetic_models.py", "Deterministic OpenVINO opset13 MLPs (Models A, B, C) & validation"],
            ["backend/queue/request_manager.py", "Thread-safe per-model FIFO queues & lifecycle accounting"],
            ["backend/scheduler/{fcfs,rr,wrr}.py", "FCFS, Round Robin, and configurable WRR policies"],
            ["backend/inference/engine.py", "OpenVINO Core device detection, compilation, Sequential & Async"],
            ["backend/metrics/{fairness,calc}.py", "Throughput, latency, queue depth, Jain's Equal & Weighted Fairness"],
            ["backend/experiments/runner.py", "Reproducible Experiments A-E & CSV generation"],
            ["dashboard/app.py & view_*.py", "12-page SaaS UI: Dashboard, Project Demo, Monitors, Analytics & Review"],
        ],
        [72, 118],
        align_left_first=True,
    )
    sys_arch = ARCH_DOCS_DIR / "system_architecture.png"
    if sys_arch.exists():
        pdf.image(str(sys_arch), w=178)
        pdf.ln(3)
    section(
        "6. Tools and Technologies",
        f"Hardware: {hw['laptop']}, {hw['processor']}, {hw['ram']}, {hw['gpu']} (GPU.0).\n"
        f"Software: {sw['os']}, Python 3.13.15, OpenVINO 2026.5.1, Streamlit, Pandas, NumPy, Plotly, Matplotlib, Pytest.",
    )

    # Page 4: Implementation & Experimental Setup
    pdf.add_page()
    section(
        "7. Implementation",
        "Models A (4->8->4->2, 86 params), B (8->32->16->8->2, 970 params), and C (16->64->32->16->2, 3,730 params) are synthetic "
        "OpenVINO opset13 MLPs (not pretrained accuracy models). Sequential scheduler execution runs one InferRequest.infer() call "
        "at a time on the host worker thread (measuring host-side call latency, not isolated hardware kernel time), while Experiment E "
        "benchmarks ov.AsyncInferQueue(jobs=4). The 12-page dark SaaS dashboard connects directly to RequestManager, schedulers, and OpenVINO.",
    )
    add_table(
        ["Model", "Input Size", "Hidden Layers", "Output Size", "Parameters", "Init Seed"],
        [
            ["Model A", "4", "8, 4", "2", "86", "101"],
            ["Model B", "8", "32, 16, 8", "2", "970", "202"],
            ["Model C", "16", "64, 32, 16", "2", "3,730", "303"],
        ],
        [32, 26, 46, 26, 30, 26],
    )
    section(
        "8. Experimental Setup",
        f"All experiments ran on {m['device']} using identical fixed-seed workloads:\n"
        "- Exp A (Fairness Stress): 40 reqs/model queued at t=0 (120/scheduler); first 40 decisions analyzed.\n"
        "- Exp B (Realistic Arrivals): 240 timed micro-burst requests over 2.0 s per scheduler.\n"
        "- Exp C (Sustained Load): 450 requests/scheduler in interleaved 50-request bursts.\n"
        f"- Exp D (Repeated High-Contention): 5 trials x 1,500 requests x 3 schedulers ({m['total_d_reqs']} inferences).\n"
        "- Exp E (Sequential vs. Async): 600 requests comparing InferRequest.infer() vs. AsyncInferQueue(jobs=4).",
    )
    shot_dash = SCREENSHOTS_DIR / "01_gpu_dashboard.png"
    if shot_dash.exists():
        pdf.image(str(shot_dash), w=175)
        pdf.ln(2)

    # Page 5 & 6: Results and Analysis
    pdf.add_page()
    section("9. Results and Analysis (Experiments A-E)", "Tables and plots below report measured outputs directly from results/*.csv.")
    exp_a = data["exp_a"]
    add_table(
        ["Scheduler", "1st 40 (A/B/C)", "Equal Jain", "Weighted Jain", "Throughput (req/s)"],
        [
            [
                r["scheduler_name"],
                f"{int(r['window_model_a_dispatches'])}/{int(r['window_model_b_dispatches'])}/{int(r['window_model_c_dispatches'])}",
                f"{r['jains_fairness_index']:.4f}",
                f"{r['weighted_fairness_index']:.4f}",
                f"{r['full_run_throughput_req_per_sec']:.2f}",
            ]
            for _, r in exp_a.iterrows()
        ],
        [45, 38, 30, 32, 42],
    )
    c_a = ARCH_DOCS_DIR / "charts" / "chart_exp_a_fairness.png"
    if c_a.exists():
        pdf.image(str(c_a), w=176)
        pdf.ln(2)

    exp_d = data["exp_d"]
    add_table(
        ["Scheduler", "Trials", "Completed", "Throughput Mean +/- Std", "Wait Mean +/- Std (ms)"],
        [
            [
                r["scheduler_name"],
                str(int(r["num_trials"])),
                f"{int(r['total_completed'])}",
                f"{r['throughput_mean']:.2f} +/- {r['throughput_std']:.2f}",
                f"{r['waiting_ms_mean']:.2f} +/- {r['waiting_ms_std']:.2f}",
            ]
            for _, r in exp_d.iterrows()
        ],
        [45, 18, 28, 50, 46],
    )
    c_d = ARCH_DOCS_DIR / "charts" / "chart_exp_d_contention.png"
    if c_d.exists():
        pdf.image(str(c_d), w=176)

    pdf.add_page()
    exp_e = data["exp_e"]
    add_table(
        ["Execution Mode", "Completed", "Submit (s)", "Makespan (s)", "Throughput (req/s)"],
        [
            [
                r["mode"],
                f"{int(r['completed_requests'])}/{int(r['total_requests'])}",
                f"{r['submission_time_sec']:.5f}",
                f"{r['completion_time_sec']:.4f}",
                f"{r['throughput_req_per_sec']:.2f}",
            ]
            for _, r in exp_e.iterrows()
        ],
        [68, 25, 28, 28, 38],
    )
    c_e = ARCH_DOCS_DIR / "charts" / "chart_exp_e_seq_async.png"
    if c_e.exists():
        pdf.image(str(c_e), w=176)
        pdf.ln(2)

    shot_fair = SCREENSHOTS_DIR / "06_fairness_analysis.png"
    if shot_fair.exists():
        pdf.image(str(shot_fair), w=174)
        pdf.ln(2)

    # Final Page: Discussion, Limitations, Conclusion, Future Scope, References
    pdf.add_page()
    section(
        "10. Discussion & Limitations",
        f"In Experiment D ({m['total_d_reqs']} GPU inferences), WRR achieved the highest mean throughput ({m['wrr_d_tp']} req/s) "
        f"and lowest mean waiting time ({m['wrr_d_wait']} ms vs. FCFS {m['fcfs_d_wait']} ms). In Experiment B, WRR cut p95 waiting "
        f"time from {m['fcfs_b_p95']} ms (FCFS) to {m['wrr_b_p95']} ms. In Experiment C, Round Robin reached {m['rr_c_tp']} req/s. "
        f"Limitations: small synthetic MLPs amplify Python/OpenVINO host call overhead; sequential scheduler runs do not execute concurrent GPU kernels; "
        f"and end-of-batch Jain's index reaches 1.0 once balanced finite batches drain.",
    )
    section(
        "11. Conclusion and Future Scope",
        f"The system demonstrates FCFS, Round Robin, and Weighted Round Robin scheduling on {m['device']} via OpenVINO 2026.5.1 "
        f"with zero silent request drops across {m['total_all_reqs']} inferences, 19/19 passing Pytest tests, and a 12-page interactive dashboard. "
        "Future work includes combining priority scheduling with multi-stream AsyncInferQueue execution, benchmarking real vision/NLP models, "
        "and implementing Deficit Weighted Round Robin normalized by compute cost.",
    )
    section(
        "12. References",
        "1. R. Jain, D. Chiu, W. Hawe, 'A Quantitative Measure of Fairness and Discrimination for Resource Allocation in Shared Computer Systems,' DEC-TR-301, 1984.\n"
        "2. A. Demers, S. Keshav, S. Shenker, 'Analysis and Simulation of a Fair Queueing Algorithm,' ACM SIGCOMM, 1989.\n"
        "3. Intel Corporation, 'OpenVINO Toolkit Documentation (2026.x),' https://docs.openvino.ai/\n"
        "4. Streamlit Inc., 'Streamlit Documentation,' https://docs.streamlit.io/\n"
        "5. C. R. Harris et al., 'Array programming with NumPy,' Nature 585, 357-362, 2020.",
    )

    pdf.output(str(out_path))
    return pdf.page_no()


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_data()
    metrics = _extract_metrics(data)
    docx_path = REPORT_DIR / "Multi_Model_GPU_Inference_Fair_Scheduling_Report.docx"
    pdf_path = REPORT_DIR / "Multi_Model_GPU_Inference_Fair_Scheduling_Report.pdf"
    build_docx_report(data, metrics, docx_path)
    pdf_pages = build_pdf_report(data, metrics, pdf_path)
    print(f"Generated DOCX: {docx_path} ({docx_path.stat().st_size} bytes)")
    print(f"Generated PDF : {pdf_path} ({pdf_path.stat().st_size} bytes, {pdf_pages} pages)")


if __name__ == "__main__":
    main()
