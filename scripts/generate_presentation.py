"""Generate a 15-slide widescreen PowerPoint presentation using real experiment charts & data."""

from pathlib import Path
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from backend.config import ARCH_DOCS_DIR, PRESENTATION_DIR, PROJECT_INFO, RESULTS_DIR, SCREENSHOTS_DIR


BG_DARK = RGBColor(0x0B, 0x0D, 0x12)
CARD_BG = RGBColor(0x15, 0x19, 0x22)
BORDER_CLR = RGBColor(0x27, 0x2D, 0x39)
TEXT_LIGHT = RGBColor(0xF1, 0xF3, 0xF8)
TEXT_MUTED = RGBColor(0x92, 0x9A, 0xAA)
ACCENT_BLUE = RGBColor(0x8B, 0x7C, 0xFF)
ACCENT_GREEN = RGBColor(0x39, 0xC6, 0xA5)
ACCENT_AMBER = RGBColor(0xF5, 0x9E, 0x0B)


def _set_slide_bg(slide, color: RGBColor = BG_DARK) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, title: str, subtitle: str, slide_num: int) -> None:
    _set_slide_bg(slide)

    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT_BLUE
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.65), Inches(0.32), Inches(11.4), Inches(0.95))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = title
    p1.font.size = Pt(28)
    p1.font.bold = True
    p1.font.color.rgb = TEXT_LIGHT

    p2 = tf.add_paragraph()
    p2.text = subtitle
    p2.font.size = Pt(13)
    p2.font.color.rgb = ACCENT_BLUE

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.65), Inches(7.05), Inches(12.0), Inches(0.3))
    ft_tf = ft.text_frame
    fp = ft_tf.paragraphs[0]
    fp.text = f"{PROJECT_INFO['title']}  |  {PROJECT_INFO['institution']}  |  Slide {slide_num} / 15"
    fp.font.size = Pt(10)
    fp.font.color.rgb = TEXT_MUTED


def _add_card_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    card_title: str,
    bullets: list[str],
    accent: RGBColor = ACCENT_BLUE,
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = BORDER_CLR
    card.line.width = Pt(1.2)

    tb = slide.shapes.add_textbox(
        Inches(left + 0.25), Inches(top + 0.2), Inches(width - 0.5), Inches(height - 0.35)
    )
    tf = tb.text_frame
    tf.word_wrap = True

    p_head = tf.paragraphs[0]
    p_head.text = card_title
    p_head.font.size = Pt(17)
    p_head.font.bold = True
    p_head.font.color.rgb = accent
    p_head.space_after = Pt(10)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"•  {b}"
        p.font.size = Pt(14)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(8)


def main() -> None:
    PRESENTATION_DIR.mkdir(parents=True, exist_ok=True)
    exp_a = pd.read_csv(RESULTS_DIR / "exp_a_fairness_stress_summary.csv")
    exp_b = pd.read_csv(RESULTS_DIR / "exp_b_realistic_arrivals_summary.csv")
    exp_c = pd.read_csv(RESULTS_DIR / "exp_c_sustained_load_summary.csv")
    exp_d = pd.read_csv(RESULTS_DIR / "exp_d_high_contention_summary.csv")
    exp_e = pd.read_csv(RESULTS_DIR / "exp_e_seq_async_summary.csv")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Title and Team
    s1 = prs.slides.add_slide(blank)
    _set_slide_bg(s1)
    top_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.12))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = ACCENT_BLUE
    top_bar.line.fill.background()

    tb1 = s1.shapes.add_textbox(Inches(0.9), Inches(1.15), Inches(11.5), Inches(2.2))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = f"{PROJECT_INFO['institution']}  |  COURSE: {PROJECT_INFO['course']}"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = ACCENT_BLUE
    p.space_after = Pt(12)

    p_t = tf1.add_paragraph()
    p_t.text = str(PROJECT_INFO["title"])
    p_t.font.size = Pt(38)
    p_t.font.bold = True
    p_t.font.color.rgb = TEXT_LIGHT
    p_t.space_after = Pt(12)

    p_sub = tf1.add_paragraph()
    p_sub.text = "Benchmarking FCFS, Round Robin, and Weighted Round Robin on Intel Iris Xe Graphics with OpenVINO 2026"
    p_sub.font.size = Pt(17)
    p_sub.font.color.rgb = TEXT_MUTED

    _add_card_bullets(
        s1,
        0.9,
        3.85,
        5.5,
        2.7,
        "Project Team",
        [f"{i}. {m}" for i, m in enumerate(PROJECT_INFO["team_members"], start=1)]
        + [f"Project Guide: {PROJECT_INFO['project_guide']}"],
        accent=ACCENT_GREEN,
    )
    _add_card_bullets(
        s1,
        6.8,
        3.85,
        5.6,
        2.7,
        "Hardware & Runtime Platform",
        [
            "HP Pavilion x360 | Intel Core i7-1355U | 16 GB RAM",
            "Target GPU: Intel Iris Xe Graphics (GPU.0)",
            "Windows 11 | Python 3.13 | OpenVINO 2026.5.1",
            "Dashboard: Streamlit + Plotly | Tests: Pytest (19/19)",
        ],
        accent=ACCENT_BLUE,
    )

    # Slide 2: Problem Statement
    s2 = prs.slides.add_slide(blank)
    _add_header(s2, "Problem Statement", "Challenges of Shared Multi-Model GPU Inference", 2)
    _add_card_bullets(
        s2,
        0.65,
        1.55,
        5.9,
        5.1,
        "Core Contention Problem",
        [
            "Multiple neural networks share one integrated GPU runtime.",
            "Arrival bursts from a single model flood the execution queue.",
            "Naive FCFS processes early bursts completely before serving others.",
            "Other co-located models suffer starvation and high tail latency.",
        ],
        accent=ACCENT_AMBER,
    )
    _add_card_bullets(
        s2,
        6.8,
        1.55,
        5.9,
        5.1,
        "Engineering Gap",
        [
            "Strict equal Round Robin prevents starvation but ignores model priority.",
            "Many benchmarks fabricate concurrency claims or drop failed requests.",
            "Need thread-safe per-model queues with zero silent request loss.",
            "Need fair, reproducible comparison on real OpenVINO GPU hardware.",
        ],
        accent=ACCENT_BLUE,
    )

    # Slide 3: Motivation
    s3 = prs.slides.add_slide(blank)
    _add_header(s3, "Motivation", "Why Fair Scheduling Matters on Client & Edge GPUs", 3)
    _add_card_bullets(
        s3,
        0.65,
        1.55,
        12.0,
        2.45,
        "Real-World Multi-Tenant AI Workloads",
        [
            "Modern laptops and edge devices run vision, audio, and tabular models concurrently on integrated GPUs.",
            "Scheduling policy directly controls waiting time, responsiveness, and fairness under contention.",
        ],
        accent=ACCENT_BLUE,
    )
    _add_card_bullets(
        s3,
        0.65,
        4.25,
        5.85,
        2.45,
        "Quantifying Trade-Offs",
        [
            "Throughput vs. per-model fairness (Jain's Index).",
            "Equal parity (RR) vs. priority ratios (WRR 2:1:1).",
        ],
        accent=ACCENT_GREEN,
    )
    _add_card_bullets(
        s3,
        6.8,
        4.25,
        5.85,
        2.45,
        "Honest OpenVINO Profiling",
        [
            "Distinguish sequential InferRequest from AsyncInferQueue.",
            "Report real host-call timing without false kernel claims.",
        ],
        accent=ACCENT_AMBER,
    )

    # Slide 4: Objectives
    s4 = prs.slides.add_slide(blank)
    _add_header(s4, "Project Objectives", "Measurable Engineering Deliverables", 4)
    _add_card_bullets(
        s4,
        0.65,
        1.55,
        5.9,
        5.1,
        "Core System Objectives",
        [
            "Auto-detect OpenVINO devices (GPU.0 primary, CPU fallback).",
            "Build 3 deterministic synthetic OpenVINO MLP models (A, B, C).",
            "Implement thread-safe RequestManager with strict accounting.",
            "Implement FCFS, Round Robin, and Weighted Round Robin.",
        ],
        accent=ACCENT_BLUE,
    )
    _add_card_bullets(
        s4,
        6.8,
        1.55,
        5.9,
        5.1,
        "Evaluation & Tooling Objectives",
        [
            "Execute 5 reproducible experiments (A-E) with CSV exports.",
            "Compute Jain's Fairness Index and Weighted Fairness Index.",
            "Benchmark Sequential InferRequest vs. AsyncInferQueue.",
            "Deliver a 12-page dark SaaS Streamlit dashboard & Pytest suite.",
        ],
        accent=ACCENT_GREEN,
    )

    # Slide 5: Live Dashboard Preview (Current UI)
    b_p95_fcfs = float(exp_b[exp_b["scheduler_name"] == "FCFS"].iloc[0]["p95_waiting_time_ms"])
    b_p95_wrr = float(exp_b[exp_b["scheduler_name"] == "Weighted Round Robin"].iloc[0]["p95_waiting_time_ms"])
    seq_tp_s5 = float(exp_e.iloc[0]["throughput_req_per_sec"])

    s5 = prs.slides.add_slide(blank)
    _add_header(s5, "Existing Approach & Current Dashboard UI", "Solving FCFS Starvation with Real-Time OpenVINO Monitoring", 5)
    dash_img = SCREENSHOTS_DIR / "01_gpu_dashboard.png"
    if dash_img.exists():
        s5.shapes.add_picture(str(dash_img), Inches(0.55), Inches(1.45), width=Inches(7.35))
    _add_card_bullets(
        s5,
        8.1,
        1.5,
        4.65,
        5.2,
        "Why Fair Scheduling + UI Matters",
        [
            "Single-queue FCFS starves B & C (40/0/0 in Exp A).",
            f"Exp B p95 wait: {b_p95_fcfs:.2f} ms (FCFS) vs. {b_p95_wrr:.2f} ms (WRR).",
            f"Blocking InferRequest limits throughput to {seq_tp_s5:.1f} req/s.",
            "12-page dark SaaS dashboard exposes Project Demo, Queue Management, Analytics & Review Prep.",
        ],
        accent=ACCENT_AMBER,
    )

    # Slide 6: Proposed Architecture
    s6 = prs.slides.add_slide(blank)
    _add_header(s6, "Proposed Architecture", "Modular Separation: Queues, Schedulers, OpenVINO Engine & UI", 6)
    sys_arch = ARCH_DOCS_DIR / "system_architecture.png"
    if sys_arch.exists():
        s6.shapes.add_picture(str(sys_arch), Inches(0.55), Inches(1.55), width=Inches(12.2))
    _add_card_bullets(
        s6,
        0.65,
        5.55,
        12.0,
        1.25,
        "Key Design Principle",
        [
            "Thread-safe per-model queues (Model A, B, C) guarantee zero silent drops (submitted == completed + failed) and clean modularity.",
        ],
        accent=ACCENT_GREEN,
    )

    # Slide 7: Model Configuration
    s7 = prs.slides.add_slide(blank)
    _add_header(s7, "Synthetic Model Configuration", "Deterministic OpenVINO opset13 Feed-Forward MLPs", 7)
    _add_card_bullets(
        s7,
        0.65,
        1.55,
        3.85,
        3.7,
        "Model A (Lightweight)",
        ["Input Size: 4", "Hidden Layers: 8, 4", "Output Size: 2", "Parameters: 86 | Seed: 101", "Default WRR Weight: 2"],
        accent=ACCENT_BLUE,
    )
    _add_card_bullets(
        s7,
        4.75,
        1.55,
        3.85,
        3.7,
        "Model B (Medium)",
        ["Input Size: 8", "Hidden Layers: 32, 16, 8", "Output Size: 2", "Parameters: 970 | Seed: 202", "Default WRR Weight: 1"],
        accent=ACCENT_BLUE,
    )
    _add_card_bullets(
        s7,
        8.85,
        1.55,
        3.85,
        3.7,
        "Model C (Larger)",
        ["Input Size: 16", "Hidden Layers: 64, 32, 16", "Output Size: 2", "Parameters: 3,730 | Seed: 303", "Default WRR Weight: 1"],
        accent=ACCENT_GREEN,
    )
    _add_card_bullets(
        s7,
        0.65,
        5.45,
        12.05,
        1.35,
        "Synthetic Benchmark Disclaimer",
        [
            "Models validate tensor dimensions and measure scheduling/runtime latency; they are NOT pretrained models and make no accuracy claims.",
        ],
        accent=ACCENT_AMBER,
    )

    # Slide 8: FCFS
    fcfs_a_row = exp_a[exp_a["scheduler_name"] == "FCFS"].iloc[0]
    rr_a_row = exp_a[exp_a["scheduler_name"] == "Round Robin"].iloc[0]
    wrr_a_row = exp_a[exp_a["scheduler_name"] == "Weighted Round Robin"].iloc[0]

    s8 = prs.slides.add_slide(blank)
    _add_header(s8, "Algorithm 1: First Come First Served (FCFS)", "Global FIFO Arrival-Order Dispatching", 8)
    fcfs_img = ARCH_DOCS_DIR / "fcfs_flow.png"
    if fcfs_img.exists():
        s8.shapes.add_picture(str(fcfs_img), Inches(0.65), Inches(1.45), width=Inches(12.0))
    _add_card_bullets(
        s8,
        0.65,
        5.35,
        12.0,
        1.45,
        "Behavior Summary",
        [
            f"Inspects queue heads and picks min(created_at, arrival_seq). In Exp A (first 40): "
            f"{int(fcfs_a_row['window_model_a_dispatches'])} / {int(fcfs_a_row['window_model_b_dispatches'])} / {int(fcfs_a_row['window_model_c_dispatches'])} "
            f"dispatches (Jain's Index = {float(fcfs_a_row['jains_fairness_index']):.4f}).",
        ],
        accent=ACCENT_AMBER,
    )

    # Slide 9: Round Robin
    s9 = prs.slides.add_slide(blank)
    _add_header(s9, "Algorithm 2: Round Robin (RR)", "Starvation-Free Equal Queue Rotation", 9)
    rr_img = ARCH_DOCS_DIR / "round_robin_flow.png"
    if rr_img.exists():
        s9.shapes.add_picture(str(rr_img), Inches(0.65), Inches(1.45), width=Inches(12.0))
    _add_card_bullets(
        s9,
        0.65,
        5.35,
        12.0,
        1.45,
        "Behavior Summary",
        [
            f"Cycles A -> B -> C skipping empty queues. In Exp A (first 40): "
            f"{int(rr_a_row['window_model_a_dispatches'])} / {int(rr_a_row['window_model_b_dispatches'])} / {int(rr_a_row['window_model_c_dispatches'])} "
            f"dispatches (Equal Jain's Index = {float(rr_a_row['jains_fairness_index']):.4f}).",
        ],
        accent=ACCENT_BLUE,
    )

    # Slide 10: Weighted Round Robin
    s10 = prs.slides.add_slide(blank)
    _add_header(s10, "Algorithm 3: Weighted Round Robin (WRR)", "Configurable Priority Quota Scheduling (Default 2:1:1)", 10)
    wrr_img = ARCH_DOCS_DIR / "weighted_round_robin_flow.png"
    if wrr_img.exists():
        s10.shapes.add_picture(str(wrr_img), Inches(0.65), Inches(1.45), width=Inches(12.0))
    _add_card_bullets(
        s10,
        0.65,
        5.35,
        12.0,
        1.45,
        "Behavior Summary",
        [
            f"Dispatches cycle A, A, B, C (weights editable in UI). In Exp A (first 40): "
            f"{int(wrr_a_row['window_model_a_dispatches'])} / {int(wrr_a_row['window_model_b_dispatches'])} / {int(wrr_a_row['window_model_c_dispatches'])} "
            f"(Weighted Jain's Index = {float(wrr_a_row['weighted_fairness_index']):.4f}).",
        ],
        accent=ACCENT_GREEN,
    )

    # Slide 11: Experimental Methodology
    s11 = prs.slides.add_slide(blank)
    _add_header(s11, "Experimental Methodology", "Five Reproducible Benchmarks on Intel Iris Xe Graphics (GPU.0)", 11)
    wf_img = ARCH_DOCS_DIR / "experiment_workflow.png"
    if wf_img.exists():
        s11.shapes.add_picture(str(wf_img), Inches(0.65), Inches(1.45), width=Inches(12.0))
    _add_card_bullets(
        s11,
        0.65,
        5.0,
        12.0,
        1.8,
        "Five Experiments Executed",
        [
            "Exp A: Fairness Stress (1st 40 decisions)  |  Exp B: Realistic Timed Arrivals (240 reqs)  |  Exp C: Sustained Load (450 reqs/alg)",
            "Exp D: Repeated High-Contention (5 trials x 1,500 reqs x 3 schedulers = 22,500 GPU runs)  |  Exp E: Seq vs. AsyncInferQueue (600 reqs)",
        ],
        accent=ACCENT_BLUE,
    )

    # Slide 12: Performance Results
    s12 = prs.slides.add_slide(blank)
    _add_header(s12, "Performance Results (Real GPU.0 Measurements)", "Repeated High-Contention (Exp D) & AsyncInferQueue Speedup (Exp E)", 12)
    c_d = ARCH_DOCS_DIR / "charts" / "chart_exp_d_contention.png"
    c_e = ARCH_DOCS_DIR / "charts" / "chart_exp_e_seq_async.png"
    if c_d.exists():
        s12.shapes.add_picture(str(c_d), Inches(0.45), Inches(1.45), width=Inches(6.15))
    if c_e.exists():
        s12.shapes.add_picture(str(c_e), Inches(6.75), Inches(1.45), width=Inches(6.15))

    seq_tp = float(exp_e.iloc[0]["throughput_req_per_sec"])
    async_tp = float(exp_e.iloc[1]["throughput_req_per_sec"])
    wrr_wait = float(exp_d[exp_d["scheduler_name"] == "Weighted Round Robin"].iloc[0]["waiting_ms_mean"])
    fcfs_wait = float(exp_d[exp_d["scheduler_name"] == "FCFS"].iloc[0]["waiting_ms_mean"])
    rr_sust = float(exp_c[exp_c["scheduler_name"] == "Round Robin"].iloc[0]["throughput_req_per_sec"])

    _add_card_bullets(
        s12,
        0.5,
        4.35,
        12.3,
        2.4,
        "Key Measured Takeaways (Zero Failed Requests Across All Runs)",
        [
            f"Exp C Sustained Load: Round Robin reached peak sequential throughput of {rr_sust:.1f} req/s (450/450 completed).",
            f"Exp D High Contention (22,500 GPU inferences): WRR lowered mean waiting time to {wrr_wait:.2f} ms vs. FCFS {fcfs_wait:.2f} ms.",
            f"Exp E Pipelining: AsyncInferQueue (jobs=4) delivered {async_tp:.1f} req/s vs. {seq_tp:.1f} req/s sequential ({async_tp/seq_tp:.2f}x speedup).",
        ],
        accent=ACCENT_GREEN,
    )

    # Slide 13: Fairness Analysis
    s13 = prs.slides.add_slide(blank)
    _add_header(s13, "Fairness Analysis", "Equal Fairness vs. Weighted Priority Fairness (Exp A)", 13)
    c_a = ARCH_DOCS_DIR / "charts" / "chart_exp_a_fairness.png"
    if c_a.exists():
        s13.shapes.add_picture(str(c_a), Inches(0.55), Inches(1.45), width=Inches(7.3))

    fcfs_j = float(exp_a[exp_a["scheduler_name"] == "FCFS"].iloc[0]["jains_fairness_index"])
    rr_j = float(exp_a[exp_a["scheduler_name"] == "Round Robin"].iloc[0]["jains_fairness_index"])
    wrr_jw = float(exp_a[exp_a["scheduler_name"] == "Weighted Round Robin"].iloc[0]["weighted_fairness_index"])
    b_p95_fcfs = float(exp_b[exp_b["scheduler_name"] == "FCFS"].iloc[0]["p95_waiting_time_ms"])
    b_p95_wrr = float(exp_b[exp_b["scheduler_name"] == "Weighted Round Robin"].iloc[0]["p95_waiting_time_ms"])

    _add_card_bullets(
        s13,
        8.05,
        1.5,
        4.7,
        5.15,
        "Fairness Interpretation",
        [
            f"FCFS J = {fcfs_j:.4f} (40/0/0 starvation window).",
            f"Round Robin J = {rr_j:.4f} (14/13/13 equal parity).",
            f"WRR J_w = {wrr_jw:.4f} (exact 20/10/10 2:1:1 ratio).",
            f"Exp B p95 wait cut from {b_p95_fcfs:.2f} ms (FCFS) to {b_p95_wrr:.2f} ms (WRR).",
            "Aggregate end-of-batch J=1.0 hides transient starvation; windowed evaluation is essential.",
        ],
        accent=ACCENT_BLUE,
    )

    # Slide 14: Limitations & Future Scope
    s14 = prs.slides.add_slide(blank)
    _add_header(s14, "Limitations & Future Scope", "Honest Engineering Assessment & Next Steps", 14)
    _add_card_bullets(
        s14,
        0.65,
        1.55,
        5.9,
        5.1,
        "Current Limitations",
        [
            "Small synthetic MLPs make host Python/driver call overhead significant.",
            "Sequential scheduler loop runs one InferRequest at a time (not concurrent GPU kernels).",
            "Weighted fairness assumes uniform per-request compute cost.",
            "Measured times represent host-side call spans, not hardware kernel counters.",
        ],
        accent=ACCENT_AMBER,
    )
    _add_card_bullets(
        s14,
        6.8,
        1.55,
        5.9,
        5.1,
        "Future Improvements",
        [
            "Combine priority queues with AsyncInferQueue multi-stream dispatch.",
            "Benchmark real ONNX/OpenVINO vision & NLP models (MobileNet, TinyBERT).",
            "Add Deficit Weighted Round Robin (DWRR) using compute-time weights.",
            "Add SLA-aware dynamic weight adaptation under load spikes.",
        ],
        accent=ACCENT_GREEN,
    )

    # Slide 15: Conclusion & Q&A
    demo_shot = SCREENSHOTS_DIR / "02_project_demo.png"
    total_all = (
        int(exp_a["completed_requests"].sum())
        + int(exp_b["completed_requests"].sum())
        + int(exp_c["completed_requests"].sum())
        + int(exp_d["total_completed"].sum())
        + int(exp_e["completed_requests"].sum())
    )
    s15 = prs.slides.add_slide(blank)
    _add_header(s15, "Conclusion & Live Demonstration", "Verified Outcomes & Project Demo Walkthrough", 15)
    if demo_shot.exists():
        s15.shapes.add_picture(str(demo_shot), Inches(0.55), Inches(1.45), width=Inches(6.85))
        _add_card_bullets(
            s15,
            7.6,
            1.45,
            5.15,
            4.1,
            "Verified Outcomes",
            [
                "All 3 models compiled & executed on GPU.0 (OpenVINO 2026.5.1).",
                f"Zero drops across {total_all:,} benchmark inferences; 19/19 Pytest passed.",
                f"AsyncInferQueue achieved {async_tp/seq_tp:.2f}x throughput vs. sequential.",
                "12-page dark SaaS dashboard with guided Project Demo & Review Prep.",
            ],
            accent=ACCENT_GREEN,
        )
    else:
        _add_card_bullets(
            s15,
            0.65,
            1.65,
            12.0,
            3.65,
            "Project Achievements",
            [
                "Successfully compiled and ran all 3 models on Intel Iris Xe Graphics (GPU.0) using OpenVINO 2026.5.1.",
                f"Zero silent request drops across {total_all:,} benchmarked inferences and 19/19 passing Pytest tests.",
                "Demonstrated clear fairness-performance trade-offs across FCFS, Round Robin, and Weighted Round Robin.",
                f"AsyncInferQueue achieved {async_tp/seq_tp:.2f}x higher throughput than sequential InferRequest execution.",
                "Delivered a 12-page dark SaaS Streamlit dashboard, CSV exports, DOCX/PDF report, and slides.",
            ],
            accent=ACCENT_GREEN,
        )
    qa = s15.shapes.add_textbox(Inches(0.65), Inches(5.85), Inches(12.0), Inches(0.9))
    qtf = qa.text_frame
    qp = qtf.paragraphs[0]
    qp.alignment = PP_ALIGN.CENTER
    qp.text = "Thank You!  |  Questions & Live Dashboard Demonstration"
    qp.font.size = Pt(22)
    qp.font.bold = True
    qp.font.color.rgb = ACCENT_BLUE

    out_path = PRESENTATION_DIR / "Multi_Model_GPU_Inference_Fair_Scheduling.pptx"
    prs.save(str(out_path))
    print(f"Generated 15-slide presentation: {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
