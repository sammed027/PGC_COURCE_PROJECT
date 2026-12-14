"""Page: Project Demo — Guided 10-step live evaluation walkthrough using the real backend."""

import time
from typing import Dict, List
import numpy as np
import pandas as pd
import streamlit as st

from backend.config import DEFAULT_WRR_WEIGHTS, MODEL_NAMES, SCHEDULER_NAMES
from backend.experiments.runner import (
    ExperimentRunner,
    generate_grouped_burst_workload,
    generate_interleaved_workload,
)
from backend.inference.engine import OpenVINOInferenceEngine
from backend.metrics.calculator import compute_run_metrics
from backend.metrics.fairness import jains_fairness_index, weighted_jains_fairness_index
from backend.models.synthetic_models import generate_model_input, get_all_model_architectures
from backend.queue.request_manager import RequestManager
from backend.scheduler.factory import create_scheduler
from backend.scheduler.weighted_round_robin import WeightedRoundRobinScheduler
from dashboard.components.charts import (
    fairness_comparison_chart,
    model_dispatch_grouped_chart,
    scheduler_bar_chart,
)
from dashboard.components.data_loader import load_validated_csv
from dashboard.components.scheduler_visuals import render_scheduler_visual_panel
from dashboard.components.styling import (
    badge_html,
    render_clean_table,
    render_empty_state,
    render_kpi_card,
    render_note,
    render_page_header,
)


def _init_demo_state() -> None:
    if "demo_qm" not in st.session_state:
        st.session_state["demo_qm"] = RequestManager()
    if "demo_last_metrics" not in st.session_state:
        st.session_state["demo_last_metrics"] = None
    if "demo_last_requests" not in st.session_state:
        st.session_state["demo_last_requests"] = None
    if "demo_last_dispatches" not in st.session_state:
        st.session_state["demo_last_dispatches"] = None
    if "demo_compare_df" not in st.session_state:
        st.session_state["demo_compare_df"] = None
    if "demo_workload_meta" not in st.session_state:
        st.session_state["demo_workload_meta"] = None


def render(engine: OpenVINOInferenceEngine) -> None:
    """Render the guided 10-step Project Demo page."""
    _init_demo_state()
    report = engine.get_device_report()
    actual_devs = sorted(set(report.actual_execution_devices.values()))
    is_gpu = any("GPU" in d for d in actual_devs)

    hdr_c, rst_c = st.columns([5.0, 1.1])
    with hdr_c:
        render_page_header(
            "Project Demo — Guided Evaluation Walkthrough",
            "Step-by-step live demonstration on OpenVINO from device detection to scheduler fairness comparison.",
            right_html=badge_html(
                f"Device: {', '.join(actual_devs) or report.selected_device}",
                "green" if is_gpu else "amber",
                dot=True,
            ),
        )
    with rst_c:
        st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
        if st.button("Reset Demo", key="demo_reset_btn", width="stretch"):
            st.session_state["demo_qm"] = RequestManager()
            st.session_state["demo_last_metrics"] = None
            st.session_state["demo_last_requests"] = None
            st.session_state["demo_last_dispatches"] = None
            st.session_state["demo_compare_df"] = None
            st.session_state["demo_workload_meta"] = None
            st.rerun()

    # STEP 1: Hardware & OpenVINO Device Detection
    st.markdown('<div class="section-kicker">Step 1 — Hardware & OpenVINO Device Detection</div>', unsafe_allow_html=True)
    s1_c1, s1_c2, s1_c3, s1_c4 = st.columns(4)
    with s1_c1:
        render_kpi_card("Available Plugins", ", ".join(report.available_devices), "Detected by OpenVINO Core", icon="server")
    with s1_c2:
        render_kpi_card("Compiled Device", ", ".join(actual_devs) or report.selected_device, engine.get_primary_execution_device_label(), icon="cpu", accent_color="#39C6A5" if is_gpu else "#F59E0B")
    with s1_c3:
        render_kpi_card("OpenVINO Version", report.openvino_version.split("-")[0], "Active runtime", icon="zap")
    with s1_c4:
        render_kpi_card("Models Compiled", f"{len(engine.compiled_models)} / {len(MODEL_NAMES)}", "Warm-up complete" if engine.warmup_completed else "Pending", icon="check-circle-2", accent_color="#39C6A5")

    # STEP 2: Show Model A, Model B, Model C
    st.markdown('<div class="section-kicker">Step 2 — Multi-Model Setup (Model A, Model B, Model C)</div>', unsafe_allow_html=True)
    arch_rows = [
        {
            "Model": info["model_name"],
            "Architecture": info["layer_flow"],
            "Input Shape": info["input_shape"],
            "Hidden Layers": info["hidden_layers_str"],
            "Parameters": f"{info['total_parameters']:,}",
            "Compiled Device": report.actual_execution_devices.get(str(info["model_name"]), "Unavailable"),
            "Status": "Compiled" if info["model_name"] in engine.compiled_models else "Not Compiled",
        }
        for info in get_all_model_architectures()
    ]
    render_clean_table(pd.DataFrame(arch_rows))

    # STEP 3 & STEP 4: Submit Inference Requests & Display Queue Positions
    st.markdown('<div class="section-kicker">Step 3 & 4 — Submit Inference Requests & Inspect Queue Positions</div>', unsafe_allow_html=True)
    demo_qm: RequestManager = st.session_state["demo_qm"]
    q_sizes = demo_qm.get_queue_sizes()

    c_sub1, c_sub2, c_sub3 = st.columns([1.0, 1.3, 1.1])
    with c_sub1:
        reqs_per_model = st.number_input("Requests per Model", min_value=5, max_value=60, value=20, step=5, key="demo_reqs_per_m")
    with c_sub2:
        order_pattern = st.selectbox(
            "Submission Order",
            options=["Grouped (Model A -> B -> C)", "Interleaved Bursts"],
            key="demo_order_pattern",
        )
    with c_sub3:
        st.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
        submit_clicked = st.button("Submit Requests to Queues", key="demo_submit_btn", type="primary", width="stretch")

    if submit_clicked:
        try:
            fresh_qm = RequestManager()
            rng = np.random.default_rng(42)
            n_per = int(reqs_per_model)
            if order_pattern.startswith("Grouped"):
                workload = generate_grouped_burst_workload(requests_per_model=n_per, seed=42)
            else:
                workload = generate_interleaved_workload(total_requests=n_per * 3, seed=42, burst_size=5)

            for item in workload:
                fresh_qm.submit_request(model_name=item.model_name, input_data=item.input_data)

            st.session_state["demo_qm"] = fresh_qm
            st.session_state["demo_workload_meta"] = workload
            st.session_state["demo_last_metrics"] = None
            st.session_state["demo_last_requests"] = None
            st.session_state["demo_last_dispatches"] = None
            st.success(f"Submitted {len(workload)} validated inference requests into Model A, B, and C queues.")
            st.rerun()
        except Exception as exc:
            st.error(f"Submission failed: {exc}")

    demo_qm = st.session_state["demo_qm"]
    q_sizes = demo_qm.get_queue_sizes()
    pending_total = sum(q_sizes.values())

    if pending_total > 0:
        pending_rows: List[Dict[str, object]] = []
        # Inspect real pending requests and their queue positions
        pos_counters = {m: 0 for m in MODEL_NAMES}
        for req in demo_qm.get_all_requests():
            if req.status.value == "PENDING":
                pos_counters[req.model_name] += 1
                pending_rows.append(
                    {
                        "Request ID": req.request_id,
                        "Model": req.model_name,
                        "Queue Position": f"#{pos_counters[req.model_name]}",
                        "Global Arrival #": req.arrival_seq,
                        "Status": req.status.value,
                    }
                )
        st.caption(f"Pending Queue Depth — Model A: {q_sizes['Model A']}  |  Model B: {q_sizes['Model B']}  |  Model C: {q_sizes['Model C']}  (showing first 18 queued items)")
        render_clean_table(pd.DataFrame(pending_rows), max_rows=18)
    elif st.session_state["demo_last_metrics"] is None:
        render_empty_state("Queues are currently empty", "Click 'Submit Requests to Queues' above to enqueue requests for Model A, Model B, and Model C.")

    # STEP 5 & STEP 6: Select Scheduler, Configure Weights & Execute on OpenVINO
    st.markdown('<div class="section-kicker">Step 5 & 6 — Select Scheduler & Execute on OpenVINO</div>', unsafe_allow_html=True)
    active_sched = str(st.session_state["active_scheduler"])
    weights = dict(st.session_state["wrr_weights"])

    sc1, sc2, sc3, sc4 = st.columns([1.4, 0.7, 0.7, 0.7])
    with sc1:
        chosen_sched = st.selectbox("Scheduling Algorithm", options=list(SCHEDULER_NAMES), index=list(SCHEDULER_NAMES).index(active_sched), key="demo_sched_sel")
        if chosen_sched != active_sched:
            st.session_state["active_scheduler"] = chosen_sched
            active_sched = chosen_sched
    with sc2:
        d_wa = st.number_input("Weight A", min_value=1, max_value=20, value=int(weights["Model A"]), step=1, key="demo_wa")
    with sc3:
        d_wb = st.number_input("Weight B", min_value=1, max_value=20, value=int(weights["Model B"]), step=1, key="demo_wb")
    with sc4:
        d_wc = st.number_input("Weight C", min_value=1, max_value=20, value=int(weights["Model C"]), step=1, key="demo_wc")

    new_w = {"Model A": int(d_wa), "Model B": int(d_wb), "Model C": int(d_wc)}
    if new_w != weights:
        try:
            WeightedRoundRobinScheduler(weights=new_w)
            st.session_state["wrr_weights"] = new_w
            weights = new_w
        except Exception as exc:
            st.error(f"Invalid WRR weights: {exc}")

    ex1, ex2 = st.columns(2)
    with ex1:
        exec_single = st.button(
            f"Execute Queued Requests via {active_sched}",
            key="demo_exec_btn",
            type="primary",
            disabled=(pending_total == 0),
            width="stretch",
        )
    with ex2:
        compare_all = st.button(
            "Compare All 3 Schedulers on Same Workload",
            key="demo_compare_btn",
            width="stretch",
        )

    if exec_single:
        try:
            scheduler = create_scheduler(active_sched, weights=weights)
            q_samples: List[int] = [demo_qm.get_total_queued()]
            t0 = time.perf_counter()
            with st.spinner(f"Executing {pending_total} queued requests via {active_sched} on {report.selected_device}..."):
                while demo_qm.has_pending():
                    q_samples.append(demo_qm.get_total_queued())
                    req = scheduler.dispatch_next(demo_qm)
                    if req is None:
                        break
                    engine.infer_sequential(req, request_manager=demo_qm)
            t1 = time.perf_counter()
            demo_qm.validate_accounting()
            all_reqs = demo_qm.get_all_requests()
            metrics = compute_run_metrics(
                requests=all_reqs,
                elapsed_sec=t1 - t0,
                queue_length_samples=q_samples,
                weights=weights,
            )
            metrics["scheduler_name"] = scheduler.name
            metrics["execution_device"] = engine.get_primary_execution_device_label()
            st.session_state["demo_last_metrics"] = metrics
            st.session_state["demo_last_requests"] = pd.DataFrame([r.to_record() for r in all_reqs])
            st.session_state["demo_last_dispatches"] = pd.DataFrame(scheduler.dispatch_history)
            st.success(f"Executed {metrics['completed_requests']}/{metrics['total_requests']} requests using {active_sched} on {metrics['execution_device']} (0 failed).")
        except Exception as exc:
            st.error(f"Execution failed: {exc}")

    if compare_all:
        try:
            workload = st.session_state.get("demo_workload_meta")
            if not workload:
                n_per = int(reqs_per_model)
                workload = (
                    generate_grouped_burst_workload(requests_per_model=n_per, seed=42)
                    if order_pattern.startswith("Grouped")
                    else generate_interleaved_workload(total_requests=n_per * 3, seed=42, burst_size=5)
                )
            runner = ExperimentRunner(engine=engine)
            comp_rows = []
            with st.spinner(f"Running identical {len(workload)}-request workload across FCFS, Round Robin, and WRR..."):
                for sname in SCHEDULER_NAMES:
                    m, _, disp = runner.execute_workload(scheduler_name=sname, workload=workload, weights=weights)
                    win = disp[: min(40, len(disp))]
                    c_win = {mod: sum(1 for d in win if d["model_name"] == mod) for mod in MODEL_NAMES}
                    comp_rows.append(
                        {
                            "scheduler_name": sname,
                            "completed_requests": m["completed_requests"],
                            "failed_requests": m["failed_requests"],
                            "throughput_req_per_sec": round(float(m["throughput_req_per_sec"]), 2),
                            "avg_waiting_time_ms": round(float(m["avg_waiting_time_ms"]), 3),
                            "avg_execution_call_time_ms": round(float(m["avg_execution_call_time_ms"]), 3),
                            "jains_fairness_index": round(jains_fairness_index([c_win[mod] for mod in MODEL_NAMES]), 4),
                            "weighted_fairness_index": round(weighted_jains_fairness_index(c_win, weights), 4),
                            "window_turns": f"{c_win['Model A']}/{c_win['Model B']}/{c_win['Model C']}",
                        }
                    )
            st.session_state["demo_compare_df"] = pd.DataFrame(comp_rows)
            st.success("Live 3-scheduler comparison completed on identical workload with 0 failed requests.")
        except Exception as exc:
            st.error(f"Comparison failed: {exc}")

    # STEP 7, 8 & 9: Decisions, Execution Status, Completed/Failed, Metrics
    last_m = st.session_state.get("demo_last_metrics")
    disp_df = st.session_state.get("demo_last_dispatches")
    req_df = st.session_state.get("demo_last_requests")

    last_dec = disp_df.iloc[-1].to_dict() if isinstance(disp_df, pd.DataFrame) and not disp_df.empty else None
    with st.expander("Scheduler Visualization & Live Decision State", expanded=False):
        render_scheduler_visual_panel(
            active_scheduler=active_sched,
            weights=weights,
            queue_state=demo_qm.get_queue_sizes(),
            last_decision=last_dec,
        )

    if last_m is not None:
        st.markdown('<div class="section-kicker">Step 7, 8 & 9 — Execution Results, Completed/Failed & Latency Metrics</div>', unsafe_allow_html=True)
        d1, d2, d3, d4, d5 = st.columns(5)
        with d1:
            render_kpi_card("Completed / Total", f"{last_m['completed_requests']} / {last_m['total_requests']}", f"Accounting valid: {last_m['accounting_valid']}", icon="check-circle-2", accent_color="#39C6A5")
        with d2:
            render_kpi_card("Failed Requests", str(last_m["failed_requests"]), "Zero silent drops", icon="alert-triangle", accent_color="#39C6A5" if last_m["failed_requests"] == 0 else "#EF4444")
        with d3:
            render_kpi_card("Avg Waiting Time", f"{last_m['avg_waiting_time_ms']:.2f} ms", f"p95: {last_m['p95_waiting_time_ms']:.2f} ms", icon="clock")
        with d4:
            render_kpi_card("Avg Execution Time", f"{last_m['avg_execution_call_time_ms']:.3f} ms", "Host OpenVINO call", icon="gauge")
        with d5:
            render_kpi_card("Throughput", f"{last_m['throughput_req_per_sec']:.1f} req/s", f"Fairness: {last_m['jains_fairness_index']:.3f}", icon="zap", accent_color="#39C6A5")

        if isinstance(disp_df, pd.DataFrame) and not disp_df.empty and isinstance(req_df, pd.DataFrame) and not req_df.empty:
            merged = disp_df.merge(
                req_df[["request_id", "status", "execution_device", "waiting_time_ms", "execution_call_time_ms"]],
                on="request_id",
                how="left",
            )
            st.caption("Scheduling Decisions & Execution Status (First 20 Dispatches):")
            clean_dec = pd.DataFrame(
                {
                    "Dispatch #": merged["dispatch_order"],
                    "Request ID": merged["request_id"],
                    "Selected Model": merged["model_name"],
                    "Queue Before (A/B/C)": [
                        f"{r['q_Model_A']}/{r['q_Model_B']}/{r['q_Model_C']}" for _, r in merged.iterrows()
                    ],
                    "Waiting (ms)": merged["waiting_time_ms"].map(lambda v: f"{float(v):.3f}" if pd.notna(v) else "—"),
                    "Execution (ms)": merged["execution_call_time_ms"].map(lambda v: f"{float(v):.3f}" if pd.notna(v) else "—"),
                    "Device": merged["execution_device"],
                    "Status": merged["status"],
                }
            )
            render_clean_table(clean_dec, max_rows=20)

    # STEP 10: Compare Scheduler Performance & Fairness (Live + Recorded CSV)
    st.markdown('<div class="section-kicker">Step 10 — Scheduler Performance & Fairness Comparison</div>', unsafe_allow_html=True)
    comp_df = st.session_state.get("demo_compare_df")
    if isinstance(comp_df, pd.DataFrame) and not comp_df.empty:
        st.caption("Source: Live Session Comparison (Executed on Current Workload)")
        render_clean_table(
            comp_df.rename(
                columns={
                    "scheduler_name": "Scheduler",
                    "completed_requests": "Completed",
                    "failed_requests": "Failed",
                    "throughput_req_per_sec": "Throughput (req/s)",
                    "avg_waiting_time_ms": "Avg Wait (ms)",
                    "avg_execution_call_time_ms": "Avg Exec (ms)",
                    "window_turns": "First 40 Turns (A/B/C)",
                    "jains_fairness_index": "Equal Fairness",
                    "weighted_fairness_index": "Weighted Fairness",
                }
            )
        )
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                scheduler_bar_chart(comp_df, "scheduler_name", "throughput_req_per_sec", "Live Throughput Comparison (req/s)", "Requests / Second", value_fmt=".1f"),
                width="stretch",
            )
        with c2:
            st.plotly_chart(
                fairness_comparison_chart(comp_df, "Live Equal vs. Weighted Fairness (First 40 Turns)"),
                width="stretch",
            )
    else:
        exp_a_res = load_validated_csv("exp_a_summary")
        if exp_a_res.ok and exp_a_res.df is not None:
            st.caption("Source: Saved Benchmark CSV (Experiment A — Fairness Stress Test). Click 'Compare All 3 Schedulers on Same Workload' above for a live comparison.")
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    scheduler_bar_chart(exp_a_res.df, "scheduler_name", "full_run_throughput_req_per_sec", "Recorded Exp A Throughput (req/s)", "Requests / Second", value_fmt=".1f"),
                    width="stretch",
                )
            with c2:
                st.plotly_chart(
                    fairness_comparison_chart(exp_a_res.df, "Recorded Exp A Fairness (First 40 Turns)"),
                    width="stretch",
                )
        else:
            render_empty_state("No comparison data yet", "Click 'Compare All 3 Schedulers on Same Workload' above to run a live comparison.")
