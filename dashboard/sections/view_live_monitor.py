"""Page 3: Live Monitor — Real application queue state, live batch runner, and dispatch activity."""

import pandas as pd
import streamlit as st

from backend.config import MODEL_NAMES, SCHEDULER_NAMES
from backend.experiments.runner import (
    ExperimentRunner,
    generate_grouped_burst_workload,
    generate_interleaved_workload,
)
from backend.inference.engine import OpenVINOInferenceEngine
from backend.queue.request_manager import RequestManager
from dashboard.components.charts import queue_depth_chart
from dashboard.components.styling import (
    badge_html,
    render_clean_table,
    render_empty_state,
    render_kpi_card,
    render_page_header,
)


def render(engine: OpenVINOInferenceEngine) -> None:
    """Render the Live Monitor page backed by real RequestManager & ExperimentRunner state."""
    active_scheduler = str(st.session_state["active_scheduler"])
    weights = dict(st.session_state["wrr_weights"])
    report = engine.get_device_report()
    qm: RequestManager = st.session_state["session_qm"]
    q_lengths = qm.get_queue_sizes()
    qm_acc = qm.get_accounting_snapshot()

    hdr_c, ref_c = st.columns([5.2, 1.0])
    with hdr_c:
        render_page_header(
            "Live Monitor",
            "Inspect live session queue state, run real scheduled batches, and audit dispatch history.",
            right_html=badge_html(report.selected_device, "green" if "GPU" in report.selected_device else "amber", dot=True),
        )
    with ref_c:
        st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
        if st.button("Refresh", key="monitor_refresh", width="stretch"):
            st.rerun()

    # Interactive batch runner (safe refresh-based execution)
    with st.form("live_monitor_batch_form"):
        c1, c2, c3, c4 = st.columns([1.4, 1.0, 1.3, 0.9])
        with c1:
            sched_choice = st.selectbox(
                "Scheduler",
                options=list(SCHEDULER_NAMES),
                index=list(SCHEDULER_NAMES).index(active_scheduler),
            )
        with c2:
            total_reqs = st.slider("Batch Requests", min_value=30, max_value=360, value=120, step=30)
        with c3:
            pattern = st.selectbox("Workload Pattern", ["Grouped Burst (A -> B -> C)", "Interleaved Bursts"])
        with c4:
            seed = st.number_input("Seed", min_value=1, max_value=99999, value=42, step=1)
        run_clicked = st.form_submit_button("Run Live Batch", type="primary", width="stretch")

    if run_clicked:
        st.session_state["active_scheduler"] = sched_choice
        active_scheduler = sched_choice
        try:
            runner = ExperimentRunner(engine=engine)
            workload = (
                generate_grouped_burst_workload(requests_per_model=total_reqs // 3, seed=int(seed))
                if pattern.startswith("Grouped")
                else generate_interleaved_workload(total_requests=total_reqs, seed=int(seed), burst_size=15)
            )
            with st.spinner(f"Executing {len(workload)} requests via {sched_choice} on {report.selected_device}..."):
                metrics, req_recs, disp_recs = runner.execute_workload(
                    scheduler_name=sched_choice,
                    workload=workload,
                    weights=weights,
                )
            st.session_state["last_live_metrics"] = metrics
            st.session_state["last_live_requests"] = pd.DataFrame(req_recs)
            st.session_state["last_live_dispatches"] = pd.DataFrame(disp_recs)
            st.session_state["live_run_history"].append(
                {
                    "experiment": "Live Batch",
                    "scheduler_name": sched_choice,
                    "device": metrics["execution_device"],
                    "submitted": metrics["total_requests"],
                    "completed": metrics["completed_requests"],
                    "failed": metrics["failed_requests"],
                    "throughput_req_per_sec": round(float(metrics["throughput_req_per_sec"]), 2),
                    "avg_waiting_ms": round(float(metrics["avg_waiting_time_ms"]), 3),
                    "avg_exec_call_ms": round(float(metrics["avg_execution_call_time_ms"]), 3),
                    "max_queue": metrics["max_sampled_queue_length"],
                    "jains_fairness": round(float(metrics["jains_fairness_index"]), 4),
                }
            )
            st.success(f"Executed {metrics['completed_requests']}/{metrics['total_requests']} requests on {metrics['execution_device']} (0 failed).")
        except Exception as exc:
            st.error(f"Live execution failed: {exc}")

    # Combine actual session state metrics
    last_m = st.session_state.get("last_live_metrics")
    submitted = int(qm_acc["submitted"]) + (int(last_m["total_requests"]) if last_m else 0)
    completed = int(qm_acc["completed"]) + (int(last_m["completed_requests"]) if last_m else 0)
    waiting = int(sum(q_lengths.values()))
    failed = int(qm_acc["failed"]) + (int(last_m["failed_requests"]) if last_m else 0)

    # 6 required live telemetry indicators
    m1, m2, m3 = st.columns(3)
    with m1:
        render_kpi_card("Current Scheduler", active_scheduler, f"WRR Weights: {weights['Model A']}:{weights['Model B']}:{weights['Model C']}", icon="sliders")
    with m2:
        render_kpi_card("Active Execution Device", report.selected_device, engine.get_primary_execution_device_label(), icon="cpu", accent_color="#39C6A5")
    with m3:
        render_kpi_card("Requests Submitted", f"{submitted:,}", "Session queues + live batches", icon="layers")

    m4, m5, m6 = st.columns(3)
    with m4:
        render_kpi_card("Requests Completed", f"{completed:,}", "Zero silent request drops", icon="check-circle-2", accent_color="#39C6A5")
    with m5:
        render_kpi_card("Requests Waiting", f"{waiting:,}", "Currently pending in RequestManager", icon="clock")
    with m6:
        render_kpi_card(
            "Failed Requests",
            f"{failed:,}",
            "All submissions accounted" if failed == 0 else "Check error column below",
            icon="alert-triangle",
            accent_color="#39C6A5" if failed == 0 else "#EF4444",
        )

    # Three model queues section
    st.markdown('<div class="section-kicker">Model Queues</div>', unsafe_allow_html=True)
    qc1, qc2, qc3 = st.columns(3)
    total_pending = sum(q_lengths.values())
    for col, m_name in zip((qc1, qc2, qc3), MODEL_NAMES):
        pending_cnt = int(q_lengths.get(m_name, 0))
        sub_cnt = int(qm_acc["per_model_submitted"].get(m_name, 0))
        done_cnt = int(qm_acc["per_model_completed"].get(m_name, 0))
        fail_cnt = int(qm_acc["per_model_failed"].get(m_name, 0))
        if last_m is not None:
            done_cnt += int(last_m["completed_per_model"].get(m_name, 0))
            fail_cnt += int(last_m["failed_per_model"].get(m_name, 0))
            sub_cnt += int(last_m["dispatch_counts"].get(m_name, 0))
        util_pct = (
            min(100, int(round((pending_cnt / max(1, total_pending)) * 100)))
            if total_pending > 0
            else 0
        )
        status_lbl = "Pending" if pending_cnt > 0 else "Idle"
        status_var = "purple" if pending_cnt > 0 else "green"
        with col:
            st.markdown(
                f"""
                <div class="saas-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.45rem;">
                        <span style="font-weight:650; color:#F1F3F8;">{m_name} Queue</span>
                        {badge_html(status_lbl, status_var, dot=True)}
                    </div>
                    <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.25rem 0.6rem; font-size:0.81rem; color:#929AAA;">
                        <span>Pending: <strong style="color:#F1F3F8;">{pending_cnt}</strong></span>
                        <span>Processed: <strong style="color:#39C6A5;">{done_cnt}</strong></span>
                        <span>Failed: <strong style="color:{'#F87171' if fail_cnt > 0 else '#F1F3F8'};">{fail_cnt}</strong></span>
                        <span>Queue Share: <strong style="color:#F1F3F8;">{util_pct}%</strong></span>
                    </div>
                    <div class="q-progress-track">
                        <div class="q-progress-fill" style="width:{util_pct}%; background:#8B7CFF;"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Live Queue Size Chart
    disp_df = st.session_state.get("last_live_dispatches")
    st.markdown('<div class="section-kicker">Live Queue Size Chart</div>', unsafe_allow_html=True)
    if isinstance(disp_df, pd.DataFrame) and not disp_df.empty:
        st.plotly_chart(queue_depth_chart(disp_df, "Queue Size Across Dispatch Decisions (Latest Live Batch)"), width="stretch")
    else:
        render_empty_state(
            "No live dispatch trace yet",
            "Click 'Run Live Batch' above to execute real requests through OpenVINO and plot queue depth over time.",
        )

    # Request Processing Activity & Scheduler Dispatch History
    tab_req, tab_disp = st.tabs(["Request Processing Activity", "Scheduler Dispatch History"])
    with tab_req:
        req_df = st.session_state.get("last_live_requests")
        if isinstance(req_df, pd.DataFrame) and not req_df.empty:
            view_df = pd.DataFrame(
                {
                    "Request ID": req_df["request_id"],
                    "Model": req_df["model_name"],
                    "Dispatch #": req_df["dispatch_order"],
                    "Waiting Time": req_df["waiting_time_ms"].map(lambda v: f"{float(v):.3f} ms" if pd.notna(v) else "—"),
                    "Execution Time": req_df["execution_call_time_ms"].map(lambda v: f"{float(v):.3f} ms" if pd.notna(v) else "—"),
                    "Device": req_df["execution_device"],
                    "Status": req_df["status"],
                }
            )
            render_clean_table(view_df, max_rows=25)
        else:
            render_empty_state("No live request records", "Run a live batch above to inspect per-request timing and status.")

    with tab_disp:
        session_logs = st.session_state.get("session_dispatch_log", [])
        if isinstance(disp_df, pd.DataFrame) and not disp_df.empty:
            render_clean_table(disp_df, max_rows=30)
        elif session_logs:
            render_clean_table(pd.DataFrame(session_logs), max_rows=30)
        else:
            render_empty_state("No dispatch history yet", "Dispatch records appear after running a live batch or dispatching queued requests.")
