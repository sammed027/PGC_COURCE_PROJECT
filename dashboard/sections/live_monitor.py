"""Section 3: Live Request Monitor — Queue tracking and interactive live OpenVINO batch execution."""

import numpy as np
import pandas as pd
import streamlit as st

from backend.config import MODEL_NAMES
from backend.experiments.runner import (
    ExperimentRunner,
    generate_grouped_burst_workload,
    generate_interleaved_workload,
)
from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.charts import bar_comparison_chart, grouped_dispatch_chart
from dashboard.components.styling import (
    render_info_panel,
    render_kpi_card,
    render_section_header,
)


def render(engine: OpenVINOInferenceEngine) -> None:
    render_section_header(
        "Live Request Monitor",
        "Inspect active queue behavior, execute a live scheduled batch on OpenVINO, and verify zero request loss",
    )

    active_scheduler = st.session_state["active_scheduler"]
    weights = st.session_state["wrr_weights"]

    with st.form("live_batch_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            sched_choice = st.selectbox(
                "Scheduling Algorithm",
                ["FCFS", "Round Robin", "Weighted Round Robin"],
                index=["FCFS", "Round Robin", "Weighted Round Robin"].index(active_scheduler),
            )
        with c2:
            total_reqs = st.slider("Total Requests", min_value=30, max_value=600, value=120, step=30)
        with c3:
            pattern = st.selectbox("Arrival Pattern", ["Grouped Burst (A->B->C)", "Interleaved Bursts"])
        with c4:
            seed = st.number_input("Seed", min_value=1, max_value=99999, value=42)
        run_live = st.form_submit_button("Execute Live Scheduled Batch", type="primary")

    if run_live:
        st.session_state["active_scheduler"] = sched_choice
        runner = ExperimentRunner(engine=engine)
        if pattern.startswith("Grouped"):
            workload = generate_grouped_burst_workload(requests_per_model=total_reqs // 3, seed=int(seed))
        else:
            workload = generate_interleaved_workload(total_requests=total_reqs, seed=int(seed), burst_size=15)

        with st.spinner(f"Running {len(workload)} requests via {sched_choice} on {engine.selected_device}..."):
            metrics, req_recs, _ = runner.execute_workload(
                scheduler_name=sched_choice,
                workload=workload,
                weights=weights,
            )
        st.session_state["last_live_metrics"] = metrics
        st.session_state["last_live_requests"] = pd.DataFrame(req_recs)
        st.session_state["live_run_history"].append(
            {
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

    last_m = st.session_state.get("last_live_metrics")
    if last_m is None:
        render_info_panel(
            "No live batch has been executed in this session yet. Click <strong>Execute Live Scheduled Batch</strong> "
            "above to submit real requests through the thread-safe per-model queues and observe live OpenVINO execution metrics."
        )
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Queue Sizes (A / B / C)", "0 / 0 / 0", "Idle")
        with c2:
            render_kpi_card("Submitted / Completed", "0 / 0", "Awaiting batch")
        with c3:
            render_kpi_card("Failed Requests", "0", "Zero silent drops")
        with c4:
            render_kpi_card("Current Scheduler", st.session_state["active_scheduler"], engine.selected_device)
        return

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card(
            "Submitted / Completed",
            f"{last_m['total_requests']} / {last_m['completed_requests']}",
            f"Accounting Valid: {last_m['accounting_valid']}",
        )
    with k2:
        render_kpi_card("Failed Requests", str(last_m["failed_requests"]), "Post-run Queue: 0 / 0 / 0")
    with k3:
        render_kpi_card(
            "Throughput",
            f"{last_m['throughput_req_per_sec']:.1f} req/s",
            f"Max Queue: {last_m['max_sampled_queue_length']}",
        )
    with k4:
        render_kpi_card(
            "Avg Wait / Exec Call",
            f"{last_m['avg_waiting_time_ms']:.2f} ms",
            f"Exec Call: {last_m['avg_execution_call_time_ms']:.3f} ms",
        )
    with k5:
        render_kpi_card(
            "Jain's Fairness",
            f"{last_m['jains_fairness_index']:.4f}",
            f"Weighted: {last_m['weighted_fairness_index']:.4f}",
        )

    disp_rows = [
        {
            "scheduler_name": last_m["scheduler_name"],
            "model_name": m,
            "dispatches": last_m["dispatch_counts"][m],
        }
        for m in MODEL_NAMES
    ]
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(
            grouped_dispatch_chart(pd.DataFrame(disp_rows), "Live Run Dispatches per Model"),
            use_container_width=True,
        )
    with col_b:
        hist_df = pd.DataFrame(st.session_state["live_run_history"])
        if not hist_df.empty:
            st.plotly_chart(
                bar_comparison_chart(
                    hist_df,
                    x="scheduler_name",
                    y="throughput_req_per_sec",
                    title="Session Live Run Throughput History",
                    y_label="Throughput (req/s)",
                ),
                use_container_width=True,
            )

    req_df: pd.DataFrame = st.session_state["last_live_requests"]
    st.subheader("Recent Request Execution Records (First 25)")
    st.dataframe(
        req_df[
            [
                "request_id",
                "model_name",
                "dispatch_order",
                "status",
                "execution_device",
                "waiting_time_ms",
                "execution_call_time_ms",
                "output_shape",
            ]
        ].head(25),
        use_container_width=True,
        hide_index=True,
    )
