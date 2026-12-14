"""Page 4: Benchmark Results — Organized into 4 clean tabs covering Experiments B, C, D, and E."""

import plotly.express as px
import streamlit as st

from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.charts import (
    _apply_dark_layout,
    bar_comparison_chart,
    trial_trend_chart,
)
from dashboard.components.sidebar import load_csv_if_exists
from dashboard.components.styling import (
    render_clean_table,
    render_info_panel,
    render_kpi_card,
    render_section_header,
    render_viva_box,
)


def render(engine: OpenVINOInferenceEngine) -> None:
    render_section_header(
        "GPU Performance & Benchmark Results",
        "Real measurements captured on Intel Iris Xe Graphics (GPU.0) across Experiments B, C, D, and E",
    )

    exp_b = load_csv_if_exists("exp_b_realistic_arrivals_summary.csv")
    exp_c = load_csv_if_exists("exp_c_sustained_load_summary.csv")
    exp_d_sum = load_csv_if_exists("exp_d_high_contention_summary.csv")
    exp_d_raw = load_csv_if_exists("exp_d_high_contention_raw.csv")
    exp_e = load_csv_if_exists("exp_e_seq_async_summary.csv")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Speed & Wait Time (Exp B & C)",
            "5-Trial Reliability (Exp D)",
            "Sequential vs Async GPU (Exp E)",
            "All Result Tables",
        ]
    )

    with tab1:
        if exp_c is not None and exp_b is not None:
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    bar_comparison_chart(
                        exp_c,
                        x="scheduler_name",
                        y="throughput_req_per_sec",
                        title="Sustained Load Speed (450 Requests — Higher is Better)",
                        y_label="Requests / Second",
                    ),
                    use_container_width=True,
                )
            with c2:
                st.plotly_chart(
                    bar_comparison_chart(
                        exp_b,
                        x="scheduler_name",
                        y="p95_waiting_time_ms",
                        title="Worst-Case Wait Time (p95, Realistic Arrivals — Lower is Better)",
                        y_label="95th Percentile Wait (ms)",
                    ),
                    use_container_width=True,
                )

            render_viva_box(
                "Key Takeaway (Experiments B & C):",
                [
                    "Under sustained load (450 requests), Round Robin achieved the highest speed (1337.8 req/s) and lowest average wait (171.3 ms).",
                    "Under realistic micro-burst arrivals (Exp B), Weighted Round Robin cut tail waiting time (p95) from 8.21 ms down to 1.97 ms.",
                ],
            )
        else:
            st.info("Run Experiments B and C to populate this tab.")

    with tab2:
        if exp_d_sum is not None and exp_d_raw is not None:
            cols = st.columns(3)
            for col, (_, r) in zip(cols, exp_d_sum.iterrows()):
                with col:
                    render_kpi_card(
                        str(r["scheduler_name"]),
                        f"{r['throughput_mean']:.1f} req/s",
                        f"Avg Wait: {r['waiting_ms_mean']:.1f} ms  |  {int(r['total_completed'])}/7500 OK",
                    )

            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    bar_comparison_chart(
                        exp_d_sum,
                        x="scheduler_name",
                        y="throughput_mean",
                        error_y="throughput_std",
                        title="Average Speed Across 5 Trials (± Std Dev)",
                        y_label="Requests / Second",
                    ),
                    use_container_width=True,
                )
            with c2:
                st.plotly_chart(
                    trial_trend_chart(
                        exp_d_raw,
                        y_col="throughput_req_per_sec",
                        title="Consistency Across Trials 1 to 5 (1,500 Reqs Each)",
                        y_label="Requests / Second",
                    ),
                    use_container_width=True,
                )

            render_viva_box(
                "Key Takeaway (Experiment D — 22,500 Total GPU Inferences):",
                [
                    "We repeated 1,500-request runs 5 times per scheduler (15 runs total) to verify stability.",
                    "All 22,500 inferences completed with 0 failures, and WRR achieved the lowest average waiting time (566.7 ms).",
                ],
            )
        else:
            st.info("Run Experiment D to populate this tab.")

    with tab3:
        if exp_e is not None and not exp_e.empty:
            cols = st.columns(2)
            for col, (_, r) in zip(cols, exp_e.iterrows()):
                with col:
                    render_kpi_card(
                        str(r["mode"]),
                        f"{r['throughput_req_per_sec']:.1f} req/s",
                        f"Finished 600 requests in {r['completion_time_sec']:.3f} sec (0 failures)",
                    )

            c1, c2 = st.columns(2)
            with c1:
                fig1 = px.bar(
                    exp_e,
                    x="mode",
                    y="throughput_req_per_sec",
                    color="mode",
                    color_discrete_sequence=["#F59E0B", "#10B981"],
                    text_auto=".1f",
                )
                fig1.update_traces(textposition="outside", cliponaxis=False)
                fig1.update_layout(xaxis_title="", yaxis_title="Requests / Second", showlegend=False)
                st.plotly_chart(_apply_dark_layout(fig1, "Speed: Sequential vs AsyncInferQueue"), use_container_width=True)
            with c2:
                fig2 = px.bar(
                    exp_e,
                    x="mode",
                    y="completion_time_sec",
                    color="mode",
                    color_discrete_sequence=["#F59E0B", "#10B981"],
                    text_auto=".3f",
                )
                fig2.update_traces(textposition="outside", cliponaxis=False)
                fig2.update_layout(xaxis_title="", yaxis_title="Total Time (Seconds)", showlegend=False)
                st.plotly_chart(_apply_dark_layout(fig2, "Total Time to Finish 600 Requests (Lower is Better)"), use_container_width=True)

            render_info_panel(
                "<strong>Why AsyncInferQueue is 2.19× Faster:</strong> Sequential mode waits for each request to finish "
                "before preparing the next one (one call at a time on the host thread). <code>AsyncInferQueue (jobs=4)</code> "
                "keeps 4 requests pipelined so the CPU and Intel GPU overlap preparation and execution."
            )
        else:
            st.info("Run Experiment E to populate this tab.")

    with tab4:
        if exp_b is not None:
            st.subheader("Experiment B: Realistic Arrivals")
            render_clean_table(
                exp_b[["scheduler_name", "completed_requests", "failed_requests", "throughput_req_per_sec", "avg_waiting_time_ms", "p95_waiting_time_ms"]]
                .rename(columns={
                    "scheduler_name": "Scheduler",
                    "completed_requests": "Completed",
                    "failed_requests": "Failed",
                    "throughput_req_per_sec": "Throughput (req/s)",
                    "avg_waiting_time_ms": "Avg Wait (ms)",
                    "p95_waiting_time_ms": "p95 Wait (ms)",
                })
            )
        if exp_c is not None:
            st.subheader("Experiment C: Sustained Load (450 Requests)")
            render_clean_table(
                exp_c[["scheduler_name", "completed_requests", "failed_requests", "throughput_req_per_sec", "avg_waiting_time_ms", "max_sampled_queue_length"]]
                .rename(columns={
                    "scheduler_name": "Scheduler",
                    "completed_requests": "Completed",
                    "failed_requests": "Failed",
                    "throughput_req_per_sec": "Throughput (req/s)",
                    "avg_waiting_time_ms": "Avg Wait (ms)",
                    "max_sampled_queue_length": "Max Queue",
                })
            )
        if exp_d_sum is not None:
            st.subheader("Experiment D: 5-Trial High Contention Summary")
            render_clean_table(
                exp_d_sum[["scheduler_name", "num_trials", "total_completed", "throughput_mean", "throughput_std", "waiting_ms_mean", "waiting_ms_std"]]
                .rename(columns={
                    "scheduler_name": "Scheduler",
                    "num_trials": "Trials",
                    "total_completed": "Total Completed",
                    "throughput_mean": "Mean Speed (req/s)",
                    "throughput_std": "Speed Std",
                    "waiting_ms_mean": "Mean Wait (ms)",
                    "waiting_ms_std": "Wait Std",
                })
            )
        if exp_e is not None:
            st.subheader("Experiment E: Sequential vs AsyncInferQueue")
            render_clean_table(
                exp_e[["mode", "completed_requests", "failed_requests", "submission_time_sec", "completion_time_sec", "throughput_req_per_sec"]]
                .rename(columns={
                    "mode": "Mode",
                    "completed_requests": "Completed",
                    "failed_requests": "Failed",
                    "submission_time_sec": "Submit Time (s)",
                    "completion_time_sec": "Total Time (s)",
                    "throughput_req_per_sec": "Throughput (req/s)",
                })
            )
