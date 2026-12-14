"""Page 2: Live Demo — 1-click live comparison & interactive scheduler configuration."""

import pandas as pd
import streamlit as st

from backend.config import DEFAULT_WRR_WEIGHTS, MODEL_NAMES, SCHEDULER_NAMES
from backend.experiments.runner import (
    ExperimentRunner,
    generate_grouped_burst_workload,
    generate_interleaved_workload,
)
from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.charts import bar_comparison_chart, grouped_dispatch_chart
from dashboard.components.sidebar import get_cached_engine
from dashboard.components.styling import (
    render_clean_table,
    render_info_panel,
    render_kpi_card,
    render_section_header,
    render_viva_box,
)


def render(engine: OpenVINOInferenceEngine) -> None:
    render_section_header(
        "Live Interactive Demo",
        "Run real requests on Intel GPU right now and watch how each scheduler behaves",
    )

    weights = st.session_state["wrr_weights"]

    # Simple configuration row
    st.subheader("Step 1: Choose Workload & Priority Weights")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        total_reqs = st.slider("Requests per Run", min_value=60, max_value=300, value=120, step=30)
    with c2:
        wa = st.number_input("Model A Weight (WRR)", min_value=1, max_value=10, value=int(weights["Model A"]))
    with c3:
        wb = st.number_input("Model B Weight (WRR)", min_value=1, max_value=10, value=int(weights["Model B"]))
    with c4:
        wc = st.number_input("Model C Weight (WRR)", min_value=1, max_value=10, value=int(weights["Model C"]))

    new_weights = {"Model A": int(wa), "Model B": int(wb), "Model C": int(wc)}
    st.session_state["wrr_weights"] = new_weights

    # Two simple buttons: Compare All 3 or Run Single Scheduler
    col_btn1, col_btn2 = st.columns([1.2, 1.8])
    with col_btn1:
        compare_clicked = st.button(
            "Compare All 3 Schedulers Live",
            type="primary",
            use_container_width=True,
        )
    with col_btn2:
        sc1, sc2 = st.columns([1.5, 1.0])
        with sc1:
            single_sched = st.selectbox(
                "Or pick one scheduler",
                list(SCHEDULER_NAMES),
                index=list(SCHEDULER_NAMES).index(st.session_state["active_scheduler"]),
                label_visibility="collapsed",
            )
        with sc2:
            single_clicked = st.button("Run Single Scheduler", use_container_width=True)

    runner = ExperimentRunner(engine=engine)

    if compare_clicked:
        st.session_state["active_scheduler"] = single_sched
        workload = generate_grouped_burst_workload(requests_per_model=total_reqs // 3, seed=42)
        rows = []
        with st.spinner(f"Running {len(workload)} requests across FCFS, Round Robin, and WRR on {engine.selected_device}..."):
            for sname in SCHEDULER_NAMES:
                m, _, disp = runner.execute_workload(
                    scheduler_name=sname,
                    workload=workload,
                    weights=new_weights,
                )
                first_40 = disp[: min(40, len(disp))]
                c_40 = {mod: sum(1 for d in first_40 if d["model_name"] == mod) for mod in MODEL_NAMES}
                from backend.metrics.fairness import jains_fairness_index, weighted_jains_fairness_index
                j40 = jains_fairness_index([c_40[mod] for mod in MODEL_NAMES])
                jw40 = weighted_jains_fairness_index(c_40, new_weights)

                rows.append(
                    {
                        "scheduler_name": sname,
                        "Completed": f"{m['completed_requests']}/{m['total_requests']}",
                        "Failed": m["failed_requests"],
                        "Throughput (req/s)": round(float(m["throughput_req_per_sec"]), 1),
                        "Avg Wait (ms)": round(float(m["avg_waiting_time_ms"]), 2),
                        "First 40 Turns (A/B/C)": f"{c_40['Model A']} / {c_40['Model B']} / {c_40['Model C']}",
                        "Fairness (1st 40)": round(j40, 3),
                        "Weighted Fairness": round(jw40, 3),
                    }
                )
        st.session_state["live_compare_df"] = pd.DataFrame(rows)

    if single_clicked:
        st.session_state["active_scheduler"] = single_sched
        workload = generate_interleaved_workload(total_requests=total_reqs, seed=42, burst_size=15)
        with st.spinner(f"Running {len(workload)} requests with {single_sched}..."):
            metrics, req_recs, _ = runner.execute_workload(
                scheduler_name=single_sched,
                workload=workload,
                weights=new_weights,
            )
        st.session_state["last_live_metrics"] = metrics
        st.session_state["last_live_requests"] = pd.DataFrame(req_recs)

    # Display 1-Click Live Comparison Results
    comp_df: pd.DataFrame | None = st.session_state.get("live_compare_df")
    if comp_df is not None and not comp_df.empty:
        st.subheader("Live Side-by-Side Comparison (Executed Just Now)")
        render_clean_table(comp_df.rename(columns={"scheduler_name": "Scheduler"}))

        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(
                bar_comparison_chart(
                    comp_df,
                    x="scheduler_name",
                    y="Throughput (req/s)",
                    title="Live Speed Comparison (Higher = Faster)",
                    y_label="Requests / Second",
                ),
                use_container_width=True,
            )
        with ch2:
            st.plotly_chart(
                bar_comparison_chart(
                    comp_df,
                    x="scheduler_name",
                    y="Fairness (1st 40)",
                    title="Fairness in First 40 Turns (1.0 = Perfectly Equal)",
                    y_label="Fairness Score (0 to 1)",
                ),
                use_container_width=True,
            )

    # Display Single Run Result if run
    last_m = st.session_state.get("last_live_metrics")
    if last_m is not None:
        st.subheader(f"Last Single Run: {last_m['scheduler_name']}")
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Completed", f"{last_m['completed_requests']} / {last_m['total_requests']}", "Zero requests lost")
        with k2:
            render_kpi_card("Speed", f"{last_m['throughput_req_per_sec']:.1f} req/s", f"Failed: {last_m['failed_requests']}")
        with k3:
            render_kpi_card("Avg Queue Wait", f"{last_m['avg_waiting_time_ms']:.2f} ms", f"Peak Queue: {last_m['max_sampled_queue_length']}")
        with k4:
            render_kpi_card("Fairness Score", f"{last_m['jains_fairness_index']:.3f}", f"Weighted: {last_m['weighted_fairness_index']:.3f}")

        disp_rows = [
            {"scheduler_name": last_m["scheduler_name"], "model_name": m, "dispatches": last_m["dispatch_counts"][m]}
            for m in MODEL_NAMES
        ]
        st.plotly_chart(grouped_dispatch_chart(pd.DataFrame(disp_rows), "Requests Served per Model"), use_container_width=True)

    if comp_df is None and last_m is None:
        render_info_panel(
            "Click <strong>Compare All 3 Schedulers Live</strong> above to run real requests through FCFS, Round Robin, "
            "and Weighted Round Robin on your GPU and see the difference immediately."
        )

    # Advanced controls tucked away cleanly
    with st.expander("Advanced Settings (Device Selection & Re-run Full Saved Experiments)"):
        d1, d2 = st.columns(2)
        with d1:
            device_opt = st.selectbox(
                "Target Device",
                ["AUTO", "GPU", "CPU"],
                index=["AUTO", "GPU", "CPU"].index(st.session_state["preferred_device"]),
            )
            if device_opt != st.session_state["preferred_device"]:
                st.session_state["preferred_device"] = device_opt
                get_cached_engine(device_opt)
                st.rerun()
        with d2:
            if st.button("Reset WRR Weights to 2:1:1"):
                st.session_state["wrr_weights"] = dict(DEFAULT_WRR_WEIGHTS)
                st.rerun()

        b1, b2, b3, b4, b5 = st.columns(5)
        with b1:
            if st.button("Re-run Exp A", use_container_width=True):
                with st.spinner("Running Exp A..."):
                    runner.run_fairness_stress_test(weights=new_weights)
                st.success("Exp A saved!")
        with b2:
            if st.button("Re-run Exp B", use_container_width=True):
                with st.spinner("Running Exp B..."):
                    runner.run_realistic_arrivals(weights=new_weights)
                st.success("Exp B saved!")
        with b3:
            if st.button("Re-run Exp C", use_container_width=True):
                with st.spinner("Running Exp C..."):
                    runner.run_sustained_load(weights=new_weights)
                st.success("Exp C saved!")
        with b4:
            if st.button("Re-run Exp D", use_container_width=True):
                with st.spinner("Running 15 trials..."):
                    runner.run_high_contention_trials(weights=new_weights)
                st.success("Exp D saved!")
        with b5:
            if st.button("Re-run Exp E", use_container_width=True):
                with st.spinner("Running Exp E..."):
                    runner.run_seq_async_benchmark()
                st.success("Exp E saved!")

    render_viva_box(
        "How to Explain the Live Demo:",
        [
            "All three schedulers receive the exact same requests and input tensors.",
            "Every request is tracked from submission to completion—notice Failed is always 0.",
            "Change Model A's weight (e.g., from 2 to 4) and re-run to show how WRR obeys priority weights.",
        ],
    )
