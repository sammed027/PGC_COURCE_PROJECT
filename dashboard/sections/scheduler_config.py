"""Section 4: Scheduler Configuration & On-Demand Experiment Runner."""

import streamlit as st

from backend.config import DEFAULT_WRR_WEIGHTS, SCHEDULER_NAMES
from backend.experiments.runner import ExperimentRunner
from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.sidebar import get_cached_engine
from dashboard.components.styling import render_info_panel, render_section_header


def render(engine: OpenVINOInferenceEngine) -> None:
    render_section_header(
        "Scheduler Configuration & Experiment Controls",
        "Select scheduler policy, customize WRR weights, switch OpenVINO target device, or re-run benchmarks",
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Active Scheduler & WRR Weights")
        selected_sched = st.radio(
            "Default Scheduler",
            options=list(SCHEDULER_NAMES),
            index=list(SCHEDULER_NAMES).index(st.session_state["active_scheduler"]),
        )
        st.session_state["active_scheduler"] = selected_sched

        w_current = st.session_state["wrr_weights"]
        wc1, wc2, wc3 = st.columns(3)
        with wc1:
            wa = st.number_input("Model A Weight", min_value=1, max_value=20, value=int(w_current["Model A"]), step=1)
        with wc2:
            wb = st.number_input("Model B Weight", min_value=1, max_value=20, value=int(w_current["Model B"]), step=1)
        with wc3:
            wc = st.number_input("Model C Weight", min_value=1, max_value=20, value=int(w_current["Model C"]), step=1)

        c_btn1, c_btn2 = st.columns(2)
        with c_btn1:
            if st.button("Apply Weights", use_container_width=True):
                st.session_state["wrr_weights"] = {"Model A": int(wa), "Model B": int(wb), "Model C": int(wc)}
                st.success(f"Updated WRR weights to {int(wa)}:{int(wb)}:{int(wc)}")
        with c_btn2:
            if st.button("Reset to Default (2:1:1)", use_container_width=True):
                st.session_state["wrr_weights"] = dict(DEFAULT_WRR_WEIGHTS)
                st.rerun()

    with col_right:
        st.subheader("OpenVINO Execution Device Preference")
        report = engine.get_device_report()
        st.write(f"**Detected OpenVINO Devices:** `{', '.join(report.available_devices)}`")
        st.write(f"**Current Execution Device:** `{engine.get_primary_execution_device_label()}`")
        device_opt = st.selectbox(
            "Preferred Device Mode",
            ["AUTO", "GPU", "CPU"],
            index=["AUTO", "GPU", "CPU"].index(st.session_state["preferred_device"]),
            help="AUTO uses Intel GPU when available and falls back to CPU only if GPU is unavailable.",
        )
        if device_opt != st.session_state["preferred_device"]:
            st.session_state["preferred_device"] = device_opt
            get_cached_engine(device_opt)
            st.rerun()

    st.markdown("---")
    st.subheader("Run Reproducible Experiments (Writes Real CSVs to results/)")
    weights = st.session_state["wrr_weights"]

    b1, b2, b3, b4, b5 = st.columns(5)
    runner = ExperimentRunner(engine=engine)

    with b1:
        if st.button("Run Exp A\n(Fairness Stress)", use_container_width=True):
            with st.spinner("Running Experiment A..."):
                runner.run_fairness_stress_test(weights=weights)
            st.success("Exp A complete!")
    with b2:
        if st.button("Run Exp B\n(Realistic Arrivals)", use_container_width=True):
            with st.spinner("Running Experiment B..."):
                runner.run_realistic_arrivals(weights=weights)
            st.success("Exp B complete!")
    with b3:
        if st.button("Run Exp C\n(Sustained Load)", use_container_width=True):
            with st.spinner("Running Experiment C (450 reqs/scheduler)..."):
                runner.run_sustained_load(weights=weights)
            st.success("Exp C complete!")
    with b4:
        if st.button("Run Exp D\n(5-Trial Contention)", use_container_width=True):
            with st.spinner("Running 15 trials x 1,500 requests..."):
                runner.run_high_contention_trials(weights=weights)
            st.success("Exp D complete!")
    with b5:
        if st.button("Run Exp E\n(Seq vs Async)", use_container_width=True):
            with st.spinner("Running Experiment E..."):
                runner.run_seq_async_benchmark()
            st.success("Exp E complete!")

    render_info_panel(
        "<strong>Fair Comparison Guarantee:</strong> Every experiment generates deterministic, seeded request "
        "workloads and replays identical request sequences and input tensors across FCFS, Round Robin, and "
        "Weighted Round Robin."
    )
