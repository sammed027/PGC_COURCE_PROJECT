"""Page 4: Scheduler Configuration — Algorithm selection, WRR weights, and safe experiment runner."""

from typing import Dict
import streamlit as st

from backend.config import DEFAULT_WRR_WEIGHTS
from backend.inference.engine import OpenVINOInferenceEngine
from backend.scheduler.factory import create_scheduler
from backend.scheduler.weighted_round_robin import WeightedRoundRobinScheduler
from dashboard.components.experiment_job import (
    ExperimentJobState,
    is_experiment_active,
    start_experiment_job,
)
from dashboard.components.icons import lucide_svg
from dashboard.components.scheduler_visuals import render_scheduler_visual_panel
from dashboard.components.sidebar import get_cached_engine
from dashboard.components.styling import (
    badge_html,
    render_clean_table,
    render_page_header,
)


def render(engine: OpenVINOInferenceEngine) -> None:
    """Render Scheduler Configuration page."""
    active_sched = str(st.session_state["active_scheduler"])
    weights: Dict[str, int] = dict(st.session_state["wrr_weights"])
    report = engine.get_device_report()

    render_page_header(
        "Scheduler Configuration",
        "Select a scheduling policy, validate WRR priority weights, and execute reproducible experiments.",
        right_html=badge_html(f"Active: {active_sched}", "purple", dot=True),
    )

    cards = [
        {
            "name": "FCFS",
            "display": "FCFS",
            "desc": "First Come First Served. Processes queued requests strictly in global arrival order.",
            "icon": "clock",
        },
        {
            "name": "Round Robin",
            "display": "ROUND ROBIN",
            "desc": "Equal opportunity among available model queues, cycling one request per queue.",
            "icon": "refresh-cw",
        },
        {
            "name": "Weighted Round Robin",
            "display": "WEIGHTED ROUND ROBIN",
            "desc": "Allocation according to configured model weights while preventing starvation.",
            "icon": "sliders",
        },
    ]

    cols = st.columns(3)
    for col, card in zip(cols, cards):
        is_sel = active_sched == card["name"]
        sel_cls = "saas-card saas-card-selected" if is_sel else "saas-card"
        sel_badge = badge_html("Selected", "purple", dot=True) if is_sel else badge_html("Available", "muted")
        icon_color = "#8B7CFF" if is_sel else "#929AAA"

        with col:
            st.markdown(
                f"""
                <div class="{sel_cls}" style="min-height:142px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.6rem;">
                        <span class="kpi-icon">{lucide_svg(card['icon'], size=15, color=icon_color)}</span>
                        {sel_badge}
                    </div>
                    <div style="font-size:0.94rem; font-weight:700; color:#F1F3F8; margin-bottom:0.35rem; letter-spacing:0.02em;">{card['display']}</div>
                    <div style="font-size:0.83rem; color:#929AAA; line-height:1.45;">{card['desc']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                "Active Policy" if is_sel else f"Select {card['name']}",
                key=f"sel_card_{card['name']}",
                type="primary" if is_sel else "secondary",
                disabled=is_sel,
                width="stretch",
            ):
                try:
                    create_scheduler(card["name"], weights=weights)
                    st.session_state["active_scheduler"] = card["name"]
                    st.rerun()
                except Exception as exc:
                    st.error(f"Invalid scheduler configuration: {exc}")

    # Editable WRR Weights + Device Selector
    st.markdown("---")
    c_wrr, c_dev = st.columns([1.45, 1.0])

    with c_wrr:
        st.markdown('<div class="section-kicker">Weighted Round Robin Weights</div>', unsafe_allow_html=True)
        if "cfg_wa" not in st.session_state:
            st.session_state["cfg_wa"] = int(weights["Model A"])
        if "cfg_wb" not in st.session_state:
            st.session_state["cfg_wb"] = int(weights["Model B"])
        if "cfg_wc" not in st.session_state:
            st.session_state["cfg_wc"] = int(weights["Model C"])

        def _reset_weights() -> None:
            st.session_state["wrr_weights"] = dict(DEFAULT_WRR_WEIGHTS)
            st.session_state["cfg_wa"] = int(DEFAULT_WRR_WEIGHTS["Model A"])
            st.session_state["cfg_wb"] = int(DEFAULT_WRR_WEIGHTS["Model B"])
            st.session_state["cfg_wc"] = int(DEFAULT_WRR_WEIGHTS["Model C"])

        w1, w2, w3, w4 = st.columns([1, 1, 1, 1.1])
        with w1:
            wa = st.number_input("Model A", min_value=1, max_value=20, step=1, key="cfg_wa")
        with w2:
            wb = st.number_input("Model B", min_value=1, max_value=20, step=1, key="cfg_wb")
        with w3:
            wc = st.number_input("Model C", min_value=1, max_value=20, step=1, key="cfg_wc")
        with w4:
            st.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
            st.button("Reset (2:1:1)", on_click=_reset_weights, width="stretch")

        new_weights = {"Model A": int(wa), "Model B": int(wb), "Model C": int(wc)}
        if new_weights != weights:
            try:
                WeightedRoundRobinScheduler(weights=new_weights)
                st.session_state["wrr_weights"] = new_weights
                weights = new_weights
                st.rerun()
            except Exception as exc:
                st.error(f"Invalid WRR weights: {exc}")

    with c_dev:
        st.markdown('<div class="section-kicker">Execution Target</div>', unsafe_allow_html=True)
        dev_choice = st.selectbox(
            "OpenVINO Device Mode",
            options=["AUTO", "GPU", "CPU"],
            index=["AUTO", "GPU", "CPU"].index(st.session_state["preferred_device"]),
        )
        if dev_choice != st.session_state["preferred_device"]:
            try:
                get_cached_engine(dev_choice)
                st.session_state["preferred_device"] = dev_choice
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to switch OpenVINO device to '{dev_choice}': {exc}")
        st.caption(f"Detected: {', '.join(report.available_devices)}  •  Active: `{engine.get_primary_execution_device_label()}`")

    # Visual explanation & live decision readout
    st.markdown("---")
    st.markdown('<div class="section-kicker">Scheduler Visualization & Live Queue State</div>', unsafe_allow_html=True)
    qm = st.session_state["session_qm"]
    sess_logs = st.session_state.get("session_dispatch_log", [])
    last_dec = sess_logs[-1] if sess_logs else None
    render_scheduler_visual_panel(
        active_scheduler=active_sched,
        weights=weights,
        queue_state=qm.get_queue_sizes(),
        last_decision=last_dec,
    )

    # Experiment Execution Section
    st.markdown("---")
    st.markdown('<div class="section-kicker">Experiment Execution</div>', unsafe_allow_html=True)

    exp_options = {
        "Fairness Stress Test (Exp A — 120 reqs/scheduler)": "exp_a",
        "Realistic Request Arrivals (Exp B — 240 reqs/scheduler)": "exp_b",
        "Sustained Load (Exp C — 450 reqs/scheduler)": "exp_c",
        "High-Contention Repeated Trials (Exp D — 5 trials × 1,500 reqs)": "exp_d",
        "Sequential vs. AsyncInferQueue (Exp E — 600 reqs/mode)": "exp_e",
    }

    current_job: ExperimentJobState | None = st.session_state.get("exp_job")
    running_now = is_experiment_active(current_job)

    e_col, scope_col, btn_col = st.columns([1.8, 1.3, 0.9])
    with e_col:
        selected_exp_label = st.selectbox("Select Experiment", options=list(exp_options.keys()))
    with scope_col:
        scope_label = st.selectbox(
            "Execution Scope",
            options=[
                "Full Comparison (All 3 Schedulers -> Save CSV)",
                f"Selected Scheduler Only ({active_sched})",
            ],
        )
    with btn_col:
        st.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
        run_exp_clicked = st.button(
            "Run Experiment",
            key="run_experiment_btn",
            type="primary",
            disabled=running_now,
            width="stretch",
        )

    if running_now:
        st.warning("An experiment is currently running. Simultaneous runs are blocked to avoid GPU contention.")

    if run_exp_clicked:
        ekey = exp_options[selected_exp_label]
        run_scope = "selected_only" if scope_label.startswith("Selected") else "all_schedulers"
        try:
            # Validate scheduler & weights before launching
            create_scheduler(active_sched, weights=weights)
            job = start_experiment_job(
                engine=engine,
                exp_key=ekey,
                exp_label=selected_exp_label,
                active_scheduler=active_sched,
                weights=weights,
                run_scope=run_scope,
                wait_timeout_sec=2.0,
            )
            st.session_state["exp_job"] = job
            current_job = job
            st.rerun()
        except Exception as exc:
            st.error(f"Could not start experiment: {exc}")

    # Live Job Status Card
    if current_job is not None:
        status_variant = {
            "Completed": "green",
            "Running": "purple",
            "Failed": "red",
        }.get(current_job.status, "muted")

        st.markdown(
            f"""
            <div class="saas-card" style="margin-top:0.5rem;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.45rem;">
                    <span style="font-weight:650; color:#F1F3F8;">{current_job.experiment_label}</span>
                    {badge_html(current_job.status, status_variant, dot=True)}
                </div>
                <div style="display:flex; flex-wrap:wrap; gap:1.25rem; font-size:0.82rem; color:#929AAA;">
                    <span>Mode: <strong style="color:#F1F3F8;">{current_job.scheduler_mode}</strong></span>
                    <span>Completed: <strong style="color:#39C6A5;">{current_job.completed_requests:,}</strong> / {current_job.expected_requests:,}</span>
                    <span>Failed: <strong style="color:{'#F87171' if current_job.failed_requests > 0 else '#F1F3F8'};">{current_job.failed_requests:,}</strong></span>
                    <span>Elapsed: <strong style="color:#F1F3F8;">{current_job.elapsed_sec:.2f} s</strong></span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(1.0, max(0.0, float(current_job.progress))))

        if current_job.is_running:
            st.info(current_job.progress_note)
            if st.button("Refresh Experiment Progress", key="refresh_exp_progress"):
                st.rerun()
        elif current_job.status == "Completed":
            st.success(f"{current_job.progress_note}  |  Saved: {', '.join(current_job.result_files)}")
        elif current_job.status == "Failed":
            st.error(current_job.error_message or "Experiment failed.")

        if current_job.summary_df is not None and not current_job.summary_df.empty:
            st.caption("Experiment Summary Output:")
            render_clean_table(current_job.summary_df)
