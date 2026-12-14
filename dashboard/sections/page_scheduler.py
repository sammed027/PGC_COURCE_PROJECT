"""Scheduler Page: select scheduling algorithm, configure WRR weights, and view selection diagrams."""

from typing import Dict, List
import streamlit as st

from backend.config import DEFAULT_WRR_WEIGHTS, SCHEDULER_NAMES
from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.styling import (
    render_callout,
    render_info_card,
    render_page_header,
)


def _scheduler_diagram_svg(title: str, dispatch_tokens: List[str], subtitle_note: str) -> str:
    """Build a crisp inline SVG showing queues -> scheduler -> dispatch sequence."""
    width = 620
    height = 128

    # Cap displayed tokens to keep diagram readable at any weight setting
    shown = dispatch_tokens[:8]
    truncated = len(dispatch_tokens) > 8

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="132" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{title} selection diagram">'
    ]

    # Left: 3 model queues
    queues = [
        ("Queue A", "[A1, A2, ...]", 14),
        ("Queue B", "[B1, B2, ...]", 50),
        ("Queue C", "[C1, C2, ...]", 86),
    ]
    for qname, qitems, y in queues:
        parts.append(
            f'<rect x="8" y="{y}" width="132" height="28" rx="5" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>'
        )
        parts.append(
            f'<text x="16" y="{y + 18}" font-family="sans-serif" font-size="11" font-weight="700" fill="#0F172A">{qname}</text>'
        )
        parts.append(
            f'<text x="72" y="{y + 18}" font-family="sans-serif" font-size="10.5" fill="#475569">{qitems}</text>'
        )
        parts.append(
            f'<line x1="142" y1="{y + 14}" x2="180" y2="64" stroke="#94A3B8" stroke-width="1.3"/>'
        )

    # Middle: Scheduler box
    parts.append(
        '<rect x="182" y="34" width="114" height="60" rx="7" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.6"/>'
    )
    parts.append(
        f'<text x="239" y="60" text-anchor="middle" font-family="sans-serif" font-size="11.5" font-weight="700" fill="#1D4ED8">{title}</text>'
    )
    parts.append(
        '<text x="239" y="76" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#475569">Selects Next</text>'
    )

    # Arrow from scheduler to dispatch sequence
    parts.append('<line x1="298" y1="64" x2="324" y2="64" stroke="#2563EB" stroke-width="1.8"/>')
    parts.append('<polygon points="322,60 329,64 322,68" fill="#2563EB"/>')

    # Right: Dispatch order container
    parts.append(
        '<rect x="332" y="18" width="280" height="92" rx="7" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>'
    )
    parts.append(
        '<text x="344" y="36" font-family="sans-serif" font-size="11" font-weight="700" fill="#0F172A">Dispatch Order to GPU</text>'
    )

    tok_w = 29
    tok_gap = 4
    start_x = 344
    for i, tok in enumerate(shown):
        tx = start_x + i * (tok_w + tok_gap)
        is_a = tok.startswith("A")
        fill = "#EFF6FF" if is_a else "#F8FAFC"
        stroke = "#2563EB" if is_a else "#94A3B8"
        parts.append(
            f'<rect x="{tx}" y="46" width="{tok_w}" height="28" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>'
        )
        parts.append(
            f'<text x="{tx + tok_w / 2}" y="64" text-anchor="middle" font-family="sans-serif" '
            f'font-size="11" font-weight="700" fill="#0F172A">{tok}</text>'
        )

    if truncated:
        parts.append(
            f'<text x="{start_x + len(shown) * (tok_w + tok_gap) + 4}" y="64" font-family="sans-serif" '
            f'font-size="12" font-weight="700" fill="#475569">...</text>'
        )

    parts.append(
        f'<text x="344" y="96" font-family="sans-serif" font-size="10.5" fill="#475569">{subtitle_note}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def render(engine: OpenVINOInferenceEngine) -> None:
    """Render the Scheduler configuration page."""
    render_page_header(
        "Scheduler Configuration",
        "Select which scheduling algorithm chooses requests from the model queues.",
    )

    schedulers = list(SCHEDULER_NAMES)
    active_sched = str(st.session_state.get("active_scheduler", "Weighted Round Robin"))
    if active_sched not in schedulers:
        active_sched = schedulers[0]

    weights: Dict[str, int] = dict(st.session_state.get("wrr_weights", DEFAULT_WRR_WEIGHTS))

    # Clear active algorithm display + selector
    c_sel, c_status = st.columns([1.4, 1.0])
    with c_sel:
        st.subheader("Select Scheduling Algorithm")
        chosen = st.radio(
            "Scheduling Algorithm",
            options=schedulers,
            index=schedulers.index(active_sched),
            horizontal=True,
            label_visibility="collapsed",
        )
        if chosen != active_sched:
            st.session_state["active_scheduler"] = chosen
            st.rerun()

    with c_status:
        sub = (
            f"Weights: Model A = {weights['Model A']}, Model B = {weights['Model B']}, Model C = {weights['Model C']}"
            if active_sched == "Weighted Round Robin"
            else "Selected for dashboard & live runs"
        )
        render_info_card("Selected Algorithm", active_sched, sub, active=True)

    # Editable WRR Weights (with explicit widget keys and on_click callback for Reset)
    if "wrr_wa" not in st.session_state:
        st.session_state["wrr_wa"] = int(weights["Model A"])
    if "wrr_wb" not in st.session_state:
        st.session_state["wrr_wb"] = int(weights["Model B"])
    if "wrr_wc" not in st.session_state:
        st.session_state["wrr_wc"] = int(weights["Model C"])

    def _reset_wrr_weights() -> None:
        st.session_state["wrr_weights"] = dict(DEFAULT_WRR_WEIGHTS)
        st.session_state["wrr_wa"] = int(DEFAULT_WRR_WEIGHTS["Model A"])
        st.session_state["wrr_wb"] = int(DEFAULT_WRR_WEIGHTS["Model B"])
        st.session_state["wrr_wc"] = int(DEFAULT_WRR_WEIGHTS["Model C"])

    st.subheader("Weighted Round Robin Weights")
    w1, w2, w3, w4 = st.columns([1, 1, 1, 1])
    with w1:
        wa = st.number_input("Model A Weight", min_value=1, max_value=10, step=1, key="wrr_wa")
    with w2:
        wb = st.number_input("Model B Weight", min_value=1, max_value=10, step=1, key="wrr_wb")
    with w3:
        wc = st.number_input("Model C Weight", min_value=1, max_value=10, step=1, key="wrr_wc")
    with w4:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        st.button("Reset Weights (2:1:1)", on_click=_reset_wrr_weights, width="stretch")

    new_weights = {"Model A": int(wa), "Model B": int(wb), "Model C": int(wc)}
    if new_weights != weights:
        st.session_state["wrr_weights"] = new_weights
        st.rerun()

    st.markdown("---")
    st.subheader("How Each Scheduler Selects Requests")

    # 1. FCFS
    fcfs_active = active_sched == "FCFS"
    render_info_card(
        "FCFS (First Come First Served)" + (" — Currently Selected" if fcfs_active else ""),
        "Processes requests in the order they arrive.",
        "If Model A sends a large burst first, Models B and C wait until all earlier Model A requests finish.",
        active=fcfs_active,
    )
    st.markdown(
        f'<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:0.5rem 0.75rem; margin-bottom:1rem;">'
        f'{_scheduler_diagram_svg("FCFS", ["A1", "A2", "A3", "B1", "C1"], "Arrival order: A arrived first, so A runs before B and C.")}'
        f"</div>",
        unsafe_allow_html=True,
    )

    # 2. Round Robin
    rr_active = active_sched == "Round Robin"
    render_info_card(
        "Round Robin" + (" — Currently Selected" if rr_active else ""),
        "Takes turns between available model queues.",
        "Skips any empty queue so GPU time is never wasted, and ensures no waiting model is starved.",
        active=rr_active,
    )
    st.markdown(
        f'<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:0.5rem 0.75rem; margin-bottom:1rem;">'
        f'{_scheduler_diagram_svg("Round Robin", ["A1", "B1", "C1", "A2", "B2", "C2"], "Equal rotation: 1 turn per model queue in each cycle.")}'
        f"</div>",
        unsafe_allow_html=True,
    )

    # 3. Weighted Round Robin
    wrr_active = active_sched == "Weighted Round Robin"
    wrr_tokens: List[str] = []
    for i in range(1, weights["Model A"] + 1):
        wrr_tokens.append(f"A{i}")
    for i in range(1, weights["Model B"] + 1):
        wrr_tokens.append(f"B{i}")
    for i in range(1, weights["Model C"] + 1):
        wrr_tokens.append(f"C{i}")

    render_info_card(
        "Weighted Round Robin" + (" — Currently Selected" if wrr_active else ""),
        "Distributes requests according to configured model weights.",
        f"Current ratio A:B:C = {weights['Model A']}:{weights['Model B']}:{weights['Model C']}. Gives higher-weight models more turns per cycle without starving others.",
        active=wrr_active,
    )
    wrr_note = f"Cycle pattern for weights {weights['Model A']}:{weights['Model B']}:{weights['Model C']}."
    wrr_svg = _scheduler_diagram_svg("Weighted RR", wrr_tokens, wrr_note)
    st.markdown(
        f'<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:0.5rem 0.75rem; margin-bottom:1rem;">'
        f"{wrr_svg}"
        f"</div>",
        unsafe_allow_html=True,
    )

    render_callout(
        "What does this mean?",
        "FCFS is simple when requests arrive steadily one by one, Round Robin keeps all models strictly equal during contention, "
        "and Weighted Round Robin lets you give extra turns (for example 2:1:1) to higher-priority or lightweight models.",
    )
