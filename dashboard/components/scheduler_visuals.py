"""Dark-theme SVG visualizations for FCFS, Round Robin, and Weighted Round Robin."""

from typing import Dict, List, Optional
import streamlit as st


def build_scheduler_svg(title: str, tokens: List[str], caption: str, active: bool = False) -> str:
    """Create a dark-theme SVG showing queues -> scheduler -> dispatch sequence."""
    width = 640
    height = 122
    shown = tokens[:8]
    truncated = len(tokens) > 8

    sched_stroke = "#8B7CFF" if active else "#39C6A5"
    sched_fill = "rgba(139, 124, 255, 0.14)" if active else "#1B202B"

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="126" xmlns="http://www.w3.org/2000/svg">'
    ]

    queues = [("Queue A", "[A1, A2...]", 12), ("Queue B", "[B1, B2...]", 47), ("Queue C", "[C1, C2...]", 82)]
    for qname, qitems, y in queues:
        parts.append(
            f'<rect x="6" y="{y}" width="136" height="27" rx="5" fill="#10131A" stroke="#272D39" stroke-width="1.2"/>'
        )
        parts.append(
            f'<text x="14" y="{y + 17}" font-family="Inter, sans-serif" font-size="10.5" font-weight="600" fill="#F1F3F8">{qname}</text>'
        )
        parts.append(
            f'<text x="72" y="{y + 17}" font-family="Inter, sans-serif" font-size="10" fill="#929AAA">{qitems}</text>'
        )
        parts.append(f'<line x1="144" y1="{y + 13}" x2="184" y2="61" stroke="#363E4F" stroke-width="1.2"/>')

    # Scheduler block
    parts.append(
        f'<rect x="186" y="31" width="118" height="60" rx="7" fill="{sched_fill}" stroke="{sched_stroke}" stroke-width="1.6"/>'
    )
    parts.append(
        f'<text x="245" y="57" text-anchor="middle" font-family="Inter, sans-serif" font-size="11.5" font-weight="700" fill="#F1F3F8">{title}</text>'
    )
    parts.append(
        '<text x="245" y="73" text-anchor="middle" font-family="Inter, sans-serif" font-size="9.5" fill="#929AAA">Selects Next</text>'
    )

    parts.append(f'<line x1="306" y1="61" x2="332" y2="61" stroke="{sched_stroke}" stroke-width="1.8"/>')
    parts.append(f'<polygon points="330,57 338,61 330,65" fill="{sched_stroke}"/>')

    # Dispatch sequence container
    parts.append(
        '<rect x="340" y="14" width="294" height="94" rx="7" fill="#10131A" stroke="#272D39" stroke-width="1.2"/>'
    )
    parts.append(
        '<text x="352" y="33" font-family="Inter, sans-serif" font-size="10.5" font-weight="600" fill="#F1F3F8">Dispatch Order to OpenVINO</text>'
    )

    tok_w = 29
    gap = 4
    start_x = 352
    for idx, tok in enumerate(shown):
        tx = start_x + idx * (tok_w + gap)
        if tok.startswith("A"):
            t_stroke, t_fill = "#8B7CFF", "rgba(139, 124, 255, 0.16)"
        elif tok.startswith("B"):
            t_stroke, t_fill = "#39C6A5", "rgba(57, 198, 165, 0.16)"
        else:
            t_stroke, t_fill = "#60A5FA", "rgba(96, 165, 250, 0.16)"
        parts.append(
            f'<rect x="{tx}" y="44" width="{tok_w}" height="27" rx="4" fill="{t_fill}" stroke="{t_stroke}" stroke-width="1.2"/>'
        )
        parts.append(
            f'<text x="{tx + tok_w / 2}" y="61" text-anchor="middle" font-family="Inter, sans-serif" font-size="10.5" font-weight="700" fill="#F1F3F8">{tok}</text>'
        )

    if truncated:
        parts.append(
            f'<text x="{start_x + len(shown) * (tok_w + gap) + 3}" y="61" font-family="Inter, sans-serif" font-size="12" font-weight="700" fill="#929AAA">...</text>'
        )

    parts.append(
        f'<text x="352" y="95" font-family="Inter, sans-serif" font-size="10" fill="#929AAA">{caption}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def render_scheduler_visual_panel(
    active_scheduler: str,
    weights: Dict[str, int],
    queue_state: Optional[Dict[str, int]] = None,
    last_decision: Optional[Dict[str, object]] = None,
) -> None:
    """Render visual explanation for all 3 schedulers plus live decision readout."""
    wrr_tokens: List[str] = []
    for i in range(1, int(weights["Model A"]) + 1):
        wrr_tokens.append(f"A{i}")
    for i in range(1, int(weights["Model B"]) + 1):
        wrr_tokens.append(f"B{i}")
    for i in range(1, int(weights["Model C"]) + 1):
        wrr_tokens.append(f"C{i}")

    diagrams = [
        (
            "FCFS",
            ["A1", "A2", "A3", "B1", "C1"],
            "Arrival order: A arrived earliest, so all A requests run before B and C.",
        ),
        (
            "Round Robin",
            ["A1", "B1", "C1", "A2", "B2", "C2"],
            "Equal rotation: takes 1 turn per non-empty model queue in each cycle.",
        ),
        (
            "Weighted Round Robin",
            wrr_tokens,
            f"Weight cycle {weights['Model A']}:{weights['Model B']}:{weights['Model C']} gives A extra turns without starving B or C.",
        ),
    ]

    for title, toks, note in diagrams:
        is_active = active_scheduler == title
        svg = build_scheduler_svg(
            "Weighted RR" if title == "Weighted Round Robin" else title,
            toks,
            note,
            active=is_active,
        )
        border = "rgba(139, 124, 255, 0.7)" if is_active else "#272D39"
        tag = " (Active)" if is_active else ""
        st.markdown(
            f'<div style="background:#151922; border:1px solid {border}; border-radius:9px; padding:0.6rem 0.75rem; margin-bottom:0.65rem;">'
            f'<div style="font-size:0.78rem; font-weight:600; color:{"#C4BCFF" if is_active else "#929AAA"}; margin-bottom:0.3rem;">{title}{tag}</div>'
            f"{svg}</div>",
            unsafe_allow_html=True,
        )

    # Live Queue State & Last Scheduling Decision readout
    q_txt = (
        f"A:{queue_state.get('Model A', 0)}  |  B:{queue_state.get('Model B', 0)}  |  C:{queue_state.get('Model C', 0)}"
        if queue_state is not None
        else "A:0  |  B:0  |  C:0"
    )
    if last_decision:
        sel_m = str(last_decision.get("model_name", "—"))
        req_id = str(last_decision.get("request_id", "—"))
        ord_no = str(last_decision.get("dispatch_order", "—"))
        dec_txt = f"Dispatch #{ord_no} -> {sel_m} ({req_id}) via {last_decision.get('scheduler_name', active_scheduler)}"
    else:
        sel_m, req_id, dec_txt = "—", "—", "No dispatch executed in this session yet"

    st.markdown(
        f"""
        <div class="saas-card" style="display:grid; grid-template-columns:repeat(4, minmax(120px, 1fr)); gap:0.75rem; font-size:0.82rem;">
            <div><div style="color:#929AAA; font-size:0.72rem;">Current Scheduler</div><div style="color:#F1F3F8; font-weight:650;">{active_scheduler}</div></div>
            <div><div style="color:#929AAA; font-size:0.72rem;">Queue State</div><div style="color:#F1F3F8; font-weight:650;">{q_txt}</div></div>
            <div><div style="color:#929AAA; font-size:0.72rem;">Selected Model / Request ID</div><div style="color:#39C6A5; font-weight:650;">{sel_m} ({req_id})</div></div>
            <div><div style="color:#929AAA; font-size:0.72rem;">Scheduling Decision</div><div style="color:#C4BCFF; font-weight:600;">{dec_txt}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
