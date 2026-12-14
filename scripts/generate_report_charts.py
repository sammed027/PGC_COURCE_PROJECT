"""Generate clean Matplotlib charts from real experiment CSVs for the report and PPTX."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.config import ARCH_DOCS_DIR, RESULTS_DIR


COLORS = {
    "FCFS": "#F59E0B",
    "Round Robin": "#38BDF8",
    "Weighted Round Robin": "#10B981",
}


def _style_ax(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=12, fontweight="bold", color="#0F172A", pad=10)
    ax.set_xlabel(xlabel, fontsize=10, color="#334155")
    ax.set_ylabel(ylabel, fontsize=10, color="#334155")
    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main() -> None:
    charts_dir = ARCH_DOCS_DIR / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Experiment A: First 40 Dispatches + Fairness Indices
    exp_a = pd.read_csv(RESULTS_DIR / "exp_a_fairness_stress_summary.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), facecolor="white")

    scheds = exp_a["scheduler_name"].tolist()
    x = np.arange(len(scheds))
    w = 0.25
    ax1.bar(x - w, exp_a["window_model_a_dispatches"], width=w, label="Model A", color="#38BDF8")
    ax1.bar(x, exp_a["window_model_b_dispatches"], width=w, label="Model B", color="#818CF8")
    ax1.bar(x + w, exp_a["window_model_c_dispatches"], width=w, label="Model C", color="#10B981")
    ax1.set_xticks(x)
    ax1.set_xticklabels(scheds, fontsize=9)
    ax1.legend(frameon=False)
    _style_ax(ax1, "Exp A: First 40 Dispatches per Model", "Scheduler", "Dispatches (out of 40)")

    w2 = 0.34
    b1 = ax2.bar(x - w2 / 2, exp_a["jains_fairness_index"], width=w2, label="Equal Jain's Index", color="#38BDF8")
    b2 = ax2.bar(x + w2 / 2, exp_a["weighted_fairness_index"], width=w2, label="Weighted Jain's Index", color="#10B981")
    ax2.set_xticks(x)
    ax2.set_xticklabels(scheds, fontsize=9)
    ax2.set_ylim(0, 1.18)
    ax2.legend(frameon=False)
    for bar in list(b1) + list(b2):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{bar.get_height():.3f}", ha="center", fontsize=8)
    _style_ax(ax2, "Exp A: Equal vs Weighted Fairness", "Scheduler", "Fairness Index (0 to 1)")

    fig.tight_layout()
    fig.savefig(charts_dir / "chart_exp_a_fairness.png", dpi=220)
    plt.close(fig)

    # 2. Experiment B & C: Realistic p95 wait + Sustained Throughput & Wait
    exp_b = pd.read_csv(RESULTS_DIR / "exp_b_realistic_arrivals_summary.csv")
    exp_c = pd.read_csv(RESULTS_DIR / "exp_c_sustained_load_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), facecolor="white")
    bars1 = ax1.bar(exp_c["scheduler_name"], exp_c["throughput_req_per_sec"], color=[COLORS[s] for s in exp_c["scheduler_name"]], width=0.5)
    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 18, f"{bar.get_height():.1f}", ha="center", fontsize=9)
    ax1.set_ylim(0, max(exp_c["throughput_req_per_sec"]) * 1.18)
    _style_ax(ax1, "Exp C: Sustained Load Throughput (450 reqs)", "Scheduler", "Throughput (req/s)")

    bars2 = ax2.bar(exp_b["scheduler_name"], exp_b["p95_waiting_time_ms"], color=[COLORS[s] for s in exp_b["scheduler_name"]], width=0.5)
    for bar in bars2:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15, f"{bar.get_height():.2f} ms", ha="center", fontsize=9)
    ax2.set_ylim(0, max(exp_b["p95_waiting_time_ms"]) * 1.18)
    _style_ax(ax2, "Exp B: Realistic Arrivals p95 Waiting Time", "Scheduler", "p95 Wait (ms)")

    fig.tight_layout()
    fig.savefig(charts_dir / "chart_exp_bc_performance.png", dpi=220)
    plt.close(fig)

    # 3. Experiment D: Repeated High-Contention Mean +/- Std
    exp_d = pd.read_csv(RESULTS_DIR / "exp_d_high_contention_summary.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), facecolor="white")
    bars1 = ax1.bar(
        exp_d["scheduler_name"],
        exp_d["throughput_mean"],
        yerr=exp_d["throughput_std"],
        capsize=5,
        color=[COLORS[s] for s in exp_d["scheduler_name"]],
        width=0.5,
    )
    ax1.set_ylim(0, max(exp_d["throughput_mean"] + exp_d["throughput_std"]) * 1.18)
    for bar, std in zip(bars1, exp_d["throughput_std"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 20, f"{bar.get_height():.1f}", ha="center", fontsize=9)
    _style_ax(ax1, "Exp D: Mean Throughput ± Std (5 Trials x 1,500)", "Scheduler", "Throughput (req/s)")

    bars2 = ax2.bar(
        exp_d["scheduler_name"],
        exp_d["waiting_ms_mean"],
        yerr=exp_d["waiting_ms_std"],
        capsize=5,
        color=[COLORS[s] for s in exp_d["scheduler_name"]],
        width=0.5,
    )
    ax2.set_ylim(0, max(exp_d["waiting_ms_mean"] + exp_d["waiting_ms_std"]) * 1.18)
    for bar, std in zip(bars2, exp_d["waiting_ms_std"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 10, f"{bar.get_height():.1f} ms", ha="center", fontsize=9)
    _style_ax(ax2, "Exp D: Mean Waiting Time ± Std (5 Trials x 1,500)", "Scheduler", "Waiting Time (ms)")

    fig.tight_layout()
    fig.savefig(charts_dir / "chart_exp_d_contention.png", dpi=220)
    plt.close(fig)

    # 4. Experiment E: Sequential vs AsyncInferQueue
    exp_e = pd.read_csv(RESULTS_DIR / "exp_e_seq_async_summary.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), facecolor="white")
    short_labels = ["Sequential\n(InferRequest)", "Asynchronous\n(AsyncInferQueue, jobs=4)"]
    bars1 = ax1.bar(short_labels, exp_e["throughput_req_per_sec"], color=["#F59E0B", "#10B981"], width=0.45)
    ax1.set_ylim(0, max(exp_e["throughput_req_per_sec"]) * 1.18)
    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50, f"{bar.get_height():.1f}", ha="center", fontsize=9)
    _style_ax(ax1, "Exp E: Throughput (600 Requests on GPU.0)", "Execution Mode", "Throughput (req/s)")

    bars2 = ax2.bar(short_labels, exp_e["completion_time_sec"], color=["#F59E0B", "#10B981"], width=0.45)
    ax2.set_ylim(0, max(exp_e["completion_time_sec"]) * 1.2)
    for bar in bars2:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{bar.get_height():.4f} s", ha="center", fontsize=9)
    _style_ax(ax2, "Exp E: Batch Completion Time (Lower is Better)", "Execution Mode", "Completion Time (s)")

    fig.tight_layout()
    fig.savefig(charts_dir / "chart_exp_e_seq_async.png", dpi=220)
    plt.close(fig)

    print(f"Generated 4 report/presentation charts in {charts_dir}")


if __name__ == "__main__":
    main()
