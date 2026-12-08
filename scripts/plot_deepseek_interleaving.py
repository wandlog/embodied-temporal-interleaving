"""Generate 3-panel DeepSeek cloud interleaving & OOO-correction figure."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "results" / "deepseek_cloud" / "deepseek_interleave_corrected.json"
OUT = REPO / "assets" / "figures" / "deepseek_interleave_ooo.png"


def main() -> None:
    d = json.loads(DATA.read_text(encoding="utf-8-sig"))
    keys = ["M1_seq", "M2_stagger", "M3_stagger", "M4_stagger"]
    labels = ["M=1\n(Seq)", "M=2\n(655ms)", "M=3\n(437ms)", "M=4\n(328ms)"]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel A: Live M=4 arrival timeline showing real OOO crossovers caught by Monotonic Gate
    ax = axes[0]
    trace = d["M4_stagger"]["trace"]
    by_arr = sorted(trace, key=lambda r: r["t_recv_ms"])
    max_seq = -1
    dropped_seqs = set()
    for r in by_arr:
        if r["seq"] <= max_seq:
            dropped_seqs.add(r["seq"])
        else:
            max_seq = r["seq"]

    t_min = min(r["t_cap_ms"] for r in trace) / 1000.0
    for r in trace[:20]:
        s = r["seq"]
        tc = r["t_cap_ms"] / 1000.0 - t_min
        tr = r["t_recv_ms"] / 1000.0 - t_min
        is_drop = s in dropped_seqs
        col = "#D64545" if is_drop else "#2B6CB0"
        lw = 2.2 if is_drop else 1.5
        ax.plot([tc, tr], [s, s], color=col, lw=lw, alpha=0.85)
        ax.scatter([tc], [s], color="#718096", s=16, zorder=4)
        ax.scatter([tr], [s], color=col, marker="x" if is_drop else "o", s=34 if is_drop else 22, zorder=5)
    # Legend proxies
    ax.plot([], [], color="#2B6CB0", marker="o", ms=4, label="Accepted (monotonic)")
    ax.plot([], [], color="#D64545", marker="x", ms=5, lw=2, label="Dropped stale (OOO)")
    ax.scatter([], [], color="#718096", s=18, label="Capture t_cap")
    ax.set_xlabel("Wall-clock time (s)")
    ax.set_ylabel("Dispatched frame seq_id")
    ax.set_title("A. Live M=4 Cloud Trace (stagger=328ms)\nMonotonic Gate Drops OOO Arrivals")
    ax.set_yticks(range(0, 20, 2))
    ax.legend(loc="lower right", fontsize=8, frameon=True)

    # Panel B: Control Rate (Hz) & Worst-Case Staleness L_worst (Raw vs Monotonic Gate)
    ax = axes[1]
    x = np.arange(len(keys))
    w = 0.34
    raw_lw = [d[k]["raw"]["L_worst_ms"] / 1000.0 for k in keys]
    gate_lw = [d[k]["monotonic_gate"]["L_worst_ms"] / 1000.0 for k in keys]
    gate_hz = [d[k]["monotonic_gate"]["hz"] for k in keys]
    raw_ooo = [d[k]["raw"]["ooo_pct"] for k in keys]

    b1 = ax.bar(x - w / 2, raw_lw, w, color="#E07A5F", alpha=0.85, label="Raw L_worst (s)")
    b2 = ax.bar(x + w / 2, gate_lw, w, color="#2B6CB0", alpha=0.9, label="Monotonic Gate L_worst (s)")
    for i, (r_v, g_v) in enumerate(zip(raw_lw, gate_lw)):
        ax.text(x[i] - w / 2, r_v + 0.12, f"{r_v:.2f}s", ha="center", va="bottom", fontsize=7.5, color="#9C3D28")
        ax.text(x[i] + w / 2, g_v + 0.12, f"{g_v:.2f}s", ha="center", va="bottom", fontsize=7.5, color="#1A4971", fontweight="bold")
    ax.annotate(
        "Real 6s cloud spike\nrescued (-65%)",
        xy=(2 - w / 2 + 0.05, 6.81),
        xytext=(2.30, 7.15),
        fontsize=7.8,
        fontweight="bold",
        color="#9C3D28",
        arrowprops=dict(arrowstyle="->", color="#9C3D28", lw=1.2),
    )

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(x, gate_hz, color="#2F855A", marker="D", ms=6, lw=2.0, label="Effective Monotonic Hz")
    hz_offsets = [(0.12, -0.18), (0.08, 0.14), (0.08, 0.14), (-0.18, -0.28)]
    for i, (hz, (dx, dy)) in enumerate(zip(gate_hz, hz_offsets)):
        ax2.text(x[i] + dx, hz + dy, f"{hz:.2f}Hz", color="#1E5631", fontsize=8, fontweight="bold")
    ax2.set_ylabel("Effective Monotonic Rate (Hz)", color="#2F855A")
    ax2.set_ylim(0, 3.6)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{lb}\n(raw OOO {ooo:.0f}%)" for lb, ooo in zip(labels, raw_ooo)], fontsize=8)
    ax.set_ylabel("Worst-Case Observation Delay L_worst (s)")
    ax.set_ylim(0, 8.2)
    ax.set_title("B. Tail-Latency Shield & Rate Scaling\n(deepseek-flash 2x256px live API)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5, frameon=True)

    # Panel C: Closed-Loop Replay — Tracking Error vs Jerk across M=1..4 & Correction Strategies
    ax = axes[2]
    styles = [
        ("raw", "Raw (no gate)", "#E07A5F", "o", "--"),
        ("monotonic_gate", "Monotonic Gate", "#2B6CB0", "s", "-"),
        ("gate_expfade", "Gate + ExpFade", "#2F855A", "^", "-"),
        ("gate_expfade_velcomp", "Gate + ExpFade + VelComp", "#6B46C1", "D", "-"),
    ]
    for mode, lab, col, mk, ls in styles:
        xs = [d[k]["sim_tracking"][mode]["rms_jerk"] for k in keys]
        ys = [d[k]["sim_tracking"][mode]["mean_err_cm"] for k in keys]
        ax.plot(xs, ys, color=col, marker=mk, ms=6.5, lw=1.7, ls=ls, label=lab, alpha=0.92)
        if mode == "raw":
            ax.text(xs[0] + 1.4, ys[0] + 0.15, "M1", fontsize=7.5, color=col)
            ax.text(xs[-1] - 5.2, ys[-1] + 0.25, "M4", fontsize=7.5, color=col, fontweight="bold")
        elif mode == "gate_expfade":
            ax.text(xs[0] + 1.3, ys[0] + 0.15, "M1", fontsize=7.5, color=col)
            ax.text(xs[-1] - 3.0, ys[-1] + 0.35, "M4", fontsize=7.8, color=col, fontweight="bold")
        elif mode == "gate_expfade_velcomp":
            ax.text(xs[0] + 1.4, ys[0] - 0.10, "M1", fontsize=7.5, color=col)
            ax.text(xs[-1] - 5.5, ys[-1] - 0.35, "M4", fontsize=7.8, color=col, fontweight="bold")
    ax.set_xlabel("Command RMS Jerk (lower is smoother)")
    ax.set_ylabel("2D Tracking Mean Error (cm)")
    ax.set_title("C. Trace-Driven Control Replay (Figure-8)\nM=4 Gate+ExpFade Cuts Jerk -78%")
    ax.set_xlim(5, 84)
    ax.set_ylim(18.0, 26.8)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180, bbox_inches="tight")
    print(f"Saved figure -> {OUT}")


if __name__ == "__main__":
    main()
