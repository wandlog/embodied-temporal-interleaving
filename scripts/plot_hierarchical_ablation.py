"""Generate 3-panel hierarchical dual-system ablation figure (A0..A3 across S1/S2/S3)."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "results" / "hierarchical" / "hierarchical_metrics.json"
OUT = REPO / "assets" / "figures" / "hierarchical_dual_loop_ablation.png"

MODES = [
    ("A0_Serial_M1_Sync", "A0\nSerial+M1"),
    ("A1_Serial_M2_ExpFade", "A1\nSerial+M2"),
    ("A2_Async_NoEpochGate", "A2\nAsync-NoGate"),
    ("A3_Full_DualLoop", "A3\nFull DualLoop"),
]
COLS = ["#64748B", "#2563EB", "#D97706", "#059669"]


def main() -> None:
    rows = json.loads(DATA.read_text(encoding="utf-8-sig"))
    by_key = {(r["scenario"], r["mode"]): r for r in rows}
    scenarios = sorted(set(r["scenario"] for r in rows))
    sc_titles = {
        "S1": "S1: 3-Cube Dynamic\nSwitch",
        "S2": "S2: 6-Stage Hurdle\nSort",
        "S3": "S3: Slip Perturb +\nStraggler",
    }

    plt.rcParams.update({
        "font.size": 9.0,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.1), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel A: Stacked Total Wall Time = Active Exec + Recovery Wait + Blocking Cloud Freeze
    ax = axes[0]
    x = np.arange(len(scenarios))
    w = 0.19
    max_tot = 0.0
    for mi, (mk, mlab) in enumerate(MODES):
        off = (mi - 1.5) * w
        exec_v = [by_key.get((s, mk), {}).get("exec_time_s", 0.0) for s in scenarios]
        rw_v = [by_key.get((s, mk), {}).get("replan_wait_s", 0.0) for s in scenarios]
        act_v = [max(0.0, e - rw) for e, rw in zip(exec_v, rw_v)]
        frz_v = [by_key.get((s, mk), {}).get("cloud_freeze_s", 0.0) for s in scenarios]
        ok_v = [by_key.get((s, mk), {}).get("success", False) for s in scenarios]
        ax.bar(x + off, act_v, w * 0.92, color=COLS[mi], alpha=0.92, label=mlab.replace("\n", " "))
        ax.bar(x + off, rw_v, w * 0.92, bottom=act_v, color=COLS[mi], alpha=0.55, hatch="...", edgecolor=COLS[mi], lw=0.6)
        ax.bar(x + off, frz_v, w * 0.92, bottom=exec_v, color=COLS[mi], alpha=0.25, hatch="///", edgecolor=COLS[mi], lw=0.7)
        for ev, fv in zip(exec_v, frz_v):
            max_tot = max(max_tot, ev + fv)
        for si, (ev, fv, ok) in enumerate(zip(exec_v, frz_v, ok_v)):
            tot = ev + fv
            mark = "P" if ok else "F"
            mc = "#065F46" if ok else "#991B1B"
            ax.text(x[si] + off, tot + 1.0, f"{tot:.1f}s\n({mark})", ha="center", va="bottom", fontsize=6.4, color=mc, fontweight="bold")
    h_a, l_a = ax.get_legend_handles_labels()
    h_a += [
        Patch(facecolor="#CBD5E1", hatch="...", edgecolor="#475569", lw=0.6, label="Dotted = Replan Wait"),
        Patch(facecolor="#E2E8F0", hatch="///", edgecolor="#475569", lw=0.7, label="Hatched = Cloud Freeze"),
    ]
    l_a += ["Dotted = Replan Wait", "Hatched = Cloud Freeze"]
    ax.set_xticks(x)
    ax.set_xticklabels([sc_titles.get(s, s) for s in scenarios], fontsize=8.4)
    ax.set_ylabel("Total Wall Time (s)")
    ax.set_title("A. Wall-Clock Time & Cloud Blocking\n(P=PASS, F=FAIL; Solid=Active Exec)")
    ax.set_ylim(0, max(12.0, max_tot * 1.24))
    ax.legend(h_a, l_a, loc="upper left", fontsize=6.8, frameon=True, ncol=1)

    # Panel B: Cross-Stage Switch Window RMS Jerk (300 ms post-switch) & Zombie Chunk Drops
    ax = axes[1]
    max_sw = 0.0
    for mi, (mk, mlab) in enumerate(MODES):
        off = (mi - 1.5) * w
        vals = [by_key.get((s, mk), {}).get("switch_jerk_rms", 0.0) for s in scenarios]
        zmb = [by_key.get((s, mk), {}).get("dropped_zombie_chunks", 0) for s in scenarios]
        max_sw = max(max_sw, max(vals) if vals else 0.0)
        ax.bar(x + off, vals, w * 0.92, color=COLS[mi], alpha=0.92, label=mlab.replace("\n", " "))
        for si, (v, z) in enumerate(zip(vals, zmb)):
            txt = f"{v:.0f}" + (f"\n(-{z}z)" if (mk == "A3_Full_DualLoop" and z > 0) else "")
            ax.text(x[si] + off, v + 18.0, txt, ha="center", va="bottom", fontsize=6.4, color=COLS[mi], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([sc_titles.get(s, s) for s in scenarios], fontsize=8.4)
    ax.set_ylabel("Switch-Window Joint RMS Jerk (rad/s^3)")
    ax.set_title("B. Cross-Stage Transition Jerk (300 ms)\n(-Nz = Zombie Chunks Dropped by EpochGate)")
    ax.set_ylim(0, max(20.0, max_sw * 1.22))
    ax.legend(loc="upper left", fontsize=7.0, frameon=True)

    # Panel C: Inter-Stage Blocking Stall vs Mean Switch-Window Jerk (Summary per Mode)
    ax = axes[2]
    xm = np.arange(len(MODES))
    avg_stall = [float(np.mean([by_key.get((s, mk), {}).get("inter_stage_stall_sum_s", 0.0) for s in scenarios])) for mk, _ in MODES]
    avg_sw = [float(np.mean([by_key.get((s, mk), {}).get("switch_jerk_rms", 0.0) for s in scenarios])) for mk, _ in MODES]
    pass_cnt = [sum(1 for s in scenarios if by_key.get((s, mk), {}).get("success", False)) for mk, _ in MODES]

    ax.bar(xm - 0.16, avg_stall, 0.32, color=COLS, alpha=0.88, label="Mean Inter-Stage Stall (s)")
    for i, st in enumerate(avg_stall):
        dy_s = 0.55 if i == 1 else 0.35
        ax.text(xm[i] - 0.16, st + dy_s, f"{st:.1f}s", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=COLS[i])
    ax.set_xticks(xm)
    ax.set_xticklabels([f"{ml}\n({pc}/{len(scenarios)} PASS)" for (_, ml), pc in zip(MODES, pass_cnt)], fontsize=7.6)
    ax.set_ylabel("Mean Inter-Stage Blocking Stall (s)")
    ax.set_ylim(0, max(5.0, max(avg_stall) * 1.38))

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(xm + 0.14, avg_sw, color="#1E293B", marker="D", ms=6.2, lw=2.0, label="Mean Switch Jerk RMS")
    for i, jk in enumerate(avg_sw):
        dy_j = -52.0 if i == 1 else 28.0
        va_j = "top" if i == 1 else "bottom"
        ax2.text(xm[i] + 0.14, jk + dy_j, f"{jk:.0f}", ha="center", va=va_j, fontsize=7.6, color="#1E293B", fontweight="bold")
    ax2.set_ylabel("Mean Switch-Window RMS Jerk (rad/s^3)", color="#1E293B")
    ax2.set_ylim(0, max(20.0, max(avg_sw) * 1.38))

    ax.set_title("C. Inter-Stage Stall vs Switch Smoothness\n(Averaged Across S1 / S2 / S3)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.0, frameon=True)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180, bbox_inches="tight")
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
