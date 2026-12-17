"""Generate 2x2 publication-grade figure for the 65-episode LIBERO public benchmark:
  - Panel A: Official LIBERO-10 (40 eps) per-task completion time (M1_Sync_K5 vs M2_Interleave_ExpFade)
  - Panel B: Official LIBERO-10 (40 eps) per-task action-space RMS jerk
  - Panel C: LIBERO-Chain (25 eps) BDDL sub-goal completion rate (%) vs inter-stage blocking stall (s)
  - Panel D: LIBERO-Chain (25 eps) stacked wall-clock time breakdown across L1-L5 (A0..A3)
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

REPO = Path(__file__).resolve().parents[1]
L10_PATH = REPO / "results" / "hierarchical" / "libero10_40ep_metrics.json"
CHAIN_PATH = REPO / "results" / "hierarchical" / "libero_chain_25ep_metrics.json"
OUT = REPO / "assets" / "figures" / "libero_hierarchical_65ep_ablation.png"

MODES_5 = [
    ("B0_Flat_Pi05", "B0\nFlat pi0.5"),
    ("A0_Serial_M1_Sync", "A0\nSerial+M1"),
    ("A1_Serial_M2_ExpFade", "A1\nSerial+M2"),
    ("A2_Async_NoEpochGate", "A2\nAsync-NoGate"),
    ("A3_Full_DualLoop", "A3\nFull DualLoop"),
]
COLS_5 = ["#94A3B8", "#64748B", "#2563EB", "#D97706", "#059669"]


def main() -> None:
    l10 = json.loads(L10_PATH.read_text(encoding="utf-8"))
    chain = json.loads(CHAIN_PATH.read_text(encoding="utf-8"))["chain"]

    plt.rcParams.update({
        "font.size": 9.0,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.2), dpi=180)
    fig.patch.set_facecolor("white")

    # ---- Panel A: LIBERO-10 Per-Task Mean Exec Time ----
    ax = axes[0, 0]
    tids = list(range(10))
    xt = np.arange(10)
    w = 0.36
    m1_t = [np.mean([r["exec_time_s"] for r in l10 if r["task_id"] == i and r["mode"] == "M1_Sync_K5"]) for i in tids]
    m2_t = [np.mean([r["exec_time_s"] for r in l10 if r["task_id"] == i and r["mode"] == "M2_Interleave_ExpFade"]) for i in tids]
    m1_sr = [sum(r["success"] for r in l10 if r["task_id"] == i and r["mode"] == "M1_Sync_K5") for i in tids]
    m2_sr = [sum(r["success"] for r in l10 if r["task_id"] == i and r["mode"] == "M2_Interleave_ExpFade") for i in tids]

    ax.bar(xt - w / 2, m1_t, w, color="#64748B", alpha=0.90, label="M1_Sync_K5 (official replan=5)")
    ax.bar(xt + w / 2, m2_t, w, color="#059669", alpha=0.92, label="M2_Interleave_ExpFade (20 Hz)")
    for i in tids:
        ax.text(xt[i] - w / 2, m1_t[i] + 0.4, f"{m1_t[i]:.1f}", ha="center", va="bottom", fontsize=6.6, color="#334155")
        ax.text(xt[i] + w / 2, m2_t[i] + 0.4, f"{m2_t[i]:.1f}", ha="center", va="bottom", fontsize=6.6, color="#065F46", fontweight="bold")
        if m1_sr[i] < 2:
            ax.text(xt[i] - w / 2, 1.0, f"{m1_sr[i]}/2", ha="center", va="bottom", fontsize=6.0, color="white", fontweight="bold")
        if m2_sr[i] < 2:
            ax.text(xt[i] + w / 2, 1.0, f"{m2_sr[i]}/2", ha="center", va="bottom", fontsize=6.0, color="white", fontweight="bold")

    ax.set_xticks(xt)
    ax.set_xticklabels([f"T{i}" for i in tids], fontsize=8.6)
    ax.set_xlabel("Official LIBERO-10 Task ID (2 trials/task; unlabeled bars = 2/2 PASS)")
    ax.set_ylabel("Mean Episode Execution Time (s)")
    ax.set_title("A. Official LIBERO-10 (40 eps): Completion Time\nM1 17.77s -> M2 13.92s (-21.7% all, -25.3% passed)")
    ax.set_ylim(0, 31.5)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True)
    ax.text(
        0.98, 0.94,
        "SR: 18/20 (90.0%) vs 18/20 (90.0%)\nSync wait: 102.3 -> 0.0 steps",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor="#059669", lw=0.8),
    )

    # ---- Panel B: LIBERO-10 Per-Task Action Jerk RMS ----
    ax = axes[0, 1]
    m1_j = [np.mean([r["action_jerk_rms"] for r in l10 if r["task_id"] == i and r["mode"] == "M1_Sync_K5"]) for i in tids]
    m2_j = [np.mean([r["action_jerk_rms"] for r in l10 if r["task_id"] == i and r["mode"] == "M2_Interleave_ExpFade"]) for i in tids]
    ax.bar(xt - w / 2, m1_j, w, color="#64748B", alpha=0.90, label="M1_Sync_K5 (mean 183.0)")
    ax.bar(xt + w / 2, m2_j, w, color="#059669", alpha=0.92, label="M2_Interleave_ExpFade (mean 47.4)")
    for i in tids:
        ax.text(xt[i] - w / 2, m1_j[i] + 3.5, f"{m1_j[i]:.0f}", ha="center", va="bottom", fontsize=6.6, color="#334155")
        ax.text(xt[i] + w / 2, m2_j[i] + 3.5, f"{m2_j[i]:.0f}", ha="center", va="bottom", fontsize=6.6, color="#065F46", fontweight="bold")
    ax.set_xticks(xt)
    ax.set_xticklabels([f"T{i}" for i in tids], fontsize=8.6)
    ax.set_xlabel("Official LIBERO-10 Task ID (pi05_libero, T_inf ~ 81-89 ms @ 20 Hz)")
    ax.set_ylabel("6-DoF Action-Space RMS Jerk")
    ax.set_title("B. Official LIBERO-10 (40 eps): Control Smoothness\nExpFade cuts action jerk by -74.1% (183.0 -> 47.4)")
    ax.set_ylim(0, 265)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    # ---- Panel C: LIBERO-Chain Sub-Goal Completion vs Inter-Stage Stall ----
    ax = axes[1, 0]
    xm = np.arange(len(MODES_5))
    sg_pct, sg_lbl, pass_cnt, avg_stall, avg_jerk = [], [], [], [], []
    for mk, _ in MODES_5:
        rs = [r for r in chain if r["mode"] == mk]
        sd = sum(r["subgoals_done"] for r in rs)
        st = sum(r["subgoals_total"] for r in rs)
        sg_pct.append(100.0 * sd / st)
        sg_lbl.append(f"{sd}/{st}\n({100.0*sd/st:.1f}%)")
        pass_cnt.append(sum(r["success"] for r in rs))
        avg_stall.append(float(np.mean([r["inter_stage_stall_sum_s"] for r in rs])))
        nz = [r["action_jerk_rms"] for r in rs if r["action_jerk_rms"] > 0]
        avg_jerk.append(float(np.mean(nz)) if nz else 0.0)

    bars = ax.bar(xm - 0.16, sg_pct, 0.34, color=COLS_5, alpha=0.92, label="BDDL Sub-Goal Completion (%)")
    for i, (pct, lbl) in enumerate(zip(sg_pct, sg_lbl)):
        ax.text(xm[i] - 0.16, pct + 2.2, lbl, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=COLS_5[i] if i > 0 else "#475569")
    ax.set_xticks(xm)
    ax.set_xticklabels([f"{ml}\n({pc}/5 PASS)" for (_, ml), pc in zip(MODES_5, pass_cnt)], fontsize=7.7)
    ax.set_ylabel("Official BDDL Sub-Goals Satisfied (%)")
    ax.set_ylim(0, 114)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.bar(xm + 0.20, avg_stall, 0.28, color="#F59E0B", alpha=0.45, hatch="///", edgecolor="#B45309", lw=0.8, label="Mean Inter-Stage Stall (s)")
    for i, st_v in enumerate(avg_stall):
        ax2.text(xm[i] + 0.20, st_v + 0.25, f"{st_v:.1f}s", ha="center", va="bottom", fontsize=7.0, color="#92400E", fontweight="bold")
    ax2.set_ylabel("Mean Inter-Stage Blocking Stall (s)", color="#92400E")
    ax2.set_ylim(0, 11.2)

    ax.set_title("C. LIBERO-Chain (25 eps, 17 BDDL Sub-Goals/Mode)\nFlat VLA 11.8% vs DualLoop 82.4-88.2% (0.0s stall)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.2, frameon=True)

    # ---- Panel D: LIBERO-Chain Stacked Wall-Clock Time (A0..A3) ----
    ax = axes[1, 1]
    scs = ["L1", "L2", "L3", "L4", "L5"]
    sc_labels = [
        "L1: 4-Task\nKitchen",
        "L2: Drawer\n+ 3 Tasks",
        "L3: 4-Obj\nBasket",
        "L4: Perturb\n+ Straggler",
        "L5: Mid-Air\nPreempt",
    ]
    by_k = {(r["scenario"], r["mode"]): r for r in chain}
    xs = np.arange(len(scs))
    ws = 0.19
    for mi, (mk, mlab) in enumerate(MODES_5[1:]):
        col = COLS_5[mi + 1]
        off = (mi - 1.5) * ws
        ex = [by_k[(s, mk)]["exec_time_s"] for s in scs]
        rw = [by_k[(s, mk)]["replan_wait_s"] for s in scs]
        ac = [max(0.0, e - r) for e, r in zip(ex, rw)]
        fz = [by_k[(s, mk)]["cloud_freeze_s"] for s in scs]
        ax.bar(xs + off, ac, ws * 0.92, color=col, alpha=0.92, label=mlab.replace("\n", " "))
        ax.bar(xs + off, rw, ws * 0.92, bottom=ac, color=col, alpha=0.52, hatch="...", edgecolor=col, lw=0.6)
        ax.bar(xs + off, fz, ws * 0.92, bottom=ex, color=col, alpha=0.25, hatch="///", edgecolor=col, lw=0.7)
        for si, s in enumerate(scs):
            r = by_k[(s, mk)]
            tot = r["total_wall_s"]
            tag = "P" if r["success"] else f"{r['subgoals_done']}/{r['subgoals_total']}"
            if s == "L5" and mk == "A0_Serial_M1_Sync":
                tag = "0/4*"
            mc = "#065F46" if r["success"] else "#991B1B"
            ax.text(xs[si] + off, tot + 1.0, f"{tot:.0f}s\n({tag})", ha="center", va="bottom", fontsize=6.0, color=mc, fontweight="bold")

    hd, ld = ax.get_legend_handles_labels()
    hd += [
        Patch(facecolor="#CBD5E1", hatch="...", edgecolor="#475569", lw=0.6),
        Patch(facecolor="#E2E8F0", hatch="///", edgecolor="#475569", lw=0.7),
    ]
    ld += ["Dotted = Replan Wait", "Hatched = Cloud Freeze"]
    ax.set_xticks(xs)
    ax.set_xticklabels(sc_labels, fontsize=8.2)
    ax.set_ylabel("Total Wall-Clock Time (s)")
    ax.set_title("D. LIBERO-Chain Wall-Clock Time Breakdown (A0..A3)\n(P=PASS; *L5 A0 returned empty [] at init)")
    ax.set_ylim(0, 82)
    ax.legend(hd, ld, loc="upper left", fontsize=6.8, frameon=True, ncol=3)

    fig.tight_layout(pad=1.6)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180, bbox_inches="tight")
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
