"""Generate publication-grade Temporal Interleaving architecture, Gantt timeline,
ExpFade weight curves, and theoretical tracking-lag verification figure."""

import math
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "assets" / "figures" / "temporal_interleaving_architecture.png"

# Clean engineering palette
C_NAVY = "#1E3A5F"
C_SLATE = "#334155"
C_LIGHT = "#F8FAFC"
C_BORDER = "#CBD5E1"
W_COLS = ["#2563EB", "#0D9488", "#D97706", "#DC2626"]  # W0, W1, W2, W3


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#FFFFFF", ec=C_SLATE, title_c=C_NAVY, lw=1.4, fs=9.2, sub_fs=7.6, title_y=0.66, sub_y=0.30):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=title_c, zorder=4)
        ax.text(x + w / 2, y + h * sub_y, subtitle, ha="center", va="center",
                fontsize=sub_fs, color="#475569", zorder=4, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=title_c, zorder=4)


def draw_arrow(ax, x0, y0, x1, y1, color=C_SLATE, lw=1.5, rad=0.0):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, zorder=5,
    )
    ax.add_patch(arr)


def main() -> None:
    plt.rcParams.update({
        "font.size": 9.0,
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.9,
    })

    fig = plt.figure(figsize=(15.6, 9.4), dpi=200)
    fig.patch.set_facecolor("white")

    # Layout Grid: Top = System Architecture (y: 0.57..0.95),
    # Bottom-Left = Gantt + ExpFade Weight Curves (x: 0.05..0.60, y: 0.07..0.50),
    # Bottom-Right = Theory vs Measured Tracking Lag (x: 0.67..0.97, y: 0.09..0.50)
    ax_arch = fig.add_axes([0.02, 0.56, 0.96, 0.40])
    ax_arch.set_xlim(0, 1.0)
    ax_arch.set_ylim(0, 1.0)
    ax_arch.axis("off")

    ax_arch.text(
        0.50, 0.96,
        "Temporal Interleaving & ExpFade Control Architecture (Zero Cross-Worker Sync)",
        ha="center", va="top", fontsize=13.0, fontweight="bold", color=C_NAVY,
    )

    # 1. Sensor Observation
    draw_box(
        ax_arch, 0.015, 0.34, 0.135, 0.36,
        "Observation\n(100 Hz)",
        "Exterior + Wrist RGB\n7-DoF Joint State\nStamp (seq, t_cap)",
        fc="#F1F5F9", ec="#64748B",
    )

    # 2. Staggered Dispatcher
    draw_box(
        ax_arch, 0.185, 0.34, 0.145, 0.36,
        "Staggered\nDispatcher",
        "Round-Robin M-Way\nInterval dt >= T_p95 / M\nZero Queueing Backlog",
        fc="#EFF6FF", ec="#2563EB", title_c="#1D4ED8",
    )
    draw_arrow(ax_arch, 0.153, 0.52, 0.182, 0.52)

    # 3. M Independent Policy Replicas container
    cont = FancyBboxPatch(
        (0.365, 0.11), 0.215, 0.78,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor="#FAFAFA", edgecolor="#94A3B8", linestyle="--", linewidth=1.2, zorder=1,
    )
    ax_arch.add_patch(cont)
    ax_arch.text(0.4725, 0.855, "M Independent Replicas (Zero Comm)",
                 ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_SLATE, zorder=2)
    ax_arch.text(0.4725, 0.145, "4x4090 VLA | 2x4090 VLM | Cloud API",
                 ha="center", va="center", fontsize=7.5, color="#64748B", style="italic", zorder=2)

    wy_positions = [0.68, 0.52, 0.36, 0.20]
    w_labels = [
        ("Worker 0 (GPU 0)", "t_cap = 0, T, 2T..."),
        ("Worker 1 (GPU 1)", "phase +T/4"),
        ("Worker 2 (GPU 2)", "phase +2T/4"),
        ("Worker 3 (GPU 3)", "phase +3T/4"),
    ]
    for i, (wy, (wt, ws)) in enumerate(zip(wy_positions, w_labels)):
        draw_box(
            ax_arch, 0.382, wy, 0.181, 0.115,
            wt, ws, fc="#FFFFFF", ec=W_COLS[i], title_c=W_COLS[i], lw=1.6, fs=8.3, sub_fs=7.1,
        )
        # Fan-out arrows
        draw_arrow(ax_arch, 0.333, 0.52, 0.379, wy + 0.057, color=W_COLS[i], lw=1.3)
        # Fan-in arrows to Monotonic Gate
        draw_arrow(ax_arch, 0.566, wy + 0.057, 0.614, 0.52, color=W_COLS[i], lw=1.3)

    # 4. Monotonic Sequence Gate
    draw_box(
        ax_arch, 0.617, 0.32, 0.140, 0.40,
        "Monotonic\nSeq Gate",
        "Accept seq > max_seq\nDrop OOO & Stragglers\n0% Regressions\nZero Buffering Wait",
        fc="#FEF2F2", ec="#DC2626", title_c="#B91C1C",
    )

    # 5. ExpFade Action-Chunk Blender
    draw_box(
        ax_arch, 0.788, 0.25, 0.198, 0.54,
        "ExpFade Chunk Blender\n(100 Hz Servo Loop)",
        "Delay-Aligned Index:\nk = round((t - t_cap) / dt_act)\n\nDecay Weight:\nw_i = exp(-delay_i / tau_d) * fade_i\n\nOutput: sum(w_i * a_i) / sum(w_i)",
        fc="#ECFDF5", ec="#059669", title_c="#047857", lw=1.7, fs=8.9, sub_fs=7.3, title_y=0.80, sub_y=0.36,
    )
    draw_arrow(ax_arch, 0.760, 0.52, 0.785, 0.52, color=C_SLATE, lw=1.6)

    # Feedback arrow from Blender bottom to Robot / Observation
    ax_arch.text(0.887, 0.16, "7-DoF Velocity / Pose Command (100 Hz)",
                 ha="center", va="center", fontsize=8.0, fontweight="bold", color="#047857")
    draw_arrow(ax_arch, 0.887, 0.255, 0.887, 0.19, color="#059669", lw=1.6)

    # Closed-loop return line at bottom of arch panel
    ax_arch.plot([0.887, 0.887, 0.082, 0.082], [0.13, 0.04, 0.04, 0.325],
                 color="#64748B", lw=1.2, ls=":", zorder=2)
    draw_arrow(ax_arch, 0.082, 0.29, 0.082, 0.335, color="#64748B", lw=1.2)
    ax_arch.text(0.48, 0.055, "Closed-Loop Physical Feedback (Franka Panda 7-DoF)",
                 ha="center", va="bottom", fontsize=7.8, color="#475569")

    # =========================================================================
    # BOTTOM-LEFT: Exact Timing Gantt (M=1 vs M=4) + ExpFade Weight Decay
    # =========================================================================
    gs_left = fig.add_gridspec(3, 1, left=0.06, right=0.59, bottom=0.07, top=0.51,
                               height_ratios=[0.75, 1.45, 1.35], hspace=0.14)
    ax_m1 = fig.add_subplot(gs_left[0])
    ax_m4 = fig.add_subplot(gs_left[1], sharex=ax_m1)
    ax_wt = fig.add_subplot(gs_left[2], sharex=ax_m1)

    T_inf = 120.0  # ms
    dt_m4 = 30.0   # ms
    t_max = 360.0  # ms

    # M=1 Async strip
    for k in range(3):
        t0 = k * T_inf
        ax_m1.barh(0, T_inf, left=t0, height=0.52, color="#64748B", alpha=0.82, edgecolor="#334155", lw=1.0)
        ax_m1.text(t0 + T_inf / 2, 0, f"W0 #{k}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        arr_t = t0 + T_inf
        if arr_t <= t_max:
            ax_m1.axvline(arr_t, color="#475569", ls="--", lw=0.9, alpha=0.6)
    ax_m1.set_yticks([0])
    ax_m1.set_yticklabels(["M=1\nAsync"], fontsize=8.5, fontweight="bold")
    ax_m1.set_ylim(-0.55, 0.78)
    ax_m1.set_title("A. Temporal Interleaving Timeline (T_inf = 120 ms): M=1 (8.3 Hz) vs M=4 (33.3 Hz) + ExpFade Weights",
                    fontsize=9.8, fontweight="bold", color=C_NAVY, loc="left", pad=6)
    ax_m1.text(358, 0.44, "L_avg = 1.50 T_inf (180 ms)  |  L_worst = 2.00 T_inf (240 ms)",
               ha="right", va="bottom", fontsize=7.5, color="#475569", fontweight="bold")
    ax_m1.spines["top"].set_visible(False)
    ax_m1.spines["right"].set_visible(False)
    plt.setp(ax_m1.get_xticklabels(), visible=False)

    # M=4 Staggered strip
    arrivals = []  # (seq, worker_idx, t_cap, t_arr)
    for seq in range(9):
        wi = seq % 4
        t0 = seq * dt_m4
        t_arr = t0 + T_inf
        if t0 < t_max:
            bar_w = min(T_inf, t_max - t0)
            ax_m4.barh(3 - wi, bar_w, left=t0, height=0.62, color=W_COLS[wi], alpha=0.85, edgecolor="white", lw=0.8)
            if bar_w >= 45:
                ax_m4.text(t0 + bar_w / 2, 3 - wi, f"#{seq}", ha="center", va="center",
                           color="white", fontsize=7.6, fontweight="bold")
        if t_arr <= t_max:
            arrivals.append((seq, wi, t0, t_arr))
            ax_m4.axvline(t_arr, color=W_COLS[wi], ls=":", lw=0.9, alpha=0.55)
            ax_wt.axvline(t_arr, color=W_COLS[wi], ls=":", lw=0.8, alpha=0.4)

    ax_m4.set_yticks([3, 2, 1, 0])
    ax_m4.set_yticklabels(["W0", "W1", "W2", "W3"], fontsize=8.3, fontweight="bold")
    ax_m4.set_ylim(-0.6, 4.25)
    ax_m4.text(358, 3.76, "Arrival every dt = 30 ms (4x rate) -> L_avg = 1.125 T_inf (135 ms), L_worst = 150 ms",
               ha="right", va="center", fontsize=7.4, color="#1E3A5F", fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.18", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.8))
    ax_m4.spines["top"].set_visible(False)
    ax_m4.spines["right"].set_visible(False)
    plt.setp(ax_m4.get_xticklabels(), visible=False)

    # ExpFade normalized weight curves over exact same time axis!
    ts = np.linspace(0, t_max, 1200)
    tau_d = 40.0
    t_fade = 30.0
    raw_w = np.zeros((4, len(ts)))
    for i_t, t in enumerate(ts):
        # For each worker, find its most recent arrived chunk at time t
        for wi in range(4):
            cands = [a for a in arrivals if a[1] == wi and a[3] <= t]
            if not cands:
                continue
            seq, _, t_cap, t_arr = cands[-1]
            staleness = max(0.0, (t - t_cap) - T_inf)
            fade = min(1.0, max(0.0, (t - t_arr) / t_fade))
            raw_w[wi, i_t] = math.exp(-staleness / tau_d) * fade
    w_sum = np.maximum(raw_w.sum(axis=0, keepdims=True), 1e-9)
    norm_w = np.where(raw_w.sum(axis=0, keepdims=True) > 1e-6, raw_w / w_sum, 0.0)

    for wi in range(4):
        ax_wt.plot(ts, norm_w[wi], color=W_COLS[wi], lw=1.8, label=f"w_{wi}")
        ax_wt.fill_between(ts, 0, norm_w[wi], color=W_COLS[wi], alpha=0.08)

    ax_wt.set_xlim(0, t_max)
    ax_wt.set_ylim(0, 1.08)
    ax_wt.set_xlabel("Wall-Clock Time t (ms)", fontsize=9.0, fontweight="bold")
    ax_wt.set_ylabel("Norm. Weight\nw_i(t)", fontsize=8.3, fontweight="bold")
    ax_wt.grid(True, alpha=0.22)
    ax_wt.spines["top"].set_visible(False)
    ax_wt.spines["right"].set_visible(False)
    ax_wt.legend(loc="upper left", ncol=2, fontsize=7.3, frameon=True,
                 title="ExpFade\n(tau=40, fade=30ms)", title_fontsize=7.2)

    # =========================================================================
    # BOTTOM-RIGHT: Closed-Form Theoretical vs Measured Tracking Distance
    # =========================================================================
    ax_th = fig.add_axes([0.665, 0.09, 0.31, 0.41])
    Kp = 6.0
    v_mean = 0.156   # 1.0x Figure-8 exact mean speed (m/s)
    tau_act = 0.095  # 95 ms Franka PD/impedance actuator lag
    eps0 = 0.022     # 2.2 cm static LoRA perception/IK floor

    L_grid = np.linspace(0.115, 0.230, 300)
    # Full open-loop static-chunk theoretical curve: e_ss = sqrt((v/Kp * exp(Kp*L) + v*tau_act)^2 + eps0^2)
    e_chunk = np.hypot((v_mean / Kp) * np.exp(Kp * L_grid) + v_mean * tau_act, eps0) * 100.0
    # Ideal linear delay-only closed-loop curve (no chunk gain attenuation): e_lin = sqrt((v*(1/Kp + L + tau_act))^2 + eps0^2)
    e_linear = np.hypot(v_mean * (1.0 / Kp + L_grid + tau_act), eps0) * 100.0

    ax_th.plot(L_grid * 1000, e_chunk, color=C_NAVY, lw=2.3,
               label=r"Theory (static chunk): $\sqrt{(\frac{\bar{v}}{K_p}e^{K_p L_{\mathrm{eff}}} + \bar{v}\tau_{\mathrm{act}})^2 + \epsilon_0^2}$")
    ax_th.plot(L_grid * 1000, e_linear, color="#64748B", lw=1.4, ls="--",
               label=r"Ideal linear lag (no chunk decay): $\bar{v}(\frac{1}{K_p}+L_{\mathrm{eff}}+\tau_{\mathrm{act}})$")
    ax_th.fill_between(L_grid * 1000, e_linear, e_chunk, color="#F59E0B", alpha=0.14,
                       label="Nonlinear chunk gain-decay penalty")

    # Overlay exact 4x4090 measured points (1.0x Figure-8)
    pts = [
        ("M4_Last",       135.0, 7.76, W_COLS[3], "o", (-10, -25)),
        ("M4_ExpDecay",   146.9, 8.22, W_COLS[1], "^", (10, -20)),
        ("M2_Last",       150.0, 8.48, W_COLS[0], "s", (-46, 10)),
        ("M4_ExpFade",    163.1, 8.67, "#059669", "D", (12, -16)),
        ("M1_Async",      180.0, 9.37, "#475569", "X", (-46, 11)),
    ]
    for name, lx, ey, col, mk, (ox, oy) in pts:
        ax_th.scatter([lx], [ey], color=col, marker=mk, s=58, edgecolor="white", linewidth=0.8, zorder=6)
        ax_th.annotate(
            f"{name}\n({ey:.2f}cm)",
            xy=(lx, ey), xytext=(ox, oy), textcoords="offset points",
            fontsize=7.3, fontweight="bold", color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7),
        )

    # Mark theoretical T_inf hard floor cleanly in lower open area
    ax_th.axvline(120.0, color="#DC2626", ls=":", lw=1.1, alpha=0.75)
    ax_th.text(121.8, 5.72, "Hard floor\nL = T_inf (120 ms)", fontsize=7.2, color="#B91C1C", fontweight="bold")

    ax_th.set_title("B. Theoretical vs Real 4x4090 Tracking Error\n(1.0x Figure-8, Max Fit Residual < 3 mm)",
                    fontsize=9.6, fontweight="bold", color=C_NAVY, loc="left", pad=6)
    ax_th.set_xlabel("Effective Observation Delay L_eff (ms, AoI)", fontsize=8.8, fontweight="bold")
    ax_th.set_ylabel("Mean 2D Tracking Distance e_ss (cm)", fontsize=8.8, fontweight="bold")
    ax_th.set_xlim(115, 215)
    ax_th.set_ylim(5.5, 12.2)
    ax_th.grid(True, alpha=0.25)
    ax_th.spines["top"].set_visible(False)
    ax_th.spines["right"].set_visible(False)
    ax_th.legend(loc="upper left", fontsize=7.0, frameon=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"Saved architecture figure -> {OUT}")


if __name__ == "__main__":
    main()
