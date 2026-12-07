#!/usr/bin/env python3
"""
fig6_top_sites_scorecard.py
===========================
Generates Figure 6: Dedicated 1x3 quantitative comparison of the Top-5 candidate
Arcadia landing sites across fixed-depth exposure probability/RAI, burial depth/uncertainty,
and 64 ppd slope vs. 100-m THEMIS thermal inertia.

Outputs:
- figures/fig6_top_sites_scorecard.pdf (TrueType vector PDF)
- figures/fig6_top_sites_scorecard.png (1000 dpi RGB, >= 7480 px)
- asr-submission/Figure_6.png (byte-identical mirror)

Usage:
    python3 scripts/04_visualization/fig6_top_sites_scorecard.py
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_utils as pu  # noqa: E402

OUT_PNG = "figures/fig6_top_sites_scorecard.png"
OUT_PDF = "figures/fig6_top_sites_scorecard.pdf"
ASR_PNG = "asr-submission/Figure_6.png"


def generate_figure():
    pu.configure_pub_style()
    print("Loading verified Top-5 candidate landing site metrics for Figure 6...")

    with open("data/processed/evaluation_metrics.json", encoding="utf-8") as f:
        eval_m = json.load(f)
    top_sites = eval_m["top_landing_sites_arcadia"]

    # Dedicated 1x3 quantitative line-art chart: 10.0 x 4.45 in @ 1000 dpi -> 10000 x 4450 px
    # 7.48 / 10.0 = 0.748 -> 11.1 pt * 0.85 * 0.748 = 7.06 pt subscripts (>= 7.0 pt!)
    fig = plt.figure(figsize=(10.0, 4.45))
    gs = fig.add_gridspec(
        1, 3,
        width_ratios=[1.02, 0.90, 1.22],
        wspace=0.27,
        left=0.155, right=0.968, top=0.895, bottom=0.255,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    y_pos = np.arange(len(top_sites))[::-1]
    y_lbls = [f"Site #{s['rank']}\n{s['lat']:.1f}°N, {s['lon']:.1f}°E" for s in top_sites]

    p_vals = np.array([s["predicted_exposure_probability_at_0p5m"] for s in top_sites])
    p_p16 = np.array([s["exposure_probability_p16_at_0p5m"] for s in top_sites])
    p_p84 = np.array([s["exposure_probability_p84_at_0p5m"] for s in top_sites])
    p_lcb = np.array([s["exposure_probability_lcb95_at_0p5m"] for s in top_sites])
    rai_vals = np.array([s["RAI_score"] for s in top_sites])

    d_vals = np.array([s["predicted_ice_depth_m"] for s in top_sites])
    d_p16 = np.array([s["predicted_ice_depth_p16_m"] for s in top_sites])
    d_p84 = np.array([s["predicted_ice_depth_p84_m"] for s in top_sites])
    d_ucb = np.array([s["depth_ucb_m"] for s in top_sites])

    s64_mean = np.array([s["slope_64_mean_deg"] for s in top_sites])
    s64_max = np.array([s["slope_64_max_deg"] for s in top_sites])
    thm_med = np.array([s["themis_ti_100m_64ppd_med_tiu"] for s in top_sites])

    # =========================================================================
    # Panel (a): posterior exposure probability interval, 5th percentile, and RAI
    # =========================================================================
    ax_a.errorbar(
        p_vals, y_pos + 0.14, xerr=[p_vals - p_p16, p_p84 - p_vals], fmt="o", color="#0072b2", ecolor="#56b4e9",
        elinewidth=2.0, capsize=3.5, markersize=7.2, label="Exposure mean (16–84%)",
    )
    ax_a.scatter(p_lcb, y_pos + 0.14, marker="|", s=95, color="#0c4a6e", lw=2.1, zorder=5, label="5th percentile")
    ax_a.barh(y_pos - 0.14, rai_vals, height=0.26, color="#e69f00", edgecolor="#0f172a", lw=0.7, label="RAI (heuristic)")
    for yp, rv in zip(y_pos, rai_vals):
        ax_a.text(rv * 0.50, yp - 0.14, f"{rv:.3f}", fontsize=9.8, fontweight="bold", va="center", ha="center", color="#111827")
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(y_lbls, fontsize=10.0, fontweight="bold")
    ax_a.set_xlim(0.0, 1.02)
    ax_a.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylim(-0.6, 5.8)
    ax_a.tick_params(axis="x", labelsize=10.4)
    ax_a.set_xlabel("Exposure probability / heuristic RAI", fontsize=10.2)
    ax_a.set_title("(a) Exposure by 0.5 m & RAI", loc="left", fontsize=11.4, fontweight="bold", pad=8)
    ax_a.legend(
        loc="upper right", ncol=1, fontsize=9.6, framealpha=0.97, edgecolor="#cbd5e1",
        borderpad=0.22, labelspacing=0.28, handlelength=1.6, handletextpad=0.42,
    )
    ax_a.grid(True, axis="x", alpha=0.25)

    # =========================================================================
    # Panel (b): D_med [16th, 84th] & D_UCB
    # =========================================================================
    ax_b.errorbar(
        d_vals, y_pos, xerr=[d_vals - d_p16, d_p84 - d_vals],
        fmt="o", color="#0072b2", ecolor="#56b4e9", elinewidth=2.0, capsize=3.5,
        markersize=7.2, label="$D_{\\mathrm{med}}$",
    )
    ax_b.scatter(d_ucb, y_pos, marker="D", s=46, color="#d55e00", edgecolor="#0f172a", lw=0.7, zorder=5, label="$D_{\\mathrm{UCB}}$")
    # Place each median label above its dot, not at the 84th percentile end, so
    # the label cannot be read as the end of the interval.
    for yp, dv in zip(y_pos, d_vals):
        ax_b.annotate(
            f"{dv:.2f} m", (dv, yp), xytext=(0, 6), textcoords="offset points",
            fontsize=10.4, fontweight="bold", va="bottom", ha="center", zorder=6,
        )
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([f"#{s['rank']}" for s in top_sites], fontsize=10.6, fontweight="bold")
    ax_b.set_xlim(0.14, 0.43)
    ax_b.set_ylim(-0.6, 6.15)
    ax_b.tick_params(axis="x", labelsize=10.4)
    ax_b.set_xlabel("Burial Depth (m)", fontsize=11.0)
    ax_b.set_title("(b) Depth & Uncertainty", loc="left", fontsize=11.4, fontweight="bold", pad=8)
    ax_b.legend(
        loc="upper center", ncol=2, fontsize=11.1, framealpha=0.94, edgecolor="#cbd5e1",
        borderpad=0.20, columnspacing=0.50, handletextpad=0.30, borderaxespad=0.35,
    )
    ax_b.grid(True, axis="x", alpha=0.25)

    # =========================================================================
    # Panel (c): 64 ppd Slope Mean/Max & 100-m THEMIS TI
    # =========================================================================
    ax_c_r = ax_c.twiny()
    ax_c_r.xaxis.set_ticks_position("bottom")
    ax_c_r.xaxis.set_label_position("bottom")
    ax_c_r.spines["bottom"].set_position(("axes", -0.22))
    ax_c_r.spines["bottom"].set_edgecolor("#d55e00")
    ax_c_r.spines["top"].set_visible(False)

    ax_c.barh(y_pos + 0.14, s64_max, height=0.24, color="#56b4e9", edgecolor="#0f172a", lw=0.6, label="64 ppd max")
    ax_c.barh(y_pos - 0.14, s64_mean, height=0.24, color="#0072b2", edgecolor="#0f172a", lw=0.6, label="64 ppd mean")
    ax_c.axvline(3.0, color="#0072b2", ls="--", lw=1.2)
    ax_c_r.plot(thm_med, y_pos, "s-", color="#d55e00", markeredgecolor="#0f172a", markersize=6.8, lw=1.5, label="THEMIS TI")
    ax_c_r.axvspan(150.0, 400.0, color="#fed7aa", alpha=0.22, zorder=0)

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([f"#{s['rank']}" for s in top_sites], fontsize=10.6, fontweight="bold")
    ax_c.set_xlim(0.0, 3.35)
    ax_c_r.set_xlim(120.0, 320.0)
    ax_c.set_ylim(-0.6, 6.15)
    ax_c.tick_params(axis="x", labelsize=10.4, colors="#0072b2")
    ax_c_r.tick_params(axis="x", labelsize=10.4, colors="#d55e00")
    ax_c.set_xlabel("64 ppd Slope (°; ≤ 3° limit)", fontsize=11.0, color="#0072b2", labelpad=3)
    ax_c_r.set_xlabel("100-m THEMIS TI (tiu)", fontsize=11.0, color="#d55e00", labelpad=3)
    ax_c.set_title("(c) Slope & THEMIS TI", loc="left", fontsize=11.4, fontweight="bold", pad=8)

    h1, lb1 = ax_c.get_legend_handles_labels()
    h2, lb2 = ax_c_r.get_legend_handles_labels()
    leg_c = ax_c_r.legend(
        h1 + h2, lb1 + lb2, loc="upper center", ncol=2, fontsize=9.8,
        frameon=True, facecolor="white", framealpha=1.0, edgecolor="#cbd5e1", borderpad=0.18, columnspacing=0.45,
        handlelength=1.3, handletextpad=0.30, borderaxespad=0.35,
    )
    leg_c.set_zorder(20)
    ax_c.grid(True, axis="x", alpha=0.25)

    pu.save_and_verify_figure(
        fig, OUT_PNG, OUT_PDF, ASR_PNG, dpi=1000, min_font_pt=9.8, pdf_dpi=350, tight=False,
    )


if __name__ == "__main__":
    generate_figure()
