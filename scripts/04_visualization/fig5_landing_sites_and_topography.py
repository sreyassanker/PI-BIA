#!/usr/bin/env python3
"""
fig5_landing_sites_and_topography.py
====================================
Generates Figure 5: Dual-panel Arcadia Planitia Resource Accessibility Index (RAI)
and multi-scale topographic + 100-m THEMIS thermal-inertia screening maps.

Outputs:
- figures/fig5_landing_sites_and_topography.pdf (TrueType vector PDF)
- figures/fig5_landing_sites_and_topography.png (600 dpi RGB)
- asr-submission/Figure_5.png (byte-identical mirror)

Usage:
    python3 scripts/04_visualization/fig5_landing_sites_and_topography.py
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_utils as pu  # noqa: E402

OUT_PNG = "figures/fig5_landing_sites_and_topography.png"
OUT_PDF = "figures/fig5_landing_sites_and_topography.pdf"
ASR_PNG = "asr-submission/Figure_5.png"


def generate_figure():
    pu.configure_pub_style()
    print("Loading verified RAI, dual-scale slopes, THEMIS TI, and Top-5 sites for Figure 5...")

    inv = np.load("data/processed/arcadia_inversion_results.npz", allow_pickle=True)
    lats = inv["lats"]
    lons = inv["lons"]
    rai = inv["RAI"]
    elev_16 = inv["elev_16"]
    s16 = inv["slope_16"]
    s64_max = inv["slope_64_max_16"]
    thm_ti = inv["themis_ti_16"]
    thm_val = inv["themis_valid_16"]

    with open("data/processed/evaluation_metrics.json", encoding="utf-8") as f:
        eval_m = json.load(f)
    top_sites = eval_m["top_landing_sites_arcadia"]

    df_bench = pd.read_csv("data/source_data/SourceData_Fig3_Benchmarks.csv")
    arc_ice = df_bench[(df_bench["In_Arcadia_Cube"] == True) & (df_bench["Ground_Truth_Ice"] == 1)]
    arc_dry = df_bench[(df_bench["In_Arcadia_Cube"] == True) & (df_bench["Ground_Truth_Ice"] == 0)]

    dlon = float(abs(lons[1] - lons[0]))
    dlat = float(abs(lats[1] - lats[0]))
    extent = [
        float(lons[0] - dlon / 2.0),
        float(lons[-1] + dlon / 2.0),
        float(lats[-1] - dlat / 2.0),
        float(lats[0] + dlat / 2.0),
    ]

    safe_eng = (elev_16 <= -3000.0) & (s16 <= 2.0) & (s64_max <= 3.0)
    screen = np.full(rai.shape, 2, dtype=int)
    screen[safe_eng & thm_val & ((thm_ti < 150.0) | (thm_ti > 400.0))] = 1
    screen[safe_eng & thm_val & (thm_ti >= 150.0) & (thm_ti <= 400.0)] = 0
    screen[~safe_eng] = 3
    screen[s64_max > 10.0] = 4

    scr_colors = ["#0072b2", "#56b4e9", "#e2e8f0", "#e69f00", "#d55e00"]
    scr_cmap = ListedColormap(scr_colors)

    # Dedicated 1x2 spatial map layout: 10.2 x 5.15 in @ 600 dpi -> 6120 x 3090 px (818.2 dpi @ 7.48 in)
    # 7.48 / 10.2 = 0.7333 -> min_font_pt = 10.0 pt => 7.33 pt >= 7.0 pt
    fig = plt.figure(figsize=(10.2, 5.15))
    gs = fig.add_gridspec(1, 2, wspace=0.36, left=0.072, right=0.965, top=0.90, bottom=0.115)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # =========================================================================
    # Panel (a): Continuous heuristic index; no arbitrary threshold contour.
    # =========================================================================
    # The index is defined on 0-1 but the observed maximum is 0.654. Scaling the
    # colour bar to the observed range keeps the pattern readable; a 0-1 scale
    # compresses every cell into the dark end of the map.
    RAI_VMAX = 0.65
    im_a = ax_a.imshow(
        rai, cmap=plt.cm.viridis, norm=Normalize(vmin=0.0, vmax=RAI_VMAX),
        origin="upper", extent=extent, aspect="auto",
    )

    ax_a.scatter(
        arc_dry["Longitude_deg_E"], arc_dry["Latitude_deg_N"],
        marker="s", s=38, color="#d55e00", edgecolor="white", linewidth=0.9, zorder=5,
    )
    ax_a.scatter(
        arc_ice["Longitude_deg_E"], arc_ice["Latitude_deg_N"],
        marker="o", s=48, color="#56b4e9", edgecolor="#0f172a", linewidth=1.0, zorder=6,
    )

    for s in top_sites:
        ax_a.plot(
            s["lon"], s["lat"], marker="*", markersize=13.5, color="#e69f00",
            markeredgecolor="#0f172a", markeredgewidth=1.0, zorder=7,
        )
        ax_a.annotate(
            f"#{s['rank']}", (s["lon"], s["lat"]), xytext=(0, -11), textcoords="offset points",
            fontsize=10.4, fontweight="bold", color="#0f172a", ha="center", va="top", zorder=8,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", alpha=0.92, edgecolor="#0f172a", lw=0.6),
        )

    leg_a = [
        plt.Line2D([0], [0], marker="*", color="none", markerfacecolor="#e69f00", markeredgecolor="#0f172a",
                   markersize=11.5, label="Top-5 Sites (#1–#5)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#56b4e9", markeredgecolor="#0f172a",
                   markersize=7.8, label="Arcadia ice (n = 5)"),
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor="#d55e00", markeredgecolor="white",
                   markersize=7.2, label="Arcadia dry (n = 10)"),
    ]
    # Keep the legend clear of the benchmark markers; in the lower-left corner it
    # covers Site 18 and Site N73.
    ax_a.legend(
        handles=leg_a, loc="lower left", bbox_to_anchor=(0.46, 0.0), borderaxespad=0.0,
        fontsize=10.2, framealpha=0.94, facecolor="white",
        edgecolor="#94a3b8", borderpad=0.30, ncol=1,
    )
    ax_a.set_xlim(180.0, 205.0)
    ax_a.set_ylim(37.0, 50.0)
    ax_a.set_xticks([180, 185, 190, 195, 200, 205])
    ax_a.set_xticklabels(["180°E", "185°E", "190°E", "195°E", "200°E", "205°E"], fontsize=10.4)
    ax_a.set_yticks([37, 40, 43, 46, 49])
    ax_a.set_yticklabels(["37°N", "40°N", "43°N", "46°N", "49°N"], fontsize=10.4)
    ax_a.set_xlabel("East Longitude (°E)", fontsize=11.0)
    ax_a.set_ylabel("Latitude (°N)", fontsize=11.0)
    ax_a.set_title("(a) Resource Accessibility Index (RAI)", loc="left", fontsize=10.9, fontweight="bold", pad=8)

    fig.canvas.draw()
    pa = ax_a.get_position()
    cax_a = fig.add_axes([pa.x1 + 0.008, pa.y0, 0.014, pa.height])
    cb_a = fig.colorbar(im_a, cax=cax_a)
    cb_a.set_ticks([0.0, 0.2, 0.4, 0.6])
    cb_a.ax.tick_params(labelsize=10.4)
    cb_a.set_label("RAI", fontsize=11.0, labelpad=4)

    # =========================================================================
    # Panel (b): Multi-Scale Slope & 100-m THEMIS TI Screening
    # =========================================================================
    ax_b.imshow(screen, cmap=scr_cmap, origin="upper", extent=extent, vmin=-0.5, vmax=4.5, aspect="auto")
    for s in top_sites:
        ax_b.plot(
            s["lon"], s["lat"], marker="*", markersize=13.5, color="#e69f00",
            markeredgecolor="#0f172a", markeredgewidth=1.0, zorder=7,
        )
        ax_b.annotate(
            f"#{s['rank']}", (s["lon"], s["lat"]), xytext=(0, -11), textcoords="offset points",
            fontsize=10.4, fontweight="bold", color="#0f172a", ha="center", va="top", zorder=8,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", alpha=0.92, edgecolor="#0f172a", lw=0.6),
        )

    f_safe = np.mean(safe_eng) * 100.0
    f_150_400 = np.mean(screen == 0) * 100.0
    f_other_ti = np.mean(screen == 1) * 100.0
    f_no_thm = np.mean(screen == 2) * 100.0
    f_slope_mod = np.mean(screen == 3) * 100.0
    f_slope_steep = np.mean(screen == 4) * 100.0
    leg_b = [
        mpatches.Patch(color="#0072b2", label=f"Passes screen, TI 150–400 TIU ({f_150_400:.1f}%)"),
        mpatches.Patch(color="#56b4e9", label=f"Passes screen, TI outside range ({f_other_ti:.1f}%)"),
        mpatches.Patch(color="#e2e8f0", label=f"Passes screen, no THEMIS ({f_no_thm:.1f}%)"),
        mpatches.Patch(color="#e69f00", label=f"Fails elevation or slope screen ({f_slope_mod:.1f}%)"),
        mpatches.Patch(color="#d55e00", label=f"Steep wall > 10° at 64 ppd ({f_slope_steep:.1f}%)"),
    ]
    ax_b.legend(
        handles=leg_b, loc="lower right", fontsize=9.8, framealpha=0.94, facecolor="white",
        edgecolor="#94a3b8", borderpad=0.22, labelspacing=0.24,
    )
    ax_b.set_xlim(180.0, 205.0)
    ax_b.set_ylim(37.0, 50.0)
    ax_b.set_xticks([180, 185, 190, 195, 200, 205])
    ax_b.set_xticklabels(["180°E", "185°E", "190°E", "195°E", "200°E", "205°E"], fontsize=10.4)
    ax_b.set_yticks([37, 40, 43, 46, 49])
    ax_b.set_yticklabels(["37°N", "40°N", "43°N", "46°N", "49°N"], fontsize=10.4)
    ax_b.set_xlabel("East Longitude (°E)", fontsize=11.0)
    ax_b.set_title(f"(b) Terrain Screen and THEMIS TI ({f_safe:.1f}% pass)", loc="left",
                   fontsize=10.9, fontweight="bold", pad=8)

    pu.save_and_verify_figure(
        fig, OUT_PNG, OUT_PDF, ASR_PNG, dpi=600, min_font_pt=10.0, pdf_dpi=350, tight=False,
    )


if __name__ == "__main__":
    generate_figure()
