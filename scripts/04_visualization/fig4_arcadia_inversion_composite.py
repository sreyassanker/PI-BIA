#!/usr/bin/env python3
"""
fig4_arcadia_inversion_composite.py
===================================
Generates Figure 4: 3x2 regional Bayesian spatial fusion composite across Arcadia
Planitia (16 ppd, 208 x 400 grid; 37-50 deg N, 180-205 deg E).

Outputs:
- figures/fig4_arcadia_inversion_composite.pdf (TrueType vector PDF)
- figures/fig4_arcadia_inversion_composite.png (600 dpi RGB)
- asr-submission/Figure_4.png (byte-identical mirror)

Usage:
    python3 scripts/04_visualization/fig4_arcadia_inversion_composite.py
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LogNorm, Normalize, PowerNorm
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_utils as pu  # noqa: E402

OUT_PNG = "figures/fig4_arcadia_inversion_composite.png"
OUT_PDF = "figures/fig4_arcadia_inversion_composite.pdf"
ASR_PNG = "asr-submission/Figure_4.png"

ARC_ICE_LAYOUT = {
    "Site 5": ((10, 8), "bottom", "left", False),
    "Site 14": ((-18, 12), "bottom", "right", True),
    "Site 18": ((14, -10), "top", "left", True),
    "Site 31": ((10, 8), "bottom", "left", False),
    "Site 47": ((-14, 14), "bottom", "right", True),
}


def apply_hillshade(data: np.ndarray, cmap, norm, hs: np.ndarray, blend: float = 0.14) -> np.ndarray:
    rgb = cmap(norm(data))[:, :, :3]
    intensity = (1.0 - blend) + blend * hs[:, :, None]
    return np.clip(rgb * intensity, 0.0, 1.0)


def generate_figure():
    pu.configure_pub_style()
    print("Loading verified 16 ppd inversion cube & Piqueux data for Figure 4...")

    inv = np.load("data/processed/arcadia_inversion_results.npz", allow_pickle=True)
    lats = inv["lats"]
    lons = inv["lons"]
    p_expose = inv["exposure_probability_at_0p5m"]
    s_prob = inv["exposure_probability_sigma_at_0p5m"]
    p_expose_p16 = inv["exposure_probability_p16_at_0p5m"]
    p_expose_p84 = inv["exposure_probability_p84_at_0p5m"]
    d_med = inv["ice_table_depth_m"]
    d_p16 = inv["ice_table_depth_p16_m"]
    d_p84 = inv["ice_table_depth_p84_m"]
    s_dpred = inv["ice_table_depth_unc"]
    elev_16 = inv["elev_16"].astype(np.float64)

    cube = np.load("data/processed/cubes/arcadia_planitia_multimodal_cube.npz")
    res16_m = float(cube["resolution_m_16"])

    df_bench = pd.read_csv("data/source_data/SourceData_Fig3_Benchmarks.csv")
    df_pq = pd.read_csv("data/source_data/SourceData_Fig4_Piqueux_Comparison.csv")

    arc_ice = df_bench[(df_bench["In_Arcadia_Cube"] == True) & (df_bench["Ground_Truth_Ice"] == 1)]
    arc_dry = df_bench[(df_bench["In_Arcadia_Cube"] == True) & (df_bench["Ground_Truth_Ice"] == 0)]

    ls = LightSource(azdeg=315, altdeg=45)
    hs = ls.hillshade(elev_16, vert_exag=6, dx=res16_m, dy=res16_m)

    dlon = float(abs(lons[1] - lons[0]))
    dlat = float(abs(lats[1] - lats[0]))
    extent = [
        float(lons[0] - dlon / 2.0),
        float(lons[-1] + dlon / 2.0),
        float(lats[-1] - dlat / 2.0),
        float(lats[0] + dlat / 2.0),
    ]

    # 3x2 layout: 10.0 x 10.9 in at 660 dpi -> 6600 x 7194 px (aspect 0.917:1).
    # 7.48 / 10.0 = 0.748, so 11.1 pt text prints at 11.1 * 0.85 * 0.748 = 7.06 pt, above the 7.0 pt floor.
    fig = plt.figure(figsize=(10.0, 10.9))
    gs = fig.add_gridspec(
        3, 2,
        height_ratios=[1.0, 1.0, 0.98],
        hspace=0.35,
        wspace=0.44,
        left=0.072, right=0.895, top=0.955, bottom=0.058,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[2, 0])
    ax_f = fig.add_subplot(gs[2, 1])

    norm_p = Normalize(vmin=0.0, vmax=1.0)
    # Full data range so no cells saturate at the colour limits.
    norm_d = Normalize(vmin=float(d_med.min()), vmax=float(d_med.max()))
    norm_up = Normalize(vmin=float(s_prob.min()), vmax=float(s_prob.max()))
    # Predictive depth uncertainty is strongly right-skewed (median 0.128 m, 99th
    # percentile 0.268 m, max 1.0 m). A linear scale to 1.0 m shows almost no
    # contrast, so clip the colour scale at 0.30 m; 0.16% of cells lie above it.
    SIGMA_D_VMAX = 0.30
    norm_ud = Normalize(vmin=float(s_dpred.min()), vmax=SIGMA_D_VMAX)

    rgb_a = apply_hillshade(p_expose, plt.cm.viridis, norm_p, hs, blend=0.14)
    rgb_b = apply_hillshade(d_med, plt.cm.cividis, norm_d, hs, blend=0.14)

    # =========================================================================
    # Panel (a): probability of exposure by a 0.5 m excavation depth
    # =========================================================================
    ax_a.imshow(rgb_a, origin="upper", extent=extent, aspect="auto")
    ax_a.scatter(
        arc_dry["Longitude_deg_E"], arc_dry["Latitude_deg_N"],
        marker="s", s=40, color="#d55e00", edgecolor="white", linewidth=1.0, zorder=5,
        label="Non-icy controls (n = 10)",
    )
    ax_a.scatter(
        arc_ice["Longitude_deg_E"], arc_ice["Latitude_deg_N"],
        marker="o", s=50, color="#56b4e9", edgecolor="#0f172a", linewidth=1.1, zorder=6,
        label="Ice craters (n = 5)",
    )
    ax_a.legend(
        loc="upper right", fontsize=10.4, framealpha=0.92, facecolor="#0f172a",
        edgecolor="#94a3b8", labelcolor="white", borderpad=0.28,
    )
    ax_a.set_title("(a) Exposure by 0.5 m Excavation", loc="left", fontsize=11.8, fontweight="bold", pad=6)

    # =========================================================================
    # Panel (b): Posterior Median Depth D_med > 0 + Leader-Lined Labels
    # =========================================================================
    ax_b.imshow(rgb_b, origin="upper", extent=extent, aspect="auto")
    for _, row in arc_ice.iterrows():
        sid = row["Site_ID"]
        lon, lat = float(row["Longitude_deg_E"]), float(row["Latitude_deg_N"])
        ax_b.plot(lon, lat, "o", color="#56b4e9", markeredgecolor="#0f172a", markersize=8.0, markeredgewidth=1.1, zorder=6)
        xytext, va, ha, arrow = ARC_ICE_LAYOUT[sid]
        if sid == "Site 18":
            lbl = "S18 (0.90 m)"
        elif sid == "Site 31":
            lbl = f"S31 ({row['d_exc_nonicy_m']:.2f}–{row['d_exc_icy_m']:.2f} m)"
        else:
            lbl = f"S{sid.split()[-1]} (≤{row['d_exc_icy_m']:.2f} m)"
        kw = dict(
            fontsize=9.6, fontweight="bold", color="#0f172a",
            xytext=xytext, textcoords="offset points", va=va, ha=ha, zorder=8,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.88, edgecolor="#0284c7", lw=0.6),
        )
        if arrow:
            kw["arrowprops"] = dict(arrowstyle="-|>", color="#0f172a", lw=1.0, shrinkB=4)
        ax_b.annotate(lbl, (lon, lat), **kw)
    ax_b.set_title("(b) Posterior Median Depth $D_{\\mathrm{med}}$ (> 0 m)", loc="left", fontsize=11.8, fontweight="bold", pad=6)

    # =========================================================================
    # Panel (c): Laplace posterior SD for the bounded 0.5 m exposure probability
    # =========================================================================
    im_c = ax_c.imshow(s_prob, cmap=plt.cm.magma, norm=norm_up, origin="upper", extent=extent, aspect="auto")
    rr_g, cc_g = np.unravel_index(np.argmax(s_prob), s_prob.shape)
    ax_c.annotate(
        f"Max $\\sigma_{{P_{{\\mathrm{{expose}}}}}}$ = {s_prob[rr_g, cc_g]:.3f}",
        (float(lons[cc_g]), float(lats[rr_g])),
        xytext=(20, -18), textcoords="offset points", fontsize=11.1, fontweight="bold",
        color="white", ha="left", va="top", zorder=8,
        arrowprops=dict(arrowstyle="-|>", color="white", lw=1.1, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#0f172a", alpha=0.84, edgecolor="white", lw=0.6),
    )
    ax_c.set_title("(c) Exposure Probability Posterior SD", loc="left", fontsize=11.8, fontweight="bold", pad=6)

    # =========================================================================
    # Panel (d): Predictive depth uncertainty sigma_D,pred (m), colour scale clipped at 0.30 m
    # =========================================================================
    im_d = ax_d.imshow(s_dpred, cmap=plt.cm.plasma, norm=norm_ud, origin="upper", extent=extent, aspect="auto")
    ax_d.set_title("(d) Modelled Depth $\\sigma_{D,\\mathrm{pred}}$ (m)", loc="left", fontsize=11.8, fontweight="bold", pad=6)

    fig.canvas.draw()
    sp_min, sp_max = float(s_prob.min()), float(s_prob.max())
    sd_min, sd_max = float(s_dpred.min()), float(s_dpred.max())
    map_specs = [
        (ax_a, plt.cm.ScalarMappable(norm=norm_p, cmap=plt.cm.viridis), [0.0, 0.25, 0.50, 0.75, 1.0], "$P_{\\mathrm{expose}}$ at 0.5 m", False, True, None),
        (        ax_b, plt.cm.ScalarMappable(norm=norm_d, cmap=plt.cm.cividis), [0.2, 0.4, 0.6, 0.8, 1.0], "$D_{\\mathrm{med}}$ (m)", False, False, None),  # noqa: E501
        (ax_c, im_c, [sp_min, 0.10, 0.20, 0.30, sp_max], "$\\sigma_{P_{\\mathrm{expose}}}$", True, True,
         [f"{sp_min:.3f}", "0.10", "0.20", "0.30", f"{sp_max:.3f}"]),
        (ax_d, im_d, [sd_min, 0.10, 0.20, SIGMA_D_VMAX], "$\\sigma_{D,\\mathrm{pred}}$ (m)", True, False,
         [f"{sd_min:.3f}", "0.10", "0.20", f"{SIGMA_D_VMAX:.2f}"]),
    ]
    for ax_m, sm_m, ticks_m, lbl_m, show_x, show_ylabel, tlbls_m in map_specs:
        ax_m.set_xlim(180.0, 205.0)
        ax_m.set_ylim(37.0, 50.0)
        ax_m.set_xticks([180, 185, 190, 195, 200, 205])
        ax_m.set_xticklabels(["180°E", "185°E", "190°E", "195°E", "200°E", "205°E"] if show_x else ["180°", "185°", "190°", "195°", "200°", "205°"], fontsize=10.6)
        ax_m.set_yticks([37, 40, 43, 46, 49])
        ax_m.set_yticklabels(["37°N", "40°N", "43°N", "46°N", "49°N"], fontsize=10.6)
        if show_ylabel:
            ax_m.set_ylabel("Latitude (°N)", fontsize=11.0)
        if show_x:
            ax_m.set_xlabel("East Longitude (°E)", fontsize=11.0)
        pm = ax_m.get_position()
        cax = fig.add_axes([pm.x1 + 0.008, pm.y0, 0.013, pm.height])
        cb = fig.colorbar(sm_m, cax=cax)
        cb.set_ticks(ticks_m)
        if tlbls_m is not None:
            cb.set_ticklabels(tlbls_m)
        cb.ax.tick_params(labelsize=10.4)
        cb.set_label(lbl_m, fontsize=11.8, labelpad=4)

    # =========================================================================
    # Panel (e): Latitudinal profile of the 0.5 m exposure scenario and D_med
    # =========================================================================
    p_tran = p_expose.mean(axis=1)
    p16_tran = p_expose_p16.mean(axis=1)
    p84_tran = p_expose_p84.mean(axis=1)
    d_tran = d_med.mean(axis=1)
    dp16_tran = d_p16.mean(axis=1)
    dp84_tran = d_p84.mean(axis=1)

    ax_e_r = ax_e.twinx()

    l1 = ax_e.plot(lats, p_tran, color="#0072b2", lw=2.2, label="$P_{\\mathrm{expose}}$ at 0.5 m (mean)")
    ax_e.fill_between(lats, p16_tran, p84_tran, color="#56b4e9", alpha=0.25)

    l2 = ax_e_r.plot(lats, d_tran, color="#d55e00", lw=2.2, ls="-", label="$D_{\\mathrm{med}}$ [16–84%]")
    ax_e_r.fill_between(lats, dp16_tran, dp84_tran, color="#fdba74", alpha=0.35)

    # Fixed label offsets for the benchmark callouts, so the labels stay clear of
    # the depth curve.
    site_label_positions = {
        "Site 18": (37.8, 1.18),
        "Site 47": (38.9, 0.68),
        "Site 31": (43.0, 0.25),
        "Site 14": (42.4, 1.43),
        "Site 5": (47.0, 1.36),
    }
    for _, row in arc_ice.iterrows():
        lat_v = float(row["Latitude_deg_N"])
        sid = row["Site_ID"]
        if sid == "Site 18":
            point_y = float(row["Direct_Depth_m"])
            label = "S18"
            ax_e_r.plot(lat_v, point_y, "*", color="#0f172a", markersize=11.0, zorder=7)
        elif sid == "Site 31":
            lo, hi = float(row["d_exc_nonicy_m"]), float(row["d_exc_icy_m"])
            ax_e_r.plot([lat_v, lat_v], [lo, hi], color="#0f172a", lw=2.2, marker="_", markersize=9, zorder=7)
            point_y = (lo + hi) / 2.0
            label = "S31"
        else:
            dv = float(row["d_exc_icy_m"])
            ax_e_r.plot(lat_v, dv, "v", color="#0f172a", markersize=7.0, zorder=7)
            point_y = dv
            label = f"S{sid.split()[-1]}"

        ax_e_r.annotate(
            label, (lat_v, point_y), xytext=site_label_positions[sid], textcoords="data",
            fontsize=9.6, fontweight="bold", color="#0f172a", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.90, edgecolor="#94a3b8", lw=0.55),
            arrowprops=dict(arrowstyle="-", color="#475569", lw=0.65, shrinkA=2, shrinkB=4),
            zorder=8,
        )

    ax_e.set_xlim(37.0, 50.0)
    ax_e.set_ylim(0.0, 1.0)
    ax_e_r.set_ylim(0.0, 1.80)
    ax_e.set_xticks([38, 40, 42, 44, 46, 48, 50])
    ax_e.set_xticklabels(["38°", "40°", "42°", "44°", "46°", "48°", "50°N"], fontsize=10.6)
    ax_e.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_e.tick_params(axis="y", labelsize=10.6, colors="#0072b2")
    ax_e_r.tick_params(axis="y", labelsize=10.6, colors="#d55e00")
    ax_e.set_xlabel("Latitude (°N)", fontsize=11.0)
    ax_e.set_ylabel("Mean $P_{\\mathrm{expose}}$ by 0.5 m", fontsize=11.8, color="#0072b2")
    ax_e_r.set_ylabel("Mean Depth $D_{\\mathrm{med}}$ (m)", fontsize=11.8, color="#d55e00")
    ax_e.set_title("(e) Arcadia Latitudinal Transition Profile", loc="left", fontsize=11.8, fontweight="bold", pad=6)
    ax_e.legend(
        handles=[
            plt.Line2D([], [], color="#0072b2", lw=2.2,
                       label="$P_{\\mathrm{expose}}$ (16–84%)"),
            plt.Line2D([], [], color="#d55e00", lw=2.2,
                       label="$D_{\\mathrm{med}}$ (16–84%)"),
            plt.Line2D([], [], color="#0f172a", marker="v", ls="none",
                       markersize=6.5, label="icy depth"),
            plt.Line2D([], [], color="#0f172a", marker="_", ls="none",
                       markersize=8, markeredgewidth=2.0, label="interval"),
            plt.Line2D([], [], color="#0f172a", marker="*", ls="none",
                       markersize=9.5, label="morphology"),
        ],
        loc="upper left", ncol=2, fontsize=9.6, framealpha=0.95, facecolor="white",
        edgecolor="#cbd5e1", borderpad=0.22, labelspacing=0.20, columnspacing=0.9,
        handlelength=1.2, handletextpad=0.3,
    )
    ax_e.grid(True, alpha=0.25)

    # =========================================================================
    # Panel (f): Cross-map comparison with Piqueux et al. (2019) MCS (n = 1,068 cells;
    # 5 training anchors marked)
    # =========================================================================
    import json
    with open("data/processed/evaluation_metrics.json", encoding="utf-8") as f:
        pq_m = json.load(f)["external_validation_piqueux2019_arcadia"]
    with open("data/processed/ablation_audit_results.json", encoding="utf-8") as f:
        pq_dir_r = json.load(f)["external_piqueux2019_analysis"]["benchmark_sites_overlap_n60"]["direct_valid_pearson_r"]
    xpq = df_pq["Piqueux2019_d_m"].values
    ypb = df_pq["PI_BIA_D_2ppd_m"].values
    # Hexagonal density bins. The log norm starts below 1 so single-cell bins stay
    # visible on the white background.
    hb = ax_f.hexbin(xpq, ypb, gridsize=26, cmap=plt.cm.Blues,
                     mincnt=1, bins="log", zorder=2)
    hb.norm.vmin = 0.6
    ax_f.plot([0.0, 0.90], [0.0, 0.90], "k--", lw=1.3, zorder=3, label="1:1 line")
    ax_f.axvline(0.80, color="#d55e00", ls=":", lw=1.5, zorder=3,
                 label="Map maximum (0.80 m)")

    dir_pq = df_bench[(df_bench["Obs_Type"] == "direct") & np.isfinite(df_bench["Piqueux2019_d_m"])]
    ax_f.scatter(
        dir_pq["Piqueux2019_d_m"], dir_pq["Predicted_D_med_m"],
        marker="D", s=60, color="#d55e00", edgecolor="white", linewidth=1.0, zorder=6,
        label=f"{len(dir_pq)} direct anchors (r={pq_dir_r:+.2f})",
    )
    dir_pq_off = {
        "Phoenix": ((8, 4), "bottom", "left"),
        "Site 1": ((8, 6), "bottom", "left"),
        "Site 7": ((8, 6), "bottom", "left"),
        "Site 11": ((9, -15), "top", "left"),
        "Site 48": ((-8, 8), "bottom", "right"),
    }
    for _, r in dir_pq.iterrows():
        sid = r["Site_ID"]
        off, va, ha = dir_pq_off[sid]
        lbl = "Phx" if sid == "Phoenix" else f"S{sid.split()[-1]}"
        ax_f.annotate(
            lbl, (float(r["Piqueux2019_d_m"]), float(r["Predicted_D_med_m"])),
            xytext=off, textcoords="offset points", fontsize=10.6, fontweight="bold",
            color="#9a3412", va=va, ha=ha, zorder=7,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.85, edgecolor="none"),
        )

    ax_f.text(
        0.97, 0.03,
        f"n = {pq_m['n_valid_cells']:,}\nr = {pq_m['pearson_r']:+.3f}, ρ = {pq_m['spearman_rho']:+.3f}\nBias = {pq_m['bias_m']:+.3f} m",
        transform=ax_f.transAxes, fontsize=9.6, ha="right", va="bottom", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.6),
    )

    pf = ax_f.get_position()
    cax_f = fig.add_axes([pf.x1 + 0.008, pf.y0, 0.014, pf.height])
    cb_f = fig.colorbar(hb, cax=cax_f)
    cb_ticks = [1, 2, 5, 10]
    cb_f.set_ticks(cb_ticks)
    cb_f.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g}"))
    cb_f.set_ticklabels([str(t) for t in cb_ticks])
    cb_f.ax.tick_params(labelsize=10.6)
    cb_f.set_label("2-ppd Cell Count", fontsize=11.0, labelpad=4)

    ax_f.set_xlim(0.0, 0.88)
    ax_f.set_ylim(0.0, 1.12)
    ax_f.tick_params(labelsize=10.6)
    ax_f.set_xlabel("Piqueux et al. (2019) MCS Depth (m)", fontsize=11.0)
    ax_f.set_ylabel("PI-BIA Depth $D_{\\mathrm{med}}$ (m)", fontsize=11.8)
    ax_f.set_title("(f) Out-of-Training MCS Check (n = 1,068)", loc="left", fontsize=11.6, fontweight="bold", pad=6)
    ax_f.legend(loc="upper left", fontsize=10.6, framealpha=0.94, edgecolor="#cbd5e1", borderpad=0.30)
    ax_f.grid(True, alpha=0.25)

    pu.save_and_verify_figure(
        fig, OUT_PNG, OUT_PDF, ASR_PNG, dpi=660, min_font_pt=10.0, pdf_dpi=350, tight=False,
    )


if __name__ == "__main__":
    generate_figure()
