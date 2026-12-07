#!/usr/bin/env python3
"""
fig1_study_area.py
==================
Generates Figure 1: Northern Hemisphere context (>= 30 deg N) and Arcadia Planitia
study corridor topography with all N = 109 verified benchmarks.

Panel (a): Unified 64 ppd MOLA MEGDR Northern Hemisphere (30-82 deg N, 0-360 deg E;
           8x8 block-averaged to 8 ppd across the seamless 180 deg E boundary),
           showing all N = 109 benchmarks (37 Dundas 2021 NH ice craters, Phoenix
           0.05 m in-situ trench, 71 non-icy 'No' controls), official IAU Arcadia
           Planitia boundary (USGS #348), and Arcadia study corridor bounding box.
Panel (b): Native 64 ppd (~926 m/pix) MOLA shaded relief across the Arcadia study
           corridor (37-50 deg N, 180-205 deg E) with all 15 enclosed benchmarks
           (5 ice craters, 10 non-icy controls), North arrow, and R=3,396.0 km
           datum scale bar.

Usage:
    python3 scripts/04_visualization/fig1_study_area.py
"""

import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap, Normalize
import matplotlib.patheffects as pe
from matplotlib.patches import Polygon as MplPolygon, Rectangle
import numpy as np
import shapefile
from scipy.interpolate import splprep, splev

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_utils as pu  # noqa: E402

MARS_RADIUS_KM = 3396.0
MOLA_E_PATH = "data/raw/mola/megt90n000gb.img"
MOLA_W_PATH = "data/raw/mola/megt90n180gb.img"
CUBE_NPZ = "data/processed/cubes/arcadia_planitia_multimodal_cube.npz"
IAU_BOUNDARY_SHP = "data/shapefiles/iau_arcadia_planitia_boundary.shp"
ICE_CSV = "data/ground_truth/fresh_ice_impacts/dundas_ice_exposing_impacts.csv"
DRY_CSV = "data/ground_truth/dry_impact_controls/control_dry_impacts.csv"
PHX_JSON = "data/ground_truth/phoenix_insitu/phoenix_trench_ground_truth.json"

OUT_PNG = "figures/fig1_study_area_and_shapefile_boundary.png"
OUT_PDF = "figures/fig1_study_area_and_shapefile_boundary.pdf"
ASR_PNG = "asr-submission/Figure_1.png"

# Label offsets for the 15 benchmarks inside Arcadia (180-205E, 37-50N), set to avoid overlap.
ARCADIA_ICE_LAYOUT = {
    "Site 5": ((8, 7), "bottom", "left", False),
    "Site 14": ((-16, 10), "bottom", "right", True),
    "Site 18": ((12, -12), "top", "left", True),
    "Site 31": ((9, 6), "bottom", "left", False),
    "Site 47": ((10, 16), "bottom", "center", True),
}

ARCADIA_DRY_LAYOUT = {
    "Site N7": ((-14, 11), "bottom", "right", True),
    "Site N15": ((-9, 6), "bottom", "right", False),
    "Site N20": ((9, -9), "top", "left", False),
    "Site N26": ((-9, 8), "bottom", "right", False),
    "Site N37": ((-16, -12), "top", "right", True),
    "Site N54": ((10, -10), "top", "left", True),
    "Site N64": ((-9, 7), "bottom", "right", False),
    "Site N66": ((9, 6), "bottom", "left", False),
    "Site N67": ((-14, 11), "bottom", "right", True),
    "Site N73": ((9, 6), "bottom", "left", False),
}


def make_planetary_relief_cmap():
    """Colorblind-safe monotonic-luminance MOLA relief palette (deep basin slate -> ochre -> ivory)."""
    stops = [
        (0.00, "#0b1e3b"),
        (0.20, "#1d4e6e"),
        (0.42, "#3f7a8c"),
        (0.62, "#86a88c"),
        (0.80, "#cdb06d"),
        (0.92, "#e5cf9e"),
        (1.00, "#f7efe0"),
    ]
    return LinearSegmentedColormap.from_list("mars_relief_safe", stops, N=256)


def load_all_benchmarks():
    ice_sites = []
    with open(ICE_CSV, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            ice_sites.append({
                "site_id": r["site_id"],
                "lat": float(r["lat"]),
                "lon": float(r["lon"]) % 360.0,
                "in_arcadia": r["in_arcadia_cube"] == "True",
                "d_exc": float(r["d_exc_icy_m"]) if r["d_exc_icy_m"] else np.nan,
                "d_non": float(r["d_exc_nonicy_m"]) if r["d_exc_nonicy_m"] else np.nan,
            })
    dry_sites = []
    with open(DRY_CSV, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            dry_sites.append({
                "site_id": r["site_id"],
                "lat": float(r["lat"]),
                "lon": float(r["lon"]) % 360.0,
                "in_arcadia": r["in_arcadia_cube"] == "True",
                "d_exc": float(r["d_exc_nonicy_m"]),
            })
    with open(PHX_JSON, "r", encoding="utf-8") as f:
        phx_raw = json.load(f)
    phx = {
        "site_id": "Phoenix",
        "lat": float(phx_raw["coordinates"]["latitude_deg_N"]),
        "lon": float(phx_raw["coordinates"]["longitude_deg_E"]) % 360.0,
        "depth_m": float(phx_raw["physical_ground_truth"]["ice_table_depth_m"]),
    }
    return ice_sites, dry_sites, phx


def load_nh_unified_mola_8ppd(lat_min=30.0, lat_max=82.0):
    """Build seamless 0-360 deg E Northern Hemisphere MOLA from unified 64 ppd tiles."""
    mola_e = np.memmap(MOLA_E_PATH, dtype=">i2", mode="r", shape=(5760, 11520))
    mola_w = np.memmap(MOLA_W_PATH, dtype=">i2", mode="r", shape=(5760, 11520))
    r0 = int(round((90.0 - lat_max) * 64.0))
    r1 = int(round((90.0 - lat_min) * 64.0))
    nrows = ((r1 - r0) // 8) * 8
    r1 = r0 + nrows
    east_blk = mola_e[r0:r1, :].astype(np.float32).reshape(nrows // 8, 8, 1440, 8).mean(axis=(1, 3))
    west_blk = mola_w[r0:r1, :].astype(np.float32).reshape(nrows // 8, 8, 1440, 8).mean(axis=(1, 3))
    nh_elev = np.concatenate([east_blk, west_blk], axis=1)
    # 8 ppd spacing in meters at mid-latitude ~55N
    dx_m = MARS_RADIUS_KM * 1000.0 * (1.0 / 8.0) * (np.pi / 180.0)
    return nh_elev, dx_m, [0.0, 360.0, 90.0 - r1 / 64.0, 90.0 - r0 / 64.0]


def load_iau_boundary():
    reader = shapefile.Reader(IAU_BOUNDARY_SHP)
    shape = reader.shape(0)
    parts = list(shape.parts) + [len(shape.points)]
    pts_p0 = shape.points[parts[0]:parts[1]]
    pts_p1 = shape.points[parts[1]:parts[2]]
    return pts_p0, pts_p1, shape.points


def generate_figure():
    pu.configure_pub_style()
    print("Loading unified 64 ppd MOLA and N = 109 verified benchmarks for Figure 1...")

    nh_elev, nh_res_m, nh_extent = load_nh_unified_mola_8ppd(30.0, 82.0)
    cube = np.load(CUBE_NPZ)
    arc_elev = cube["elevation"].astype(np.float32)
    arc_res_m = float(cube["resolution_m"])
    lat_min, lat_max = float(cube["lat_bounds"][0]), float(cube["lat_bounds"][1])
    lon_min, lon_max = float(cube["lon_bounds"][0]), float(cube["lon_bounds"][1])

    ice_sites, dry_sites, phx = load_all_benchmarks()
    pts_p0, pts_p1, all_shp_pts = load_iau_boundary()

    cmap = make_planetary_relief_cmap()
    ls_nh = LightSource(azdeg=315, altdeg=40)
    shaded_nh = ls_nh.shade(
        nh_elev, cmap=cmap, blend_mode="soft", vmin=-5500, vmax=1500,
        dx=nh_res_m, dy=nh_res_m, vert_exag=11,
    )

    ls_arc = LightSource(azdeg=315, altdeg=38)
    shaded_arc = ls_arc.shade(
        arc_elev, cmap=cmap, blend_mode="soft", vmin=-4850, vmax=-3000,
        dx=arc_res_m, dy=arc_res_m, vert_exag=20,
    )

    # Compact vertical layout: 10.6 x 11.2 in (aspect ~ 0.95:1), min_font = 10.2 pt -> ~7.2 pt at 7.48 in
    fig = plt.figure(figsize=(10.6, 11.2))
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[0.40, 0.60],
        width_ratios=[1.0, 0.032],
        hspace=0.45,
        wspace=0.04,
        left=0.075, right=0.90, top=0.955, bottom=0.05,
    )

    ax_nh = fig.add_subplot(gs[0, 0])
    cax_nh = fig.add_subplot(gs[0, 1])
    ax_arc = fig.add_subplot(gs[1, 0])
    cax_arc = fig.add_subplot(gs[1, 1])

    # =========================================================================
    # Panel (a): Unified Northern Hemisphere (>= 30 deg N, seamless 180 deg E)
    # =========================================================================
    ax_nh.imshow(shaded_nh, origin="upper", extent=nh_extent, aspect="auto")

    # Seamless outer IAU Arcadia Planitia polygon
    poly_pts = pts_p0[:18] + pts_p1[2:] + [pts_p1[1], pts_p0[18], pts_p0[0]]
    iau_patch = MplPolygon(poly_pts, closed=True, facecolor="#fde047", alpha=0.14, edgecolor="none", zorder=2)
    ax_nh.add_patch(iau_patch)
    ax_nh.plot(
        [p[0] for p in poly_pts], [p[1] for p in poly_pts],
        color="#fde047", lw=1.8, ls="--",
        path_effects=[pe.withStroke(linewidth=3.0, foreground="#0f172a")],
        zorder=3,
    )

    # Arcadia corridor bounding box (Panel b zoom)
    box_lons = [lon_min, lon_max, lon_max, lon_min, lon_min]
    box_lats = [lat_min, lat_min, lat_max, lat_max, lat_min]
    ax_nh.plot(
        box_lons, box_lats, color="#ffffff", lw=3.0, ls="-", zorder=4,
    )
    ax_nh.plot(
        box_lons, box_lats, color="#d55e00", lw=1.8, ls="-", zorder=5,
    )
    ax_nh.text(
        192.5, 57.5, "Arcadia Corridor\n(Panel b)", fontsize=10.2, fontweight="bold",
        color="#ffffff", ha="center", va="center", zorder=7,
        path_effects=[pe.withStroke(linewidth=2.8, foreground="#0f172a")],
    )

    # Plot all N = 109 benchmarks
    arc_ice = [s for s in ice_sites if s["in_arcadia"]]
    out_ice = [s for s in ice_sites if not s["in_arcadia"]]
    arc_dry = [s for s in dry_sites if s["in_arcadia"]]
    out_dry = [s for s in dry_sites if not s["in_arcadia"]]

    ax_nh.scatter(
        [s["lon"] for s in out_dry], [s["lat"] for s in out_dry],
        marker="s", s=34, color="#d55e00", edgecolor="white", linewidth=0.8, zorder=5,
    )
    ax_nh.scatter(
        [s["lon"] for s in out_ice], [s["lat"] for s in out_ice],
        marker="o", s=40, color="#56b4e9", edgecolor="#0f172a", linewidth=0.9, zorder=6,
    )
    ax_nh.scatter(
        [s["lon"] for s in arc_dry], [s["lat"] for s in arc_dry],
        marker="s", s=44, color="#d55e00", edgecolor="#fde047", linewidth=1.2, zorder=6,
    )
    ax_nh.scatter(
        [s["lon"] for s in arc_ice], [s["lat"] for s in arc_ice],
        marker="o", s=50, color="#56b4e9", edgecolor="#fde047", linewidth=1.3, zorder=7,
    )
    ax_nh.scatter(
        [phx["lon"]], [phx["lat"]],
        marker="*", s=180, color="#cc79a7", edgecolor="white", linewidth=1.1, zorder=8,
    )
    ax_nh.annotate(
        "Phoenix (0.05 m)", (phx["lon"], phx["lat"]),
        xytext=(8, 6), textcoords="offset points", fontsize=10.2, fontweight="bold",
        color="#ffffff", ha="left", va="bottom", zorder=9,
        path_effects=[pe.withStroke(linewidth=2.8, foreground="#0f172a")],
    )

    # Geographic basin labels for context
    for txt, lx, ly in [
        ("Utopia\nPlanitia", 106, 54),
        ("Acidalia\nPlanitia", 332, 49),
        ("Vastitas Borealis", 35, 67),
    ]:
        ax_nh.text(
            lx, ly, txt, fontsize=10.2, fontstyle="italic", color="#e2e8f0",
            ha="center", va="center", zorder=4,
            path_effects=[pe.withStroke(linewidth=2.2, foreground="#0f172a")],
        )

    ax_nh.set_xlim(0.0, 360.0)
    ax_nh.set_ylim(30.0, 82.0)
    ax_nh.set_xticks([0, 60, 120, 180, 240, 300, 360])
    ax_nh.set_xticklabels(["0°E", "60°E", "120°E", "180°E", "240°E", "300°E", "360°E"], fontsize=10.5)
    ax_nh.set_yticks([30, 45, 60, 75])
    ax_nh.set_yticklabels(["30°N", "45°N", "60°N", "75°N"], fontsize=10.5)
    ax_nh.set_ylabel("Latitude (°N)", fontsize=11.5)
    ax_nh.set_title(
        "(a) Northern Hemisphere MOLA (≥30°N; N = 109 benchmarks)",
        loc="left", fontsize=12.0, fontweight="bold", color="#0f172a", pad=7,
    )

    sm_nh = plt.cm.ScalarMappable(norm=Normalize(vmin=-5500, vmax=1500), cmap=cmap)
    cb_nh = fig.colorbar(sm_nh, cax=cax_nh)
    cb_nh.set_ticks([-5000, -3500, -2000, -500, 1000])
    cb_nh.ax.tick_params(labelsize=10.2)
    cb_nh.set_label("NH Elevation (m)", fontsize=11.0, labelpad=6)

    # Shared legend, placed in the band between panels.
    leg_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#56b4e9",
                   markeredgecolor="#0f172a", markersize=8.5, label="Ice-exposing crater (n = 37; 5 in Arcadia)"),
        plt.Line2D([0], [0], marker="*", color="none", markerfacecolor="#cc79a7",
                   markeredgecolor="#0f172a", markersize=11.5, label="Phoenix trench (n = 1; 0.05 m)"),
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor="#d55e00",
                   markeredgecolor="white", markersize=8.0, label="Non-icy control crater (n = 71; 10 in Arcadia)"),
        plt.Line2D([0], [0], color="#fde047", lw=2.0, ls="--",
                   path_effects=[pe.withStroke(linewidth=3.2, foreground="#0f172a")],
                   label="IAU Arcadia Planitia boundary (USGS #348)"),
        plt.Line2D([0], [0], color="#d55e00", lw=2.2, ls="-",
                   label="Arcadia study corridor (180°–205°E, 37°–50°N)"),
    ]
    fig.legend(
        handles=leg_handles, loc="center", bbox_to_anchor=(0.488, 0.583),
        ncol=2, fontsize=10.2, frameon=True, facecolor="#f8fafc", edgecolor="#94a3b8",
        columnspacing=1.3, handletextpad=0.5, borderpad=0.45,
    )

    # =========================================================================
    # Panel (b): Arcadia Planitia Zoom (64 ppd, 180-205E, 37-50N)
    # =========================================================================
    ax_arc.imshow(shaded_arc, origin="upper", extent=[lon_min, lon_max, lat_min, lat_max], aspect="auto")

    # Trim the IAU boundary to the Arcadia corridor.
    corridor_pts = [pt for pt in all_shp_pts if (184.0 <= pt[0] <= 208.0 and 36.0 <= pt[1] <= 50.0)]
    corridor_pts.sort(key=lambda p: p[1])
    p0_b, p1_b = corridor_pts[0], corridor_pts[1]
    lon_bot = p0_b[0] + ((lat_min - p0_b[1]) / (p1_b[1] - p0_b[1])) * (p1_b[0] - p0_b[0])
    p0_t, p1_t = corridor_pts[-2], corridor_pts[-1]
    lat_right = p0_t[1] + ((lon_max - p0_t[0]) / (p1_t[0] - p0_t[0])) * (p1_t[1] - p0_t[1])
    b_pts = [(lon_bot, lat_min)] + corridor_pts[1:-1] + [(lon_max, lat_right)]
    tck, _ = splprep([[p[0] for p in b_pts], [p[1] for p in b_pts]], s=0, k=2)
    s_lons, s_lats = splev(np.linspace(0, 1, 120), tck)
    ax_arc.plot(
        s_lons, s_lats, color="#fde047", lw=2.3, ls="--",
        path_effects=[pe.withStroke(linewidth=3.8, foreground="#0f172a")], zorder=4,
    )

    # Plot and label all 15 Arcadia benchmarks.
    for s in arc_ice:
        sid, lon, lat = s["site_id"], s["lon"], s["lat"]
        ax_arc.plot(
            lon, lat, "o", color="#56b4e9", markeredgecolor="#0f172a",
            markeredgewidth=1.3, markersize=9.5, zorder=7,
        )
        xytext, va, ha, arrow = ARCADIA_ICE_LAYOUT.get(sid, ((8, 6), "bottom", "left", False))
        if sid == "Site 18":
            lbl = "Site 18 (0.90 m)"
        elif sid == "Site 31":
            lbl = f"Site 31 ({s['d_non']:.2f}–{s['d_exc']:.2f} m)"
        else:
            lbl = f"{sid} (≤{s['d_exc']:.2f} m)"
        kw = dict(
            fontsize=10.4, fontweight="bold", color="#082f49",
            xytext=xytext, textcoords="offset points", va=va, ha=ha, zorder=8,
            path_effects=[pe.withStroke(linewidth=3.2, foreground="white")],
        )
        if arrow:
            kw["arrowprops"] = dict(arrowstyle="-|>", color="#082f49", lw=1.2, shrinkB=5)
        ax_arc.annotate(lbl, (lon, lat), **kw)

    for s in arc_dry:
        sid, lon, lat = s["site_id"], s["lon"], s["lat"]
        ax_arc.plot(
            lon, lat, "s", color="#d55e00", markeredgecolor="white",
            markeredgewidth=1.3, markersize=8.5, zorder=6,
        )
        xytext, va, ha, arrow = ARCADIA_DRY_LAYOUT.get(sid, ((8, 5), "bottom", "left", False))
        kw = dict(
            fontsize=10.2, fontweight="bold", color="#7c2d12",
            xytext=xytext, textcoords="offset points", va=va, ha=ha, zorder=8,
            path_effects=[pe.withStroke(linewidth=3.0, foreground="white")],
        )
        if arrow:
            kw["arrowprops"] = dict(arrowstyle="-|>", color="#7c2d12", lw=1.1, shrinkB=5)
        ax_arc.annotate(sid, (lon, lat), **kw)

    # North Arrow (top right)
    na_x, na_yb, na_yt, na_w = 203.9, 48.35, 49.15, 0.30
    lw_p = MplPolygon(
        [[na_x, na_yt], [na_x - na_w, na_yb], [na_x, na_yb + 0.16]],
        closed=True, facecolor="#0f172a", edgecolor="#0f172a", lw=0.9, zorder=8,
    )
    rw_p = MplPolygon(
        [[na_x, na_yt], [na_x, na_yb + 0.16], [na_x + na_w, na_yb]],
        closed=True, facecolor="white", edgecolor="#0f172a", lw=0.9, zorder=8,
    )
    ax_arc.add_patch(lw_p)
    ax_arc.add_patch(rw_p)
    ax_arc.text(
        na_x, na_yt + 0.10, "N", fontsize=11.0, fontweight="bold", ha="center", va="bottom",
        color="#0f172a", zorder=9, path_effects=[pe.withStroke(linewidth=2.8, foreground="white")],
    )

    # Calibrated Scale Bar at 43.5 N using exact PDS Mars Radius R = 3,396.0 km
    # 1 deg lon = 3396.0 * (pi/180) * cos(43.5 deg) = 42.9936 km -> 100 km = 2.3259 deg
    sb_x0, sb_y0, sb_100, sb_h = 197.8, 37.85, 2.3259, 0.22
    ax_arc.add_patch(Rectangle((sb_x0, sb_y0), sb_100, sb_h, facecolor="#0f172a", edgecolor="white", lw=1.0, zorder=8))
    ax_arc.add_patch(Rectangle((sb_x0 + sb_100, sb_y0), sb_100, sb_h, facecolor="white", edgecolor="#0f172a", lw=1.0, zorder=8))
    for tx, tlbl in [(sb_x0, "0"), (sb_x0 + sb_100, "100"), (sb_x0 + 2 * sb_100, "200 km")]:
        ax_arc.text(
            tx, sb_y0 + sb_h + 0.10, tlbl, fontsize=10.2, fontweight="bold", color="#0f172a",
            ha="center", va="bottom", zorder=9,
            path_effects=[pe.withStroke(linewidth=2.8, foreground="white")],
        )
    ax_arc.text(
        sb_x0 + sb_100, sb_y0 - 0.12, "Scale at 43.5°N (R = 3,396.0 km)",
        fontsize=10.2, fontweight="bold", color="#0f172a", ha="center", va="top", zorder=9,
        path_effects=[pe.withStroke(linewidth=2.8, foreground="white")],
    )

    ax_arc.set_xlim(lon_min, lon_max)
    ax_arc.set_ylim(lat_min, lat_max)
    ax_arc.set_xticks([180, 185, 190, 195, 200, 205])
    ax_arc.set_xticklabels(["180°E", "185°E", "190°E", "195°E", "200°E", "205°E"], fontsize=10.5)
    ax_arc.set_yticks([37, 40, 43, 46, 49])
    ax_arc.set_yticklabels(["37°N", "40°N", "43°N", "46°N", "49°N"], fontsize=10.5)
    ax_arc.set_xlabel("East Longitude (°E)", fontsize=11.5)
    ax_arc.set_ylabel("Latitude (°N)", fontsize=11.5)
    ax_arc.set_title(
        "(b) Arcadia Planitia Study Corridor (64 ppd MOLA; n = 15 benchmarks)",
        loc="left", fontsize=12.0, fontweight="bold", color="#0f172a", pad=7,
    )

    sm_arc = plt.cm.ScalarMappable(norm=Normalize(vmin=-4850, vmax=-3000), cmap=cmap)
    cb_arc = fig.colorbar(sm_arc, cax=cax_arc)
    cb_arc.set_ticks([-4800, -4400, -4000, -3600, -3200])
    cb_arc.ax.tick_params(labelsize=10.2)
    cb_arc.set_label("Arcadia Elevation (m)", fontsize=11.0, labelpad=6)

    pu.save_and_verify_figure(
        fig, OUT_PNG, OUT_PDF, ASR_PNG, dpi=600, min_font_pt=10.2, pdf_dpi=350, tight=False,
    )


if __name__ == "__main__":
    generate_figure()
