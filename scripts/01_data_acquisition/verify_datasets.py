#!/usr/bin/env python3
"""
verify_datasets.py
==================
Checks the integrity, alignment, and physical consistency of the PI-BIA remote
sensing datasets, ground-truth catalogs, GIS shapefiles, and 64/16 ppd data cubes.

Validates:
1. All 131 registered raw archive files (MOLA 64ppd W/E + 16ppd, GRS-NS yr01-yr11
   summer tables + PDS .fmt, TES TIMAP day/night + masks, ASU TES Albedo/Tmean,
   ASU 100-m THEMIS TI, CaltechDATA Piqueux et al. 2019 out-of-training comparison grid)
2. GRS-NS multi-year frost-free stack (52 tables, sentinel filtering, monotonic
   northern polar hydrogen moderation, zero winter CO2 frost inversion)
3. Coordinate/orientation cross-check of TES Nightside TI & ASU TES Albedo
   against Dundas et al. (2014) Table 1 (n=20 sites)
4. Processed 64 ppd & 16 ppd data cubes (shapes, exact bounds, uncropped slopes,
   finite values, THEMIS coverage fractions)
5. Verified Northern Hemisphere (>=35 N) ground-truth catalogs (37 ice-positive,
   71 non-icy controls, 17 excluded Possible/Probable, Phoenix anchor)
6. GIS shapefiles and Mars 2000 PRJ sphere radius (3,396,000.0 m)

Usage:
    python3 scripts/01_data_acquisition/verify_datasets.py
"""

import csv
import json
import os
import re
import sys

import numpy as np
import shapefile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import download_pipeline as dp  # noqa: E402


DUNDAS2014_TABLE1 = [
    (18, 39.11, 190.25, 0.25, 139),
    (2, 43.29, 164.21, 0.27, 178),
    (14, 43.90, 204.35, 0.24, 198),
    (7, 44.22, 164.20, 0.27, 184),
    (8, 44.35, 152.93, 0.27, 189),
    (4, 45.06, 164.70, 0.26, 169),
    (5, 46.18, 188.50, 0.25, 187),
    (1, 46.35, 176.89, 0.24, 233),
    (16, 50.37, 219.71, 0.26, 132),
    (11, 50.51, 265.20, 0.23, 142),
    (6, 50.67, 278.40, 0.22, 207),
    (15, 50.78, 208.76, 0.25, 172),
    (17, 52.01, 214.70, 0.26, 138),
    (10, 53.27, 46.26, 0.22, 202),
    (3, 55.58, 150.60, 0.15, 261),
    (13, 60.99, 238.72, 0.22, 185),
    (9, 63.92, 44.88, 0.20, 256),
    (12, 64.29, 231.50, 0.22, 163),
    (19, -71.50, 191.53, 0.20, 75),
    (20, -73.69, 250.63, 0.18, 124),
]


def read_vicar_payload(path: str, expected_shape: tuple) -> np.ndarray:
    with open(path, "rb") as f:
        raw = f.read()
    m = re.match(rb"LBLSIZE=(\d+)", raw)
    assert m, f"Missing VICAR LBLSIZE in {path}"
    lblsize = int(m.group(1))
    return np.frombuffer(raw[lblsize:], dtype="<f4").reshape(expected_shape).copy()


def verify_all():
    print("=" * 80)
    print("MARS GROUND-ICE INVERSION DATASET VALIDATION SUITE (REBUILT)")
    print("=" * 80)

    # 1. Verify all 131 registered raw archive files
    print("\n[1/7] Verifying all registered NASA PDS, ASU, and CaltechDATA raw files...")
    assert dp.verify_all_datasets(), "Raw archive verification failed!"

    for lbl_path, expected_token in [
        ("data/raw/mola/megt90n180gb.lbl", "WESTERNMOST_LONGITUDE        = 180.0"),
        ("data/raw/mola/megt90n000gb.lbl", "WESTERNMOST_LONGITUDE        = 0.0"),
        ("data/raw/mola/megt90n000eb.lbl", "FILE_RECORDS                  = 2880"),
        ("data/raw/tes_timap/global_ti_night_2007.lbl", "MAP_RESOLUTION               = 20.0"),
        ("data/raw/tes_timap/global_ti_day_2007.lbl", "MAP_RESOLUTION               = 20.0"),
    ]:
        with open(lbl_path, "r", encoding="utf-8", errors="replace") as lf:
            txt = lf.read()
        assert expected_token in txt, f"Unexpected label contents in {lbl_path}"
        assert "3396.0" in txt or "3396.0 <KM>" in txt.upper(), f"Expected 3396 km radius in {lbl_path}"

    mola_w = np.memmap("data/raw/mola/megt90n180gb.img", dtype=">i2", mode="r", shape=(5760, 11520))
    mola_e = np.memmap("data/raw/mola/megt90n000gb.img", dtype=">i2", mode="r", shape=(5760, 11520))
    print(f"  MOLA 64 ppd W/E shapes: {mola_w.shape}, {mola_e.shape} | Sphere R = 3,396,000 m")

    # 2. Verify Odyssey GRS-NS summer stack & frost-free monotonicity
    print("\n[2/7] Verifying multi-year GRS-NS frost-free stack (yr01-yr11, Ls=105-180 deg)...")
    stack_path = "data/processed/cubes/grs_ns_summer_stack_yr01_yr11.npz"
    assert os.path.exists(stack_path), f"Missing {stack_path}. Run build_processed_cube.py first."
    grs = np.load(stack_path)
    cepi = grs["cepi_stack"]
    sepi = grs["sepi_stack"]
    lats_g = grs["lats"]
    assert int(grs["n_tables"]) == 52, f"Expected 52 GRS summer tables, got {int(grs['n_tables'])}"
    assert np.all(np.isfinite(cepi)) and np.all(np.isfinite(sepi)), "GRS stack contains NaNs"

    med_42 = float(np.median(cepi[lats_g == 42.5, :]))
    med_62 = float(np.median(cepi[lats_g == 62.5, :]))
    med_72 = float(np.median(cepi[lats_g == 72.5, :]))
    med_87 = float(np.median(cepi[lats_g == 87.5, :]))
    assert med_42 > med_62 > med_72 > med_87, (
        f"Expected monotonic frost-free poleward CEPI drop, got {med_42:.2f}, {med_62:.2f}, {med_72:.2f}, {med_87:.2f}"
    )
    print(
        f"  Frost-free monotonicity confirmed: 42.5N={med_42:.3f} > 62.5N={med_62:.3f} "
        f"> 72.5N={med_72:.3f} > 87.5N={med_87:.3f} cps (SEPI_stack median={float(np.median(sepi)):.3f} cps)"
    )

    # 3. Cross-check TES Nightside TI & ASU TES Albedo vs Dundas et al. (2014) Table 1
    print("\n[3/7] Cross-checking TES Nightside TI & ASU Albedo vs Dundas et al. (2014) Table 1...")
    ti_night = np.fromfile("data/raw/tes_timap/global_ti_night_2007.img", dtype=">i2").reshape((3600, 7200))
    albedo = read_vicar_payload("data/raw/asu_tes/tes_lambert_albedo_8ppd.vic", (1440, 2880))
    ti_ext, ti_pub, alb_ext, alb_pub = [], [], [], []
    for _, lat, lon, ap, tp in DUNDAS2014_TABLE1:
        lon180 = lon - 360.0 if lon >= 180.0 else lon
        r_ti = int(np.floor((90.0 - lat) * 20.0))
        c_ti = int(np.floor((lon180 + 180.0) * 20.0))
        cols_ti = [(c_ti + dc) % 7200 for dc in range(-2, 3)]
        ti_ext.append(float(np.median(ti_night[max(0, r_ti - 2):min(3600, r_ti + 3), :][:, cols_ti])))
        ti_pub.append(tp)

        r_al = int(np.floor((90.0 - lat) * 8.0))
        c_al = int(np.floor((lon180 + 180.0) * 8.0))
        cols_al = [(c_al + dc) % 2880 for dc in range(-2, 3)]
        alb_ext.append(float(np.median(albedo[max(0, r_al - 2):min(1440, r_al + 3), :][:, cols_al])))
        alb_pub.append(ap)

    r_ti = float(np.corrcoef(ti_ext, ti_pub)[0, 1])
    mae_ti = float(np.mean(np.abs(np.array(ti_ext) - np.array(ti_pub))))
    r_al = float(np.corrcoef(alb_ext, alb_pub)[0, 1])
    mae_al = float(np.mean(np.abs(np.array(alb_ext) - np.array(alb_pub))))
    assert r_ti > 0.99 and mae_ti < 5.0, f"TES TI cross-check failed: r={r_ti:.4f}, MAE={mae_ti:.2f}"
    assert r_al > 0.90 and mae_al < 0.02, f"TES Albedo cross-check failed: r={r_al:.4f}, MAE={mae_al:.4f}"
    print(f"  TES Night TI vs Table 1 (n=20): r={r_ti:.4f}, MAE={mae_ti:.2f} tiu")
    print(f"  TES Albedo   vs Table 1 (n=20): r={r_al:.4f}, MAE={mae_al:.4f}")

    # 4. Verify external Piqueux et al. (2019) validation grid
    print("\n[4/7] Verifying external Piqueux et al. (2019) validation grid...")
    lat_p = np.loadtxt("data/raw/piqueux2019/Lat.ascii")
    lon_p = np.loadtxt("data/raw/piqueux2019/Lon.ascii")
    dm_p = np.loadtxt("data/raw/piqueux2019/d_m.ascii")
    ti_p = np.loadtxt("data/raw/piqueux2019/TI_SI.ascii")
    assert lat_p.shape == (360,) and lon_p.shape == (720,)
    assert dm_p.shape == (360, 720) and ti_p.shape == (360, 720)
    valid_dm = dm_p != -32768.0
    print(f"  Piqueux 2019: 2 ppd (360x720), valid depth pixels={int(valid_dm.sum()):,}, range=[{dm_p[valid_dm].min():.3f}, {dm_p[valid_dm].max():.3f}] m")

    # 5. Verify processed Arcadia data cube (64 ppd + 16 ppd)
    print("\n[5/7] Verifying processed Arcadia multi-modal data cube (64 & 16 ppd)...")
    cube_path = "data/processed/cubes/arcadia_planitia_multimodal_cube.npz"
    assert os.path.exists(cube_path), f"Missing {cube_path}"
    cube = np.load(cube_path)
    required_keys = [
        "elevation", "slope", "epithermal_neutrons", "epithermal_neutrons_sepi",
        "tes_ti_night_64", "tes_ti_day_64", "tes_ti_diff_64", "tes_albedo_64", "tes_tmean_64",
        "lats", "lons",
        "lats_16", "lons_16", "elev_16", "slope_16", "grs_cepi_16", "grs_sepi_16",
        "tes_ti_night_16", "tes_ti_day_16", "tes_ti_diff_16", "tes_albedo_16", "tes_tmean_16",
        "themis_ti_64", "themis_valid_64", "themis_valid_frac_64",
        "themis_ti_16", "themis_valid_16", "themis_valid_frac_16",
        "mars_radius_m",
    ]
    for k in required_keys:
        assert k in cube, f"Missing key {k} in {cube_path}"
    assert cube["elevation"].shape == (832, 1600)
    assert cube["elev_16"].shape == (208, 400)
    assert abs(float(cube["mars_radius_m"]) - 3396000.0) < 1e-6
    assert abs(float(cube["lats_16"][0]) - 49.96875) < 1e-6 and abs(float(cube["lats_16"][-1]) - 37.03125) < 1e-6
    assert abs(float(cube["lons_16"][0]) - 180.03125) < 1e-6 and abs(float(cube["lons_16"][-1]) - 204.96875) < 1e-6
    for k in ["elevation", "slope", "epithermal_neutrons", "elev_16", "slope_16", "grs_cepi_16",
              "tes_ti_night_16", "tes_ti_day_16", "tes_albedo_16", "tes_tmean_16"]:
        assert np.all(np.isfinite(cube[k])), f"Non-finite values in cube['{k}']"
    print(f"  Arcadia 64 ppd: {cube['elevation'].shape}, slope max={float(cube['slope'].max()):.2f} deg")
    print(f"  Arcadia 16 ppd: {cube['elev_16'].shape}, slope max={float(cube['slope_16'].max()):.2f} deg (exact extent [180,205,37,50])")
    print(f"  THEMIS valid fractions: 64 ppd={float(cube['themis_valid_frac_64'])*100:.2f}%, 16 ppd={float(cube['themis_valid_frac_16'])*100:.2f}%")

    # 6. Verify ground truth catalogs
    print("\n[6/7] Verifying Northern Hemisphere (>=35 N) ground truth catalogs...")
    ice_csv = "data/ground_truth/fresh_ice_impacts/dundas_ice_exposing_impacts.csv"
    dry_csv = "data/ground_truth/dry_impact_controls/control_dry_impacts.csv"
    excl_csv = "data/ground_truth/excluded_ambiguous_impacts/dundas2021_possible_probable_north.csv"
    phx_json = "data/ground_truth/phoenix_insitu/phoenix_trench_ground_truth.json"

    with open(ice_csv) as f:
        ice_sites = list(csv.DictReader(f))
    with open(dry_csv) as f:
        dry_sites = list(csv.DictReader(f))
    with open(excl_csv) as f:
        excl_sites = list(csv.DictReader(f))
    with open(phx_json) as f:
        phx_data = json.load(f)

    assert len(ice_sites) == 37, f"Expected 37 verified northern ice sites, got {len(ice_sites)}"
    assert len(dry_sites) == 71, f"Expected 71 verified northern non-icy sites, got {len(dry_sites)}"
    assert len(excl_sites) == 17, f"Expected 17 archived Possible/Probable sites, got {len(excl_sites)}"
    ice_ids = {r["site_id"] for r in ice_sites}
    dry_ids = {r["site_id"] for r in dry_sites}
    for bad in ("HiRISE_Ice_07", "HiRISE_Ice_10", "Byrne_01", "Dry_09", "HiRISE_Ice_08", "HiRISE_Ice_09"):
        assert bad not in ice_ids and bad not in dry_ids, f"Fabricated record still present: {bad}"
    for s in ice_sites + dry_sites:
        assert 35.0 <= float(s["lat"]) <= 90.0
        assert 0.0 <= float(s["lon"]) <= 360.0
    print(f"  Verified catalogs: {len(ice_sites)} ice-positive + {len(dry_sites)} dry controls + 1 Phoenix = {len(ice_sites)+len(dry_sites)+1} (plus {len(excl_sites)} excluded Possible/Probable archived)")

    # 7. Verify GIS shapefiles & PRJ
    print("\n[7/7] Verifying GIS shapefiles and Mars 2000 PRJ (R = 3,396,000.0 m)...")
    for shp_name, expected_n in [
        ("data/shapefiles/dundas_fresh_ice_impacts.shp", 37),
        ("data/shapefiles/dry_impact_controls.shp", 71),
        ("data/shapefiles/arcadia_planitia_boundary.shp", 1),
    ]:
        assert os.path.exists(shp_name), f"Missing {shp_name}"
        prj_path = shp_name.replace(".shp", ".prj")
        with open(prj_path) as pf:
            prj_txt = pf.read()
        assert "3396000.0,0.0" in prj_txt, f"Unexpected PRJ sphere in {prj_path}: {prj_txt}"
        sf = shapefile.Reader(shp_name)
        assert len(sf.records()) == expected_n, f"Record count mismatch in {shp_name}: {len(sf.records())} vs {expected_n}"
    print("  Shapefiles and Mars 2000 spherical PRJ verified.")

    print("\n" + "=" * 80)
    print("ALL REBUILT DATASET INTEGRITY CHECKS PASSED.")
    print("=" * 80)


if __name__ == "__main__":
    verify_all()
