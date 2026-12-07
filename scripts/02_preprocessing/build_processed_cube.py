#!/usr/bin/env python3
"""
build_processed_cube.py
=======================
Harmonizes and rasterizes multi-sensor orbital observations into unified
64 ppd (~926 m) and 16 ppd (~3.70 km, 4x4 block-averaged) Data Cubes for
Martian shallow ground-ice inversion.

Ingests:
1. MGS MOLA MEGDR 64 ppd Northern Hemisphere topography (0-180E & 180-360E):
   - megt90n000gb.img & megt90n180gb.img (R = 3,396,000.0 m per PDS3 labels)
   - Uncropped padded spherical-metric slopes BEFORE cropping so boundary cells
     receive exact central finite differences with zero edge bias.
   - 16 ppd elevation & slope computed from uncropped 4x4 block-averaged MOLA
     (zero [::4] aliasing and zero NW sub-pixel shift).
2. 2001 Mars Odyssey GRS-NS (ODY-M-GRS-5-AND-V2.0) multi-year frost-free stack:
   - Dispersion-weighted (1/SEPI^2) stack of northern-summer tables
     across yr01-yr11 (Ls = 105-180 deg; n = 52 tables) with sentinel/NaN/NEPI>=5
     filtering and periodic 0/360 deg E longitudinal wrapping for bicubic splines.
3. MGS TES Nightside & Dayside Thermal Inertia (MGS-M-TES-5-TIMAP-V1.0, 20 ppd):
   - Putzig & Mellon (2007) nightside TI, dayside TI, and diurnal contrast (day - night).
4. ASU JMARS MGS TES Bolometric Lambert Albedo (8 ppd) & Annual Mean Temperature (8 ppd).
5. ASU 100-m THEMIS Quantitative Thermal Inertia (thm_ti_100m_32bit) over Arcadia
   Planitia at 64 ppd and 16 ppd, with explicit valid-pixel masks and coverage fractions.

Outputs:
- data/processed/cubes/grs_ns_summer_stack_yr01_yr11.npz (global 5x5 deg stack)
- data/processed/cubes/arcadia_planitia_multimodal_cube.npz (and utopia/acidalia with --region all)

Usage:
    python3 scripts/02_preprocessing/build_processed_cube.py
    python3 scripts/02_preprocessing/build_processed_cube.py --region all
"""

import argparse
import glob
import os
import re
import sys
from typing import Dict, Tuple

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt

# Spherical Mars radius matching MGS MOLA MEGDR and MGS TES TIMAP PDS3 labels (3396.0 km)
MARS_RADIUS_M = 3396000.0
TES_TI_MIN_VALID = 5.0
TES_TI_MAX_VALID = 5000.0

REGIONS: Dict[str, dict] = {
    "arcadia": {
        "name": "Arcadia Planitia",
        "lat_min": 37.0,
        "lat_max": 50.0,
        "lon_min": 180.0,
        "lon_max": 205.0,
        "out_file": "data/processed/cubes/arcadia_planitia_multimodal_cube.npz",
    },
    "utopia": {
        "name": "Utopia Planitia",
        "lat_min": 40.0,
        "lat_max": 55.0,
        "lon_min": 80.0,
        "lon_max": 115.0,
        "out_file": "data/processed/cubes/utopia_planitia_multimodal_cube.npz",
    },
    "acidalia": {
        "name": "Acidalia Planitia",
        "lat_min": 35.0,
        "lat_max": 52.0,
        "lon_min": 310.0,
        "lon_max": 350.0,
        "out_file": "data/processed/cubes/acidalia_planitia_multimodal_cube.npz",
    },
}


def compute_grs_summer_stack() -> dict:
    """
    Loads all northern-summer (Ls = 105-180 deg) Odyssey GRS-NS AND tables across
    yr01-yr11, filters invalid/sentinel/-999/NaN/low-NEPI cells, and computes the
    SEPI-dispersion-weighted multi-year CEPI stack and a working propagated
    dispersion scale. NEPI-scaled standard errors are retained as a sensitivity
    diagnostic rather than assumed to be independent-sample errors.
    """
    summer_dir = "data/raw/odyssey_grs/summer_yr01_yr11"
    files = sorted(glob.glob(os.path.join(summer_dir, "and_*.dat")))
    if not files:
        sys.exit(f"ERROR: Missing GRS summer tables in {summer_dir}. Run download_pipeline.py first.")

    cepi_list, nepi_list, sepi_list = [], [], []
    ref_lats, ref_lons = None, None
    for fp in files:
        arr = np.fromfile(fp, dtype=">f4").reshape((2592, 11))
        if ref_lats is None:
            ref_lats = arr[:, 0].copy()
            ref_lons = arr[:, 1].copy()
        cepi_list.append(arr[:, 5])
        nepi_list.append(arr[:, 6])
        sepi_list.append(arr[:, 7])

    cepi_s = np.stack(cepi_list, axis=0)
    nepi_s = np.stack(nepi_list, axis=0)
    sepi_s = np.stack(sepi_list, axis=0)

    # Filter NaN, PDS INVALID_CONSTANT (-999), non-positive values, and NEPI < 5
    # (prevents degenerate 2-interval sample-std collapses like SEPI=0.008 from dominating 1/SEPI^2)
    valid = (
        np.isfinite(cepi_s)
        & np.isfinite(sepi_s)
        & np.isfinite(nepi_s)
        & (cepi_s != -999.0)
        & (sepi_s != -999.0)
        & (cepi_s > 0.0)
        & (sepi_s > 0.0)
        & (nepi_s >= 5.0)
    )
    safe_var = np.where(valid, sepi_s ** 2, 1.0)
    w = np.where(valid, 1.0 / safe_var, 0.0)
    w_sum = np.sum(w, axis=0)
    cepi_stack = np.where(
        w_sum > 0.0,
        np.sum(w * np.where(valid, cepi_s, 0.0), axis=0) / np.where(w_sum > 0.0, w_sum, 1.0),
        np.nan,
    )
    sepi_stack = np.where(w_sum > 0.0, 1.0 / np.sqrt(np.where(w_sum > 0.0, w_sum, 1.0)), np.nan)
    n_obs = np.sum(valid, axis=0).astype(np.int32)
    n_intervals = np.sum(np.where(valid, nepi_s, 0.0), axis=0).astype(np.int32)

    # Conventional independent-observation error for bin means, retained only
    # as a sensitivity diagnostic because interval dependence is unknown.
    w_sem = np.where(valid, nepi_s / safe_var, 0.0)
    w_sem_sum = np.sum(w_sem, axis=0)
    sem_stack = np.where(w_sem_sum > 0.0, 1.0 / np.sqrt(np.where(w_sem_sum > 0.0, w_sem_sum, 1.0)), np.nan)

    lats_desc = ref_lats.reshape((36, 72))[:, 0]  # 87.5 down to -87.5
    lons_asc = ref_lons.reshape((36, 72))[0, :]   # 2.5 to 357.5
    cepi_grid = cepi_stack.reshape((36, 72))
    sepi_grid = sepi_stack.reshape((36, 72))
    sem_grid = sem_stack.reshape((36, 72))

    # Persist global 5x5 deg stack for downstream verification
    stack_out = "data/processed/cubes/grs_ns_summer_stack_yr01_yr11.npz"
    os.makedirs(os.path.dirname(stack_out), exist_ok=True)
    np.savez_compressed(
        stack_out,
        lats=lats_desc,
        lons=lons_asc,
        cepi_stack=cepi_grid.astype(np.float32),
        sepi_stack=sepi_grid.astype(np.float32),
        sem_stack=sem_grid.astype(np.float32),
        n_obs=n_obs.reshape((36, 72)),
        n_intervals=n_intervals.reshape((36, 72)),
        n_tables=np.int32(len(files)),
        files=np.array([os.path.basename(f) for f in files]),
    )
    print(f"  GRS-NS frost-free stack ({len(files)} tables, yr01-yr11, Ls=105-180 deg): "
          f"CEPI=[{np.nanmin(cepi_grid):.2f}, {np.nanmax(cepi_grid):.2f}] cps, "
          f"SEPI_stack=[{np.nanmin(sepi_grid):.3f}, {np.nanmax(sepi_grid):.3f}] cps, "
          f"NaNs={int(np.sum(~np.isfinite(cepi_grid)))}")
    return {
        "lats_asc": lats_desc[::-1],
        "lons": lons_asc,
        "cepi_asc": cepi_grid[::-1, :],
        "sepi_asc": sepi_grid[::-1, :],
    }


def build_periodic_interpolator(
    lats_asc: np.ndarray,
    lons_0_360: np.ndarray,
    grid_asc: np.ndarray,
    method: str = "cubic",
) -> RegularGridInterpolator:
    """
    Constructs a RegularGridInterpolator with periodic 0/360 deg E wrapping
    across the prime meridian using at least a 2-column halo on each side.
    """
    pad_w = 2
    dlon = float(lons_0_360[1] - lons_0_360[0])
    lons_wrapped = np.concatenate([
        lons_0_360[-pad_w:] - 360.0,
        lons_0_360,
        lons_0_360[:pad_w] + 360.0,
    ])
    grid_wrapped = np.concatenate([
        grid_asc[:, -pad_w:],
        grid_asc,
        grid_asc[:, :pad_w],
    ], axis=1)
    assert np.allclose(np.diff(lons_wrapped), dlon), "Longitude grid must be uniform"
    return RegularGridInterpolator(
        (lats_asc, lons_wrapped),
        grid_wrapped.astype(np.float64),
        method=method,
        bounds_error=False,
        fill_value=None,
    )


def eval_grid(rgi: RegularGridInterpolator, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    lon_g, lat_g = np.meshgrid(lons, lats)
    pts = np.stack([lat_g.ravel(), lon_g.ravel()], axis=1)
    return rgi(pts).reshape((len(lats), len(lons))).astype(np.float32)


def extract_mola_64_padded(
    lat_min: float, lat_max: float, lon_min: float, lon_max: float, pad: int = 4
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extracts a padded 64 ppd Northern Hemisphere MOLA topography tile across the full
    0-360 deg E mosaic (megt90n000gb.img for 0-180E + megt90n180gb.img for 180-360E).
    """
    mola_e_path = "data/raw/mola/megt90n000gb.img"
    mola_w_path = "data/raw/mola/megt90n180gb.img"
    for p in (mola_e_path, mola_w_path):
        if not os.path.exists(p) or os.path.getsize(p) != 5760 * 11520 * 2:
            sys.exit(f"ERROR: Missing or invalid 64 ppd MOLA tile: {p}")

    mola_e = np.memmap(mola_e_path, dtype=">i2", mode="r", shape=(5760, 11520))
    mola_w = np.memmap(mola_w_path, dtype=">i2", mode="r", shape=(5760, 11520))

    scale = 64
    row_start = int(round((90.0 - lat_max) * scale))
    row_end = int(round((90.0 - lat_min) * scale))
    col_start = int(round(lon_min * scale))
    col_end = int(round(lon_max * scale))

    raw_rows = np.clip(np.arange(row_start - pad, row_end + pad), 0, 5759)
    raw_cols = np.arange(col_start - pad, col_end + pad) % 23040

    tile = np.empty((len(raw_rows), len(raw_cols)), dtype=np.float32)
    e_mask = raw_cols < 11520
    if np.any(e_mask):
        tile[:, e_mask] = mola_e[np.ix_(raw_rows, raw_cols[e_mask])]
    if np.any(~e_mask):
        tile[:, ~e_mask] = mola_w[np.ix_(raw_rows, raw_cols[~e_mask] - 11520)]

    lats_pad = 90.0 - (np.arange(row_start - pad, row_end + pad) + 0.5) / float(scale)
    lons_pad = (np.arange(col_start - pad, col_end + pad) + 0.5) / float(scale)
    return tile, lats_pad, lons_pad


def compute_spherical_slope(elev: np.ndarray, lats: np.ndarray, scale_ppd: float) -> np.ndarray:
    """Computes central-difference terrain slope (deg) with cos(lat) convergence."""
    dy_m = MARS_RADIUS_M * (1.0 / scale_ppd) * (np.pi / 180.0)
    dx_m_per_row = dy_m * np.cos(np.radians(lats))
    dy = np.gradient(elev.astype(np.float64), dy_m, axis=0)
    dx = np.gradient(elev.astype(np.float64), axis=1) / dx_m_per_row[:, None]
    return np.degrees(np.arctan(np.sqrt(dx ** 2 + dy ** 2))).astype(np.float32)


def read_vicar_grid(path: str, expected_shape: Tuple[int, int]) -> np.ndarray:
    with open(path, "rb") as f:
        raw = f.read()
    m = re.match(rb"LBLSIZE=(\d+)", raw)
    if not m:
        raise ValueError(f"Invalid VICAR header in {path}")
    lblsize = int(m.group(1))
    hdr = raw[:lblsize].decode("ascii", errors="replace")
    realfmt_m = re.search(r"REALFMT='([^']+)'", hdr)
    dtype = "<f4" if (realfmt_m and realfmt_m.group(1) == "RIEEE") else ">f4"
    return np.frombuffer(raw[lblsize:], dtype=dtype).reshape(expected_shape).copy()


def impute_invalid_periodic(arr: np.ndarray, valid_mask: np.ndarray, pad: int = 40) -> np.ndarray:
    """
    Fills masked/corrupted cells by nearest valid neighbor with periodic 0/360 deg E wrapping.
    """
    if np.all(valid_mask):
        return arr.copy()
    arr_w = np.concatenate([arr[:, -pad:], arr, arr[:, :pad]], axis=1)
    val_w = np.concatenate([valid_mask[:, -pad:], valid_mask, valid_mask[:, :pad]], axis=1)
    _, idx = distance_transform_edt(~val_w, return_distances=True, return_indices=True)
    filled_w = arr_w[idx[0], idx[1]]
    return filled_w[:, pad:-pad]


def load_validated_tes_timap(apply_mask_and_bounds: bool = True) -> dict:
    """
    Reads datainfo.txt and loads MGS TES TIMAP 20 ppd nightside/dayside grids together
    with their PDS interpolation masks (global_ti_msk_{night,day}_2007.img), where
    mask == 0 marks source pixels already infilled in the distributed map product.
    The PDS-provided values are retained at those locations. Values outside the
    documented 5--5000 TIU range are flagged; when requested, only those values
    are replaced by nearest valid neighbors.
    """
    datainfo_path = "data/raw/tes_timap/datainfo.txt"
    ti_night_path = "data/raw/tes_timap/global_ti_night_2007.img"
    ti_day_path = "data/raw/tes_timap/global_ti_day_2007.img"
    msk_night_path = "data/raw/tes_timap/global_ti_msk_night_2007.img"
    msk_day_path = "data/raw/tes_timap/global_ti_msk_day_2007.img"
    for p in (datainfo_path, ti_night_path, ti_day_path, msk_night_path, msk_day_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing required TES TIMAP file: {p}")

    with open(datainfo_path, "r", encoding="utf-8", errors="replace") as df:
        datainfo_txt = df.read()
    if 'value of "0"' not in datainfo_txt and "value of '0'" not in datainfo_txt:
        raise ValueError(f"Unexpected TIMAP mask convention in {datainfo_path}")

    # TES TIMAP 20 ppd: PDS3 WESTERNMOST_LONGITUDE=-180, EASTERNMOST_LONGITUDE=180
    # Rolling 3600 cols puts 0.025..359.975 deg E in ascending East longitude.
    ti_night_raw = np.roll(np.fromfile(ti_night_path, dtype=">i2").reshape((3600, 7200)), 3600, axis=1).astype(np.float64)
    ti_day_raw = np.roll(np.fromfile(ti_day_path, dtype=">i2").reshape((3600, 7200)), 3600, axis=1).astype(np.float64)
    msk_night = np.roll(np.fromfile(msk_night_path, dtype=">u1").reshape((3600, 7200)), 3600, axis=1)
    msk_day = np.roll(np.fromfile(msk_day_path, dtype=">u1").reshape((3600, 7200)), 3600, axis=1)

    infill_night = msk_night == 0
    infill_day = msk_day == 0
    spike_night = (~np.isfinite(ti_night_raw)) | (ti_night_raw < TES_TI_MIN_VALID) | (ti_night_raw > TES_TI_MAX_VALID)
    spike_day = (~np.isfinite(ti_day_raw)) | (ti_day_raw < TES_TI_MIN_VALID) | (ti_day_raw > TES_TI_MAX_VALID)
    valid_night = ~spike_night
    valid_day = ~spike_day

    if apply_mask_and_bounds:
        # Operate on Northern Hemisphere + 1 deg equatorial buffer (rows 0..1820) for speed,
        # while retaining clean full-globe array dimensions.
        ti_night_e = ti_night_raw.copy()
        ti_day_e = ti_day_raw.copy()
        ti_night_e[:1820, :] = impute_invalid_periodic(ti_night_raw[:1820, :], valid_night[:1820, :])
        ti_day_e[:1820, :] = impute_invalid_periodic(ti_day_raw[:1820, :], valid_day[:1820, :])
    else:
        ti_night_e = ti_night_raw
        ti_day_e = ti_day_raw

    return {
        "ti_night_e": ti_night_e,
        "ti_day_e": ti_day_e,
        "ti_diff_e": ti_day_e - ti_night_e,
        "valid_night_e": valid_night,
        "valid_day_e": valid_day,
        "infill_night_e": infill_night,
        "infill_day_e": infill_day,
        "spike_night_e": spike_night,
        "spike_day_e": spike_day,
    }


def load_tes_and_asu_interpolators() -> Dict[str, RegularGridInterpolator]:
    """Loads validated Putzig & Mellon (2007) 20 ppd TES TI + masks and ASU 8 ppd Albedo & Tmean."""
    timap = load_validated_tes_timap(apply_mask_and_bounds=True)
    ti_night_e = timap["ti_night_e"]
    ti_day_e = timap["ti_day_e"]
    ti_diff_e = timap["ti_diff_e"]

    lats_20_asc = (90.0 - (np.arange(3600) + 0.5) / 20.0)[::-1]
    lons_20 = (np.arange(7200) + 0.5) / 20.0

    # ASU 8 ppd VICAR: BBOX=-180,-90,180,90 -> roll 1440 cols to 0.0625..359.9375 deg E
    alb_raw = read_vicar_grid("data/raw/asu_tes/tes_lambert_albedo_8ppd.vic", (1440, 2880))
    tmean_raw = read_vicar_grid("data/raw/asu_tes/mars_yearly_avg_temperature_8ppd.vic", (1440, 2880))
    alb_e = np.roll(alb_raw, 1440, axis=1)
    tmean_e = np.roll(tmean_raw, 1440, axis=1)

    lats_8_asc = (90.0 - (np.arange(1440) + 0.5) / 8.0)[::-1]
    lons_8 = (np.arange(2880) + 0.5) / 8.0

    return {
        "tes_ti_night": build_periodic_interpolator(lats_20_asc, lons_20, ti_night_e[::-1, :], method="linear"),
        "tes_ti_day": build_periodic_interpolator(lats_20_asc, lons_20, ti_day_e[::-1, :], method="linear"),
        "tes_ti_diff": build_periodic_interpolator(lats_20_asc, lons_20, ti_diff_e[::-1, :], method="linear"),
        "tes_ti_night_valid": build_periodic_interpolator(
            lats_20_asc, lons_20, timap["valid_night_e"][::-1, :].astype(np.float64), method="nearest"
        ),
        "tes_ti_day_valid": build_periodic_interpolator(
            lats_20_asc, lons_20, timap["valid_day_e"][::-1, :].astype(np.float64), method="nearest"
        ),
        "tes_albedo": build_periodic_interpolator(lats_8_asc, lons_8, alb_e[::-1, :], method="linear"),
        "tes_tmean": build_periodic_interpolator(lats_8_asc, lons_8, tmean_e[::-1, :], method="linear"),
    }


def process_cube(region_key: str, grs_stack: dict, tes_interps: Dict[str, RegularGridInterpolator]):
    cfg = REGIONS[region_key]
    print(f"\nProcessing Multi-Modal Data Cube for: {cfg['name']} ({region_key})")
    print(f"  Lat bounds: [{cfg['lat_min']} N, {cfg['lat_max']} N] | Lon bounds: [{cfg['lon_min']} E, {cfg['lon_max']} E]")
    os.makedirs(os.path.dirname(cfg["out_file"]), exist_ok=True)

    # 1. MOLA 64 ppd padded (pad=4 -> 1 pixel border at 16 ppd) for uncropped slopes
    pad = 4
    elev_pad_64, lats_pad_64, lons_pad_64 = extract_mola_64_padded(
        cfg["lat_min"], cfg["lat_max"], cfg["lon_min"], cfg["lon_max"], pad=pad
    )
    slope_pad_64 = compute_spherical_slope(elev_pad_64, lats_pad_64, scale_ppd=64.0)

    elev_64 = elev_pad_64[pad:-pad, pad:-pad].astype(np.float32)
    slope_64 = slope_pad_64[pad:-pad, pad:-pad].astype(np.float32)
    crop_lats = lats_pad_64[pad:-pad]
    crop_lons = lons_pad_64[pad:-pad]
    n_rows_64, n_cols_64 = elev_64.shape
    print(f"  64 ppd MOLA: shape={elev_64.shape}, elev=[{elev_64.min():.1f}, {elev_64.max():.1f}] m, "
          f"slope mean={slope_64.mean():.3f} deg, max={slope_64.max():.2f} deg")

    # 2. 4x4 block-averaged 16 ppd grid (with 1-pixel 16 ppd border for uncropped slopes)
    n_rows_16_pad = elev_pad_64.shape[0] // 4
    n_cols_16_pad = elev_pad_64.shape[1] // 4
    elev_pad_16 = (
        elev_pad_64.reshape(n_rows_16_pad, 4, n_cols_16_pad, 4).mean(axis=(1, 3)).astype(np.float32)
    )
    lats_pad_16 = lats_pad_64.reshape(n_rows_16_pad, 4).mean(axis=1)
    lons_pad_16 = lons_pad_64.reshape(n_cols_16_pad, 4).mean(axis=1)
    slope_pad_16 = compute_spherical_slope(elev_pad_16, lats_pad_16, scale_ppd=16.0)

    elev_16 = elev_pad_16[1:-1, 1:-1].astype(np.float32)
    slope_16 = slope_pad_16[1:-1, 1:-1].astype(np.float32)
    lats_16 = lats_pad_16[1:-1]
    lons_16 = lons_pad_16[1:-1]
    print(f"  16 ppd MOLA (4x4 avg): shape={elev_16.shape}, elev=[{elev_16.min():.1f}, {elev_16.max():.1f}] m, "
          f"slope mean={slope_16.mean():.3f} deg, max={slope_16.max():.2f} deg")

    # 3. GRS-NS stacked CEPI & SEPI (periodic 0/360E bicubic spline)
    rgi_cepi = build_periodic_interpolator(grs_stack["lats_asc"], grs_stack["lons"], grs_stack["cepi_asc"], method="cubic")
    rgi_sepi = build_periodic_interpolator(grs_stack["lats_asc"], grs_stack["lons"], grs_stack["sepi_asc"], method="cubic")
    grs_cepi_64 = eval_grid(rgi_cepi, crop_lats, crop_lons)
    grs_sepi_64 = eval_grid(rgi_sepi, crop_lats, crop_lons)
    grs_cepi_16 = eval_grid(rgi_cepi, lats_16, lons_16)
    grs_sepi_16 = eval_grid(rgi_sepi, lats_16, lons_16)
    print(f"  GRS CEPI (16 ppd): [{grs_cepi_16.min():.2f}, {grs_cepi_16.max():.2f}] cps | "
          f"SEPI_stack: [{grs_sepi_16.min():.3f}, {grs_sepi_16.max():.3f}] cps")

    # 4. TES Nightside TI, Dayside TI, Diurnal Contrast, Albedo, Tmean on both 64 & 16 ppd grids
    tes_64 = {k: eval_grid(v, crop_lats, crop_lons) for k, v in tes_interps.items()}
    tes_16 = {k: eval_grid(v, lats_16, lons_16) for k, v in tes_interps.items()}
    tes_n_valid_64 = tes_64["tes_ti_night_valid"] > 0.5
    tes_d_valid_64 = tes_64["tes_ti_day_valid"] > 0.5
    tes_n_valid_16 = tes_16["tes_ti_night_valid"] > 0.5
    tes_d_valid_16 = tes_16["tes_ti_day_valid"] > 0.5
    print(f"  TES 16 ppd (PDS values; valid range 5-5000 tiu): night_ti=[{tes_16['tes_ti_night'].min():.1f}, {tes_16['tes_ti_night'].max():.1f}] "
          f"(valid={float(np.mean(tes_n_valid_16))*100:.2f}%), "
          f"day_ti=[{tes_16['tes_ti_day'].min():.1f}, {tes_16['tes_ti_day'].max():.1f}] "
          f"(valid={float(np.mean(tes_d_valid_16))*100:.2f}%), "
          f"alb=[{tes_16['tes_albedo'].min():.3f}, {tes_16['tes_albedo'].max():.3f}], "
          f"tmean=[{tes_16['tes_tmean'].min():.1f}, {tes_16['tes_tmean'].max():.1f}] K")

    # 5. Companion ASU 100-m THEMIS Quantitative Thermal Inertia over Arcadia
    payload = {
        # 64 ppd cube keys
        "elevation": elev_64,
        "slope": slope_64,
        "epithermal_neutrons": grs_cepi_64,
        "epithermal_neutrons_sepi": grs_sepi_64,
        "tes_ti_night_64": tes_64["tes_ti_night"],
        "tes_ti_day_64": tes_64["tes_ti_day"],
        "tes_ti_diff_64": tes_64["tes_ti_diff"],
        "tes_ti_night_valid_64": tes_n_valid_64,
        "tes_ti_day_valid_64": tes_d_valid_64,
        "tes_albedo_64": tes_64["tes_albedo"],
        "tes_tmean_64": tes_64["tes_tmean"],
        "lats": crop_lats,
        "lons": crop_lons,
        # 4x4 block-averaged 16 ppd modeling grid keys
        "lats_16": lats_16,
        "lons_16": lons_16,
        "elev_16": elev_16,
        "slope_16": slope_16,
        "grs_cepi_16": grs_cepi_16,
        "grs_sepi_16": grs_sepi_16,
        "tes_ti_night_16": tes_16["tes_ti_night"],
        "tes_ti_day_16": tes_16["tes_ti_day"],
        "tes_ti_diff_16": tes_16["tes_ti_diff"],
        "tes_ti_night_valid_16": tes_n_valid_16,
        "tes_ti_day_valid_16": tes_d_valid_16,
        "tes_ti_night_valid_frac_16": np.float64(np.mean(tes_n_valid_16)),
        "tes_ti_day_valid_frac_16": np.float64(np.mean(tes_d_valid_16)),
        "tes_albedo_16": tes_16["tes_albedo"],
        "tes_tmean_16": tes_16["tes_tmean"],
        # Metadata
        "lat_bounds": np.array([cfg["lat_min"], cfg["lat_max"]], dtype=np.float64),
        "lon_bounds": np.array([cfg["lon_min"], cfg["lon_max"]], dtype=np.float64),
        "pixel_scale_deg": np.float64(1.0 / 64.0),
        "resolution_m": np.float64(MARS_RADIUS_M * (1.0 / 64.0) * (np.pi / 180.0)),
        "pixel_scale_deg_16": np.float64(1.0 / 16.0),
        "resolution_m_16": np.float64(MARS_RADIUS_M * (1.0 / 16.0) * (np.pi / 180.0)),
        "mars_radius_m": np.float64(MARS_RADIUS_M),
        "grs_stack_spec": np.array(
            "ODY-M-GRS-5-AND-V2.0 yr01-yr11 Ls=105-180 (52 tables), 1/SEPI^2 weighted, NEPI>=5"
        ),
    }

    if region_key == "arcadia":
        thm64_path = "data/raw/asu_themis/arcadia_thm_ti_64ppd.vic"
        thm16_path = "data/raw/asu_themis/arcadia_thm_ti_16ppd.vic"
        if os.path.exists(thm64_path) and os.path.exists(thm16_path):
            thm64_raw = read_vicar_grid(thm64_path, (n_rows_64, n_cols_64))
            thm16_raw = read_vicar_grid(thm16_path, (len(lats_16), len(lons_16)))
            valid_64 = np.isfinite(thm64_raw) & (thm64_raw != -32768.0) & (thm64_raw > 0.0)
            valid_16 = np.isfinite(thm16_raw) & (thm16_raw != -32768.0) & (thm16_raw > 0.0)
            thm64 = np.where(valid_64, thm64_raw, np.nan).astype(np.float32)
            thm16 = np.where(valid_16, thm16_raw, np.nan).astype(np.float32)
            frac64 = float(np.mean(valid_64))
            frac16 = float(np.mean(valid_16))
            payload["themis_ti_64"] = thm64
            payload["themis_valid_64"] = valid_64
            payload["themis_valid_frac_64"] = np.float64(frac64)
            payload["themis_ti_16"] = thm16
            payload["themis_valid_16"] = valid_16
            payload["themis_valid_frac_16"] = np.float64(frac16)
            print(f"  THEMIS 100m TI (Arcadia): 64 ppd valid={int(valid_64.sum()):,}/{thm64.size:,} ({frac64*100:.2f}%), "
                  f"16 ppd valid={int(valid_16.sum()):,}/{thm16.size:,} ({frac16*100:.2f}%)")

    np.savez_compressed(cfg["out_file"], **payload)
    print(f"  Wrote: {cfg['out_file']} ({os.path.getsize(cfg['out_file']) / 1024:.1f} KB)")


def main():
    parser = argparse.ArgumentParser(description="Build harmonized planetary multi-modal data cubes.")
    parser.add_argument(
        "--region",
        choices=["arcadia", "utopia", "acidalia", "all"],
        default="arcadia",
        help="Target study sector",
    )
    args = parser.parse_args()

    print("Building global Odyssey GRS-NS summer stack and loading TES/ASU rasters...")
    grs_stack = compute_grs_summer_stack()
    tes_interps = load_tes_and_asu_interpolators()

    targets = ["arcadia", "utopia", "acidalia"] if args.region == "all" else [args.region]
    for r in targets:
        process_cube(r, grs_stack, tes_interps)


if __name__ == "__main__":
    main()
