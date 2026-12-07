#!/usr/bin/env python3
"""
train_model.py
==============
Coordinate-free censored depth and exposure-probability model for shallow ground ice.

Methodology:
1. Coordinate-Free Planetary Remote Sensing Core (zero raw lat/lon predictors):
   - Uniform 64 ppd MGS MOLA MEGDR (0-360 deg E, R = 3,396,000.0 m): elevation & log1p(spherical slope)
   - Multi-year frost-free Mars Odyssey GRS-NS summer stack (yr01-yr11, Ls = 105-180 deg, 52 tables):
     periodic bicubic CEPI & propagated uncertainty SEPI_stack
   - NASA PDS MGS TES TIMAP (20 ppd): Nightside Thermal Inertia & Diurnal TI Contrast (day - night)
   - ASU MGS TES (8 ppd): Bolometric Lambert Albedo & Annual Mean Surface Temperature (T_mean)
2. Joint censored mixture model across N = 109 verified Northern Hemisphere benchmarks
   (38 ice-positive incl. Phoenix, 71 non-icy controls):
   - P_ice(x) is a latent occurrence factor, not a calibrated natural-prevalence map.
   - ln D(x) | ice occurrence ~ Normal(mu_D(x), sigma_D^2).
   - A non-icy crater at excavation depth d_cav contributes the coherent mixture likelihood
     P(no ice) + P(ice) P(D > d_cav | ice), rather than an uncensored binary occurrence label.
   - Exact physical observation likelihoods:
     (a) Direct measurements (5 Dundas 2021 Table 1 strong-layer depths + Phoenix 0.05 m trench)
     (b) Interval-censored clusters (d_nonicy_max < d_icy_min)
     (c) Left-censored icy craters (D <= 0.084 * D_icy_min, incl. d_nonicy >= d_icy clusters)
     (d) Presence-only confirmed icy site lacking numeric diameter (Site 27)
     (e) Right-censored non-icy controls: P(D > d_cav) on the potential ice-table depth
   - Main mapped estimand: P(exposure by an excavation depth of 0.5 m | orbital features,
     curated benchmark sampling frame); 1.0 m is a secondary depth scenario.
   - Crater-level cross-validation evaluates exposure at each held-out crater's observed d_cav.
   - All seven listed predictors and fixed regularization are used; no feature or hyperparameter
     selection is performed using the benchmark labels.
3. Approximate Laplace Parameter Covariance + Odyssey GRS Input-Noise Propagation:
   - Finite-difference Hessian approximation; Sigma_Laplace = (H_NLL + R)^(-1), using the prior precision matrix R
   - Laplace posterior draws plus GRS SEPI_stack input-error draws for bounded fixed-depth exposure intervals
4. Regional 16 ppd Inversion, Heuristic Preliminary Screening RAI, & Out-of-Training MCS Comparison:
   - 16 ppd (208 x 400) Arcadia Planitia block-averaged grid (no [::4] aliasing, no NW offset)
   - Heuristic screening combines a lower uncertainty bound on the 0.5 m exposure probability,
     terrain slope and an elevation proxy; it is not a validated landing-safety metric.
   - Candidate sites screened with 64 ppd local max slope, 100 m THEMIS TI, and >= 2.5 deg spherical spacing
   - Out-of-training depth comparison against Piqueux et al. (2019) MCS/THEMIS 2 ppd depth grid (n = 1,068 cells; shares TES albedo & MOLA)

Usage:
    python3 scripts/03_modeling/train_model.py
"""

import csv
import json
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

_PREP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "02_preprocessing"))
if _PREP_DIR not in sys.path:
    sys.path.insert(0, _PREP_DIR)
from build_processed_cube import load_validated_tes_timap  # noqa: E402

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.stats import norm, pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold

MARS_RADIUS_M = 3396000.0
# The crater-size-derived excavation depths are represented by catalog bounds. No extra
# population-wide excavation scatter is imposed in the primary fit because a transferable
# per-crater error model is not supplied with the catalog. A 30% log-scatter remains a
# sensitivity scenario in run_ablation_and_audit.py.
EXCAVATION_SCALING_TAU = 0.0

# Fixed model configuration used for every reported result. The seven predictors and
# regularization settings were fixed for this study and were not selected by maximizing
# the benchmark-label CV score. This repository does not contain a dated
# pre-registration artifact, so the manuscript describes the configuration as fixed,
# not as prospectively pre-registered.
PRIMARY_FORMULATION = "joint"
PRIMARY_OCCURRENCE_L2 = 8.0
PRIMARY_BETA0_PRIOR_SD = 0.8
FIXED_EXPOSURE_REFERENCES_M = (0.5, 1.0)
REPORT_CV_SEED = 42
PRIMARY_MODEL_ID = "joint_censored_full7_l2_8_tau_exc_0"
PRIMARY_FIT_KWARGS = {
    "formulation": PRIMARY_FORMULATION,
    "l2_beta": PRIMARY_OCCURRENCE_L2,
    "l2_gamma": 8.0,
    "beta0_prior_sd": PRIMARY_BETA0_PRIOR_SD,
}

PRIMARY_FEATURE_NAMES = [
    "elev_16",
    "log_slope_64_blk16",
    "cepi",
    "tes_ti_night",
    "tes_ti_diff",
    "tes_albedo",
    "tes_tmean",
]

ALL_EXTRACTED_NAMES = [
    "lat",
    "lon",
    "elev_64",
    "slope_64",
    "log_slope_64",
    "elev_16",
    "slope_16",
    "log_slope_16",
    "log_slope_64_blk16",
    "cepi",
    "sepi",
    "sem",
    "tes_ti_night",
    "tes_ti_day",
    "tes_ti_diff",
    "tes_albedo",
    "tes_tmean",
]


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def logit(p: float) -> float:
    """Logit of a scalar probability clipped away from 0/1."""
    p = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(np.log(p / (1.0 - p)))


def log_sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable log(sigmoid(z))."""
    return -np.logaddexp(0.0, -z)


def log1m_sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable log(1 - sigmoid(z))."""
    return -np.logaddexp(0.0, z)


def log_diff_exp(log_a: np.ndarray, log_b: np.ndarray) -> np.ndarray:
    """Computes log(exp(log_a) - exp(log_b)) safely for log_a >= log_b."""
    diff = np.minimum(log_b - log_a, -1e-15)
    return log_a + np.log(-np.expm1(diff))


def log_norm_cdf_interval(z_lo: np.ndarray, z_hi: np.ndarray) -> np.ndarray:
    """Computes log(Phi(z_hi) - Phi(z_lo)) without float underflow across all tails."""
    use_sf = (z_lo > 0.0) & (z_hi > 0.0)
    out = np.empty_like(z_lo, dtype=np.float64)
    if np.any(~use_sf):
        la = log_ndtr(z_lo[~use_sf])
        lb = log_ndtr(z_hi[~use_sf])
        out[~use_sf] = log_diff_exp(lb, la)
    if np.any(use_sf):
        la = log_ndtr(-z_hi[use_sf])
        lb = log_ndtr(-z_lo[use_sf])
        out[use_sf] = log_diff_exp(lb, la)
    return out


def compute_quantile_ece(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    """Equal-count quantile-binned Expected Calibration Error (avoids empty-bin artifacts)."""
    n = len(y_true)
    if n == 0:
        return float("nan")
    order = np.argsort(p_pred)
    y_sorted = y_true[order]
    p_sorted = p_pred[order]
    bins = np.array_split(np.arange(n), min(n_bins, n))
    ece = 0.0
    for idx in bins:
        if len(idx) > 0:
            ece += (len(idx) / float(n)) * abs(float(np.mean(y_sorted[idx])) - float(np.mean(p_sorted[idx])))
    return float(ece)


def build_periodic_interpolator(
    lats_asc: np.ndarray,
    lons_0_360: np.ndarray,
    grid_asc: np.ndarray,
    method: str = "cubic",
) -> RegularGridInterpolator:
    """Constructs a RegularGridInterpolator with periodic 0/360 deg E wrapping."""
    pad_w = 2
    lons_w = np.concatenate([lons_0_360[-pad_w:] - 360.0, lons_0_360, lons_0_360[:pad_w] + 360.0])
    grid_w = np.concatenate([grid_asc[:, -pad_w:], grid_asc, grid_asc[:, :pad_w]], axis=1)
    return RegularGridInterpolator(
        (lats_asc, lons_w),
        grid_w.astype(np.float64),
        method=method,
        bounds_error=False,
        fill_value=None,
    )


def read_vicar_grid(path: str, expected_shape: Tuple[int, int]) -> np.ndarray:
    """Reads an ASU JMARS VICAR numeric raster grid."""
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


def load_ground_truth_catalog() -> List[dict]:
    """
    Loads all N = 109 verified Northern Hemisphere (>= 35 deg N) benchmarks:
    - 37 confirmed Dundas et al. (2021) Table S4 ice sites (36 'Yes' + 1 'Yes (CTX)' Site 6;
      Site 27 has Uncertain diameter; 5 carry Table 1 direct strong-layer depths)
    - 71 confirmed Dundas et al. (2021) Table S4 non-icy controls ('No')
    - 1 Phoenix in-situ robotic trenching anchor (Smith et al., 2009; Mellon et al., 2009)
    """
    ice_csv = "data/ground_truth/fresh_ice_impacts/dundas_ice_exposing_impacts.csv"
    dry_csv = "data/ground_truth/dry_impact_controls/control_dry_impacts.csv"
    phx_json = "data/ground_truth/phoenix_insitu/phoenix_trench_ground_truth.json"

    for p in (ice_csv, dry_csv, phx_json):
        assert os.path.exists(p), f"Missing verified ground-truth file: {p}"

    samples: List[dict] = []
    with open(ice_csv, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rng = r.get("direct_depth_range", "").strip()
            if rng and "-" in rng:
                d_lo_dir, d_hi_dir = [float(v) for v in rng.split("-")]
            else:
                d_lo_dir, d_hi_dir = np.nan, np.nan
            d_icy = float(r["d_exc_icy_m"]) if r.get("d_exc_icy_m", "").strip() else np.nan
            d_non = float(r["d_exc_nonicy_m"]) if r.get("d_exc_nonicy_m", "").strip() else np.nan
            d_dir = float(r["direct_depth_m"]) if r.get("direct_depth_m", "").strip() else np.nan

            if np.isfinite(d_dir):
                obs_type = "direct"
            elif np.isfinite(d_icy) and np.isfinite(d_non) and d_non < d_icy:
                obs_type = "interval"
            elif np.isfinite(d_icy):
                obs_type = "left"
            else:
                obs_type = "presence_only"

            samples.append({
                "site_id": r["site_id"],
                "lat": float(r["lat"]),
                "lon": float(r["lon"]) % 360.0,
                "ice": 1,
                "status": r["ice_exposure_status"],
                "obs_type": obs_type,
                "d_exc_icy": d_icy,
                "d_exc_nonicy": d_non,
                "direct_depth": d_dir,
                "direct_lo": d_lo_dir,
                "direct_hi": d_hi_dir,
                "direct_n": int(r["direct_depth_N"]) if r.get("direct_depth_N", "").strip() else 1,
                "d_cav": d_icy,
                "region": r["region"],
                "in_arcadia": r["in_arcadia_cube"] == "True",
                "hirise_id": r["hirise_id"],
                "source": r["source"],
            })

    with open(dry_csv, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            d_non = float(r["d_exc_nonicy_m"])
            samples.append({
                "site_id": r["site_id"],
                "lat": float(r["lat"]),
                "lon": float(r["lon"]) % 360.0,
                "ice": 0,
                "status": r["ice_exposure_status"],
                "obs_type": "right",
                "d_exc_icy": np.nan,
                "d_exc_nonicy": d_non,
                "direct_depth": np.nan,
                "direct_lo": np.nan,
                "direct_hi": np.nan,
                "direct_n": 0,
                "d_cav": d_non,
                "region": r["region"],
                "in_arcadia": r["in_arcadia_cube"] == "True",
                "hirise_id": r["hirise_id"],
                "source": r["source"],
            })

    with open(phx_json, "r", encoding="utf-8") as f:
        phx = json.load(f)
    rng = phx["physical_ground_truth"]["ice_table_depth_range_m"]
    d_lo_p, d_hi_p = [float(v) for v in rng.split("-")]
    samples.append({
        "site_id": "Phoenix",
        "lat": float(phx["coordinates"]["latitude_deg_N"]),
        "lon": float(phx["coordinates"]["longitude_deg_E"]) % 360.0,
        "ice": 1,
        "status": "In-Situ",
        "obs_type": "direct",
        "d_exc_icy": np.nan,
        "d_exc_nonicy": np.nan,
        "direct_depth": float(phx["physical_ground_truth"]["ice_table_depth_m"]),
        "direct_lo": d_lo_p,
        "direct_hi": d_hi_p,
        "direct_n": 1,
        "d_cav": np.nan,
        "region": "MC-01 Mare Boreum",  # 68.22 deg N lies in USGS MC-01 Mare Boreum
        "in_arcadia": False,
        "hirise_id": "In-Situ Trench (Snow White)",
        "source": phx["publication"]["citation"],
    })
    return samples


def extract_global_multimodal_features(
    samples: List[dict], apply_timap_mask: bool = True
) -> Dict[str, np.ndarray]:
    """
    Extracts harmonized multi-sensor features at exact site coordinates from:
    - Uniform 64 ppd MOLA Northern Hemisphere (0-180E & 180-360E) & 4x4 block-avg 16 ppd MOLA
    - Frost-free multi-year Odyssey GRS-NS summer stack (yr01-yr11, Ls=105-180 deg)
    - NASA PDS MGS TES TIMAP 20 ppd Nightside & Dayside Thermal Inertia (retaining
      PDS-infilled values and flagging values outside 5--5000 TIU)
    - ASU MGS TES 8 ppd Lambert Albedo & Annual Mean Surface Temperature
    """
    mola_e_path = "data/raw/mola/megt90n000gb.img"
    mola_w_path = "data/raw/mola/megt90n180gb.img"
    grs_path = "data/processed/cubes/grs_ns_summer_stack_yr01_yr11.npz"
    alb_path = "data/raw/asu_tes/tes_lambert_albedo_8ppd.vic"
    tm_path = "data/raw/asu_tes/mars_yearly_avg_temperature_8ppd.vic"

    for p in (mola_e_path, mola_w_path, grs_path, alb_path, tm_path):
        assert os.path.exists(p), f"Missing required dataset: {p}"

    mola_e = np.memmap(mola_e_path, dtype=">i2", mode="r", shape=(5760, 11520))
    mola_w = np.memmap(mola_w_path, dtype=">i2", mode="r", shape=(5760, 11520))

    grs = np.load(grs_path)
    rgi_cepi = build_periodic_interpolator(grs["lats"][::-1], grs["lons"], grs["cepi_stack"][::-1, :], "cubic")
    rgi_sepi = build_periodic_interpolator(grs["lats"][::-1], grs["lons"], grs["sepi_stack"][::-1, :], "cubic")
    rgi_sem = build_periodic_interpolator(grs["lats"][::-1], grs["lons"], grs["sem_stack"][::-1, :], "cubic")

    timap = load_validated_tes_timap(apply_mask_and_bounds=apply_timap_mask)
    ti_n = timap["ti_night_e"]
    ti_d = timap["ti_day_e"]
    ti_diff = timap["ti_diff_e"]
    lats_20_asc = (90.0 - (np.arange(3600) + 0.5) / 20.0)[::-1]
    lons_20 = (np.arange(7200) + 0.5) / 20.0

    alb = np.roll(read_vicar_grid(alb_path, (1440, 2880)), 1440, axis=1)
    tmean = np.roll(read_vicar_grid(tm_path, (1440, 2880)), 1440, axis=1)
    lats_8_asc = (90.0 - (np.arange(1440) + 0.5) / 8.0)[::-1]
    lons_8 = (np.arange(2880) + 0.5) / 8.0

    rgi_ti_n = build_periodic_interpolator(lats_20_asc, lons_20, ti_n[::-1, :], "linear")
    rgi_ti_d = build_periodic_interpolator(lats_20_asc, lons_20, ti_d[::-1, :], "linear")
    rgi_ti_df = build_periodic_interpolator(lats_20_asc, lons_20, ti_diff[::-1, :], "linear")
    rgi_alb = build_periodic_interpolator(lats_8_asc, lons_8, alb[::-1, :], "linear")
    rgi_tm = build_periodic_interpolator(lats_8_asc, lons_8, tmean[::-1, :], "linear")

    dy64_m = MARS_RADIUS_M * (1.0 / 64.0) * (np.pi / 180.0)
    dy16_m = MARS_RADIUS_M * (1.0 / 16.0) * (np.pi / 180.0)

    n = len(samples)
    out = {k: np.zeros(n, dtype=np.float64) for k in ALL_EXTRACTED_NAMES}
    out["tes_ti_night_infill"] = np.zeros(n, dtype=bool)
    out["tes_ti_day_infill"] = np.zeros(n, dtype=bool)
    out["tes_ti_night_spike"] = np.zeros(n, dtype=bool)
    out["tes_ti_day_spike"] = np.zeros(n, dtype=bool)

    for i, s in enumerate(samples):
        lat, lon = s["lat"], s["lon"]
        out["lat"][i] = lat
        out["lon"][i] = lon

        # 64 ppd MOLA across 0-360 deg E mosaic
        r64 = int(np.clip(np.floor((90.0 - lat) * 64.0), 0, 5759))
        c64 = int(np.floor(lon * 64.0)) % 23040
        rows = np.clip(np.arange(r64 - 1, r64 + 2), 0, 5759)
        cols = np.arange(c64 - 1, c64 + 2) % 23040
        patch64 = np.empty((3, 3), dtype=np.float64)
        for j, cc in enumerate(cols):
            patch64[:, j] = mola_e[rows, cc] if cc < 11520 else mola_w[rows, cc - 11520]
        out["elev_64"][i] = patch64[1, 1]
        dx64_m = dy64_m * np.cos(np.radians(lat))
        dy_g = np.gradient(patch64, dy64_m, axis=0)
        dx_g = np.gradient(patch64, dx64_m, axis=1)
        slp64 = float(np.degrees(np.arctan(np.sqrt(dx_g[1, 1] ** 2 + dy_g[1, 1] ** 2))))
        out["slope_64"][i] = slp64
        out["log_slope_64"][i] = np.log1p(slp64)

        # 4x4 block-averaged 16 ppd MOLA elevation + 4x4 block-averaged 64 ppd log-slope
        # (exact same 16 ppd spatial support as compute_regional_inversion_and_rai)
        r16 = int(np.clip(np.floor((90.0 - lat) * 16.0), 0, 1439))
        c16 = int(np.floor(lon * 16.0)) % 5760
        patch16 = np.empty((3, 3), dtype=np.float64)
        for ir, rr16 in enumerate(np.clip(np.arange(r16 - 1, r16 + 2), 0, 1439)):
            for jc, cc16 in enumerate(np.arange(c16 - 1, c16 + 2) % 5760):
                rr64_s, cc64_s = rr16 * 4, cc16 * 4
                blk = (
                    mola_e[rr64_s : rr64_s + 4, cc64_s : cc64_s + 4]
                    if cc64_s < 11520
                    else mola_w[rr64_s : rr64_s + 4, cc64_s - 11520 : cc64_s - 11520 + 4]
                )
                patch16[ir, jc] = float(np.mean(blk))
        out["elev_16"][i] = patch16[1, 1]
        lat16_c = 90.0 - (r16 + 0.5) / 16.0
        dx16_m = dy16_m * np.cos(np.radians(lat16_c))
        dy16_g = np.gradient(patch16, dy16_m, axis=0)
        dx16_g = np.gradient(patch16, dx16_m, axis=1)
        slp16 = float(np.degrees(np.arctan(np.sqrt(dx16_g[1, 1] ** 2 + dy16_g[1, 1] ** 2))))
        out["slope_16"][i] = slp16
        out["log_slope_16"][i] = np.log1p(slp16)

        # Exact 4x4 block-mean of 64 ppd ln(1 + slope_64) inside cell (r16, c16)
        rr64_0, cc64_0 = r16 * 4, c16 * 4
        rows66 = np.clip(np.arange(rr64_0 - 1, rr64_0 + 5), 0, 5759)
        cols66 = np.arange(cc64_0 - 1, cc64_0 + 5) % 23040
        patch66 = np.empty((6, 6), dtype=np.float64)
        for j, cc in enumerate(cols66):
            patch66[:, j] = mola_e[rows66, cc] if cc < 11520 else mola_w[rows66, cc - 11520]
        lats66 = 90.0 - (np.arange(rr64_0 - 1, rr64_0 + 5) + 0.5) / 64.0
        dx66_m_per_row = dy64_m * np.cos(np.radians(lats66))
        dy66_g = np.gradient(patch66, dy64_m, axis=0)
        dx66_g = np.gradient(patch66, axis=1) / dx66_m_per_row[:, None]
        slp66 = np.degrees(np.arctan(np.sqrt(dx66_g[1:5, 1:5] ** 2 + dy66_g[1:5, 1:5] ** 2)))
        out["log_slope_64_blk16"][i] = float(np.mean(np.log1p(slp66)))

        pt = np.array([[lat, lon]], dtype=np.float64)
        out["cepi"][i] = float(rgi_cepi(pt)[0])
        out["sepi"][i] = float(rgi_sepi(pt)[0])
        out["sem"][i] = float(rgi_sem(pt)[0])
        out["tes_ti_night"][i] = float(rgi_ti_n(pt)[0])
        out["tes_ti_day"][i] = float(rgi_ti_d(pt)[0])
        out["tes_ti_diff"][i] = float(rgi_ti_df(pt)[0])
        r20 = int(np.clip(np.floor((90.0 - lat) * 20.0), 0, 3599))
        c20 = int(np.floor(lon * 20.0)) % 7200
        out["tes_ti_night_infill"][i] = bool(timap["infill_night_e"][r20, c20])
        out["tes_ti_day_infill"][i] = bool(timap["infill_day_e"][r20, c20])
        out["tes_ti_night_spike"][i] = bool(timap["spike_night_e"][r20, c20])
        out["tes_ti_day_spike"][i] = bool(timap["spike_day_e"][r20, c20])
        out["tes_albedo"][i] = float(rgi_alb(pt)[0])
        out["tes_tmean"][i] = float(rgi_tm(pt)[0])

    return out


def prepare_observation_arrays(
    samples: List[dict],
    inverted_cluster_mode: str = "left_censored",
    direct_tau_mode: str = "dundas_combined",
) -> dict:
    """Packs observation types and log-depth bounds for vectorized likelihood evaluation."""
    n = len(samples)
    obs_type = []
    d_obs = np.zeros(n, dtype=np.float64)
    tau_obs = np.zeros(n, dtype=np.float64)
    d_lo = np.zeros(n, dtype=np.float64)
    d_hi = np.zeros(n, dtype=np.float64)
    d_cav = np.zeros(n, dtype=np.float64)

    for i, s in enumerate(samples):
        if s["ice"] == 1:
            if s["obs_type"] == "direct":
                obs_type.append("direct")
                d_obs[i] = np.log(s["direct_depth"])
                # Dundas et al. report a within-site spread, not a confidence
                # interval. range/4 is a working log-scale approximation. Their
                # approximate ±30% per-crater morphology error is reduced by
                # sqrt(N) here under an independent-error assumption. These are
                # assumptions, and the audit varies the error treatment.
                tau_rng = (np.log(s["direct_hi"]) - np.log(s["direct_lo"])) / 4.0
                if s["site_id"] == "Phoenix" or direct_tau_mode == "range_only":
                    tau_obs[i] = tau_rng
                elif direct_tau_mode == "dundas_combined":
                    # Dundas et al. (2021a) Table 1: the observed range excludes
                    # the approximate ±30% individual-crater morphology error.
                    n_cr = max(int(s.get("direct_n", 1)), 1)
                    tau_meas = np.log(1.30) / np.sqrt(float(n_cr))
                    tau_obs[i] = float(np.hypot(tau_rng, tau_meas))
                elif direct_tau_mode == "floor_30pct":
                    tau_obs[i] = max(tau_rng, float(np.log(1.30)))
                else:
                    raise ValueError(f"Unknown direct_tau_mode: {direct_tau_mode}")
            elif s["obs_type"] == "interval":
                obs_type.append("interval")
                d_lo[i] = np.log(s["d_exc_nonicy"])
                d_hi[i] = np.log(s["d_exc_icy"])
            elif s["obs_type"] == "left":
                is_inverted_cluster = np.isfinite(s["d_exc_nonicy"]) and (s["d_exc_nonicy"] >= s["d_exc_icy"])
                if is_inverted_cluster and inverted_cluster_mode == "presence_only":
                    obs_type.append("presence_only")
                else:
                    obs_type.append("left")
                    d_hi[i] = np.log(s["d_exc_icy"])
            else:
                obs_type.append("presence_only")
        else:
            obs_type.append("right")
            d_cav[i] = np.log(s["d_exc_nonicy"])

    obs_arr = np.array(obs_type)
    return {
        "obs_type": obs_arr,
        "y": np.array([s["ice"] for s in samples], dtype=np.int64),
        "d_obs": d_obs,
        "tau_obs": tau_obs,
        "d_lo": d_lo,
        "d_hi": d_hi,
        "d_cav": d_cav,
    }


def build_joint_bounds(feature_names: List[str], apply_constraints: bool) -> Tuple[List[tuple], List[dict]]:
    """Constructs physical sign constraints for L-BFGS-B and metadata labels."""
    bounds: List[tuple] = []
    meta: List[dict] = []

    for fn in feature_names:
        if apply_constraints and fn in ("cepi", "tes_tmean"):
            b, desc = (None, 0.0), "<= 0"
        elif apply_constraints and fn == "tes_ti_diff":
            b, desc = (0.0, None), ">= 0"
        else:
            b, desc = (None, None), "unconstrained"
        bounds.append(b)
        meta.append({"param": f"beta_{fn}", "bound": desc, "lo": b[0], "hi": b[1]})

    bounds.append((None, None))
    meta.append({"param": "beta_0", "bound": "unconstrained", "lo": None, "hi": None})

    for fn in feature_names:
        if apply_constraints and fn in ("cepi", "tes_tmean"):
            b, desc = (0.0, None), ">= 0"
        else:
            b, desc = (None, None), "unconstrained"
        bounds.append(b)
        meta.append({"param": f"gamma_{fn}", "bound": desc, "lo": b[0], "hi": b[1]})

    bounds.append((None, None))
    meta.append({"param": "gamma_0", "bound": "unconstrained", "lo": None, "hi": None})

    bounds.append((np.log(0.08), np.log(2.0)))
    meta.append({"param": "log_sigma_D", "bound": "[ln(0.08), ln(2.0)]", "lo": np.log(0.08), "hi": np.log(2.0)})
    return bounds, meta


def _constraint_status(
    theta: np.ndarray,
    bound_meta: List[dict],
    active_mask: Optional[np.ndarray] = None,
) -> List[dict]:
    """Reports MAP parameter values against each declared bound."""
    status = []
    for idx_m, bm in enumerate(bound_meta):
        val = float(theta[idx_m])
        excluded = bool(active_mask is not None and not active_mask[idx_m])
        active = False
        if not excluded:
            if bm["lo"] is not None and abs(val - bm["lo"]) <= 1e-5:
                active = True
            if bm["hi"] is not None and abs(val - bm["hi"]) <= 1e-5:
                active = True
        status.append({
            "param": bm["param"],
            "value": val,
            "bound": bm["bound"],
            "active_at_map": bool(active),
            "excluded_by_stability_screen": excluded,
        })
    return status


def _fit_joint_model(
    X_norm: np.ndarray,
    obs_data: dict,
    feature_names: List[str],
    l2_beta: float,
    l2_gamma: float,
    beta0_prior_mean: float,
    beta0_prior_sd: float,
    tau_exc: float,
    apply_constraints: bool,
    direct_mode: str,
    beta0_fixed: bool = False,
) -> dict:
    """Original fully coupled censored mixture (kept as the diagnostic baseline)."""
    p = X_norm.shape[1]
    obs_type = obs_data["obs_type"]
    m_dir = obs_type == "direct"
    m_int = obs_type == "interval"
    m_left = obs_type == "left"
    m_pres = obs_type == "presence_only"
    m_right = obs_type == "right"

    d_obs = obs_data["d_obs"]
    tau_obs = obs_data["tau_obs"]
    d_lo = obs_data["d_lo"]
    d_hi = obs_data["d_hi"]
    d_cav = obs_data["d_cav"]

    reg_diag = np.concatenate([
        np.full(p, l2_beta, dtype=np.float64),
        [1.0 / (beta0_prior_sd ** 2)],
        np.full(p, l2_gamma, dtype=np.float64),
        [0.01],
        [2.0],
    ])
    R = np.diag(reg_diag)
    theta_prior = np.zeros(2 * p + 3, dtype=np.float64)
    theta_prior[p] = beta0_prior_mean
    theta_prior[2 * p + 1] = np.log(0.5)
    theta_prior[2 * p + 2] = np.log(0.4)

    def nll_fn(theta: np.ndarray) -> float:
        beta = theta[:p]
        beta0 = theta[p]
        gamma = theta[p + 1 : 2 * p + 1]
        gamma0 = theta[2 * p + 1]
        sig = np.exp(theta[2 * p + 2])
        sig_cr = np.sqrt(sig ** 2 + tau_exc ** 2)

        eta = X_norm @ beta + beta0
        mu_d = X_norm @ gamma + gamma0
        lp = log_sigmoid(eta)
        l1mp = log1m_sigmoid(eta)

        ll = 0.0
        if np.any(m_dir):
            if direct_mode == "gaussian":
                vd = sig ** 2 + tau_obs[m_dir] ** 2
                ll += float(np.sum(lp[m_dir] - 0.5 * np.log(2.0 * np.pi * vd) - 0.5 * ((d_obs[m_dir] - mu_d[m_dir]) ** 2) / vd))
            else:
                z_lo_d = (d_obs[m_dir] - 2.0 * tau_obs[m_dir] - mu_d[m_dir]) / sig
                z_hi_d = (d_obs[m_dir] + 2.0 * tau_obs[m_dir] - mu_d[m_dir]) / sig
                ll += float(np.sum(lp[m_dir] + log_norm_cdf_interval(z_lo_d, z_hi_d)))
        if np.any(m_int):
            ll += float(np.sum(lp[m_int] + log_norm_cdf_interval((d_lo[m_int] - mu_d[m_int]) / sig_cr, (d_hi[m_int] - mu_d[m_int]) / sig_cr)))
        if np.any(m_left):
            ll += float(np.sum(lp[m_left] + log_ndtr((d_hi[m_left] - mu_d[m_left]) / sig_cr)))
        if np.any(m_pres):
            ll += float(np.sum(lp[m_pres]))
        if np.any(m_right):
            ll += float(np.sum(np.logaddexp(l1mp[m_right], lp[m_right] + log_ndtr(-(d_cav[m_right] - mu_d[m_right]) / sig_cr))))
        return -ll

    def obj_fn(theta: np.ndarray) -> float:
        diff = theta - theta_prior
        return nll_fn(theta) + 0.5 * float(np.sum(reg_diag * (diff ** 2)))

    bounds, bound_meta = build_joint_bounds(feature_names, apply_constraints=apply_constraints)
    if beta0_fixed:
        bounds[p] = (beta0_prior_mean, beta0_prior_mean)
    res = minimize(obj_fn, theta_prior.copy(), method="L-BFGS-B", bounds=bounds, options={"maxiter": 1500, "ftol": 1e-13, "maxls": 50})

    return {
        "theta": res.x,
        "success": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "nit": int(res.nit),
        "nfev": int(res.nfev),
        "max_grad_inf": float(np.max(np.abs(res.jac))),
        "nll_at_map": float(nll_fn(res.x)),
        "obj_at_map": float(res.fun),
        "R": R,
        "reg_diag": reg_diag,
        "theta_prior": theta_prior,
        "nll_fn": nll_fn,
        "constraint_status": _constraint_status(res.x, bound_meta),
        "p": p,
        "tau_exc": tau_exc,
        "formulation": "joint",
        "occurrence_l2": l2_beta,
        "beta0_prior_sd": beta0_prior_sd,
        "dry_censoring": "mixture",
        "dry_weights_mean": None,
        "stage1_theta": res.x[: p + 1].copy(),
        "stage2_theta": res.x[p + 1 :].copy(),
    }


def fit_joint_censored_model(
    X_norm: np.ndarray,
    obs_data: dict,
    feature_names: List[str],
    l2_beta: float = PRIMARY_OCCURRENCE_L2,
    l2_gamma: float = 8.0,
    beta0_prior_mean: Optional[float] = None,
    beta0_prior_sd: Optional[float] = None,
    tau_exc: float = EXCAVATION_SCALING_TAU,
    apply_constraints: bool = False,
    direct_mode: str = "gaussian",
    formulation: str = PRIMARY_FORMULATION,
    beta0_fixed: bool = False,
) -> dict:
    """
    Fits the joint censored mixture model.

    The latent occurrence factor is not calibrated to natural terrain prevalence:
    the benchmark catalog is case-control sampled. The primary mapped output is
    the model-based exposure probability at a stated excavation depth.
    """
    if beta0_prior_mean is None:
        y = np.asarray(obs_data.get("y", np.where(obs_data["obs_type"] == "right", 0, 1)), dtype=np.float64)
        beta0_prior_mean = logit(float(np.mean(y)))
    if beta0_prior_sd is None:
        beta0_prior_sd = 0.8 if formulation in ("joint", "joint_free", "joint_censored") else PRIMARY_BETA0_PRIOR_SD

    if formulation in ("joint", "joint_free", "joint_censored"):
        return _fit_joint_model(
            X_norm, obs_data, feature_names, l2_beta, l2_gamma,
            beta0_prior_mean, beta0_prior_sd, tau_exc, apply_constraints,
            direct_mode, beta0_fixed=beta0_fixed,
        )
    raise ValueError(f"Unknown formulation: {formulation}")



def compute_laplace_covariance(fit_res: dict, eps: float = 1e-5) -> dict:
    """
    Approximates the Laplace posterior covariance as (H_NLL + R)^(-1), with H_NLL
    estimated by central finite differences. Uses the same prior precision matrix R
    as MAP optimization and checks whether the resulting matrix is positive definite.
    """
    theta_hat = fit_res["theta"]
    nll_fn = fit_res["nll_fn"]
    R = fit_res["R"]
    k = len(theta_hat)

    H_nll = np.zeros((k, k), dtype=np.float64)
    f0 = nll_fn(theta_hat)
    for i in range(k):
        ei = np.zeros(k, dtype=np.float64)
        ei[i] = eps
        H_nll[i, i] = (nll_fn(theta_hat + ei) - 2.0 * f0 + nll_fn(theta_hat - ei)) / (eps ** 2)
        for j in range(i + 1, k):
            ej = np.zeros(k, dtype=np.float64)
            ej[j] = eps
            v = (
                nll_fn(theta_hat + ei + ej)
                - nll_fn(theta_hat + ei - ej)
                - nll_fn(theta_hat - ei + ej)
                + nll_fn(theta_hat - ei - ej)
            ) / (4.0 * eps ** 2)
            H_nll[i, j] = v
            H_nll[j, i] = v

    H_nll = 0.5 * (H_nll + H_nll.T)
    H_post = H_nll + R
    evals = np.linalg.eigvalsh(H_post)
    is_psd = bool(np.all(evals > 0.0))
    cov_laplace = np.linalg.inv(H_post) if is_psd else np.linalg.pinv(H_post)
    return {
        "H_nll": H_nll,
        "H_post": H_post,
        "cov_laplace": cov_laplace,
        "eigenvalues": evals,
        "min_eigenvalue": float(evals.min()),
        "max_eigenvalue": float(evals.max()),
        "condition_number": float(evals.max() / max(evals.min(), 1e-12)),
        "strictly_positive_definite": is_psd,
    }


def predict_joint_with_uncertainty(
    X_norm: np.ndarray,
    fit_res: dict,
    feature_names: List[str],
    std_scale: np.ndarray,
    sepi_vals: Optional[np.ndarray] = None,
    cov_laplace: Optional[np.ndarray] = None,
    d_cav_log: Optional[np.ndarray] = None,
    d_refs_m: Optional[Sequence[float]] = None,
) -> dict:
    """
    Predicts occurrence P_ice, log-depth mu_D, median/mean depth (m), Laplace + GRS SEPI
    uncertainties, 16th-84th predictive intervals, and crater ice-exposure probability P_expose.

    d_cav_log : held-out crater excavation depths.  If supplied, returns the
                retrospective crater-conditioned P_expose(x, d_cav).  This is the
                only output that uses observed d_cav.
    d_refs_m  : fixed reference depths (e.g. 0.5 m, 1.0 m).  Returns the strictly
                orbital-only P_expose(x | d_cav=d_ref) = P_ice(x) * Phi((ln d_ref - mu_D)/sig_cr),
                which never touches held-out d_cav.
    """
    theta = fit_res["theta"]
    p = fit_res["p"]
    tau_exc = fit_res["tau_exc"]

    beta, beta0 = theta[:p], theta[p]
    gamma, gamma0 = theta[p + 1 : 2 * p + 1], theta[2 * p + 1]
    sig_D = float(np.exp(theta[2 * p + 2]))
    sig_cr = float(np.sqrt(sig_D ** 2 + tau_exc ** 2))

    eta = X_norm @ beta + beta0
    p_ice = sigmoid(eta)
    mu_d = X_norm @ gamma + gamma0
    d_med = np.exp(mu_d)
    d_mean = np.exp(mu_d + 0.5 * sig_D ** 2)

    out = {
        "p_ice": p_ice,
        "eta": eta,
        "mu_d": mu_d,
        "d_med_m": d_med,
        "d_mean_m": d_mean,
        "sigma_D_log": sig_D,
    }

    if cov_laplace is not None:
        X_tilde = np.hstack([X_norm, np.ones((len(X_norm), 1), dtype=np.float64)])
        cov_beta = cov_laplace[: p + 1, : p + 1]
        cov_gamma = cov_laplace[p + 1 : 2 * p + 2, p + 1 : 2 * p + 2]

        var_eta_param = np.maximum(np.sum((X_tilde @ cov_beta) * X_tilde, axis=1), 0.0)
        var_mu_param = np.maximum(np.sum((X_tilde @ cov_gamma) * X_tilde, axis=1), 0.0)

        if sepi_vals is not None and "cepi" in feature_names:
            cidx = feature_names.index("cepi")
            j_eta_cepi = beta[cidx] / std_scale[cidx]
            j_mu_cepi = gamma[cidx] / std_scale[cidx]
            var_eta_grs = (j_eta_cepi ** 2) * (sepi_vals ** 2)
            var_mu_grs = (j_mu_cepi ** 2) * (sepi_vals ** 2)
        else:
            var_eta_grs = np.zeros(len(X_norm), dtype=np.float64)
            var_mu_grs = np.zeros(len(X_norm), dtype=np.float64)

        var_eta = var_eta_param + var_eta_grs
        var_mu_epist = var_mu_param + var_mu_grs
        sig_mu_epist = np.sqrt(var_mu_epist)
        sig_lnd_pred = np.sqrt(var_mu_epist + sig_D ** 2)

        sig_prob = np.clip(p_ice * (1.0 - p_ice) * np.sqrt(var_eta), 0.0, 0.5)
        d_16 = np.exp(mu_d - sig_lnd_pred)
        d_84 = np.exp(mu_d + sig_lnd_pred)
        sig_d_pred = 0.5 * (d_84 - d_16)
        sig_d_epist = 0.5 * (np.exp(mu_d + sig_mu_epist) - np.exp(mu_d - sig_mu_epist))

        out.update({
            "sigma_prob": sig_prob,
            "var_eta_param": var_eta_param,
            "var_eta_grs": var_eta_grs,
            "sigma_mu_epist_log": sig_mu_epist,
            "sigma_lnd_pred_log": sig_lnd_pred,
            "var_mu_param": var_mu_param,
            "var_mu_grs": var_mu_grs,
            "d_p16_m": d_16,
            "d_p84_m": d_84,
            "sigma_d_epist_m": sig_d_epist,
            "sigma_d_pred_m": sig_d_pred,
        })

        if d_refs_m is not None:
            # Keep a delta-method calculation as a fallback, then replace it
            # with bounded posterior summaries when the Laplace covariance is
            # available. Linearized probability errors can exceed [0, 1] near
            # steep response regions, so they are unsuitable as map intervals.
            X_tilde = np.hstack([X_norm, np.ones((len(X_norm), 1), dtype=np.float64)])
            cov_full = np.asarray(cov_laplace, dtype=np.float64)
            sigma_expose_refs = {}
            for d_ref in d_refs_m:
                z = (np.log(float(d_ref)) - mu_d) / sig_cr
                cdf_z = norm.cdf(z)
                pdf_z = norm.pdf(z)
                p_ref = p_ice * cdf_z
                grad_eta = p_ice * (1.0 - p_ice) * cdf_z
                grad_mu = -p_ice * pdf_z / sig_cr
                grad_log_sig = -p_ice * pdf_z * z * (sig_D ** 2 / sig_cr ** 2)
                grad = np.zeros((len(X_norm), 2 * p + 3), dtype=np.float64)
                grad[:, :p + 1] = X_tilde * grad_eta[:, None]
                grad[:, p + 1:2 * p + 2] = X_tilde * grad_mu[:, None]
                grad[:, 2 * p + 2] = grad_log_sig
                var_ref = np.einsum("ni,ij,nj->n", grad, cov_full, grad)

                if sepi_vals is not None and "cepi" in feature_names:
                    cidx = feature_names.index("cepi")
                    d_eta_d_cepi = beta[cidx] / std_scale[cidx]
                    d_mu_d_cepi = gamma[cidx] / std_scale[cidx]
                    v_cepi = np.asarray(sepi_vals, dtype=np.float64) ** 2
                    var_ref += v_cepi * (
                        (grad_eta * d_eta_d_cepi) ** 2
                        + (grad_mu * d_mu_d_cepi) ** 2
                        + 2.0 * grad_eta * grad_mu * d_eta_d_cepi * d_mu_d_cepi
                    )
                sigma_expose_refs[float(d_ref)] = np.sqrt(np.maximum(var_ref, 0.0))
            out["sigma_p_expose_at_ref_m"] = sigma_expose_refs

            # Integrate the bounded exposure probability over the joint
            # Gaussian Laplace approximation. GRS CEPI uncertainty is sampled
            # on the same draw for occurrence and depth, preserving its induced
            # covariance. Chunking bounds memory for regional grids.
            n_draws = 2048
            chunk_size = 2048
            rng = np.random.default_rng(42)
            theta_draws = rng.multivariate_normal(theta, cov_full, size=n_draws)
            beta_draws = theta_draws[:, : p + 1]
            gamma_draws = theta_draws[:, p + 1 : 2 * p + 2]
            sig_d_draws = np.exp(theta_draws[:, 2 * p + 2])
            sig_cr_draws = np.sqrt(sig_d_draws ** 2 + tau_exc ** 2)
            n_points = len(X_norm)
            p_ice_sd = np.empty(n_points, dtype=np.float64)
            posterior_summaries = {
                float(d_ref): {
                    "mean": np.empty(n_points, dtype=np.float64),
                    "sigma": np.empty(n_points, dtype=np.float64),
                    "p025": np.empty(n_points, dtype=np.float64),
                    "p05": np.empty(n_points, dtype=np.float64),
                    "p16": np.empty(n_points, dtype=np.float64),
                    "p84": np.empty(n_points, dtype=np.float64),
                }
                for d_ref in d_refs_m
            }
            cepi_idx = feature_names.index("cepi") if "cepi" in feature_names else None
            cepi_sd = None
            if sepi_vals is not None and cepi_idx is not None:
                cepi_sd = np.nan_to_num(
                    np.asarray(sepi_vals, dtype=np.float64) / std_scale[cepi_idx],
                    nan=0.0, posinf=0.0, neginf=0.0,
                )

            for start in range(0, n_points, chunk_size):
                stop = min(start + chunk_size, n_points)
                x_chunk = np.column_stack((X_norm[start:stop], np.ones(stop - start)))
                eta_draws = beta_draws @ x_chunk.T
                mu_draws = gamma_draws @ x_chunk.T
                if cepi_sd is not None:
                    cepi_noise = rng.normal(size=(n_draws, stop - start)) * cepi_sd[start:stop]
                    eta_draws += beta_draws[:, cepi_idx, None] * cepi_noise
                    mu_draws += gamma_draws[:, cepi_idx, None] * cepi_noise
                p_ice_draws = sigmoid(eta_draws)
                p_ice_sd[start:stop] = np.std(p_ice_draws, axis=0, ddof=1)
                for d_ref in d_refs_m:
                    exposure_draws = p_ice_draws * norm.cdf(
                        (np.log(float(d_ref)) - mu_draws) / sig_cr_draws[:, None]
                    )
                    q025, q05, q16, q84 = np.quantile(exposure_draws, [0.025, 0.05, 0.16, 0.84], axis=0)
                    summary = posterior_summaries[float(d_ref)]
                    summary["mean"][start:stop] = np.mean(exposure_draws, axis=0)
                    summary["sigma"][start:stop] = np.std(exposure_draws, axis=0, ddof=1)
                    summary["p025"][start:stop] = q025
                    summary["p05"][start:stop] = q05
                    summary["p16"][start:stop] = q16
                    summary["p84"][start:stop] = q84

            out["sigma_prob"] = p_ice_sd
            out["p_expose_at_ref_m_posterior_mean"] = {
                ref: summary["mean"] for ref, summary in posterior_summaries.items()
            }
            out["sigma_p_expose_at_ref_m"] = {
                ref: summary["sigma"] for ref, summary in posterior_summaries.items()
            }
            out["p_expose_at_ref_m_p05"] = {
                ref: summary["p05"] for ref, summary in posterior_summaries.items()
            }
            out["p_expose_at_ref_m_p025"] = {
                ref: summary["p025"] for ref, summary in posterior_summaries.items()
            }
            out["p_expose_at_ref_m_p16"] = {
                ref: summary["p16"] for ref, summary in posterior_summaries.items()
            }
            out["p_expose_at_ref_m_p84"] = {
                ref: summary["p84"] for ref, summary in posterior_summaries.items()
            }

    if d_cav_log is not None:
        valid_c = np.isfinite(d_cav_log)
        p_expose = np.full(len(X_norm), np.nan, dtype=np.float64)
        p_expose[valid_c] = p_ice[valid_c] * norm.cdf((d_cav_log[valid_c] - mu_d[valid_c]) / sig_cr)
        out["p_expose"] = p_expose

    if d_refs_m is not None:
        out["p_expose_at_ref_m"] = {
            float(d_ref): p_ice * norm.cdf((np.log(float(d_ref)) - mu_d) / sig_cr)
            for d_ref in d_refs_m
        }
        if "p_expose_at_ref_m_posterior_mean" in out:
            out["p_expose_at_ref_m"] = out["p_expose_at_ref_m_posterior_mean"]

    return out


def compute_binary_metrics(y_true: np.ndarray, p_pred: np.ndarray, threshold: float = 0.5) -> dict:
    """Computes classification, probabilistic calibration, and skill metrics."""
    y_bin = (p_pred >= threshold).astype(int)
    p_clip = np.clip(p_pred, 1e-12, 1.0 - 1e-12)
    brier = float(brier_score_loss(y_true, p_pred))
    base_rate = float(np.mean(y_true))
    brier_ref = base_rate * (1.0 - base_rate)
    bss = float(1.0 - brier / brier_ref) if brier_ref > 0.0 else 0.0
    has_both = len(np.unique(y_true)) == 2
    return {
        "n": int(len(y_true)),
        "n_pos": int(np.sum(y_true == 1)),
        "n_neg": int(np.sum(y_true == 0)),
        "roc_auc": float(roc_auc_score(y_true, p_pred)) if has_both else None,
        "pr_auc": float(average_precision_score(y_true, p_pred)) if has_both else None,
        "accuracy": float(accuracy_score(y_true, y_bin)),
        "f1": float(f1_score(y_true, y_bin, zero_division=0)),
        "brier": brier,
        "brier_skill_score": bss,
        "log_loss": float(log_loss(y_true, p_clip, labels=[0, 1])),
        "quantile_ece_10bin": compute_quantile_ece(y_true, p_pred, 10),
    }


def compute_ranking_metrics(y_true: np.ndarray, score: np.ndarray) -> dict:
    """Ranking-only metrics for a non-probability baseline score."""
    has_both = len(np.unique(y_true)) == 2
    return {
        "n": int(len(y_true)),
        "n_pos": int(np.sum(y_true == 1)),
        "n_neg": int(np.sum(y_true == 0)),
        "roc_auc": float(roc_auc_score(y_true, score)) if has_both else None,
        "pr_auc": float(average_precision_score(y_true, score)) if has_both else None,
    }


def cross_validate_model(
    X: np.ndarray,
    y: np.ndarray,
    obs_data: dict,
    feature_names: List[str],
    fit_kwargs: Optional[dict] = None,
    n_splits: int = 5,
    seed: int = REPORT_CV_SEED,
    d_cav_log: Optional[np.ndarray] = None,
    d_refs_m: Sequence[float] = FIXED_EXPOSURE_REFERENCES_M,
) -> dict:
    """Strict fold-internal standardization + OOF predictions for all outputs."""
    fit_kwargs = dict(fit_kwargs or {})
    n = len(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_p_ice = np.full(n, np.nan, dtype=np.float64)
    oof_p_expose = np.full(n, np.nan, dtype=np.float64)
    oof_refs = {float(d): np.full(n, np.nan, dtype=np.float64) for d in d_refs_m}
    fold_aucs, fold_briers, fold_lls, fold_f1s = [], [], [], []

    for tr, va in skf.split(X, y):
        mf = X[tr].mean(axis=0)
        sf = X[tr].std(axis=0) + 1e-6
        obs_tr = {k: v[tr] for k, v in obs_data.items()}
        rf = fit_joint_censored_model((X[tr] - mf) / sf, obs_tr, feature_names, **fit_kwargs)
        pv = predict_joint_with_uncertainty(
            (X[va] - mf) / sf, rf, feature_names, sf,
            d_cav_log=(d_cav_log[va] if d_cav_log is not None else None),
            d_refs_m=d_refs_m,
        )
        oof_p_ice[va] = pv["p_ice"]
        if d_cav_log is not None:
            oof_p_expose[va] = pv["p_expose"]
        for d_ref in oof_refs:
            oof_refs[d_ref][va] = pv["p_expose_at_ref_m"][d_ref]
        cm_v = np.isfinite(d_cav_log[va]) if d_cav_log is not None else np.ones(len(va), dtype=bool)
        if np.any(cm_v) and len(np.unique(y[va][cm_v])) == 2:
            fold_aucs.append(float(roc_auc_score(y[va][cm_v], pv["p_expose"][cm_v])))
            fold_briers.append(float(brier_score_loss(y[va][cm_v], pv["p_expose"][cm_v])))
            fold_lls.append(float(log_loss(y[va][cm_v], np.clip(pv["p_expose"][cm_v], 1e-12, 1 - 1e-12), labels=[0, 1])))
            fold_f1s.append(float(f1_score(y[va][cm_v], (pv["p_expose"][cm_v] >= 0.5).astype(int), zero_division=0)))

    return {
        "oof_p_ice": oof_p_ice,
        "oof_p_expose": oof_p_expose,
        "oof_p_expose_at_ref_m": oof_refs,
        "fold_auc": fold_aucs,
        "fold_brier": fold_briers,
        "fold_log_loss": fold_lls,
        "fold_f1": fold_f1s,
    }


def depth_loocv_predictions(
    X: np.ndarray,
    obs_data: dict,
    feature_names: List[str],
    fit_kwargs: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """LOOCV predictions of median depth at the direct measurement anchors (n=6)."""
    fit_kwargs = dict(fit_kwargs or {})
    y = np.asarray(obs_data["y"])
    n = len(y)
    dir_mask = np.array([t == "direct" for t in obs_data["obs_type"]])
    dir_idxs = np.where(dir_mask)[0]
    preds = np.zeros(len(dir_idxs), dtype=np.float64)
    for k_i, di in enumerate(dir_idxs):
        tr = np.array([idx for idx in range(n) if idx != di])
        mf = X[tr].mean(axis=0)
        sf = X[tr].std(axis=0) + 1e-6
        obs_tr = {k: v[tr] for k, v in obs_data.items()}
        rf = fit_joint_censored_model((X[tr] - mf) / sf, obs_tr, feature_names, **fit_kwargs)
        pv = predict_joint_with_uncertainty((X[di : di + 1] - mf) / sf, rf, feature_names, sf)
        preds[k_i] = pv["d_med_m"][0]
    return preds, dir_idxs, dir_mask


def summarize_oof_predictions(y: np.ndarray, oof: dict, d_cav_log: np.ndarray) -> dict:
    """Score held-out crater exposure at each crater's observed excavation depth.

    Fixed-depth maps are scenario products. Because catalog crater depths vary,
    their labels cannot validate the fixed 0.5 m or 1.0 m map scenarios.
    """
    crater_mask = np.isfinite(d_cav_log)
    out = {
        "estimand": "crater exposure at the observed excavation depth d_cav",
        "crater_exposure_5fold_cv_pooled": compute_binary_metrics(y[crater_mask], oof["oof_p_expose"][crater_mask]),
    }
    d_cav_baseline = compute_ranking_metrics(y[crater_mask], d_cav_log[crater_mask])
    out["d_cav_only_baseline_crater_subset"] = d_cav_baseline
    out["orbital_feature_gain_over_d_cav"] = {
        "conditioned_auc_minus_d_cav_only_auc": (
            out["crater_exposure_5fold_cv_pooled"]["roc_auc"] - d_cav_baseline["roc_auc"]
        ),
        "conditioned_pr_auc_minus_d_cav_only_pr_auc": (
            out["crater_exposure_5fold_cv_pooled"]["pr_auc"] - d_cav_baseline["pr_auc"]
        ),
    }
    return out


def evaluate_primary_model(
    samples: List[dict],
    feat_dict: Dict[str, np.ndarray],
    fit_res: dict,
    laplace: dict,
    mu: np.ndarray,
    sd: np.ndarray,
    fit_kwargs: Optional[dict] = None,
) -> dict:
    """Evaluates in-sample, 5-fold OOF, direct-depth LOOCV, and censoring-bound violations."""
    fit_kwargs = dict(fit_kwargs or {})
    print("[3/5] Evaluating held-out crater exposure at observed excavation depth...")
    X = np.column_stack([feat_dict[fn] for fn in PRIMARY_FEATURE_NAMES])
    y = np.array([s["ice"] for s in samples], dtype=np.int64)
    sepi = feat_dict["sepi"]
    n = len(samples)

    d_cav_log = np.array([np.log(s["d_cav"]) if np.isfinite(s["d_cav"]) else np.nan for s in samples])
    crater_mask = np.isfinite(d_cav_log)
    dir_mask = np.array([s["obs_type"] == "direct" for s in samples])
    dir_depths = np.array([s["direct_depth"] for s in samples])[dir_mask]
    icy_b_mask = np.array([s["ice"] == 1 and np.isfinite(s["d_exc_icy"]) for s in samples])
    icy_b_vals = np.array([s["d_exc_icy"] if np.isfinite(s["d_exc_icy"]) else np.nan for s in samples])
    dry_b_mask = y == 0
    dry_b_vals = np.array([s["d_exc_nonicy"] if s["ice"] == 0 else np.nan for s in samples])
    int_mask = np.array([s["obs_type"] == "interval" for s in samples])

    # In-sample predictions (all products)
    X_norm = (X - mu) / sd
    pred_in = predict_joint_with_uncertainty(
        X_norm, fit_res, PRIMARY_FEATURE_NAMES, sd, sepi_vals=sepi,
        cov_laplace=laplace["cov_laplace"], d_cav_log=d_cav_log,
        d_refs_m=FIXED_EXPOSURE_REFERENCES_M,
    )
    in_det = compute_binary_metrics(y[crater_mask], pred_in["p_expose"][crater_mask])

    # Strict 5-fold OOF predictions for every product
    obs_all = prepare_observation_arrays(samples)
    oof = cross_validate_model(
        X, y, obs_all, PRIMARY_FEATURE_NAMES, fit_kwargs=fit_kwargs,
        n_splits=5, seed=REPORT_CV_SEED, d_cav_log=d_cav_log,
    )
    oof_block = summarize_oof_predictions(y, oof, d_cav_log)
    cv_det_pooled = oof_block["crater_exposure_5fold_cv_pooled"]
    d_cav_baseline = oof_block["d_cav_only_baseline_crater_subset"]
    orbital_gain = oof_block["orbital_feature_gain_over_d_cav"]

    # LOOCV on the 6 direct depth anchors (refitting the full model on N-1)
    dir_loocv_pred, dir_idxs, _ = depth_loocv_predictions(X, obs_all, PRIMARY_FEATURE_NAMES, fit_kwargs=fit_kwargs)

    dir_in_pred = pred_in["d_med_m"][dir_mask]
    dir_in_rmse = float(np.sqrt(mean_squared_error(dir_depths, dir_in_pred)))
    dir_in_mae = float(mean_absolute_error(dir_depths, dir_in_pred))
    dir_in_r2 = float(r2_score(dir_depths, dir_in_pred))
    dir_loo_rmse = float(np.sqrt(mean_squared_error(dir_depths, dir_loocv_pred)))
    dir_loo_mae = float(mean_absolute_error(dir_depths, dir_loocv_pred))
    dir_loo_r2 = float(r2_score(dir_depths, dir_loocv_pred))
    dir_loo_log_rmse = float(np.sqrt(mean_squared_error(np.log(dir_depths), np.log(dir_loocv_pred))))

    # Censoring-bound violations across all censored observations.  A violation
    # is a posterior median depth on the wrong side of an observed bound; lower
    # is better.  The 1-sigma rates use the 16th (icy) / 84th (dry) percentile.
    d_med_in = pred_in["d_med_m"]
    d_16_in = pred_in["d_p16_m"]
    d_84_in = pred_in["d_p84_m"]
    icy_med_viol = float(np.mean(d_med_in[icy_b_mask] > icy_b_vals[icy_b_mask]))
    dry_med_viol = float(np.mean(d_med_in[dry_b_mask] < dry_b_vals[dry_b_mask]))
    icy_1sig_viol = float(np.mean(d_16_in[icy_b_mask] > icy_b_vals[icy_b_mask]))
    dry_1sig_viol = float(np.mean(d_84_in[dry_b_mask] < dry_b_vals[dry_b_mask]))
    int_med_hit = float(np.mean((d_med_in[int_mask] >= np.array([s["d_exc_nonicy"] for s in samples])[int_mask]) & (d_med_in[int_mask] <= icy_b_vals[int_mask])))

    print(f"  P(exposure at observed d_cav) [n={int(crater_mask.sum())}]: OOF AUC={cv_det_pooled['roc_auc']:.4f} | "
          f"PR-AUC={cv_det_pooled['pr_auc']:.4f} | BSS={cv_det_pooled['brier_skill_score']:.4f} | Q-ECE={cv_det_pooled['quantile_ece_10bin']:.4f}")
    print(f"  d_cav-only baseline (n={d_cav_baseline['n']}): AUC={d_cav_baseline['roc_auc']:.4f} | PR-AUC={d_cav_baseline['pr_auc']:.4f} | "
          f"orbital gain in conditioned AUC={orbital_gain['conditioned_auc_minus_d_cav_only_auc']:+.4f}")
    print(f"  Direct Depth Anchors (n=6): In-sample RMSE={dir_in_rmse:.4f} m (R2={dir_in_r2:.4f}) | LOOCV RMSE={dir_loo_rmse:.4f} m (R2={dir_loo_r2:.4f})")
    print(f"  Bound Violations (Median): Icy <= d_exc_icy: {icy_med_viol*100:.1f}% ({int(np.sum(d_med_in[icy_b_mask] > icy_b_vals[icy_b_mask]))}/{int(icy_b_mask.sum())}) | Dry > d_cav: {dry_med_viol*100:.1f}% ({int(np.sum(d_med_in[dry_b_mask] < dry_b_vals[dry_b_mask]))}/{int(dry_b_mask.sum())})")

    return {
        "primary_estimand": "crater exposure at observed excavation depth d_cav",
        "primary_estimand_validation": cv_det_pooled,
        "crater_exposure_in_sample_descriptive": in_det,
        "crater_conditioned_exposure_5fold_cv_folds": {
            "fold_mean_auc": float(np.mean(oof["fold_auc"])) if oof["fold_auc"] else None,
            "fold_std_auc": float(np.std(oof["fold_auc"])) if oof["fold_auc"] else None,
            "fold_mean_f1": float(np.mean(oof["fold_f1"])) if oof["fold_f1"] else None,
            "fold_std_f1": float(np.std(oof["fold_f1"])) if oof["fold_f1"] else None,
            "fold_mean_brier": float(np.mean(oof["fold_brier"])) if oof["fold_brier"] else None,
            "fold_std_brier": float(np.std(oof["fold_brier"])) if oof["fold_brier"] else None,
            "per_fold_auc": oof["fold_auc"],
        },
        "d_cav_only_baseline_crater_subset": d_cav_baseline,
        "orbital_feature_gain_over_d_cav": orbital_gain,
        # Compatibility aliases used by existing figure/export scripts.
        # The fixed-depth map scenarios are intentionally not assigned CV scores.
        "crater_exposure_at_observed_d_cav_in_sample": in_det,
        "crater_exposure_at_observed_d_cav_5fold_cv_pooled": cv_det_pooled,
        "crater_exposure_at_observed_d_cav_5fold_cv_folds": {
            "fold_mean_auc": float(np.mean(oof["fold_auc"])) if oof["fold_auc"] else None,
            "fold_std_auc": float(np.std(oof["fold_auc"])) if oof["fold_auc"] else None,
            "fold_mean_f1": float(np.mean(oof["fold_f1"])) if oof["fold_f1"] else None,
            "fold_std_f1": float(np.std(oof["fold_f1"])) if oof["fold_f1"] else None,
            "fold_mean_brier": float(np.mean(oof["fold_brier"])) if oof["fold_brier"] else None,
            "per_fold_auc": oof["fold_auc"],
        },
        "direct_depth_n6": {
            "in_sample_rmse_m": dir_in_rmse,
            "in_sample_mae_m": dir_in_mae,
            "in_sample_r2": dir_in_r2,
            "loocv_rmse_m": dir_loo_rmse,
            "loocv_mae_m": dir_loo_mae,
            "loocv_r2": dir_loo_r2,
            "loocv_log_rmse": dir_loo_log_rmse,
            "site_predictions": [
                {
                    "site_id": samples[di]["site_id"],
                    "measured_m": float(samples[di]["direct_depth"]),
                    "range_m": [float(samples[di]["direct_lo"]), float(samples[di]["direct_hi"])],
                    "pred_in_sample_m": float(dir_in_pred[k_i]),
                    "pred_loocv_m": float(dir_loocv_pred[k_i]),
                }
                for k_i, di in enumerate(dir_idxs)
            ],
        },
        "censoring_bound_violations": {
            "definition": (
                "Fraction of censored sites whose posterior median depth lies on the wrong side "
                "of the observed bound (icy: D_med > d_exc_icy; dry: D_med < d_cav). Lower is better. "
                "The 1-sigma rates use the 16th (icy) / 84th (dry) percentile instead of the median."
            ),
            "n_icy_upper_bounds": int(icy_b_mask.sum()),
            "icy_median_violation_rate": icy_med_viol,
            "icy_1sigma_lower_violation_rate": icy_1sig_viol,
            "n_dry_lower_bounds": int(dry_b_mask.sum()),
            "dry_median_violation_rate": dry_med_viol,
            "dry_1sigma_upper_violation_rate": dry_1sig_viol,
            "n_strict_interval_clusters": int(int_mask.sum()),
            "strict_interval_median_inside_rate": int_med_hit,
        },
    }


def evaluate_piqueux_external(d_med_16: np.ndarray, cube: dict) -> dict:
    """
    Out-of-training comparison against Piqueux et al. (2019) MCS/THEMIS 2 ppd depth grid
    (excluded from training; shares MGS TES albedo & MOLA inputs) across Arcadia Planitia (1,068 valid cells).
    """
    lat_p = np.loadtxt("data/raw/piqueux2019/Lat.ascii")
    lon_p = np.loadtxt("data/raw/piqueux2019/Lon.ascii")
    dm_p = np.loadtxt("data/raw/piqueux2019/d_m.ascii")
    ti_p = np.loadtxt("data/raw/piqueux2019/TI_SI.ascii")

    arc_lat_m = (lat_p >= 37.0) & (lat_p <= 50.0)
    arc_lon_m = (lon_p >= 180.0) & (lon_p <= 205.0)
    arc_dm = dm_p[np.ix_(arc_lat_m, arc_lon_m)]
    arc_ti = ti_p[np.ix_(arc_lat_m, arc_lon_m)]
    valid = arc_dm != -32768.0

    # Block-average 16 ppd (208 x 400) -> exact 2 ppd (26 x 50) matching 0.5 deg Piqueux cells
    d_2ppd = d_med_16.reshape(26, 8, 50, 8).mean(axis=(1, 3))
    r_p, p_r = pearsonr(d_2ppd[valid], arc_dm[valid])
    rho_p, p_rho = spearmanr(d_2ppd[valid], arc_dm[valid])
    diff = d_2ppd[valid] - arc_dm[valid]
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    bias = float(np.mean(diff))

    return {
        "n_total_cells": int(arc_dm.size),
        "n_valid_cells": int(valid.sum()),
        "coverage_frac": float(np.mean(valid)),
        "piqueux_median_m": float(np.median(arc_dm[valid])),
        "piqueux_range_m": [float(arc_dm[valid].min()), float(arc_dm[valid].max())],
        "pibia_2ppd_median_m": float(np.median(d_2ppd[valid])),
        "pibia_2ppd_range_m": [float(d_2ppd[valid].min()), float(d_2ppd[valid].max())],
        "pearson_r": float(r_p),
        "pearson_p": float(p_r),
        "spearman_rho": float(rho_p),
        "spearman_p": float(p_rho),
        "rmse_m": rmse,
        "mae_m": mae,
        "bias_m": bias,
        "d_2ppd_grid": d_2ppd,
        "arc_dm_grid": arc_dm,
        "arc_ti_grid": arc_ti,
        "valid_mask": valid,
        "lat_2ppd": lat_p[arc_lat_m],
        "lon_2ppd": lon_p[arc_lon_m],
    }


def spherical_deg_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle angular distance in degrees on a sphere."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    cos_sig = np.clip(np.sin(phi1) * np.sin(phi2) + np.cos(phi1) * np.cos(phi2) * np.cos(dl), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_sig)))


def spatial_block_cv_buffered(
    X: np.ndarray,
    y: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    feature_names: List[str],
    obs_data: dict,
    fit_kwargs: dict,
    block_size_deg: Tuple[float, float] = (10.0, 20.0),
    buffer_deg: float = 5.0,
    min_train: int = 20,
    d_cav_log: Optional[np.ndarray] = None,
) -> dict:
    """Leave-one-spatial-block-out CV with a great-circle exclusion buffer.

    Each unique geographic block (``block_size_deg``) is held out in turn.  All
    training sites within ``buffer_deg`` great-circle degrees of any held-out
    site are removed from that fold's training set, so that the ~300-600 km GRS
    neutron footprint cannot leak across the train/test boundary.  If a fold
    would lose an entire class (or fall below ``min_train``), the buffer is
    reduced in 1-degree steps and the reduction is recorded.  The returned
    pooled metrics therefore use only blocks that retained a usable training
    set; coverage is reported explicitly.
    """
    n = len(y)
    if d_cav_log is None:
        d_cav_log = np.full(n, np.nan, dtype=np.float64)
    dlat, dlon = float(block_size_deg[0]), float(block_size_deg[1])
    blk_ids = (np.floor(lats / dlat).astype(int) * 1000
               + np.floor(lons / dlon).astype(int))
    unique_blocks = np.unique(blk_ids)

    p_ice = np.full(n, np.nan, dtype=np.float64)
    p_expose = np.full(n, np.nan, dtype=np.float64)
    buffer_used_per_site = np.full(n, np.nan, dtype=np.float64)
    fold_rows = []
    skipped = []

    for bid in unique_blocks:
        va = np.where(blk_ids == bid)[0]
        # Great-circle distance from every site to the nearest held-out site.
        dmin = np.array([
            min(spherical_deg_distance(lats[i], lons[i], lats[j], lons[j])
                for j in va)
            for i in range(n)
        ])
        used_buffer = float(buffer_deg)
        while True:
            tr = np.where((blk_ids != bid) & (dmin > used_buffer))[0]
            if (len(tr) >= min_train
                    and np.sum(y[tr] == 1) >= 2
                    and np.sum(y[tr] == 0) >= 2):
                break
            if used_buffer <= 0.0:
                break
            used_buffer = max(0.0, used_buffer - 1.0)

        if (len(tr) < min_train
                or np.sum(y[tr] == 1) < 2
                or np.sum(y[tr] == 0) < 2):
            skipped.append({
                "block_id": int(bid),
                "n_test": int(len(va)),
                "n_train_after_buffer": int(len(tr)),
                "buffer_used_deg": float(used_buffer),
            })
            continue

        mf = X[tr].mean(axis=0)
        sf = X[tr].std(axis=0) + 1e-6
        obs_tr = {k: v[tr] for k, v in obs_data.items()}
        rf = fit_joint_censored_model(
            (X[tr] - mf) / sf, obs_tr, feature_names, **dict(fit_kwargs)
        )
        pv = predict_joint_with_uncertainty(
            (X[va] - mf) / sf, rf, feature_names, sf,
            d_cav_log=d_cav_log[va],
        )
        p_ice[va] = pv["p_ice"]
        p_expose[va] = pv["p_expose"]
        buffer_used_per_site[va] = used_buffer
        fold_rows.append({
            "block_id": int(bid),
            "n_test": int(len(va)),
            "n_test_ice": int(np.sum(y[va] == 1)),
            "n_train_after_buffer": int(len(tr)),
            "n_train_ice": int(np.sum(y[tr] == 1)),
            "buffer_used_deg": float(used_buffer),
        })

    valid = np.isfinite(p_ice)
    crater_valid = np.isfinite(d_cav_log) & valid
    if not (np.any(y[valid] == 1) and np.any(y[valid] == 0)):
        raise RuntimeError("Buffered spatial CV retained only one class; reduce buffer/min_train.")
    if not (np.any(y[crater_valid] == 1) and np.any(y[crater_valid] == 0)):
        raise RuntimeError("Buffered spatial CV retained only one crater class.")

    det_metrics = compute_binary_metrics(y[crater_valid], p_expose[crater_valid])
    fpr, tpr, _ = roc_curve(y[crater_valid], p_expose[crater_valid])
    return {
        "block_size_deg": [dlat, dlon],
        "buffer_deg": float(buffer_deg),
        "min_train": int(min_train),
        "n_blocks_total": int(len(unique_blocks)),
        "n_blocks_used": int(len(fold_rows)),
        "n_blocks_skipped": int(len(skipped)),
        "n_craters_scored": int(crater_valid.sum()),
        "n_craters_unscored": int((np.isfinite(d_cav_log) & ~valid).sum()),
        "crater_coverage_pct": float(100.0 * crater_valid.sum() / max(np.isfinite(d_cav_log).sum(), 1)),
        "fold_rows": fold_rows,
        "skipped_blocks": skipped,
        "crater_exposure_at_observed_d_cav": det_metrics,
        "estimand": "crater exposure at observed excavation depth d_cav",
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "predictions": {
            "p_expose": p_expose.tolist(),
            "buffer_used_deg_per_site": buffer_used_per_site.tolist(),
            "valid_crater_predictions": crater_valid.tolist(),
        },
    }

def compute_regional_inversion_and_rai(fit_res: dict, laplace: dict, mu: np.ndarray, sd: np.ndarray) -> Tuple[List[dict], dict, dict]:
    """Computes 16 ppd (208 x 400) regional inversion grids, RAI, Piqueux comparison, and top-five sites."""
    print("[4/5] Computing 16 ppd (208 x 400) Arcadia Planitia Bayesian inversion and RAI...")
    cube_path = "data/processed/cubes/arcadia_planitia_multimodal_cube.npz"
    cube = np.load(cube_path)

    lats_16 = cube["lats_16"]
    lons_16 = cube["lons_16"]
    elev_16 = cube["elev_16"].astype(np.float64)
    slope_16 = cube["slope_16"].astype(np.float64)
    cepi_16 = cube["grs_cepi_16"].astype(np.float64)
    sepi_16 = cube["grs_sepi_16"].astype(np.float64)
    ti_night_16 = cube["tes_ti_night_16"].astype(np.float64)
    ti_diff_16 = cube["tes_ti_diff_16"].astype(np.float64)
    albedo_16 = cube["tes_albedo_16"].astype(np.float64)
    tmean_16 = cube["tes_tmean_16"].astype(np.float64)
    themis_ti_16 = cube["themis_ti_16"].astype(np.float64)
    themis_valid_16 = cube["themis_valid_16"]

    slope_64 = cube["slope"].astype(np.float64)
    themis_ti_64 = cube["themis_ti_64"].astype(np.float64)

    n_rows, n_cols = elev_16.shape  # (208, 400)
    slope_64_blk_mean = slope_64.reshape(n_rows, 4, n_cols, 4).mean(axis=(1, 3))
    slope_64_blk_max = slope_64.reshape(n_rows, 4, n_cols, 4).max(axis=(1, 3))
    log_slope_64_blk16 = np.log1p(slope_64).reshape(n_rows, 4, n_cols, 4).mean(axis=(1, 3))

    cube_features = {
        "elev_16": elev_16,
        "log_slope_64_blk16": log_slope_64_blk16,
        "cepi": cepi_16,
        "tes_ti_night": ti_night_16,
        "tes_ti_diff": ti_diff_16,
        "tes_albedo": albedo_16,
        "tes_tmean": tmean_16,
    }
    feat_grid = np.stack([cube_features[fn].ravel() for fn in PRIMARY_FEATURE_NAMES], axis=1)
    feat_norm = (feat_grid - mu) / sd

    pred = predict_joint_with_uncertainty(
        feat_norm,
        fit_res,
        PRIMARY_FEATURE_NAMES,
        sd,
        sepi_vals=sepi_16.ravel(),
        cov_laplace=laplace["cov_laplace"],
        d_refs_m=FIXED_EXPOSURE_REFERENCES_M,
    )

    grid_prob = pred["p_ice"].reshape(n_rows, n_cols)
    grid_prob_unc = pred["sigma_prob"].reshape(n_rows, n_cols)
    grid_depth = pred["d_med_m"].reshape(n_rows, n_cols)
    grid_depth_mean = pred["d_mean_m"].reshape(n_rows, n_cols)
    grid_depth_p16 = pred["d_p16_m"].reshape(n_rows, n_cols)
    grid_depth_p84 = pred["d_p84_m"].reshape(n_rows, n_cols)
    grid_depth_epist = pred["sigma_d_epist_m"].reshape(n_rows, n_cols)
    grid_depth_unc = pred["sigma_d_pred_m"].reshape(n_rows, n_cols)
    grid_sigma_mu_epist = pred["sigma_mu_epist_log"].reshape(n_rows, n_cols)
    grid_p_expose_ref = {
        float(d_ref): pred["p_expose_at_ref_m"][d_ref].reshape(n_rows, n_cols)
        for d_ref in FIXED_EXPOSURE_REFERENCES_M
    }
    grid_p_expose_sigma_ref = {
        float(d_ref): pred["sigma_p_expose_at_ref_m"][d_ref].reshape(n_rows, n_cols)
        for d_ref in FIXED_EXPOSURE_REFERENCES_M
    }
    grid_p_expose_p05_ref = {
        float(d_ref): pred["p_expose_at_ref_m_p05"][d_ref].reshape(n_rows, n_cols)
        for d_ref in FIXED_EXPOSURE_REFERENCES_M
    }
    grid_p_expose_p025_ref = {
        float(d_ref): pred["p_expose_at_ref_m_p025"][d_ref].reshape(n_rows, n_cols)
        for d_ref in FIXED_EXPOSURE_REFERENCES_M
    }
    grid_p_expose_p16_ref = {
        float(d_ref): pred["p_expose_at_ref_m_p16"][d_ref].reshape(n_rows, n_cols)
        for d_ref in FIXED_EXPOSURE_REFERENCES_M
    }
    grid_p_expose_p84_ref = {
        float(d_ref): pred["p_expose_at_ref_m_p84"][d_ref].reshape(n_rows, n_cols)
        for d_ref in FIXED_EXPOSURE_REFERENCES_M
    }
    grid_p_expose_lcb_ref = grid_p_expose_p05_ref

    # Heuristic Resource Accessibility Index (RAI). The exposure probability
    # already incorporates the depth distribution, so do not multiply by a
    # second depth penalty. The posterior 5th percentile is used for screening
    # and is not an independently validated probability guarantee.
    p_lcb = grid_p_expose_lcb_ref[0.5]
    d_ucb = grid_depth * np.exp(grid_sigma_mu_epist)
    slope_factor = np.clip(1.0 - slope_16 / 10.0, 0.0, 1.0)
    edl_factor = np.clip((-elev_16 - 1500.0) / 2500.0, 0.0, 1.0)
    rai_grid = np.clip(p_lcb * slope_factor * edl_factor, 0.0, 1.0)

    # Candidate landing site mask:
    # - EDL atmospheric margin: elev_16 <= -3000 m
    # - Dual-scale terrain smoothness: 16 ppd slope <= 2.0 deg AND sub-pixel 64 ppd max slope <= 3.0 deg
    # - 100 m THEMIS thermal inertia coverage verified (themis_valid_16)
    # - Minimal 0.25 deg edge margin inside [37, 50] x [180, 205] (no artificial 48.5 N ceiling)
    interior_mask = (
        (elev_16 <= -3000.0)
        & (slope_16 <= 2.0)
        & (slope_64_blk_max <= 3.0)
        & themis_valid_16
        & (lats_16[:, None] >= 37.25)
        & (lats_16[:, None] <= 49.75)
        & (lons_16[None, :] >= 180.25)
        & (lons_16[None, :] <= 204.75)
    )
    masked_rai = np.where(interior_mask, rai_grid, -1.0)
    sorted_idx = np.argsort(masked_rai.ravel())[::-1]

    top_sites = []
    for idx in sorted_idx:
        rr, cc = divmod(int(idx), n_cols)
        if masked_rai[rr, cc] < 0.0:
            break
        lat_s = float(lats_16[rr])
        lon_s = float(lons_16[cc])
        if all(spherical_deg_distance(s["lat"], s["lon"], lat_s, lon_s) >= 2.5 for s in top_sites):
            thm_blk = themis_ti_64[rr * 4 : (rr + 1) * 4, cc * 4 : (cc + 1) * 4]
            thm_64_med = float(np.nanmedian(thm_blk))
            thm_64_mean = float(np.nanmean(thm_blk))
            top_sites.append({
                "rank": len(top_sites) + 1,
                "lat": round(lat_s, 3),
                "lon": round(lon_s, 3),
                "elevation_m": int(round(elev_16[rr, cc])),
                "slope_16_deg": round(float(slope_16[rr, cc]), 3),
                "slope_64_mean_deg": round(float(slope_64_blk_mean[rr, cc]), 3),
                "slope_64_max_deg": round(float(slope_64_blk_max[rr, cc]), 3),
                "slope_deg": round(float(slope_16[rr, cc]), 3),
                "themis_ti_100m_64ppd_med_tiu": round(thm_64_med, 1),
                "themis_ti_100m_64ppd_mean_tiu": round(thm_64_mean, 1),
                "themis_ti_100m_16ppd_tiu": round(float(themis_ti_16[rr, cc]), 1),
                "predicted_exposure_probability_at_0p5m": round(float(grid_p_expose_ref[0.5][rr, cc]), 4),
                "exposure_probability_sigma_at_0p5m": round(float(grid_p_expose_sigma_ref[0.5][rr, cc]), 4),
                "exposure_probability_p05_at_0p5m": round(float(grid_p_expose_p05_ref[0.5][rr, cc]), 4),
                "exposure_probability_p16_at_0p5m": round(float(grid_p_expose_p16_ref[0.5][rr, cc]), 4),
                "exposure_probability_p84_at_0p5m": round(float(grid_p_expose_p84_ref[0.5][rr, cc]), 4),
                "exposure_probability_lcb95_at_0p5m": round(float(p_lcb[rr, cc]), 4),
                "predicted_exposure_probability_at_1p0m": round(float(grid_p_expose_ref[1.0][rr, cc]), 4),
                "exposure_probability_sigma_at_1p0m": round(float(grid_p_expose_sigma_ref[1.0][rr, cc]), 4),
                # Retain the latent factor for model auditing; it is not the
                # headline product and is not calibrated to natural prevalence.
                "predicted_ice_prob": round(float(grid_prob[rr, cc]), 4),
                "epistemic_uncertainty": round(float(grid_prob_unc[rr, cc]), 4),
                "predicted_ice_depth_m": round(float(grid_depth[rr, cc]), 3),
                "predicted_ice_depth_p16_m": round(float(grid_depth_p16[rr, cc]), 3),
                "predicted_ice_depth_p84_m": round(float(grid_depth_p84[rr, cc]), 3),
                "depth_epistemic_unc_m": round(float(grid_depth_epist[rr, cc]), 3),
                "depth_uncertainty_m": round(float(grid_depth_unc[rr, cc]), 3),
                "depth_ucb_m": round(float(d_ucb[rr, cc]), 3),
                "RAI_score": round(float(rai_grid[rr, cc]), 4),
            })
            if len(top_sites) == 5:
                break

    print(f"  Ranked {len(top_sites)} preliminary candidate sites (spherical separation >= 2.5 deg):")
    for s in top_sites:
        print(
            f"    #{s['rank']}: {s['lat']:.3f}N, {s['lon']:.3f}E | Elev={s['elevation_m']}m | "
            f"slp16={s['slope_16_deg']:.2f} slp64_max={s['slope_64_max_deg']:.2f} | "
            f"THM_TI={s['themis_ti_100m_64ppd_med_tiu']:.1f} tiu | P_expose(0.5m)="
            f"{s['predicted_exposure_probability_at_0p5m']:.3f}±{s['exposure_probability_sigma_at_0p5m']:.3f} | "
            f"D={s['predicted_ice_depth_m']:.2f}m [{s['predicted_ice_depth_p16_m']:.2f}, {s['predicted_ice_depth_p84_m']:.2f}] | RAI={s['RAI_score']:.3f}"
        )

    piqueux_eval = evaluate_piqueux_external(grid_depth, cube)
    print(
        f"  External Piqueux et al. (2019) check (n={piqueux_eval['n_valid_cells']}/{piqueux_eval['n_total_cells']} valid 2 ppd cells): "
        f"r={piqueux_eval['pearson_r']:+.4f}, rho={piqueux_eval['spearman_rho']:+.4f}, RMSE={piqueux_eval['rmse_m']:.4f} m, bias={piqueux_eval['bias_m']:+.4f} m"
    )

    out_npz = "data/processed/arcadia_inversion_results.npz"
    np.savez_compressed(
        out_npz,
        lats=lats_16,
        lons=lons_16,
        ice_probability=grid_prob,
        ice_probability_unc=grid_prob_unc,
        latent_occurrence_probability=grid_prob,
        exposure_probability_at_0p5m=grid_p_expose_ref[0.5],
        exposure_probability_sigma_at_0p5m=grid_p_expose_sigma_ref[0.5],
        exposure_probability_p05_at_0p5m=grid_p_expose_p05_ref[0.5],
        exposure_probability_p025_at_0p5m=grid_p_expose_p025_ref[0.5],
        exposure_probability_p16_at_0p5m=grid_p_expose_p16_ref[0.5],
        exposure_probability_p84_at_0p5m=grid_p_expose_p84_ref[0.5],
        exposure_probability_lcb95_at_0p5m=grid_p_expose_lcb_ref[0.5],
        exposure_probability_at_1p0m=grid_p_expose_ref[1.0],
        exposure_probability_sigma_at_1p0m=grid_p_expose_sigma_ref[1.0],
        exposure_probability_p05_at_1p0m=grid_p_expose_p05_ref[1.0],
        exposure_probability_p025_at_1p0m=grid_p_expose_p025_ref[1.0],
        exposure_probability_p16_at_1p0m=grid_p_expose_p16_ref[1.0],
        exposure_probability_p84_at_1p0m=grid_p_expose_p84_ref[1.0],
        exposure_probability_lcb95_at_1p0m=grid_p_expose_lcb_ref[1.0],
        ice_table_depth_m=grid_depth,
        ice_table_depth_mean_m=grid_depth_mean,
        ice_table_depth_p16_m=grid_depth_p16,
        ice_table_depth_p84_m=grid_depth_p84,
        ice_table_depth_epist_unc=grid_depth_epist,
        ice_table_depth_unc=grid_depth_unc,
        ice_table_depth_ucb_m=d_ucb,
        p_expose_0p5m=grid_p_expose_ref[0.5],
        p_expose_1p0m=grid_p_expose_ref[1.0],
        RAI=rai_grid,
        elev_16=elev_16,
        slope_16=slope_16,
        slope_64_mean_16=slope_64_blk_mean,
        slope_64_max_16=slope_64_blk_max,
        themis_ti_16=themis_ti_16,
        themis_valid_16=themis_valid_16,
        grs_sepi_16=sepi_16,
        piqueux_d_2ppd=piqueux_eval["d_2ppd_grid"],
        piqueux_ref_2ppd=piqueux_eval["arc_dm_grid"],
        piqueux_valid_2ppd=piqueux_eval["valid_mask"],
        piqueux_lats=piqueux_eval["lat_2ppd"],
        piqueux_lons=piqueux_eval["lon_2ppd"],
        top_sites=top_sites,
    )
    print(f"  Wrote: {out_npz}")

    grs_eta_frac = float(np.mean(pred["var_eta_grs"] / np.maximum(pred["var_eta_param"] + pred["var_eta_grs"], 1e-12)))
    grs_mu_frac = float(np.mean(pred["var_mu_grs"] / np.maximum(pred["var_mu_param"] + pred["var_mu_grs"], 1e-12)))

    grid_stats = {
        "shape": [int(n_rows), int(n_cols)],
        "primary_map_estimand": "benchmark-frame probability of exposure by excavation depth 0.5 m",
        "exposure_probability_0p5m_range": [float(grid_p_expose_ref[0.5].min()), float(grid_p_expose_ref[0.5].max())],
        "exposure_probability_0p5m_median": float(np.median(grid_p_expose_ref[0.5])),
        "exposure_probability_0p5m_sigma_range": [float(grid_p_expose_sigma_ref[0.5].min()), float(grid_p_expose_sigma_ref[0.5].max())],
        "exposure_probability_0p5m_sigma_median": float(np.median(grid_p_expose_sigma_ref[0.5])),
        "exposure_probability_0p5m_p05_range": [float(grid_p_expose_p05_ref[0.5].min()), float(grid_p_expose_p05_ref[0.5].max())],
        "exposure_probability_0p5m_p16_p84_median_width": float(np.median(grid_p_expose_p84_ref[0.5] - grid_p_expose_p16_ref[0.5])),
        "exposure_probability_1p0m_range": [float(grid_p_expose_ref[1.0].min()), float(grid_p_expose_ref[1.0].max())],
        "latent_occurrence_probability_range_diagnostic": [float(grid_prob.min()), float(grid_prob.max())],
        "depth_median_m_range": [float(grid_depth.min()), float(grid_depth.max())],
        "depth_median_m_p05_p95": [float(np.percentile(grid_depth, 5)), float(np.percentile(grid_depth, 95))],
        "depth_median_m_median": float(np.median(grid_depth)),
        "depth_epist_unc_median_m": float(np.median(grid_depth_epist)),
        "depth_pred_unc_median_m": float(np.median(grid_depth_unc)),
        "rai_range": [float(rai_grid.min()), float(rai_grid.max())],
        "rai_median": float(np.median(rai_grid)),
        "grs_sepi_mean_var_share_latent_occurrence": grs_eta_frac,
        "grs_sepi_mean_var_share_logdepth": grs_mu_frac,
    }
    piqueux_summary = {k: v for k, v in piqueux_eval.items() if not isinstance(v, np.ndarray)}
    return top_sites, grid_stats, piqueux_summary


def evaluate_timap_mask_sensitivity(
    samples: List[dict],
    feat_masked: Dict[str, np.ndarray],
    metrics_masked: dict,
    fit_masked: dict,
    fit_kwargs: Optional[dict] = None,
) -> dict:
    """
    Compares the PDS TIMAP values as distributed against an infill-excluded
    subset. PDS infill flags are retained as provenance; flagged values are not
    overwritten in the primary product.
    """
    print("  Running TES TIMAP infill sensitivity comparison...")
    n_night_infill = int(np.sum(feat_masked["tes_ti_night_infill"]))
    n_day_infill = int(np.sum(feat_masked["tes_ti_day_infill"]))
    n_night_spike = int(np.sum(feat_masked["tes_ti_night_spike"]))
    n_day_spike = int(np.sum(feat_masked["tes_ti_day_spike"]))
    any_bad = (
        feat_masked["tes_ti_night_infill"]
        | feat_masked["tes_ti_day_infill"]
        | feat_masked["tes_ti_night_spike"]
        | feat_masked["tes_ti_day_spike"]
    )
    keep_idx = np.where(~any_bad)[0]
    fit_kwargs = dict(fit_kwargs or {})

    def _fit_and_summarize(sub_samples: List[dict], sub_feat: Dict[str, np.ndarray]) -> dict:
        X_s = np.column_stack([sub_feat[fn] for fn in PRIMARY_FEATURE_NAMES])
        mu_s = X_s.mean(axis=0)
        sd_s = X_s.std(axis=0) + 1e-6
        obs_s = prepare_observation_arrays(sub_samples)
        fit_s = fit_joint_censored_model((X_s - mu_s) / sd_s, obs_s, PRIMARY_FEATURE_NAMES, apply_constraints=False, **fit_kwargs)
        lap_s = compute_laplace_covariance(fit_s)
        ev_s = evaluate_primary_model(sub_samples, sub_feat, fit_s, lap_s, mu_s, sd_s, fit_kwargs=fit_kwargs)
        return {
            "n_sites": len(sub_samples),
            "sigma_D_log": float(np.exp(fit_s["theta"][-1])),
            "theta": fit_s["theta"],
            "cv5_crater_exposure_auc_at_observed_d_cav": ev_s["crater_exposure_at_observed_d_cav_5fold_cv_pooled"]["roc_auc"],
            "cv5_crater_exposure_brier_at_observed_d_cav": ev_s["crater_exposure_at_observed_d_cav_5fold_cv_pooled"]["brier"],
            "cv5_crater_exposure_auc": ev_s["primary_estimand_validation"]["roc_auc"],
            "direct_depth_loocv_rmse_m": ev_s["direct_depth_n6"]["loocv_rmse_m"],
            "direct_depth_loocv_r2": ev_s["direct_depth_n6"]["loocv_r2"],
        }

    # Unmasked raw TIMAP baseline (N = 109)
    feat_raw = extract_global_multimodal_features(samples, apply_timap_mask=False)
    res_raw = _fit_and_summarize(samples, feat_raw)

    # Strict infill/spike-excluded subset
    sub_samples = [samples[i] for i in keep_idx]
    sub_feat = {k: v[keep_idx] for k, v in feat_masked.items()}
    res_excl = _fit_and_summarize(sub_samples, sub_feat)

    max_theta_diff_vs_raw = float(np.max(np.abs(fit_masked["theta"] - res_raw["theta"])))
    res_raw.pop("theta")
    res_excl.pop("theta")

    res_masked = {
        "n_sites": len(samples),
        "sigma_D_log": float(np.exp(fit_masked["theta"][-1])),
        "cv5_crater_exposure_auc_at_observed_d_cav": metrics_masked["crater_exposure_at_observed_d_cav_5fold_cv_pooled"]["roc_auc"],
        "cv5_crater_exposure_brier_at_observed_d_cav": metrics_masked["crater_exposure_at_observed_d_cav_5fold_cv_pooled"]["brier"],
        "cv5_crater_exposure_auc": metrics_masked["primary_estimand_validation"]["roc_auc"],
        "direct_depth_loocv_rmse_m": metrics_masked["direct_depth_n6"]["loocv_rmse_m"],
        "direct_depth_loocv_r2": metrics_masked["direct_depth_n6"]["loocv_r2"],
    }

    return {
        "site_flags_N109": {
            "night_infill_mask0": n_night_infill,
            "day_infill_mask0": n_day_infill,
            "night_outside_pds_5_5000_tiu": n_night_spike,
            "day_outside_pds_5_5000_tiu": n_day_spike,
            "unique_flagged_sites": int(np.sum(any_bad)),
            "clean_sites_remaining": int(len(keep_idx)),
        },
        "max_param_abs_diff_masked_vs_unmasked": max_theta_diff_vs_raw,
        "masked_and_imputed_primary": res_masked,
        "unmasked_raw_timap": res_raw,
        "strict_infill_excluded": res_excl,
    }


def verify_feature_scale_parity(samples: List[dict], feat_dict: Dict[str, np.ndarray]) -> dict:
    """
    Verifies that site-level MOLA features (elev_16, log_slope_64_blk16) extracted by
    extract_global_multimodal_features match the 16 ppd regional cube arrays used in
    compute_regional_inversion_and_rai at all enclosed Arcadia benchmarks (n = 15).
    """
    cube = np.load("data/processed/cubes/arcadia_planitia_multimodal_cube.npz")
    lats_16 = cube["lats_16"]
    lons_16 = cube["lons_16"]
    elev_16 = cube["elev_16"].astype(np.float64)
    slope_64 = cube["slope"].astype(np.float64)
    n_rows, n_cols = elev_16.shape
    log_slope_64_blk16 = np.log1p(slope_64).reshape(n_rows, 4, n_cols, 4).mean(axis=(1, 3))

    elev_diffs, slp_diffs = [], []
    for i, s in enumerate(samples):
        if not s["in_arcadia"]:
            continue
        # Enclosing 16 ppd cell matching floor((90-lat)*16) / floor(lon*16) bin boundaries
        r16_global = int(np.clip(np.floor((90.0 - s["lat"]) * 16.0), 0, 1439))
        c16_global = int(np.floor(s["lon"] * 16.0)) % 5760
        rr = r16_global - 640   # 50.0 N -> row 640 in global 16 ppd grid
        cc = c16_global - 2880  # 180.0 E -> col 2880 in global 16 ppd grid
        elev_diffs.append(abs(float(feat_dict["elev_16"][i]) - float(elev_16[rr, cc])))
        slp_diffs.append(abs(float(feat_dict["log_slope_64_blk16"][i]) - float(log_slope_64_blk16[rr, cc])))

    max_elev_diff = float(max(elev_diffs))
    max_slp_diff = float(max(slp_diffs))
    assert max_elev_diff < 1e-4, f"elev_16 scale mismatch: {max_elev_diff}"
    assert max_slp_diff < 1e-4, f"log_slope_64_blk16 scale mismatch: {max_slp_diff}"
    return {
        "n_arcadia_benchmarks": len(elev_diffs),
        "max_abs_diff_elev_16_m": max_elev_diff,
        "max_abs_diff_log_slope_64_blk16": max_slp_diff,
    }


def main():
    print("[1/5] Loading N = 109 verified benchmarks and global multi-modal archives...")
    samples = load_ground_truth_catalog()
    feat_dict = extract_global_multimodal_features(samples, apply_timap_mask=True)
    scale_parity = verify_feature_scale_parity(samples, feat_dict)
    print(
        f"  Feature-scale parity (n={scale_parity['n_arcadia_benchmarks']} Arcadia sites): "
        f"max |Δelev_16|={scale_parity['max_abs_diff_elev_16_m']:.2e} m, "
        f"max |Δlog_slope_64_blk16|={scale_parity['max_abs_diff_log_slope_64_blk16']:.2e}"
    )
    obs_data = prepare_observation_arrays(samples)

    n_ice = sum(1 for s in samples if s["ice"] == 1)
    n_dry = sum(1 for s in samples if s["ice"] == 0)
    print(f"  Benchmarks: N={len(samples)} ({n_ice} ice-positive incl. Phoenix, {n_dry} non-icy controls)")
    print(
        f"  TES TIMAP flags (N=109): night_infill={int(np.sum(feat_dict['tes_ti_night_infill']))}/109, "
        f"day_infill={int(np.sum(feat_dict['tes_ti_day_infill']))}/109, "
        f"night_spike={int(np.sum(feat_dict['tes_ti_night_spike']))}, "
        f"day_spike={int(np.sum(feat_dict['tes_ti_day_spike']))}"
    )

    print(f"[2/5] Fitting fixed model {PRIMARY_MODEL_ID}; no score-based feature or hyperparameter selection...")
    X = np.column_stack([feat_dict[fn] for fn in PRIMARY_FEATURE_NAMES])
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    X_norm = (X - mu) / sd

    fit_kwargs = dict(PRIMARY_FIT_KWARGS)
    fit_c = fit_joint_censored_model(X_norm, obs_data, PRIMARY_FEATURE_NAMES, apply_constraints=False, **fit_kwargs)
    fit_constrained = fit_joint_censored_model(X_norm, obs_data, PRIMARY_FEATURE_NAMES, apply_constraints=True, **fit_kwargs)
    max_cu_diff = float(np.max(np.abs(fit_c["theta"] - fit_constrained["theta"])))
    laplace = compute_laplace_covariance(fit_c)

    print(f"  MAP converged={fit_c['success']} | sigma_D={np.exp(fit_c['theta'][-1]):.4f} | "
          f"beta0={fit_c['theta'][fit_c['p']]:+.4f} | "
          f"H_post min_eig={laplace['min_eigenvalue']:.3f}, PSD={laplace['strictly_positive_definite']} | "
          f"Max diff constrained vs unconstrained={max_cu_diff:.2e}")

    metrics = evaluate_primary_model(samples, feat_dict, fit_c, laplace, mu, sd, fit_kwargs=fit_kwargs)
    top_sites, grid_stats, piqueux_summary = compute_regional_inversion_and_rai(fit_c, laplace, mu, sd)
    timap_sens = evaluate_timap_mask_sensitivity(samples, feat_dict, metrics, fit_c, fit_kwargs=fit_kwargs)

    p = fit_c["p"]
    beta_hat = fit_c["theta"][:p]
    beta0_hat = float(fit_c["theta"][p])
    gamma_hat = fit_c["theta"][p + 1 : 2 * p + 1]
    gamma0_hat = float(fit_c["theta"][2 * p + 1])
    sigD_hat = float(np.exp(fit_c["theta"][2 * p + 2]))
    se_all = np.sqrt(np.diag(laplace["cov_laplace"]))
    beta_se = se_all[:p]
    beta0_se = float(se_all[p])
    gamma_se = se_all[p + 1 : 2 * p + 1]
    gamma0_se = float(se_all[2 * p + 1])
    log_sigD_se = float(se_all[2 * p + 2])
    beta_z = np.divide(beta_hat, beta_se, out=np.zeros_like(beta_hat), where=beta_se > 1e-12)
    active_idx = list(range(len(fit_c["theta"])))
    H_active = laplace["H_post"][np.ix_(active_idx, active_idx)]
    ev_active = np.linalg.eigvalsh(H_active)
    active_condition_number = float(ev_active.max() / max(ev_active.min(), 1e-12))

    output_metrics = {
        "experiment": "Coordinate-Free Joint Censored Mixture Model for Fixed-Depth Exposure (PI-BIA)",
        "data_sources": (
            "Uniform 64 ppd MGS MOLA MEGDR (R=3,396,000 m), 52-table Odyssey GRS-NS yr01-yr11 Ls=105-180 deg stack, "
            "PDS MGS TES TIMAP 20 ppd Day/Night TI, ASU MGS TES 8 ppd Albedo & Annual Mean Temp, "
            "ASU 100-m THEMIS TI, Dundas et al. (2021) Table S4 & Table 1, Phoenix in-situ (Smith et al. 2009), "
            "and out-of-training Piqueux et al. (2019) MCS/THEMIS 2 ppd grid"
        ),
        "ground_truth_counts": {
            "total_sites": len(samples),
            "ice_positive_total": n_ice,
            "ice_impact_craters": n_ice - 1,
            "phoenix_in_situ": 1,
            "dry_non_icy_controls": n_dry,
            "direct_depth_measurements": int(np.sum(obs_data["obs_type"] == "direct")),
            "strict_interval_censored_clusters": int(np.sum(obs_data["obs_type"] == "interval")),
            "left_censored_icy_craters": int(np.sum(obs_data["obs_type"] == "left")),
            "presence_only_uncertain_diam": int(np.sum(obs_data["obs_type"] == "presence_only")),
            "right_censored_dry_controls": int(np.sum(obs_data["obs_type"] == "right")),
        },
        "features": PRIMARY_FEATURE_NAMES,
        "feature_scale_parity_arcadia_n15": scale_parity,
        "feature_standardization": {
            "mean": {fn: float(mu[i]) for i, fn in enumerate(PRIMARY_FEATURE_NAMES)},
            "std": {fn: float(sd[i]) for i, fn in enumerate(PRIMARY_FEATURE_NAMES)},
        },
        "model_formulation": {
            "model_id": PRIMARY_MODEL_ID,
            "formulation": fit_c["formulation"],
            "latent_occurrence_factor": "P_ice(x), not calibrated to natural terrain prevalence",
            "depth_stage": "log-normal ice-table depth conditional on ice occurrence",
            "dry_observation_likelihood": "P(no ice | x) + P(ice | x) P(D > d_cav | ice, x)",
            "dry_censoring": fit_c["dry_censoring"],
            "feature_names": list(PRIMARY_FEATURE_NAMES),
            "feature_or_hyperparameter_selection": "none by benchmark-label score; one fixed model and setting used across validation folds",
            "physical_sign_constraints_primary": False,
            "fixed_exposure_reference_depths_m": list(FIXED_EXPOSURE_REFERENCES_M),
            "case_control_probability_note": "Probabilities are conditional on the curated benchmark sampling frame and are not estimates of natural terrain prevalence.",
            "validation_note": "CV scores exposure at each held-out crater's observed d_cav. The 0.5 m and 1.0 m maps are scenarios and are not scored against labels observed at varying depths.",
        },
        "model_specification": {
            "model_id": PRIMARY_MODEL_ID,
            "fit_kwargs": fit_kwargs,
            "features": list(PRIMARY_FEATURE_NAMES),
            "selection_by_benchmark_score": False,
            "selection_provenance": (
                "Configuration fixed for this study; no dated pre-registration artifact is "
                "included in the repository."
            ),
        },
        "hyperparameters": {
            "formulation": fit_c["formulation"],
            "occurrence_l2_beta": float(fit_c["occurrence_l2"]),
            "l2_gamma": 8.0,
            "beta0_prior_mean": float(fit_c["theta_prior"][p]),
            "beta0_prior_sd": float(fit_c["beta0_prior_sd"]),
            "dry_censoring": fit_c["dry_censoring"],
            "tau_exc_crater_scaling": EXCAVATION_SCALING_TAU,
            "direct_tau_mode": "dundas_combined",
        },
        "model_parameters": {
            "occurrence_beta_standardized": {fn: float(beta_hat[i]) for i, fn in enumerate(PRIMARY_FEATURE_NAMES)},
            "occurrence_beta_se": {fn: float(beta_se[i]) for i, fn in enumerate(PRIMARY_FEATURE_NAMES)},
            "occurrence_beta_z": {fn: float(beta_z[i]) for i, fn in enumerate(PRIMARY_FEATURE_NAMES)},
            "occurrence_beta0": beta0_hat,
            "occurrence_beta0_se": beta0_se,
            "log_depth_gamma_standardized": {fn: float(gamma_hat[i]) for i, fn in enumerate(PRIMARY_FEATURE_NAMES)},
            "log_depth_gamma_se": {fn: float(gamma_se[i]) for i, fn in enumerate(PRIMARY_FEATURE_NAMES)},
            "log_depth_gamma0": gamma0_hat,
            "log_depth_gamma0_se": gamma0_se,
            "intrinsic_log_depth_sigma_D": sigD_hat,
            "log_sigma_D_se": log_sigD_se,
            "constrained_vs_unconstrained_max_param_diff": max_cu_diff,
            "optimizer_diagnostics": {
                "success": fit_c["success"],
                "status": fit_c["status"],
                "message": fit_c["message"],
                "nit": fit_c["nit"],
                "nfev": fit_c["nfev"],
                "max_grad_inf": fit_c["max_grad_inf"],
            },
            "constraint_activity": fit_c["constraint_status"],
            "laplace_hessian": {
                "min_eigenvalue": laplace["min_eigenvalue"],
                "max_eigenvalue": laplace["max_eigenvalue"],
                "condition_number": laplace["condition_number"],
                "condition_number_active_block": active_condition_number,
                "n_active_parameters": int(len(active_idx)),
                "n_structural_zero_parameters": int(len(fit_c["theta"]) - len(active_idx)),
                "strictly_positive_definite": laplace["strictly_positive_definite"],
            },
        },
        "metrics_PI_BIA": metrics,
        "timap_mask_sensitivity": timap_sens,
        "arcadia_16ppd_grid_summary": grid_stats,
        "external_validation_piqueux2019_arcadia": piqueux_summary,
        "top_landing_sites_arcadia": top_sites,
    }

    with open("data/processed/evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(output_metrics, f, indent=2)
    print("  Wrote: data/processed/evaluation_metrics.json")
    print("\n[5/5] Fixed-depth exposure model and validation products complete!\n")


if __name__ == "__main__":
    main()
