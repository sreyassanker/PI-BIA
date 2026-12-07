#!/usr/bin/env python3
"""
run_ablation_and_audit.py
=========================
Runs the PI-BIA verification, ablation, spatial cross-validation, and sensitivity analyses,
including an out-of-training comparison with the Piqueux et al. (2019) MCS grid.

Read-only on raw/source/ground-truth inputs; writes verified results exclusively to:
    data/processed/ablation_audit_results.json

Usage:
    python3 scripts/03_modeling/run_ablation_and_audit.py
"""

import glob
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    LeaveOneOut,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "03_modeling"))
import train_model as tm  # noqa: E402

OUT_JSON = os.path.join(REPO_ROOT, "data", "processed", "ablation_audit_results.json")


def subset_obs(obs_all: dict, idx: np.ndarray) -> dict:
    return {k: v[idx] for k, v in obs_all.items()}


def reg_metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    res = y_pred - y_true
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {
        "n": int(len(y_true)),
        "rmse_m": rmse,
        "rmse_cm": rmse * 100.0,
        "mae_m": mae,
        "mae_cm": mae * 100.0,
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else None,
        "bias_m": float(np.mean(res)),
        "max_abs_err_m": float(np.max(np.abs(res))),
    }


def _phoenix_leave_out_sensitivity(samples: List[dict], X_prim: np.ndarray, y: np.ndarray,
                                    obs_all: dict, feature_names: List[str],
                                    fit_kwargs: dict) -> dict:
    """Leave-Phoenix-out (n = 5) sensitivity: remove the Arctic trench anchor and refit.

    Returns a dict with the original metrics and the leave-one-out differences
    in R², RMSE, and MAE for the direct-depth LOOCV (n = 6 → n = 5).
    """
    from sklearn.metrics import r2_score

    # Identify Phoenix site (68.22°N, 0.05 m direct depth)
    phoenix_idx = None
    for i, s in enumerate(samples):
        if s["site_id"] == "Phoenix" and s["obs_type"] == "direct":
            phoenix_idx = i
            break
    if phoenix_idx is None:
        return {"error": "Phoenix direct site not found"}

    # Full-model direct-depth LOOCV metrics (n = 6)
    import train_model as tm
    direct_idx_all = np.where(obs_all["obs_type"] == "direct")[0]
    dir_depths = np.array([float(samples[i]["direct_depth"]) for i in direct_idx_all])
    base_pred, _, _ = tm.depth_loocv_predictions(
        X_prim, obs_all, feature_names, fit_kwargs=fit_kwargs
    )
    base_metrics = {
        "n": int(len(dir_depths)),
        "rmse_m": float(np.sqrt(np.mean((dir_depths - base_pred) ** 2))),
        "mae_m": float(np.mean(np.abs(dir_depths - base_pred))),
        "r2": float(r2_score(dir_depths, base_pred)) if len(dir_depths) > 1 else None,
    }

    # Leave-Phoenix-out: drop the Arctic trench anchor from the training set,
    # then run LOOCV over the five remaining direct-depth craters only.
    no_phoenix = np.array([i for i in range(len(samples)) if i != phoenix_idx])
    direct_idx_no = np.array([i for i in direct_idx_all if i != phoenix_idx])
    no_phoenix_depths = np.array([float(samples[i]["direct_depth"]) for i in direct_idx_no])
    loo_pred = np.zeros(len(direct_idx_no), dtype=np.float64)
    for k_i, di in enumerate(direct_idx_no):
        tr = np.array([j for j in no_phoenix if j != di])
        mf_tr = X_prim[tr].mean(axis=0)
        sf_tr = X_prim[tr].std(axis=0) + 1e-6
        obs_tr = {k: v[tr] for k, v in obs_all.items()}
        rf_tr = tm.fit_joint_censored_model(
            (X_prim[tr] - mf_tr) / sf_tr, obs_tr, feature_names, **fit_kwargs
        )
        pv = tm.predict_joint_with_uncertainty(
            (X_prim[di:di + 1] - mf_tr) / sf_tr, rf_tr, feature_names, sf_tr
        )
        loo_pred[k_i] = pv["d_med_m"][0]

    new_metrics = {
        "n": int(len(no_phoenix_depths)),
        "rmse_m": float(np.sqrt(np.mean((no_phoenix_depths - loo_pred) ** 2))),
        "mae_m": float(np.mean(np.abs(no_phoenix_depths - loo_pred))),
        "r2": float(r2_score(no_phoenix_depths, loo_pred)) if len(no_phoenix_depths) > 1 else None,
    }

    diff = {
        "dR2": float((new_metrics["r2"] or 0) - (base_metrics["r2"] or 0)),
        "dRMSE_m": float((new_metrics["rmse_m"] or 0) - (base_metrics["rmse_m"] or 0)),
        "dMAE_m": float((new_metrics["mae_m"] or 0) - (base_metrics["mae_m"] or 0)),
    }

    return {
        "n_full": base_metrics["n"],
        "n_phoenix_removed": new_metrics["n"],
        "full_metrics": base_metrics,
        "phoenix_removed_metrics": new_metrics,
        "differences": diff,
    }


def summarize_grid(arr: np.ndarray) -> dict:
    pcts = np.percentile(arr, [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100])
    return {
        "min": float(pcts[0]),
        "p01": float(pcts[1]),
        "p05": float(pcts[2]),
        "p10": float(pcts[3]),
        "p25": float(pcts[4]),
        "median": float(pcts[5]),
        "p75": float(pcts[6]),
        "p90": float(pcts[7]),
        "p95": float(pcts[8]),
        "p99": float(pcts[9]),
        "max": float(pcts[10]),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
    }


def run_ablation_suite(
    label: str,
    feature_names: List[str],
    samples: List[dict],
    feat_dict: Dict[str, np.ndarray],
    obs_all: dict,
    cube: dict,
    piqueux_pack: dict,
    n_repeats: int = 100,
    tau_exc: float = tm.EXCAVATION_SCALING_TAU,
    fit_kwargs: Optional[dict] = None,
) -> dict:
    """Evaluates a feature configuration across all CV schemes, spatial holdouts, depths, and Piqueux."""
    print(f"  Running ablation: {label} ({len(feature_names)} features)...")
    fit_kwargs = dict(fit_kwargs or {})
    X = np.column_stack([feat_dict[fn] for fn in feature_names])
    y = np.array([s["ice"] for s in samples], dtype=np.int64)
    n, p = X.shape

    d_cav_log = np.array([np.log(s["d_cav"]) if np.isfinite(s["d_cav"]) else np.nan for s in samples])
    crater_mask = np.isfinite(d_cav_log)
    dir_mask = np.array([s["obs_type"] == "direct" for s in samples])
    dir_depths = np.array([s["direct_depth"] for s in samples])[dir_mask]
    icy_b_mask = np.array([s["ice"] == 1 and np.isfinite(s["d_exc_icy"]) for s in samples])
    icy_b_vals = np.array([s["d_exc_icy"] if np.isfinite(s["d_exc_icy"]) else np.nan for s in samples])
    dry_b_mask = y == 0
    dry_b_vals = np.array([s["d_exc_nonicy"] if s["ice"] == 0 else np.nan for s in samples])
    in_arc = np.array([s["in_arcadia"] for s in samples])

    # 1. Full in-sample fit + sign-constrained sensitivity check
    mu0 = X.mean(axis=0)
    sd0 = X.std(axis=0) + 1e-6
    fit_in = tm.fit_joint_censored_model((X - mu0) / sd0, obs_all, feature_names, tau_exc=tau_exc, apply_constraints=False, **fit_kwargs)
    fit_constrained = tm.fit_joint_censored_model((X - mu0) / sd0, obs_all, feature_names, tau_exc=tau_exc, apply_constraints=True, **fit_kwargs)
    pred_in = tm.predict_joint_with_uncertainty((X - mu0) / sd0, fit_in, feature_names, sd0, d_cav_log=d_cav_log)

    # 2. 5-fold Stratified CV (seed=42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof5_det = np.full(n, np.nan)
    fold5_aucs, fold5_briers, fold5_counts = [], [], []
    for f_i, (tr, va) in enumerate(skf.split(X, y), 1):
        mf, sf = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-6
        rf = tm.fit_joint_censored_model((X[tr] - mf) / sf, subset_obs(obs_all, tr), feature_names, tau_exc=tau_exc, **fit_kwargs)
        pv = tm.predict_joint_with_uncertainty((X[va] - mf) / sf, rf, feature_names, sf, d_cav_log=d_cav_log[va])
        oof5_det[va] = pv["p_expose"]
        cm_v = crater_mask[va]
        fold5_aucs.append(float(roc_auc_score(y[va][cm_v], pv["p_expose"][cm_v])))
        fold5_briers.append(float(np.mean((pv["p_expose"][cm_v] - y[va][cm_v]) ** 2)))
        fold5_counts.append({
            "fold": f_i,
            "n_total": int(len(va)),
            "n_pos_total": int(np.sum(y[va] == 1)),
            "n_neg_total": int(np.sum(y[va] == 0)),
            "n_craters": int(np.sum(cm_v)),
            "n_pos_craters": int(np.sum(y[va][cm_v] == 1)),
            "n_neg_craters": int(np.sum(y[va][cm_v] == 0)),
        })

    # 3. 100-repeat 5-fold Stratified CV (500 folds)
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=42)
    rep_aucs_det, rep_briers_det, rep_lls_det = [], [], []
    buf_det = np.full(n, np.nan)
    for fidx, (tr, va) in enumerate(rskf.split(X, y)):
        mf, sf = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-6
        rf = tm.fit_joint_censored_model((X[tr] - mf) / sf, subset_obs(obs_all, tr), feature_names, tau_exc=tau_exc, **fit_kwargs)
        pv = tm.predict_joint_with_uncertainty((X[va] - mf) / sf, rf, feature_names, sf, d_cav_log=d_cav_log[va])
        buf_det[va] = pv["p_expose"]
        if (fidx + 1) % 5 == 0:
            m_det = tm.compute_binary_metrics(y[crater_mask], buf_det[crater_mask])
            rep_aucs_det.append(m_det["roc_auc"])
            rep_briers_det.append(m_det["brier"])
            rep_lls_det.append(m_det["log_loss"])
            buf_det = np.full(n, np.nan)

    # 4. LOOCV (N=109)
    loo = LeaveOneOut()
    loo_det = np.full(n, np.nan)
    for tr, va in loo.split(X):
        mf, sf = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-6
        rf = tm.fit_joint_censored_model((X[tr] - mf) / sf, subset_obs(obs_all, tr), feature_names, tau_exc=tau_exc, **fit_kwargs)
        pv = tm.predict_joint_with_uncertainty((X[va] - mf) / sf, rf, feature_names, sf, d_cav_log=d_cav_log[va])
        loo_det[va] = pv["p_expose"]

    # 5. Spatial Block CV (>= 5 deg and >= 10 deg geographic blocks)
    lats, lons = feat_dict["lat"], feat_dict["lon"]
    spatial_blocks = {}
    for b_label, dlat_b, dlon_b in [("blocks_5x10deg", 5.0, 10.0), ("blocks_10x20deg", 10.0, 20.0)]:
        blk_ids = (np.floor(lats / dlat_b).astype(int) * 1000) + np.floor(lons / dlon_b).astype(int)
        sb_det = np.full(n, np.nan)
        u_blks = np.unique(blk_ids)
        for bid in u_blks:
            va = np.where(blk_ids == bid)[0]
            tr = np.where(blk_ids != bid)[0]
            mf, sf = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-6
            rf = tm.fit_joint_censored_model((X[tr] - mf) / sf, subset_obs(obs_all, tr), feature_names, tau_exc=tau_exc, **fit_kwargs)
            pv = tm.predict_joint_with_uncertainty((X[va] - mf) / sf, rf, feature_names, sf, d_cav_log=d_cav_log[va])
            sb_det[va] = pv["p_expose"]
        blk_sizes = [int(np.sum(blk_ids == b)) for b in u_blks]
        single_cls = int(sum(1 for b in u_blks if len(np.unique(y[blk_ids == b])) < 2))
        cross_lt3 = []
        min_cross_deg = 999.0
        for ii in range(n):
            for jj in range(ii + 1, n):
                if blk_ids[ii] != blk_ids[jj]:
                    dg = tm.spherical_deg_distance(float(lats[ii]), float(lons[ii]), float(lats[jj]), float(lons[jj]))
                    if dg < min_cross_deg:
                        min_cross_deg = dg
                    if dg < 3.0:
                        cross_lt3.append(round(dg, 2))
        sb_det_metrics = tm.compute_binary_metrics(y[crater_mask], sb_det[crater_mask])
        spatial_blocks[b_label] = {
            "n_blocks": int(len(u_blks)),
            "single_class_blocks": single_cls,
            "block_size_min_med_max": [min(blk_sizes), float(np.median(blk_sizes)), max(blk_sizes)],
            "min_cross_block_dist_deg": round(float(min_cross_deg), 3),
            "cross_boundary_pairs_lt_3deg": len(cross_lt3),
            "buffer_deg": 0.0,
            "leakage_note": (
                "Unbuffered leave-one-block-out CV: the held-out block is excluded, but training "
                "sites immediately across the block boundary are retained. Because the GRS neutron "
                "footprint is ~300-600 km (~5-10 deg on Mars), this estimate is spatially optimistic. Use "
                "primary_model_spatial_cv_buffered for the 5-degree buffer-based estimate (a weak stress test, not leakage-free transfer)."
            ),
            "crater_exposure_at_observed_d_cav": sb_det_metrics,
        }

    # 6. Leave-Arcadia-Out (15 sites inside 37-50N, 180-205E)
    tr_a, te_a = np.where(~in_arc)[0], np.where(in_arc)[0]
    ma, sa = X[tr_a].mean(axis=0), X[tr_a].std(axis=0) + 1e-6
    ra = tm.fit_joint_censored_model((X[tr_a] - ma) / sa, subset_obs(obs_all, tr_a), feature_names, tau_exc=tau_exc, **fit_kwargs)
    pva = tm.predict_joint_with_uncertainty((X[te_a] - ma) / sa, ra, feature_names, sa, d_cav_log=d_cav_log[te_a])

    # 7. Leave-One-Province-Out (verified USGS quadrangles MC-01..MC-07)
    regs = np.array([s["region"] for s in samples])
    lopo_det = np.full(n, np.nan)
    lopo_per_prov = {}
    for reg in np.unique(regs):
        va = np.where(regs == reg)[0]
        tr = np.where(regs != reg)[0]
        mr, sr = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-6
        rr = tm.fit_joint_censored_model((X[tr] - mr) / sr, subset_obs(obs_all, tr), feature_names, tau_exc=tau_exc, **fit_kwargs)
        pvr = tm.predict_joint_with_uncertainty((X[va] - mr) / sr, rr, feature_names, sr, d_cav_log=d_cav_log[va])
        lopo_det[va] = pvr["p_expose"]
        cm_r = crater_mask[va]
        lopo_per_prov[str(reg)] = {
            "n_total": int(len(va)),
            "n_ice": int(y[va].sum()),
            "n_dry": int((1 - y[va]).sum()),
            "crater_exposure_at_observed_d_cav": tm.compute_binary_metrics(y[va][cm_r], pvr["p_expose"][cm_r]) if np.any(cm_r) else None,
        }

    # 8. Direct depth LOOCV (n=6)
    dir_idxs = np.where(dir_mask)[0]
    dir_loo = np.zeros(len(dir_idxs))
    for k_i, di in enumerate(dir_idxs):
        tr = np.array([k for k in range(n) if k != di])
        mf, sf = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-6
        rf = tm.fit_joint_censored_model((X[tr] - mf) / sf, subset_obs(obs_all, tr), feature_names, tau_exc=tau_exc, **fit_kwargs)
        pv = tm.predict_joint_with_uncertainty((X[di : di + 1] - mf) / sf, rf, feature_names, sf)
        dir_loo[k_i] = pv["d_med_m"][0]

    # 9. External Piqueux 2019 check on Arcadia 16 ppd cube
    lat_g_16, lon_g_16 = np.meshgrid(cube["lats_16"], cube["lons_16"], indexing="ij")
    log_slp64_blk16 = np.log1p(cube["slope"].astype(np.float64)).reshape(208, 4, 400, 4).mean(axis=(1, 3))
    cube_map = {
        "lat": lat_g_16,
        "lon": lon_g_16,
        "elev_16": cube["elev_16"].astype(np.float64),
        "log_slope_64_blk16": log_slp64_blk16,
        "log_slope_16": np.log1p(cube["slope_16"].astype(np.float64)),
        "cepi": cube["grs_cepi_16"].astype(np.float64),
        "tes_ti_night": cube["tes_ti_night_16"].astype(np.float64),
        "tes_ti_diff": cube["tes_ti_diff_16"].astype(np.float64),
        "tes_albedo": cube["tes_albedo_16"].astype(np.float64),
        "tes_tmean": cube["tes_tmean_16"].astype(np.float64),
    }
    Xg = np.stack([cube_map[fn].ravel() for fn in feature_names], axis=1)
    pg_out = tm.predict_joint_with_uncertainty((Xg - mu0) / sd0, fit_in, feature_names, sd0)
    d_med_16 = pg_out["d_med_m"].reshape(208, 400)
    d_2ppd = d_med_16.reshape(26, 8, 50, 8).mean(axis=(1, 3))
    v_pq = piqueux_pack["valid"]
    arc_dm = piqueux_pack["arc_dm"]
    r_pq, _ = pearsonr(d_2ppd[v_pq], arc_dm[v_pq])
    rho_pq, _ = spearmanr(d_2ppd[v_pq], arc_dm[v_pq])

    return {
        "label": label,
        "features": feature_names,
        "tau_exc": tau_exc,
        "parameters": {
            "beta": {fn: float(fit_in["theta"][i]) for i, fn in enumerate(feature_names)},
            "beta0": float(fit_in["theta"][p]),
            "gamma": {fn: float(fit_in["theta"][p + 1 + i]) for i, fn in enumerate(feature_names)},
            "gamma0": float(fit_in["theta"][2 * p + 1]),
            "sigma_D_log": float(np.exp(fit_in["theta"][2 * p + 2])),
            "primary_vs_sign_constrained_max_diff": float(np.max(np.abs(fit_in["theta"] - fit_constrained["theta"]))),
            "constraint_activity": fit_in["constraint_status"],
        },
        "in_sample": {
            "crater_exposure_at_observed_d_cav": tm.compute_binary_metrics(y[crater_mask], pred_in["p_expose"][crater_mask]),
            "direct_depth_n6": reg_metrics_dict(dir_depths, pred_in["d_med_m"][dir_mask]),
            "icy_upper_bound_violation_rate": float(np.mean(pred_in["d_med_m"][icy_b_mask] > icy_b_vals[icy_b_mask])),
            "dry_lower_bound_violation_rate": float(np.mean(pred_in["d_med_m"][dry_b_mask] < dry_b_vals[dry_b_mask])),
        },
        "cv_5fold_seed42": {
            "fold_mean_auc_det": float(np.mean(fold5_aucs)),
            "fold_std_auc_det": float(np.std(fold5_aucs)),
            "fold_mean_brier_det": float(np.mean(fold5_briers)),
            "per_fold_counts": fold5_counts,
            "pooled_crater_exposure_at_observed_d_cav": tm.compute_binary_metrics(y[crater_mask], oof5_det[crater_mask]),
        },
        f"cv_5fold_{n_repeats}repeats": {
            "n_repeats": n_repeats,
            "crater_exposure_auc_mean": float(np.mean(rep_aucs_det)),
            "crater_exposure_auc_std": float(np.std(rep_aucs_det)),
            "crater_exposure_brier_mean": float(np.mean(rep_briers_det)),
            "crater_exposure_brier_std": float(np.std(rep_briers_det)),
            "crater_exposure_logloss_mean": float(np.mean(rep_lls_det)),
            "crater_exposure_logloss_std": float(np.std(rep_lls_det)),
        },
        "loocv": {
            "crater_exposure_at_observed_d_cav": tm.compute_binary_metrics(y[crater_mask], loo_det[crater_mask]),
        },
        "direct_depth_loocv_n6": reg_metrics_dict(dir_depths, dir_loo),
        "spatial_block_cv": spatial_blocks,
        "leave_arcadia_out_n15": {
            "crater_exposure_at_observed_d_cav": tm.compute_binary_metrics(y[te_a], pva["p_expose"]),
        },
        "leave_one_province_out": {
            "pooled_crater_exposure_at_observed_d_cav": tm.compute_binary_metrics(y[crater_mask], lopo_det[crater_mask]),
            "per_province": lopo_per_prov,
        },
        # Depth ranges for the 6 direct measurement sites, extracted from the
        "piqueux_2019_arcadia_n1068": {
            "pearson_r": float(r_pq),
            "spearman_rho": float(rho_pq),
            "rmse_m": float(np.sqrt(np.mean((d_2ppd[v_pq] - arc_dm[v_pq]) ** 2))),
            "mae_m": float(np.mean(np.abs(d_2ppd[v_pq] - arc_dm[v_pq]))),
            "bias_m": float(np.mean(d_2ppd[v_pq] - arc_dm[v_pq])),
        },
    }


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    print("Running full PI-BIA ablation, spatial CV, sensitivity, and out-of-training comparison suite...")

    samples = tm.load_ground_truth_catalog()
    # Extract multimodal features in a child process so the large MOLA/TIMAP
    # rasters and interpolators are fully released before the long-running
    # audits (which otherwise exhaust memory on 8 GB machines).
    import pickle
    import subprocess
    import tempfile
    _fd, _tmp = tempfile.mkstemp(suffix=".pkl")
    os.close(_fd)
    os.remove(_tmp)
    _code = (
        "import os, sys, pickle\n"
        "os.chdir(%r)\n"
        "sys.path.insert(0, %r)\n"
        "import train_model as tm\n"
        "samples = tm.load_ground_truth_catalog()\n"
        "feat_dict = tm.extract_global_multimodal_features(samples)\n"
        "with open(%r, 'wb') as _f:\n"
        "    pickle.dump(feat_dict, _f)\n"
    ) % (REPO_ROOT, os.path.join(REPO_ROOT, "scripts", "03_modeling"), _tmp)
    subprocess.run([sys.executable, "-c", _code], check=True)
    with open(_tmp, "rb") as _f:
        feat_dict = pickle.load(_f)
    os.remove(_tmp)
    obs_all = tm.prepare_observation_arrays(samples)
    cube = np.load("data/processed/cubes/arcadia_planitia_multimodal_cube.npz")
    inv = np.load("data/processed/arcadia_inversion_results.npz", allow_pickle=True)
    with open("data/processed/evaluation_metrics.json", encoding="utf-8") as f:
        eval_json = json.load(f)

    # Use the fixed model written by train_model.py. No outcome-based
    # feature or hyperparameter selection is performed.
    model_spec = eval_json.get("model_specification") or {}
    primary_fit_kwargs = model_spec.get("fit_kwargs")
    if not primary_fit_kwargs:
        raise KeyError(
            "evaluation_metrics.json has no model_specification.fit_kwargs; "
            "rerun scripts/03_modeling/train_model.py before the audit."
        )
    primary_fit_kwargs = dict(primary_fit_kwargs)
    primary_model_id = model_spec.get("model_id", tm.PRIMARY_MODEL_ID)

    # Load Piqueux et al. (2019) external grid
    lat_p = np.loadtxt("data/raw/piqueux2019/Lat.ascii")
    lon_p = np.loadtxt("data/raw/piqueux2019/Lon.ascii")
    dm_p = np.loadtxt("data/raw/piqueux2019/d_m.ascii")
    ti_p = np.loadtxt("data/raw/piqueux2019/TI_SI.ascii")
    arc_lat_m = (lat_p >= 37.0) & (lat_p <= 50.0)
    arc_lon_m = (lon_p >= 180.0) & (lon_p <= 205.0)
    arc_dm = dm_p[np.ix_(arc_lat_m, arc_lon_m)]
    piqueux_pack = {"arc_dm": arc_dm, "valid": arc_dm != -32768.0}

    y = np.array([s["ice"] for s in samples], dtype=np.int64)
    n = len(samples)
    # Reuse one deterministic five-fold split definition for all fixed-model
    # sensitivity checks. Feature scaling and model fitting remain fold-local.
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    d_cav_log = np.array([np.log(s["d_cav"]) if np.isfinite(s["d_cav"]) else np.nan for s in samples])
    crater_mask = np.isfinite(d_cav_log)
    dir_mask = np.array([s["obs_type"] == "direct" for s in samples])
    dir_depths = np.array([s["direct_depth"] for s in samples])[dir_mask]
    in_arc = np.array([s["in_arcadia"] for s in samples])

    # =========================================================================
    # PART A: Exact Reproducibility Check vs train_model.py Artifacts
    # =========================================================================
    print("[1/4] Verifying reproducibility against arcadia_inversion_results.npz & evaluation_metrics.json...")
    X_prim = np.column_stack([feat_dict[fn] for fn in tm.PRIMARY_FEATURE_NAMES])
    mu_p, sd_p = X_prim.mean(axis=0), X_prim.std(axis=0) + 1e-6
    fit_p = tm.fit_joint_censored_model((X_prim - mu_p) / sd_p, obs_all, tm.PRIMARY_FEATURE_NAMES, **primary_fit_kwargs)
    lap_p = tm.compute_laplace_covariance(fit_p)

    # Recompute regional grids
    elev_16 = cube["elev_16"].astype(np.float64)
    slope_16 = cube["slope_16"].astype(np.float64)
    cepi_16 = cube["grs_cepi_16"].astype(np.float64)
    sepi_16 = cube["grs_sepi_16"].astype(np.float64)
    ti_n_16 = cube["tes_ti_night_16"].astype(np.float64)
    ti_df_16 = cube["tes_ti_diff_16"].astype(np.float64)
    alb_16 = cube["tes_albedo_16"].astype(np.float64)
    tm_16 = cube["tes_tmean_16"].astype(np.float64)
    log_slp64_blk = np.log1p(cube["slope"].astype(np.float64)).reshape(208, 4, 400, 4).mean(axis=(1, 3))
    cube_features = {
        "elev_16": elev_16,
        "log_slope_64_blk16": log_slp64_blk,
        "cepi": cepi_16,
        "tes_ti_night": ti_n_16,
        "tes_ti_diff": ti_df_16,
        "tes_albedo": alb_16,
        "tes_tmean": tm_16,
    }
    Xg = (np.stack([cube_features[fn].ravel() for fn in tm.PRIMARY_FEATURE_NAMES], axis=1) - mu_p) / sd_p
    pred_g = tm.predict_joint_with_uncertainty(
        Xg, fit_p, tm.PRIMARY_FEATURE_NAMES, sd_p, sepi_vals=sepi_16.ravel(),
        cov_laplace=lap_p["cov_laplace"], d_refs_m=tm.FIXED_EXPOSURE_REFERENCES_M,
    )
    latent_p_ice = pred_g["p_ice"].reshape(208, 400).copy()
    latent_p_ice_sigma = pred_g["sigma_prob"].reshape(208, 400).copy()
    P2 = pred_g["p_expose_at_ref_m"][0.5].reshape(208, 400).copy()
    Up2 = pred_g["sigma_p_expose_at_ref_m"][0.5].reshape(208, 400).copy()
    D2 = pred_g["d_med_m"].reshape(208, 400).copy()
    Ud2 = pred_g["sigma_d_pred_m"].reshape(208, 400).copy()
    P_lcb95 = pred_g["p_expose_at_ref_m_p05"][0.5].reshape(208, 400).copy()
    rai2 = np.clip(
        P_lcb95
        * np.clip(1.0 - slope_16 / 10.0, 0.0, 1.0)
        * np.clip((-elev_16 - 1500.0) / 2500.0, 0.0, 1.0),
        0.0, 1.0
    )

    repro_diffs = {
        "latent_occurrence_probability_max_abs_diff": float(np.max(np.abs(latent_p_ice - inv["ice_probability"]))),
        "latent_occurrence_sigma_max_abs_diff": float(np.max(np.abs(latent_p_ice_sigma - inv["ice_probability_unc"]))),
        "exposure_probability_0p5m_max_abs_diff": float(np.max(np.abs(P2 - inv["exposure_probability_at_0p5m"]))),
        "exposure_probability_sigma_0p5m_max_abs_diff": float(np.max(np.abs(Up2 - inv["exposure_probability_sigma_at_0p5m"]))),
        "ice_table_depth_m_max_abs_diff": float(np.max(np.abs(D2 - inv["ice_table_depth_m"]))),
        "ice_table_depth_unc_max_abs_diff": float(np.max(np.abs(Ud2 - inv["ice_table_depth_unc"]))),
        "RAI_max_abs_diff": float(np.max(np.abs(rai2 - inv["RAI"]))),
        "json_beta_max_diff": float(max(
            abs(fit_p["theta"][i] - eval_json["model_parameters"]["occurrence_beta_standardized"][fn])
            for i, fn in enumerate(tm.PRIMARY_FEATURE_NAMES)
        )),
        "json_gamma_max_diff": float(max(
            abs(fit_p["theta"][fit_p["p"] + 1 + i] - eval_json["model_parameters"]["log_depth_gamma_standardized"][fn])
            for i, fn in enumerate(tm.PRIMARY_FEATURE_NAMES)
        )),
    }
    del latent_p_ice_sigma, P_lcb95
    import gc
    gc.collect()


    # =========================================================================
    # PART B: Full Feature & Model Ablation Suite (100-Repeat CV, Spatial CV, LOPO, Piqueux)
    # =========================================================================
    print("[2/4] Running feature & physical-modality ablations (with 100-repeat 5-fold CV & Spatial Block CV)...")
    ablation_configs = [
        ("Primary_Phys64", tm.PRIMARY_FEATURE_NAMES),
        ("Phys64_Plus_Lat", ["lat"] + tm.PRIMARY_FEATURE_NAMES),
        ("Phys64_Plus_Lon", ["lon"] + tm.PRIMARY_FEATURE_NAMES),
        ("Phys64_Plus_LatLon", ["lat", "lon"] + tm.PRIMARY_FEATURE_NAMES),
        ("Latitude_Only", ["lat"]),
        ("Phys16_ScaleMatched", ["elev_16", "log_slope_16", "cepi", "tes_ti_night", "tes_ti_diff", "tes_albedo", "tes_tmean"]),
        ("MOLA64_GRS_Only", ["elev_16", "log_slope_64_blk16", "cepi"]),
        ("Thermophysical_Only", ["tes_ti_night", "tes_ti_diff", "tes_albedo", "tes_tmean"]),
        ("Nuclear_Only", ["cepi"]),
        ("Topography_Only", ["elev_16", "log_slope_64_blk16"]),
    ]
    # All model variants use the same joint censored likelihood and fixed penalties.
    ablation_fit_kwargs = dict(primary_fit_kwargs)
    ablations = {}
    for key, fns in ablation_configs:
        kw = primary_fit_kwargs if key == "Primary_Phys64" else ablation_fit_kwargs
        ablations[key] = run_ablation_suite(
            key, fns, samples, feat_dict, obs_all, cube, piqueux_pack, n_repeats=100,
            tau_exc=tm.EXCAVATION_SCALING_TAU, fit_kwargs=kw,
        )
        import gc
        gc.collect()


    # =========================================================================
    # PART C: Sensitivity Checks
    # =========================================================================
    print("[3/4] Running fixed-model sensitivity checks (excavation scatter, anchors, and uncertainty)...")
    # C2. Exact-bound sensitivity (tau_exc = 0.00)
    tau0_suite = run_ablation_suite(
        "Primary_Phys64_tau0", tm.PRIMARY_FEATURE_NAMES, samples, feat_dict, obs_all, cube, piqueux_pack,
        n_repeats=20, tau_exc=0.0, fit_kwargs=primary_fit_kwargs,
    )

    # C3. Site 6 (Yes (CTX)) exclusion sensitivity
    no_s6_idx = np.array([i for i, s in enumerate(samples) if s["site_id"] != "Site 6"])
    X_ns6 = X_prim[no_s6_idx]
    m_ns6, s_ns6 = X_ns6.mean(axis=0), X_ns6.std(axis=0) + 1e-6
    fit_ns6 = tm.fit_joint_censored_model((X_ns6 - m_ns6) / s_ns6, subset_obs(obs_all, no_s6_idx), tm.PRIMARY_FEATURE_NAMES, **primary_fit_kwargs)
    oof_ns6_det = np.full(len(no_s6_idx), np.nan)
    y_ns6 = y[no_s6_idx]
    dc_ns6 = d_cav_log[no_s6_idx]
    cm_ns6 = np.isfinite(dc_ns6)
    obs_ns6 = subset_obs(obs_all, no_s6_idx)
    for tr, va in skf.split(X_ns6, y_ns6):
        mf, sf = X_ns6[tr].mean(axis=0), X_ns6[tr].std(axis=0) + 1e-6
        rf = tm.fit_joint_censored_model((X_ns6[tr] - mf) / sf, subset_obs(obs_ns6, tr), tm.PRIMARY_FEATURE_NAMES, **primary_fit_kwargs)
        pv = tm.predict_joint_with_uncertainty((X_ns6[va] - mf) / sf, rf, tm.PRIMARY_FEATURE_NAMES, sf, d_cav_log=dc_ns6[va])
        oof_ns6_det[va] = pv["p_expose"]
    site6_sensitivity = {
        "n_without_site6": int(len(no_s6_idx)),
        "max_param_abs_diff_vs_full": float(np.max(np.abs(fit_ns6["theta"] - fit_p["theta"]))),
        "cv5_crater_exposure_at_observed_d_cav": tm.compute_binary_metrics(y_ns6[cm_ns6], oof_ns6_det[cm_ns6]),
    }

    # C4. Inverted co-located cluster sensitivity (Sites 17, 23, 33 as presence_only vs left_censored)
    obs_inv_pres = tm.prepare_observation_arrays(samples, inverted_cluster_mode="presence_only")
    fit_inv_pres = tm.fit_joint_censored_model((X_prim - mu_p) / sd_p, obs_inv_pres, tm.PRIMARY_FEATURE_NAMES, **primary_fit_kwargs)
    oof_ip_det = np.full(n, np.nan)
    for tr, va in skf.split(X_prim, y):
        mf, sf = X_prim[tr].mean(axis=0), X_prim[tr].std(axis=0) + 1e-6
        rf = tm.fit_joint_censored_model((X_prim[tr] - mf) / sf, subset_obs(obs_inv_pres, tr), tm.PRIMARY_FEATURE_NAMES, **primary_fit_kwargs)
        pv = tm.predict_joint_with_uncertainty((X_prim[va] - mf) / sf, rf, tm.PRIMARY_FEATURE_NAMES, sf, d_cav_log=d_cav_log[va])
        oof_ip_det[va] = pv["p_expose"]
    inverted_cluster_sensitivity = {
        "max_param_abs_diff_vs_left_censored": float(np.max(np.abs(fit_inv_pres["theta"] - fit_p["theta"]))),
        "cv5_crater_exposure_at_observed_d_cav": tm.compute_binary_metrics(y[crater_mask], oof_ip_det[crater_mask]),
    }

    # C5. Direct measurement interval likelihood sensitivity vs Gaussian
    fit_dir_int = tm.fit_joint_censored_model((X_prim - mu_p) / sd_p, obs_all, tm.PRIMARY_FEATURE_NAMES, direct_mode="interval", **primary_fit_kwargs)
    direct_mode_sensitivity = {
        "max_param_abs_diff_vs_gaussian": float(np.max(np.abs(fit_dir_int["theta"] - fit_p["theta"]))),
        "sigma_D_interval_mode": float(np.exp(fit_dir_int["theta"][-1])),
    }

    # C6. Arcadia-only internal CV (n=15) & Outside-Arcadia vs Arcadia subsets
    X_arc, y_arc, dc_arc = X_prim[in_arc], y[in_arc], d_cav_log[in_arc]
    obs_arc = subset_obs(obs_all, np.where(in_arc)[0])
    loo_arc_det = np.zeros(len(y_arc))
    for tr, va in LeaveOneOut().split(X_arc):
        mf, sf = X_arc[tr].mean(axis=0), X_arc[tr].std(axis=0) + 1e-6
        rf = tm.fit_joint_censored_model((X_arc[tr] - mf) / sf, subset_obs(obs_arc, tr), tm.PRIMARY_FEATURE_NAMES, **primary_fit_kwargs)
        pv = tm.predict_joint_with_uncertainty((X_arc[va] - mf) / sf, rf, tm.PRIMARY_FEATURE_NAMES, sf, d_cav_log=dc_arc[va])
        loo_arc_det[va] = pv["p_expose"]

    # C7. Excavation scaling scatter tau_exc sweep {0.00, 0.15, 0.30, 0.45, 0.60}
    tau_exc_sweep = []
    dir_idxs_all = np.where(dir_mask)[0]
    for te_val in [0.00, 0.15, 0.30, 0.45, 0.60]:
        f_te = tm.fit_joint_censored_model((X_prim - mu_p) / sd_p, obs_all, tm.PRIMARY_FEATURE_NAMES, tau_exc=te_val, **primary_fit_kwargs)
        oof_te = np.full(n, np.nan)
        for tr, va in skf.split(X_prim, y):
            mf, sf = X_prim[tr].mean(axis=0), X_prim[tr].std(axis=0) + 1e-6
            rf = tm.fit_joint_censored_model((X_prim[tr] - mf) / sf, subset_obs(obs_all, tr), tm.PRIMARY_FEATURE_NAMES, tau_exc=te_val, **primary_fit_kwargs)
            pv = tm.predict_joint_with_uncertainty((X_prim[va] - mf) / sf, rf, tm.PRIMARY_FEATURE_NAMES, sf, d_cav_log=d_cav_log[va])
            oof_te[va] = pv["p_expose"]
        dir_loo_te = np.zeros(len(dir_idxs_all))
        for k_i, di in enumerate(dir_idxs_all):
            tr = np.array([k for k in range(n) if k != di])
            mf, sf = X_prim[tr].mean(axis=0), X_prim[tr].std(axis=0) + 1e-6
            rf = tm.fit_joint_censored_model((X_prim[tr] - mf) / sf, subset_obs(obs_all, tr), tm.PRIMARY_FEATURE_NAMES, tau_exc=te_val, **primary_fit_kwargs)
            dir_loo_te[k_i] = tm.predict_joint_with_uncertainty((X_prim[di : di + 1] - mf) / sf, rf, tm.PRIMARY_FEATURE_NAMES, sf)["d_med_m"][0]
        m_te = tm.compute_binary_metrics(y[crater_mask], oof_te[crater_mask])
        tau_exc_sweep.append({
            "tau_exc": te_val,
            "sigma_D_log": float(np.exp(f_te["theta"][-1])),
            "cv5_roc_auc": m_te["roc_auc"],
            "cv5_log_loss": m_te["log_loss"],
            "cv5_brier": m_te["brier"],
            "direct_depth_loocv_rmse_m": float(np.sqrt(mean_squared_error(dir_depths, dir_loo_te))),
        })

    # C8. Direct measurement error treatment sensitivity (range_only vs dundas_combined vs floor_30pct)
    direct_tau_sens = {}
    for dmode in ["range_only", "dundas_combined", "floor_30pct"]:
        o_dm = tm.prepare_observation_arrays(samples, direct_tau_mode=dmode)
        f_dm = tm.fit_joint_censored_model((X_prim - mu_p) / sd_p, o_dm, tm.PRIMARY_FEATURE_NAMES, **primary_fit_kwargs)
        oof_dm = np.full(n, np.nan)
        for tr, va in skf.split(X_prim, y):
            mf, sf = X_prim[tr].mean(axis=0), X_prim[tr].std(axis=0) + 1e-6
            rf = tm.fit_joint_censored_model((X_prim[tr] - mf) / sf, subset_obs(o_dm, tr), tm.PRIMARY_FEATURE_NAMES, **primary_fit_kwargs)
            oof_dm[va] = tm.predict_joint_with_uncertainty((X_prim[va] - mf) / sf, rf, tm.PRIMARY_FEATURE_NAMES, sf, d_cav_log=d_cav_log[va])["p_expose"]
        dir_dm = np.zeros(len(dir_idxs_all))
        for k_i, di in enumerate(dir_idxs_all):
            tr = np.array([k for k in range(n) if k != di])
            mf, sf = X_prim[tr].mean(axis=0), X_prim[tr].std(axis=0) + 1e-6
            rf = tm.fit_joint_censored_model((X_prim[tr] - mf) / sf, subset_obs(o_dm, tr), tm.PRIMARY_FEATURE_NAMES, **primary_fit_kwargs)
            dir_dm[k_i] = tm.predict_joint_with_uncertainty((X_prim[di : di + 1] - mf) / sf, rf, tm.PRIMARY_FEATURE_NAMES, sf)["d_med_m"][0]
        direct_tau_sens[dmode] = {
            "sigma_D_log": float(np.exp(f_dm["theta"][-1])),
            "max_param_abs_diff_vs_primary": float(np.max(np.abs(f_dm["theta"] - fit_p["theta"]))),
            "cv5_roc_auc": tm.compute_binary_metrics(y[crater_mask], oof_dm[crater_mask])["roc_auc"],
            "direct_depth_loocv_rmse_m": float(np.sqrt(mean_squared_error(dir_depths, dir_dm))),
        }

    # C9. GRS neutron stack weighting (NEPI/SEPI^2 vs 1/SEPI^2) & uncertainty (sem_stack vs sepi_stack)
    grs_files = sorted(glob.glob("data/raw/odyssey_grs/summer_yr01_yr11/and_*.dat"))
    cepi_arr, nepi_arr, sepi_arr = [], [], []
    for fp in grs_files:
        arr = np.fromfile(fp, dtype=">f4").reshape((2592, 11))
        cepi_arr.append(arr[:, 5].reshape((36, 72)))
        nepi_arr.append(arr[:, 6].reshape((36, 72)))
        sepi_arr.append(arr[:, 7].reshape((36, 72)))
    cepi_s = np.stack(cepi_arr, axis=0).astype(np.float64)
    nepi_s = np.stack(nepi_arr, axis=0).astype(np.float64)
    sepi_s = np.stack(sepi_arr, axis=0).astype(np.float64)
    v_grs = np.isfinite(cepi_s) & np.isfinite(sepi_s) & np.isfinite(nepi_s) & (cepi_s > 0) & (sepi_s > 0) & (nepi_s >= 5.0)
    sv_grs = np.where(v_grs, sepi_s ** 2, 1.0)
    w_nepi = np.where(v_grs, nepi_s / sv_grs, 0.0)
    ws_nepi = np.sum(w_nepi, axis=0)
    cepi_nepi_grid = np.where(ws_nepi > 0, np.sum(w_nepi * np.where(v_grs, cepi_s, 0.0), axis=0) / np.where(ws_nepi > 0, ws_nepi, 1.0), np.nan)
    grs_npz = np.load("data/processed/cubes/grs_ns_summer_stack_yr01_yr11.npz")
    lats_g_asc = grs_npz["lats"][::-1] if grs_npz["lats"][0] > grs_npz["lats"][-1] else grs_npz["lats"]
    cnepi_asc = cepi_nepi_grid[::-1] if grs_npz["lats"][0] > grs_npz["lats"][-1] else cepi_nepi_grid
    sem_asc = grs_npz["sem_stack"][::-1] if grs_npz["lats"][0] > grs_npz["lats"][-1] else grs_npz["sem_stack"]
    rgi_cnepi = tm.build_periodic_interpolator(lats_g_asc, grs_npz["lons"], cnepi_asc)
    rgi_sem = tm.build_periodic_interpolator(lats_g_asc, grs_npz["lons"], sem_asc)
    pts_sites = np.array([[s["lat"], s["lon"]] for s in samples])
    cnepi_sites = np.array([float(rgi_cnepi(p[None, :])[0]) for p in pts_sites])
    fd_nepi = dict(feat_dict)
    fd_nepi["cepi"] = cnepi_sites
    X_nepi = np.column_stack([fd_nepi[fn] for fn in tm.PRIMARY_FEATURE_NAMES])
    mn, sn = X_nepi.mean(axis=0), X_nepi.std(axis=0) + 1e-6
    f_nepi = tm.fit_joint_censored_model((X_nepi - mn) / sn, obs_all, tm.PRIMARY_FEATURE_NAMES, **primary_fit_kwargs)
    lap_nepi = tm.compute_laplace_covariance(f_nepi)
    la16, lo16 = np.meshgrid(cube["lats_16"], cube["lons_16"], indexing="ij")
    pts_16 = np.column_stack([la16.ravel(), lo16.ravel()])
    cnepi_16 = rgi_cnepi(pts_16).reshape(208, 400)
    sem_16 = rgi_sem(pts_16).reshape(208, 400)
    Xg_nepi = (np.stack([elev_16.ravel(), log_slp64_blk.ravel(), cnepi_16.ravel(), ti_n_16.ravel(), ti_df_16.ravel(), alb_16.ravel(), tm_16.ravel()], axis=1) - mn) / sn
    pred_sem = tm.predict_joint_with_uncertainty(
        Xg_nepi, f_nepi, tm.PRIMARY_FEATURE_NAMES, sn, sepi_vals=sem_16.ravel(),
        cov_laplace=lap_nepi["cov_laplace"], d_refs_m=tm.FIXED_EXPOSURE_REFERENCES_M,
    )
    P_sem = pred_sem["p_expose_at_ref_m"][0.5].reshape(208, 400)
    Up_sem = pred_sem["sigma_p_expose_at_ref_m"][0.5].reshape(208, 400)
    P_sem_p05 = pred_sem["p_expose_at_ref_m_p05"][0.5].reshape(208, 400)
    D_sem = pred_sem["d_med_m"].reshape(208, 400)
    Ud_sem = pred_sem["sigma_d_pred_m"].reshape(208, 400)
    rai_sem = np.clip(P_sem_p05 * np.clip(1.0 - slope_16 / 10.0, 0.0, 1.0) * np.clip((-elev_16 - 1500.0) / 2500.0, 0.0, 1.0), 0.0, 1.0)
    int_m_16 = (elev_16 <= -3000.0) & (slope_16 <= 2.0) & (inv["slope_64_max_16"] <= 3.0) & cube["themis_valid_16"] & (la16 >= 37.25) & (la16 <= 49.75) & (lo16 >= 180.25) & (lo16 <= 204.75)
    top5_sem = []
    for idx_s in np.argsort(np.where(int_m_16, rai_sem, -1.0).ravel())[::-1]:
        rr, cc = divmod(int(idx_s), 400)
        if not int_m_16[rr, cc]:
            break
        la_s, lo_s = float(cube["lats_16"][rr]), float(cube["lons_16"][cc])
        if all(tm.spherical_deg_distance(t[0], t[1], la_s, lo_s) >= 2.5 for t in top5_sem):
            top5_sem.append((round(la_s, 3), round(lo_s, 3)))
            if len(top5_sem) == 5:
                break
    top5_prim = [(s["lat"], s["lon"]) for s in eval_json["top_landing_sites_arcadia"]]
    grs_stack_sens = {
        "site_cepi_pearson_r": float(np.corrcoef(feat_dict["cepi"], cnepi_sites)[0, 1]),
        "site_cepi_max_abs_diff_cps": float(np.max(np.abs(feat_dict["cepi"] - cnepi_sites))),
        "max_param_abs_diff_vs_primary": float(np.max(np.abs(f_nepi["theta"] - fit_p["theta"]))),
        "arcadia_median_sepi_cps": float(np.median(sepi_16)),
        "arcadia_median_sem_cps": float(np.median(sem_16)),
        "sigma_exposure_0p5m_median_sepi_vs_sem": [float(np.median(Up2)), float(np.median(Up_sem))],
        "sigma_d_pred_median_sepi_vs_sem_m": [float(np.median(Ud2)), float(np.median(Ud_sem))],
        "grs_depth_var_share_sepi_vs_sem": [
            float(np.mean(pred_g["var_mu_grs"] / np.maximum(pred_g["var_mu_param"] + pred_g["var_mu_grs"], 1e-12))),
            float(np.mean(pred_sem["var_mu_grs"] / np.maximum(pred_sem["var_mu_param"] + pred_sem["var_mu_grs"], 1e-12))),
        ],
        "rai_grid_spearman_rho": float(spearmanr(rai2.ravel(), rai_sem.ravel())[0]),
        "top5_sites_identical_coords": top5_prim == top5_sem,
        "top5_coords_sem": top5_sem,
    }

    # C10. Fixed-model beta0-prior / L2 sensitivity, plus Hessian step sensitivity.
    prior_sens = []
    occ_prior_cases = [
        ("occurrence_l2_0.10", np.log(38.0 / 71.0), 0.5, 0.10),
        ("occurrence_l2_0.25", np.log(38.0 / 71.0), 0.5, 0.25),
        ("occurrence_l2_0.50", np.log(38.0 / 71.0), 0.5, 0.50),
        ("occurrence_l2_2.0", np.log(38.0 / 71.0), 0.5, 2.0),
        ("occurrence_l2_8.0", np.log(38.0 / 71.0), 0.5, 8.0),
        ("beta0_prior_sd_0.10", np.log(38.0 / 71.0), 0.10, 0.25),
        ("beta0_prior_sd_1.00", np.log(38.0 / 71.0), 1.00, 0.25),
        ("uniform_prevalence_prior", 0.0, 0.5, 0.25),
    ]
    for p_label, b0m, b0s, l2v in occ_prior_cases:
        kw_s = {**primary_fit_kwargs, "l2_beta": l2v, "beta0_prior_mean": b0m, "beta0_prior_sd": b0s}
        fp_s = tm.fit_joint_censored_model((X_prim - mu_p) / sd_p, obs_all, tm.PRIMARY_FEATURE_NAMES, **kw_s)
        pg_s = tm.predict_joint_with_uncertainty(
            Xg, fp_s, tm.PRIMARY_FEATURE_NAMES, sd_p,
            d_refs_m=tm.FIXED_EXPOSURE_REFERENCES_M,
        )
        oof_det_s = np.full(n, np.nan)
        for tr, va in skf.split(X_prim, y):
            mf, sf = X_prim[tr].mean(axis=0), X_prim[tr].std(axis=0) + 1e-6
            rf = tm.fit_joint_censored_model((X_prim[tr] - mf) / sf, subset_obs(obs_all, tr), tm.PRIMARY_FEATURE_NAMES, **kw_s)
            pv_s = tm.predict_joint_with_uncertainty((X_prim[va] - mf) / sf, rf, tm.PRIMARY_FEATURE_NAMES, sf, d_cav_log=d_cav_log[va])
            oof_det_s[va] = pv_s["p_expose"]
        prior_sens.append({
            "case": p_label,
            "l2_beta": l2v,
            "beta0_prior_mean": b0m,
            "beta0_prior_sd": b0s,
            "beta0_hat": float(fp_s["theta"][fit_p["p"]]),
            "arcadia_exposure_by_0p5m_median": float(np.median(pg_s["p_expose_at_ref_m"][0.5])),
            "arcadia_d_med_median_m": float(np.median(pg_s["d_med_m"])),
            "cv5_crater_exposure_auc_at_observed_d_cav": tm.compute_binary_metrics(y[crater_mask], oof_det_s[crater_mask])["roc_auc"],
        })

    se_base = np.sqrt(np.diag(lap_p["cov_laplace"]))
    hessian_eps_sens = []
    for eps_v in [1e-4, 1e-5, 1e-6]:
        lp_e = tm.compute_laplace_covariance(fit_p, eps=eps_v)
        se_e = np.sqrt(np.diag(lp_e["cov_laplace"]))
        hessian_eps_sens.append({
            "eps": eps_v,
            "min_eigenvalue": lp_e["min_eigenvalue"],
            "condition_number": lp_e["condition_number"],
            "max_rel_se_diff_vs_1e5": float(np.max(np.abs(se_e - se_base) / np.maximum(se_base, 1e-12))),
        })

    # C11. Heuristic RAI posterior-quantile and THEMIS TI window sensitivity
    safe_eng_16 = (elev_16 <= -3000.0) & (slope_16 <= 2.0) & (inv["slope_64_max_16"] <= 3.0)
    rai_sens = []
    for r_lbl, kp, ti_lo, ti_hi in [
        ("posterior_16th_percentile", 0.16, 150.0, 400.0),
        ("posterior_5th_percentile", 0.05, 150.0, 400.0),
        ("posterior_2p5th_percentile", 0.025, 150.0, 400.0),
        ("posterior_5th_percentile_ti_120_450", 0.05, 120.0, 450.0),
        ("posterior_5th_percentile_ti_175_350", 0.05, 175.0, 350.0),
    ]:
        p_lower = {
            0.16: pred_g["p_expose_at_ref_m_p16"][0.5],
            0.05: pred_g["p_expose_at_ref_m_p05"][0.5],
            0.025: pred_g["p_expose_at_ref_m_p025"][0.5],
        }[kp].reshape(208, 400)
        r_alt = np.clip(
            p_lower
            * np.clip(1.0 - slope_16 / 10.0, 0.0, 1.0)
            * np.clip((-elev_16 - 1500.0) / 2500.0, 0.0, 1.0),
            0.0, 1.0,
        )
        t5_r = []
        for idx_s in np.argsort(np.where(int_m_16, r_alt, -1.0).ravel())[::-1]:
            rr, cc = divmod(int(idx_s), 400)
            if not int_m_16[rr, cc]:
                break
            la_s, lo_s = float(cube["lats_16"][rr]), float(cube["lons_16"][cc])
            if all(tm.spherical_deg_distance(t[0], t[1], la_s, lo_s) >= 2.5 for t in t5_r):
                t5_r.append((round(la_s, 3), round(lo_s, 3)))
                if len(t5_r) == 5:
                    break
        thm_pass = safe_eng_16 & cube["themis_valid_16"] & (cube["themis_ti_16"] >= ti_lo) & (cube["themis_ti_16"] <= ti_hi)
        rai_sens.append({
            "case": r_lbl,
            "grid_spearman_rho_vs_base": float(spearmanr(rai2.ravel(), r_alt.ravel())[0]),
            "rai_range": [float(r_alt.min()), float(r_alt.max())],
            "safe_and_themis_window_frac": float(np.mean(thm_pass)),
            "top5_sites_identical_coords": t5_r == top5_prim,
            "n_shared_top5": int(len(set(t5_r) & set(top5_prim))),
        })

    # =========================================================================
    # PART C12: Full out-of-fold product validation, before vs after
    # =========================================================================
    print("  Computing 5-fold OOF exposure metrics at each crater's observed d_cav...")
    primary_oof = tm.cross_validate_model(
        X_prim, y, obs_all, tm.PRIMARY_FEATURE_NAMES,
        fit_kwargs=primary_fit_kwargs, n_splits=5, seed=tm.REPORT_CV_SEED,
        d_cav_log=d_cav_log, d_refs_m=tm.FIXED_EXPOSURE_REFERENCES_M,
    )
    primary_oof_products = tm.summarize_oof_predictions(y, primary_oof, d_cav_log)
    primary_depth_loo_pred, _, _ = tm.depth_loocv_predictions(
        X_prim, obs_all, tm.PRIMARY_FEATURE_NAMES, fit_kwargs=primary_fit_kwargs
    )
    primary_depth_loo = reg_metrics_dict(dir_depths, primary_depth_loo_pred)

    print("  Computing buffered spatial block CV for the primary model (5 deg and 10 deg blocks)...")
    buffered_spatial = {}
    for label, size in (("blocks_5x10deg", (5.0, 10.0)), ("blocks_10x20deg", (10.0, 20.0))):
        buffered_spatial[label] = tm.spatial_block_cv_buffered(
            X_prim, y, feat_dict["lat"], feat_dict["lon"], tm.PRIMARY_FEATURE_NAMES,
            obs_all, primary_fit_kwargs, block_size_deg=size, buffer_deg=5.0,
            min_train=20, d_cav_log=d_cav_log,
        )
        print(
            f"    {label}: AUC={buffered_spatial[label]['crater_exposure_at_observed_d_cav']['roc_auc']:.4f} | "
            f"blocks used={buffered_spatial[label]['n_blocks_used']}/"
            f"{buffered_spatial[label]['n_blocks_total']} | "
            f"crater coverage={buffered_spatial[label]['crater_coverage_pct']:.1f}%"
        )

    # =========================================================================
    # PART D: Out-of-Training MCS Comparison & Regional Characterization
    # =========================================================================
    print("[4/4] Compiling Piqueux (2019) benchmark overlap & regional grid diagnostics...")
    # Piqueux at benchmark sites (60 / 109 valid)
    pq_site_vals = np.full(n, np.nan)
    for i, s in enumerate(samples):
        ri = int(np.argmin(np.abs(lat_p - s["lat"])))
        ci = int(np.argmin(np.abs(lon_p - s["lon"])))
        dv = dm_p[ri, ci]
        if dv != -32768.0:
            pq_site_vals[i] = dv
    pred_in_prim = tm.predict_joint_with_uncertainty(
        (X_prim - mu_p) / sd_p, fit_p, tm.PRIMARY_FEATURE_NAMES, sd_p,
        sepi_vals=feat_dict["sepi"], cov_laplace=lap_p["cov_laplace"],
        d_cav_log=d_cav_log, d_refs_m=tm.FIXED_EXPOSURE_REFERENCES_M,
    )

    # Contradictory-site audit: two listed dry controls at 49.35-49.56 N and three
    # icy Arcadia craters with low 0.5 m exposure probability (Sites 18, 31, 47).
    contradiction_site_audit = {}
    for target in ["Site N20", "Site N54", "Site 18", "Site 31", "Site 47"]:
        idx = next((i for i, s in enumerate(samples) if s["site_id"] == target), None)
        if idx is None:
            continue
        contradiction_site_audit[target] = {
            "lat": float(samples[idx]["lat"]),
            "lon": float(samples[idx]["lon"]),
            "ice_label": int(y[idx]),
            "in_arcadia": bool(in_arc[idx]),
            "d_cav_m": float(samples[idx]["d_cav"]) if np.isfinite(samples[idx]["d_cav"]) else None,
            "p_ice": float(pred_in_prim["p_ice"][idx]),
            "p_expose_conditioned": float(pred_in_prim["p_expose"][idx]),
            "p_expose_at_0.5m": float(pred_in_prim["p_expose_at_ref_m"][0.5][idx]),
            "p_expose_at_1.0m": float(pred_in_prim["p_expose_at_ref_m"][1.0][idx]),
            "d_med_m": float(pred_in_prim["d_med_m"][idx]),
        }

    has_pq = np.isfinite(pq_site_vals)
    has_pq_ice = has_pq & (y == 1)
    has_pq_dir = has_pq & dir_mask
    r_dir_pq, p_dir_pq = pearsonr(pred_in_prim["d_med_m"][has_pq_dir], pq_site_vals[has_pq_dir])
    pq_nh = lat_p >= 35.0
    lat_nh_g = np.broadcast_to(lat_p[pq_nh, None], dm_p[pq_nh].shape)
    pq_band_stats = {}
    for b_lo, b_hi in [(35, 40), (40, 45), (45, 50), (50, 55), (55, 65), (65, 80)]:
        bm = (lat_nh_g >= b_lo) & (lat_nh_g < b_hi)
        vm = bm & (dm_p[pq_nh] != -32768.0)
        pq_band_stats[f"{b_lo}_{b_hi}N"] = {
            "valid_frac": float(np.sum(vm) / np.sum(bm)),
            "median_dm_m": float(np.median(dm_p[pq_nh][vm])),
        }

    # Regional grid summaries & transects
    lats_16 = cube["lats_16"]
    safe_eng = (elev_16 <= -3000.0) & (slope_16 <= 2.0) & (inv["slope_64_max_16"] <= 3.0)
    p_tran = P2.mean(axis=1)
    d_tran = D2.mean(axis=1)

    # Feature collinearity matrix across N=109
    corr_keys = ["lat", "elev_16", "log_slope_64_blk16", "cepi", "tes_ti_night", "tes_ti_diff", "tes_albedo", "tes_tmean"]
    corr_mat = np.corrcoef(np.column_stack([feat_dict[k] for k in corr_keys]), rowvar=False)
    results = {
        "metadata": {
            "script": "scripts/03_modeling/run_ablation_and_audit.py",
            "mars_radius_m": tm.MARS_RADIUS_M,
            "n_total_benchmarks": n,
            "n_ice_positive": int(np.sum(y == 1)),
            "n_dry_controls": int(np.sum(y == 0)),
            "n_arcadia_corridor": int(np.sum(in_arc)),
            "validation_target": "crater exposure at the observed excavation depth; metrics are conditional on the curated 38:71 benchmark sample",
        },
        "reproducibility_vs_saved_artifacts": repro_diffs,
        "primary_model_protocol": {
            "primary_model_id": primary_model_id,
            "fit_kwargs": primary_fit_kwargs,
            "feature_selection_by_benchmark_score": False,
            "hyperparameter_selection_by_benchmark_score": False,
            "selection_provenance": (
                "The configuration is fixed across all reported analyses. The repository does "
                "not contain a dated pre-registration artifact."
            ),
            "note": (
                "The primary map is P(exposure by 0.5 m) within the curated benchmark sampling frame; "
                "1.0 m is a secondary scenario. OOF scores evaluate exposure at each held-out crater's "
                "observed d_cav. Fixed-depth map scenarios are not scored against variable-depth labels."
            ),
        },
        "primary_model_oof_products": {
            "fit_kwargs": primary_fit_kwargs,
            "metrics": primary_oof_products,
            "direct_depth_loocv_n6": primary_depth_loo,
        },
        "primary_model_spatial_cv_buffered": buffered_spatial,
        "contradiction_site_audit": contradiction_site_audit,
        "d_cav_only_baseline_crater_subset": primary_oof_products["d_cav_only_baseline_crater_subset"],
        "orbital_feature_gain_over_d_cav": primary_oof_products["orbital_feature_gain_over_d_cav"],
        "feature_collinearity_N109": {
            "features": corr_keys,
            "pearson_matrix": corr_mat.tolist(),
        },
        "ablation_suite": ablations,
        "sensitivity_and_baselines": {
            "tau_exc_zero_sensitivity": tau0_suite,
            "tau_exc_sweep": tau_exc_sweep,
            "direct_tau_sensitivity": direct_tau_sens,
            "grs_stack_weighting_sensitivity": grs_stack_sens,
            "prior_prevalence_and_l2_sensitivity": prior_sens,
            "hessian_step_sensitivity": hessian_eps_sens,
            "rai_weight_and_threshold_sensitivity": rai_sens,
            "site6_ctx_exclusion_sensitivity": site6_sensitivity,
            # Leave-Phoenix-out (n = 5) sensitivity: remove the Arctic trench anchor
            # at 68.22°N, 0.05 m and refit; report ΔR², ΔRMSE, ΔMAE.
            "leave_phoenix_out_sensitivity": _phoenix_leave_out_sensitivity(samples, X_prim, y, obs_all,
                                                                          tm.PRIMARY_FEATURE_NAMES, primary_fit_kwargs),
            "inverted_cluster_presence_only_sensitivity": inverted_cluster_sensitivity,
            "direct_interval_likelihood_sensitivity": direct_mode_sensitivity,
            "arcadia_only_internal_loocv_n15": tm.compute_binary_metrics(y_arc, loo_arc_det),
        },
        "external_piqueux2019_analysis": {
            "arcadia_2ppd_overlap_n1068": ablations["Primary_Phys64"]["piqueux_2019_arcadia_n1068"],
            "benchmark_sites_overlap_n60": {
                "n_valid": int(has_pq.sum()),
                "n_ice_valid": int(has_pq_ice.sum()),
                "n_direct_valid": int(has_pq_dir.sum()),
                "all_valid_pearson_r": float(pearsonr(pred_in_prim["d_med_m"][has_pq], pq_site_vals[has_pq])[0]),
                "all_valid_spearman_rho": float(spearmanr(pred_in_prim["d_med_m"][has_pq], pq_site_vals[has_pq])[0]),
                "direct_valid_pearson_r": float(r_dir_pq),
                "direct_valid_pearson_p": float(p_dir_pq),
                "direct_valid_rmse_m": float(np.sqrt(np.mean((pred_in_prim["d_med_m"][has_pq_dir] - pq_site_vals[has_pq_dir]) ** 2))),
                "piqueux_vs_direct_measured_r": float(pearsonr(dir_depths[np.isfinite(pq_site_vals[dir_mask])], pq_site_vals[has_pq_dir])[0]),
            },
            "northern_hemisphere_coverage_by_lat": pq_band_stats,
        },
        "regional_arcadia_16ppd_audit": {
            "grid_summaries": {
                "exposure_probability_at_0p5m": summarize_grid(P2),
                "exposure_probability_sigma_at_0p5m": summarize_grid(Up2),
                "latent_occurrence_probability_diagnostic": summarize_grid(latent_p_ice),
                "ice_table_depth_med_m": summarize_grid(D2),
                "ice_table_depth_epist_unc_m": summarize_grid(pred_g["sigma_d_epist_m"].reshape(208, 400)),
                "ice_table_depth_pred_unc_m": summarize_grid(Ud2),
                "RAI": summarize_grid(rai2),
            },
            "operational_fractions": {
                "safe_engineering_dual_scale_frac": float(np.mean(safe_eng)),
                "themis_valid_16_frac": float(np.mean(cube["themis_valid_16"])),
                "note": "No validated probability or RAI threshold is asserted.",
                "zero_negative_depths_check": bool(np.all(D2 > 0.0)),
            },
            "transect_summary": {
                "p_expose_0p5m_mean_37_0N": float(p_tran[-1]),
                "p_expose_0p5m_mean_43_5N": float(p_tran[np.argmin(np.abs(lats_16 - 43.5))]),
                "p_expose_0p5m_mean_50_0N": float(p_tran[0]),
                "d_med_mean_37_0N_m": float(d_tran[-1]),
                "d_med_mean_43_5N_m": float(d_tran[np.argmin(np.abs(lats_16 - 43.5))]),
                "d_med_mean_50_0N_m": float(d_tran[0]),
            },
            "top_5_landing_sites": eval_json["top_landing_sites_arcadia"],
        },
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote verified ablation & audit results to: {OUT_JSON}")


if __name__ == "__main__":
    main()
