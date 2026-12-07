#!/usr/bin/env python3
"""
export_source_data.py
=====================
Exports discrete verified Source Data CSVs and master Excel workbook for
publication and open-science compliance using the fixed joint censored model
and verified datasets.

Outputs in data/source_data/:
- SourceData_Fig3_Benchmarks.csv         (N = 109 verified NH benchmarks + predictions)
- SourceData_Fig3_ROC.csv                (In-sample, 5-fold CV, LOOCV, Spatial Block ROCs)
- SourceData_Fig3_Ablations.csv          (10 joint-model feature/modality ablations)
- SourceData_Fig4_Transects.csv          (Arcadia fixed-depth exposure & D_med profiles)
- SourceData_Fig4_Uncertainty_Dist.csv   (Exposure-probability and depth uncertainty distributions)
- SourceData_Fig4_Piqueux_Comparison.csv (n = 1,068 2-ppd Arcadia out-of-training comparison cells)
- SourceData_Fig5_RAI_Screen.csv         (16-ppd RAI and terrain/THEMIS screening class grid)
- SourceData_Fig6_Scorecard.csv          (Top-5 candidate landing sites engineering & RAI metrics)
- SourceData_Table3_LandingSites.csv     (Table 3 publication summary for Sites #1-#5)
- SourceData_Master.xlsx                 (Consolidated multi-sheet workbook)

Usage:
    python3 scripts/04_visualization/export_source_data.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.model_selection import LeaveOneOut, StratifiedKFold

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "03_modeling"))
import train_model as tm  # noqa: E402


def _interp_roc(y_true: np.ndarray, y_score: np.ndarray, fpr_grid: np.ndarray) -> np.ndarray:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    out = np.interp(fpr_grid, fpr, tpr)
    out[0] = 0.0
    out[-1] = 1.0
    return out


def export_all() -> None:
    out_dir = "data/source_data"
    os.makedirs(out_dir, exist_ok=True)
    print(f"Exporting verified Source Data files to {out_dir}/...")

    with open("data/processed/evaluation_metrics.json", encoding="utf-8") as f:
        eval_metrics = json.load(f)
    with open("data/processed/ablation_audit_results.json", encoding="utf-8") as f:
        ablation_audit = json.load(f)
    publication_audit_path = "data/processed/publication_audit_results.json"
    if not os.path.exists(publication_audit_path):
        raise FileNotFoundError(
            f"{publication_audit_path} is missing. Run "
            "scripts/03_modeling/publication_audit.py before this export; "
            "without it SourceData_TableS_PublicationSensitivity.csv would be empty."
        )
    with open(publication_audit_path, encoding="utf-8") as f:
        publication_audit = json.load(f)
    model_spec = eval_metrics.get("model_specification") or {}
    fit_kwargs = model_spec.get("fit_kwargs")
    if not fit_kwargs:
        raise KeyError(
            "evaluation_metrics.json has no model_specification.fit_kwargs; "
            "rerun scripts/03_modeling/train_model.py before exporting Source Data."
        )
    fit_kwargs = dict(fit_kwargs)
    audit_fit = (ablation_audit.get("primary_model_protocol") or {}).get("fit_kwargs")
    if audit_fit and dict(audit_fit) != fit_kwargs:
        raise ValueError(
            "ablation_audit_results.json was built with a different primary model than "
            "evaluation_metrics.json; rerun scripts/03_modeling/run_ablation_and_audit.py."
        )
    inv = np.load("data/processed/arcadia_inversion_results.npz", allow_pickle=True)

    # =========================================================================
    # 1. Load N = 109 verified benchmarks & fit Primary_Phys64 predictions
    # =========================================================================
    samples = tm.load_ground_truth_catalog()
    feat_dict = tm.extract_global_multimodal_features(samples)
    obs_all = tm.prepare_observation_arrays(samples)

    X = np.column_stack([feat_dict[fn] for fn in tm.PRIMARY_FEATURE_NAMES])
    y = np.array([s["ice"] for s in samples], dtype=np.int64)
    n = len(samples)
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    X_norm = (X - mu) / sd

    d_cav_log = np.array([np.log(s["d_cav"]) if np.isfinite(s["d_cav"]) else np.nan for s in samples])
    crater_mask = np.isfinite(d_cav_log)

    fit_c = tm.fit_joint_censored_model(X_norm, obs_all, tm.PRIMARY_FEATURE_NAMES, **fit_kwargs)
    laplace = tm.compute_laplace_covariance(fit_c)
    pred_in = tm.predict_joint_with_uncertainty(
        X_norm, fit_c, tm.PRIMARY_FEATURE_NAMES, sd,
        sepi_vals=feat_dict["sepi"], cov_laplace=laplace["cov_laplace"], d_cav_log=d_cav_log,
        d_refs_m=tm.FIXED_EXPOSURE_REFERENCES_M,
    )

    # 5-fold Stratified CV (seed=42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof5_det = np.full(n, np.nan, dtype=np.float64)
    oof5_ice = np.zeros(n, dtype=np.float64)
    fpr_grid = np.linspace(0.0, 1.0, 101)
    fold_tprs = []
    for tr, va in skf.split(X, y):
        mf, sf = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-6
        obs_tr = {k: v[tr] for k, v in obs_all.items()}
        rf = tm.fit_joint_censored_model((X[tr] - mf) / sf, obs_tr, tm.PRIMARY_FEATURE_NAMES, **fit_kwargs)
        pv = tm.predict_joint_with_uncertainty((X[va] - mf) / sf, rf, tm.PRIMARY_FEATURE_NAMES, sf, d_cav_log=d_cav_log[va])
        oof5_ice[va] = pv["p_ice"]
        oof5_det[va] = pv["p_expose"]
        cm_v = crater_mask[va]
        fold_tprs.append(_interp_roc(y[va][cm_v], pv["p_expose"][cm_v], fpr_grid))

    # LOOCV (N = 109)
    loo_det = np.full(n, np.nan, dtype=np.float64)
    for tr, va in LeaveOneOut().split(X):
        mf, sf = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-6
        obs_tr = {k: v[tr] for k, v in obs_all.items()}
        rf = tm.fit_joint_censored_model((X[tr] - mf) / sf, obs_tr, tm.PRIMARY_FEATURE_NAMES, **fit_kwargs)
        pv = tm.predict_joint_with_uncertainty((X[va] - mf) / sf, rf, tm.PRIMARY_FEATURE_NAMES, sf, d_cav_log=d_cav_log[va])
        oof_val = pv["p_expose"][0]
        loo_det[va[0]] = oof_val

    # Buffered spatial block CV (10 x 20 deg, requested 5 deg great-circle buffer).
    # Reuse the audit artifact when available so Source Data, figures, and the
    # ablation audit share exactly the same held-out predictions.
    lats, lons = feat_dict["lat"], feat_dict["lon"]
    buffered_10x20 = (ablation_audit.get("primary_model_spatial_cv_buffered") or {}).get("blocks_10x20deg")
    if (buffered_10x20
            and len(buffered_10x20.get("predictions", {}).get("p_expose", [])) == n):
        sb10_det = np.asarray(buffered_10x20["predictions"]["p_expose"], dtype=np.float64)
        sb10_requested_buffer_deg = float(buffered_10x20.get("buffer_deg", 5.0))
        sb10_buffer_actual = np.asarray(
            buffered_10x20["predictions"].get("buffer_used_deg_per_site", [np.nan] * n),
            dtype=np.float64,
        )
    else:
        print("  Audit artifact lacks buffered spatial predictions; recomputing 10x20 deg buffered CV...")
        buffered_10x20 = tm.spatial_block_cv_buffered(
            X, y, lats, lons, tm.PRIMARY_FEATURE_NAMES, obs_all, fit_kwargs,
            block_size_deg=(10.0, 20.0), buffer_deg=5.0, min_train=20,
            d_cav_log=d_cav_log,
        )
        sb10_det = np.asarray(buffered_10x20["predictions"]["p_expose"], dtype=np.float64)
        sb10_requested_buffer_deg = float(buffered_10x20.get("buffer_deg", 5.0))
        sb10_buffer_actual = np.asarray(
            buffered_10x20["predictions"].get("buffer_used_deg_per_site", [np.nan] * n),
            dtype=np.float64,
        )

    # Direct depth LOOCV mapping (n = 6)
    direct_loo_map = {
        row["site_id"]: row["pred_loocv_m"]
        for row in eval_metrics["metrics_PI_BIA"]["direct_depth_n6"]["site_predictions"]
    }

    # Piqueux 2019 lookup at benchmark sites
    lat_p = np.loadtxt("data/raw/piqueux2019/Lat.ascii")
    lon_p = np.loadtxt("data/raw/piqueux2019/Lon.ascii")
    dm_p = np.loadtxt("data/raw/piqueux2019/d_m.ascii")
    pq_vals = []
    for s in samples:
        ri = int(np.argmin(np.abs(lat_p - s["lat"])))
        ci = int(np.argmin(np.abs(lon_p - s["lon"])))
        dv = float(dm_p[ri, ci])
        pq_vals.append(np.nan if dv == -32768.0 else round(dv, 4))

    bench_rows = []
    for i, s in enumerate(samples):
        rng_str = ""
        if np.isfinite(s["direct_lo"]) and np.isfinite(s["direct_hi"]):
            rng_str = f"{s['direct_lo']:.2f}-{s['direct_hi']:.2f}"
        bench_rows.append({
            "Site_ID": s["site_id"],
            "Latitude_deg_N": s["lat"],
            "Longitude_deg_E": s["lon"],
            "Region_USGS_Quad": s["region"],
            "In_Arcadia_Cube": bool(s["in_arcadia"]),
            "Class": "Ice-Exposing" if s["ice"] == 1 else "Non-Icy Control",
            "Ground_Truth_Ice": int(s["ice"]),
            "Ice_Exposure_Status": s["status"],
            "Obs_Type": s["obs_type"],
            "d_exc_icy_m": round(float(s["d_exc_icy"]), 4) if np.isfinite(s["d_exc_icy"]) else np.nan,
            "d_exc_nonicy_m": round(float(s["d_exc_nonicy"]), 4) if np.isfinite(s["d_exc_nonicy"]) else np.nan,
            "Direct_Depth_m": round(float(s["direct_depth"]), 4) if np.isfinite(s["direct_depth"]) else np.nan,
            "Direct_Depth_Range_m": rng_str,
            "elev_16_m": round(float(feat_dict["elev_16"][i]), 2),
            "log_slope_64_blk16": round(float(feat_dict["log_slope_64_blk16"][i]), 4),
            "elev_64_m": round(float(feat_dict["elev_64"][i]), 2),
            "slope_64_deg": round(float(feat_dict["slope_64"][i]), 4),
            "log_slope_64": round(float(feat_dict["log_slope_64"][i]), 4),
            "GRS_CEPI_cps": round(float(feat_dict["cepi"][i]), 4),
            "GRS_SEPI_cps": round(float(feat_dict["sepi"][i]), 4),
            "TES_TI_Night_tiu": round(float(feat_dict["tes_ti_night"][i]), 2),
            "TES_TI_Diff_tiu": round(float(feat_dict["tes_ti_diff"][i]), 2),
            "TES_Albedo": round(float(feat_dict["tes_albedo"][i]), 4),
            "TES_Tmean_K": round(float(feat_dict["tes_tmean"][i]), 2),
            "Latent_P_ice_case_control_frame": round(float(pred_in["p_ice"][i]), 4),
            "Latent_P_ice_sigma_laplace": round(float(pred_in["sigma_prob"][i]), 4),
            "Predicted_P_expose_by_0p5m_in_sample": round(float(pred_in["p_expose_at_ref_m"][0.5][i]), 4),
            "Sigma_P_expose_by_0p5m": round(float(pred_in["sigma_p_expose_at_ref_m"][0.5][i]), 4),
            "P_expose_by_0p5m_p05": round(float(pred_in["p_expose_at_ref_m_p05"][0.5][i]), 4),
            "P_expose_by_0p5m_p16": round(float(pred_in["p_expose_at_ref_m_p16"][0.5][i]), 4),
            "P_expose_by_0p5m_p84": round(float(pred_in["p_expose_at_ref_m_p84"][0.5][i]), 4),
            "Predicted_P_expose_by_1p0m_in_sample": round(float(pred_in["p_expose_at_ref_m"][1.0][i]), 4),
            "Sigma_P_expose_by_1p0m": round(float(pred_in["sigma_p_expose_at_ref_m"][1.0][i]), 4),
            "Predicted_P_expose_at_observed_d_cav_in_sample": round(float(pred_in["p_expose"][i]), 4) if np.isfinite(pred_in["p_expose"][i]) else np.nan,
            # Full precision: 4-decimal rounding creates tied scores and shifts the
            # pooled AUC in the third decimal (0.8905 -> 0.8891).
            "OOF_5Fold_P_expose_at_observed_d_cav": float(oof5_det[i]) if np.isfinite(oof5_det[i]) else np.nan,
            "LOOCV_P_expose_at_observed_d_cav": float(loo_det[i]) if np.isfinite(loo_det[i]) else np.nan,
            "Spatial10x20_P_expose_at_observed_d_cav": float(sb10_det[i]) if np.isfinite(sb10_det[i]) else np.nan,
            "Spatial10x20_Requested_Buffer_deg": sb10_requested_buffer_deg,
            "Spatial10x20_Actual_Buffer_deg": round(float(sb10_buffer_actual[i]), 2) if np.isfinite(sb10_buffer_actual[i]) else np.nan,
            "Predicted_D_med_m": round(float(pred_in["d_med_m"][i]), 4),
            "Predicted_D_p16_m": round(float(pred_in["d_p16_m"][i]), 4),
            "Predicted_D_p84_m": round(float(pred_in["d_p84_m"][i]), 4),
            "Predicted_D_LOOCV_m": round(float(direct_loo_map[s["site_id"]]), 4) if s["site_id"] in direct_loo_map else np.nan,
            "Piqueux2019_d_m": pq_vals[i],
        })
    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(os.path.join(out_dir, "SourceData_Fig3_Benchmarks.csv"), index=False)

    # =========================================================================
    # 2. Figure 3 ROC Curves (crater detection P_expose across n = 107)
    # =========================================================================
    y_cr = y[crater_mask]
    cv5_pooled_tpr = _interp_roc(y_cr, oof5_det[crater_mask], fpr_grid)
    loo_tpr = _interp_roc(y_cr, loo_det[crater_mask], fpr_grid)
    sb10_valid = crater_mask & np.isfinite(sb10_det)
    sb10_tpr = _interp_roc(y[sb10_valid], sb10_det[sb10_valid], fpr_grid)
    mean_fold_tpr = np.mean(fold_tprs, axis=0)
    mean_fold_tpr[0], mean_fold_tpr[-1] = 0.0, 1.0
    std_fold_tpr = np.std(fold_tprs, axis=0)

    df_roc = pd.DataFrame({
        "FPR_crater_exposure_at_observed_d_cav": np.round(fpr_grid, 4),
        "CV5_Pooled_TPR": np.round(cv5_pooled_tpr, 4),
        "LOOCV_TPR": np.round(loo_tpr, 4),
        "Spatial10x20deg_5degBuffer_TPR": np.round(sb10_tpr, 4),
        "CV5_FoldMean_TPR": np.round(mean_fold_tpr, 4),
        "CV5_FoldSplitSD_TPR": np.round(std_fold_tpr, 4),
        "CV5_TPR_Upper_1SplitSD": np.round(np.minimum(mean_fold_tpr + std_fold_tpr, 1.0), 4),
        "CV5_TPR_Lower_1SplitSD": np.round(np.maximum(mean_fold_tpr - std_fold_tpr, 0.0), 4),
    })
    df_roc.to_csv(os.path.join(out_dir, "SourceData_Fig3_ROC.csv"), index=False)

    # Exact (unsmoothed) ROC points, so a drawn curve reproduces its printed AUC exactly.
    # Long format: the three curves have different numbers of points.
    roc_exact_rows = []
    for curve_name, yy, ss in (
        ("CV5_Pooled", y_cr, oof5_det[crater_mask]),
        ("LOOCV", y_cr, loo_det[crater_mask]),
        ("Spatial10x20deg_5degBuffer", y[sb10_valid], sb10_det[sb10_valid]),
    ):
        f_ex, t_ex, _ = roc_curve(yy, ss)
        roc_exact_rows.extend(
            {"Curve": curve_name, "FPR": float(a), "TPR": float(b)}
            for a, b in zip(f_ex, t_ex)
        )
    df_rocx = pd.DataFrame(roc_exact_rows)
    df_rocx.to_csv(os.path.join(out_dir, "SourceData_Fig3_ROC_Exact.csv"), index=False)

    # =========================================================================
    # 3. Figure 3 Ablation Suite
    # =========================================================================
    label_map = {
        "Primary_Phys64": "Primary Phys64",
        "Phys64_Plus_Lat": "Phys64 + Latitude",
        "Phys64_Plus_Lon": "Phys64 + Longitude",
        "Phys64_Plus_LatLon": "Phys64 + Lat + Lon",
        "Latitude_Only": "Latitude Only",
        "Phys16_ScaleMatched": "Phys16 Scale-Matched",
        "Thermophysical_Only": "Thermophysical Only",
        "MOLA64_GRS_Only": "MOLA64 + GRS",
        "Nuclear_Only": "Nuclear Only (CEPI)",
        "Topography_Only": "Topography Only",
    }
    ab_rows = []
    primary_depth_loo = (
        ablation_audit.get("primary_model_oof_products", {}).get("direct_depth_loocv_n6")
    )
    for name, d in ablation_audit["ablation_suite"].items():
        depth_loo = d.get("direct_depth_loocv_n6")
        if depth_loo is None and name == "Primary_Phys64":
            depth_loo = primary_depth_loo
        if depth_loo is None:
            depth_loo = {}
        ab_rows.append({
            "Model": name,
            "Display_Label": label_map.get(name, name),
            "Num_Features": len(d["features"]),
            "Features": ";".join(d["features"]),
            "Uses_Lat": "lat" in d["features"],
            "Uses_Lon": "lon" in d["features"],
                        "CV5_Crater_Exposure_AUC_at_observed_d_cav": round(d["cv_5fold_seed42"]["pooled_crater_exposure_at_observed_d_cav"]["roc_auc"], 4),
            "CV5_Crater_Exposure_Brier_at_observed_d_cav": round(d["cv_5fold_seed42"]["pooled_crater_exposure_at_observed_d_cav"]["brier"], 4),
            "CV5_Crater_Exposure_LogLoss_at_observed_d_cav": round(d["cv_5fold_seed42"]["pooled_crater_exposure_at_observed_d_cav"]["log_loss"], 4),
            "Repeat_CV5_Crater_Exposure_AUC_Mean": round(d["cv_5fold_100repeats"]["crater_exposure_auc_mean"], 4),
            "Repeat_CV5_Crater_Exposure_AUC_SD": round(d["cv_5fold_100repeats"]["crater_exposure_auc_std"], 4),
            "Repeat_CV5_Crater_Exposure_Brier_Mean": round(d["cv_5fold_100repeats"]["crater_exposure_brier_mean"], 4),
            "Repeat_CV5_Crater_Exposure_LogLoss_Mean": round(d["cv_5fold_100repeats"]["crater_exposure_logloss_mean"], 4),
            "LOOCV_AUC": round(d["loocv"]["crater_exposure_at_observed_d_cav"]["roc_auc"], 4),
            "Spatial5x10_Unbuffered_AUC": round(d["spatial_block_cv"]["blocks_5x10deg"]["crater_exposure_at_observed_d_cav"]["roc_auc"], 4),
            "Spatial10x20_Unbuffered_AUC": round(d["spatial_block_cv"]["blocks_10x20deg"]["crater_exposure_at_observed_d_cav"]["roc_auc"], 4),
            "Spatial10x20_Buffered_AUC": (
                round(publication_audit["buffered_spatial_cv_coverage"]["blocks_10x20deg"]["auc"], 4)
                if name == "Primary_Phys64"
                and publication_audit.get("buffered_spatial_cv_coverage", {}).get("blocks_10x20deg", {}).get("auc") is not None
                else np.nan
            ),
            "Spatial_Buffer_deg": 5.0 if name == "Primary_Phys64" else np.nan,
            "Spatial_Leakage_Note": (
                "Unbuffered values omit a train/test buffer and are spatially optimistic. "
                "The buffered column uses a 5-degree great-circle exclusion."
                if name == "Primary_Phys64"
                else "Unbuffered; spatially optimistic. The buffered estimate is reported for the primary model only."
            ),
            "LOPO_AUC": round(d["leave_one_province_out"]["pooled_crater_exposure_at_observed_d_cav"]["roc_auc"], 4),
            "Leave_Arcadia_Out_AUC": round(d["leave_arcadia_out_n15"]["crater_exposure_at_observed_d_cav"]["roc_auc"], 4),
            "Direct_LOOCV_RMSE_m": round(depth_loo["rmse_m"], 4) if depth_loo else np.nan,
            "Direct_LOOCV_MAE_m": round(depth_loo["mae_m"], 4) if depth_loo else np.nan,
            "Direct_LOOCV_R2": round(depth_loo["r2"], 4) if depth_loo else np.nan,
            "Piqueux_Arcadia_r": round(d["piqueux_2019_arcadia_n1068"]["pearson_r"], 4),
            "Piqueux_Arcadia_rho": round(d["piqueux_2019_arcadia_n1068"]["spearman_rho"], 4),
        })
    df_ab = pd.DataFrame(ab_rows)
    df_ab.to_csv(os.path.join(out_dir, "SourceData_Fig3_Ablations.csv"), index=False)

    # =========================================================================
    # 3b. Publication sensitivity table (reported in the revised manuscript)
    # =========================================================================
    sensitivity_rows = []
    rule = (publication_audit.get("d_cav_aggregation_rule_sensitivity") or {})
    for rule_name, values in rule.items():
        if rule_name == "summary" or not isinstance(values, dict):
            continue
        sensitivity_rows.append({
            "Analysis": "d_cav aggregation rule",
            "Case": rule_name,
            "Description": values.get("description"),
            "n": values.get("model_oof", {}).get("n"),
            "ROC_AUC": values.get("model_oof", {}).get("roc_auc"),
            "PR_AUC": values.get("model_oof", {}).get("pr_auc"),
            "Brier": values.get("model_oof", {}).get("brier"),
            "Baseline_ROC_AUC": values.get("d_cav_only_baseline", {}).get("roc_auc"),
            "Model_Minus_Baseline_AUC": values.get("model_minus_baseline_auc"),
        })
    logistic = publication_audit.get("simple_logistic_benchmark") or {}
    for case, values in logistic.items():
        if not isinstance(values, dict):
            continue
        sensitivity_rows.append({
            "Analysis": "Simple logistic benchmark",
            "Case": case,
            "Description": "Same 5-fold split and fold-internal standardization",
            "n": values.get("n"),
            "ROC_AUC": values.get("roc_auc"),
            "PR_AUC": values.get("pr_auc"),
            "Brier": values.get("brier"),
            "Baseline_ROC_AUC": np.nan,
            "Model_Minus_Baseline_AUC": np.nan,
        })
    arc = publication_audit.get("arcadia_fixed_depth_reference_check") or {}
    for case, auc_val in [
        ("Arcadia, fixed 0.5 m reference (not validation)", arc.get("arcadia_fixed_0p5m_auc")),
        ("Arcadia, observed d_cav", arc.get("arcadia_observed_d_cav_auc")),
        ("Non-Arcadia, fixed 0.5 m reference", arc.get("non_arcadia_fixed_0p5m_auc")),
        ("Non-Arcadia, observed d_cav", arc.get("non_arcadia_observed_d_cav_auc")),
    ]:
        sensitivity_rows.append({
            "Analysis": "Reference-depth sensitivity",
            "Case": case,
            "Description": arc.get("warning", ""),
            "n": arc.get("n_arcadia") if case.startswith("Arcadia") else 92,
            "ROC_AUC": auc_val,
            "PR_AUC": np.nan,
            "Brier": np.nan,
            "Baseline_ROC_AUC": np.nan,
            "Model_Minus_Baseline_AUC": np.nan,
        })
    tau = (ablation_audit.get("sensitivity_and_baselines") or {}).get("tau_exc_sweep") or []
    for values in tau:
        sensitivity_rows.append({
            "Analysis": "tau_exc sweep",
            "Case": f"tau_exc={values.get('tau_exc')}",
            "Description": "Primary is the first row; larger tau values improve both metrics",
            "n": 107,
            "ROC_AUC": values.get("cv5_roc_auc"),
            "PR_AUC": np.nan,
            "Brier": values.get("cv5_brier"),
            "Baseline_ROC_AUC": np.nan,
            "Model_Minus_Baseline_AUC": np.nan,
            "Direct_LOOCV_RMSE_m": values.get("direct_depth_loocv_rmse_m"),
        })
    df_sens = pd.DataFrame(sensitivity_rows)
    df_sens.to_csv(os.path.join(out_dir, "SourceData_TableS_PublicationSensitivity.csv"), index=False)

    # =========================================================================
    # 4. Figure 4 Transects, Unclipped Uncertainty Distribution, & Piqueux Check
    # =========================================================================
    lats_16 = inv["lats"]
    p_grid = inv["exposure_probability_at_0p5m"]
    p_grid_1m = inv["exposure_probability_at_1p0m"]
    u_prob = inv["exposure_probability_sigma_at_0p5m"]
    p16_grid = inv["exposure_probability_p16_at_0p5m"]
    p84_grid = inv["exposure_probability_p84_at_0p5m"]
    d_med = inv["ice_table_depth_m"]
    d_p16 = inv["ice_table_depth_p16_m"]
    d_p84 = inv["ice_table_depth_p84_m"]
    d_unc = inv["ice_table_depth_unc"]
    d_ep = inv["ice_table_depth_epist_unc"]
    rai = inv["RAI"]

    df_tran = pd.DataFrame({
        "Latitude_deg_N": np.round(lats_16, 4),
        "Mean_P_expose_by_0p5m": np.round(p_grid.mean(axis=1), 4),
        "Mean_P_expose_p16_by_0p5m": np.round(p16_grid.mean(axis=1), 4),
        "Mean_P_expose_p84_by_0p5m": np.round(p84_grid.mean(axis=1), 4),
        "Mean_Pointwise_SD_P_expose_by_0p5m": np.round(u_prob.mean(axis=1), 4),
        "Mean_P_expose_by_1p0m": np.round(p_grid_1m.mean(axis=1), 4),
        "Mean_D_med_m": np.round(d_med.mean(axis=1), 4),
        "Std_D_med_m": np.round(d_med.std(axis=1), 4),
        "Mean_D_p16_m": np.round(d_p16.mean(axis=1), 4),
        "Mean_D_p84_m": np.round(d_p84.mean(axis=1), 4),
        "Mean_Sigma_D_pred_m": np.round(d_unc.mean(axis=1), 4),
        "Mean_RAI": np.round(rai.mean(axis=1), 4),
    })
    df_tran.to_csv(os.path.join(out_dir, "SourceData_Fig4_Transects.csv"), index=False)

    # Full uncertainty distributions (40 bins across the field min..max)
    u_min, u_max = float(u_prob.min()), float(u_prob.max())
    d_min, d_max = float(d_unc.min()), float(d_unc.max())
    c_u, e_u = np.histogram(u_prob.ravel(), bins=40, range=(u_min, u_max), density=True)
    c_d, e_d = np.histogram(d_unc.ravel(), bins=40, range=(d_min, d_max), density=True)
    df_unc_dist = pd.DataFrame({
        "Sigma_P_expose_0p5m_Bin_Left": np.round(e_u[:-1], 5),
        "Sigma_P_expose_0p5m_Bin_Right": np.round(e_u[1:], 5),
        "Sigma_P_expose_0p5m_Density": np.round(c_u, 4),
        "Sigma_D_pred_Bin_Left_m": np.round(e_d[:-1], 5),
        "Sigma_D_pred_Bin_Right_m": np.round(e_d[1:], 5),
        "Sigma_D_pred_Density": np.round(c_d, 4),
    })
    df_unc_dist.to_csv(os.path.join(out_dir, "SourceData_Fig4_Uncertainty_Dist.csv"), index=False)

    # Piqueux 2019 Arcadia 2-ppd comparison (n = 1,068 valid cells)
    pq_valid = inv["piqueux_valid_2ppd"]
    pq_lats = inv["piqueux_lats"]
    pq_lons = inv["piqueux_lons"]
    pq_lat_g, pq_lon_g = np.meshgrid(pq_lats, pq_lons, indexing="ij")
    ti_p = np.loadtxt("data/raw/piqueux2019/TI_SI.ascii")
    arc_ti = ti_p[np.ix_((lat_p >= 37.0) & (lat_p <= 50.0), (lon_p >= 180.0) & (lon_p <= 205.0))]
    pq_pibia = inv["piqueux_d_2ppd"]
    pq_ref = inv["piqueux_ref_2ppd"]

    df_pq = pd.DataFrame({
        "Latitude_deg_N": np.round(pq_lat_g[pq_valid], 4),
        "Longitude_deg_E": np.round(pq_lon_g[pq_valid], 4),
        "PI_BIA_D_2ppd_m": np.round(pq_pibia[pq_valid], 4),
        "Piqueux2019_d_m": np.round(pq_ref[pq_valid], 4),
        "Piqueux2019_TI_SI": np.round(arc_ti[pq_valid], 2),
        "Diff_PIBIA_minus_Piqueux_m": np.round((pq_pibia - pq_ref)[pq_valid], 4),
    })
    df_pq.to_csv(os.path.join(out_dir, "SourceData_Fig4_Piqueux_Comparison.csv"), index=False)

    # =========================================================================
    # 4b. Figure 5 RAI and screening-class grid
    # =========================================================================
    lats_5 = inv["lats"]
    lons_5 = inv["lons"]
    elev_16 = inv["elev_16"]
    slope_16 = inv["slope_16"]
    slope_64_max_16 = inv["slope_64_max_16"]
    themis_ti_16 = inv["themis_ti_16"]
    themis_valid_16 = inv["themis_valid_16"]
    # Same classes as fig5_landing_sites_and_topography.py: 0 = passes with TI in
    # the 150-400 TIU window, 1 = passes with TI outside it, 2 = passes without
    # valid THEMIS coverage, 3 = fails elevation or slope, 4 = steep wall.
    safe_eng = (elev_16 <= -3000.0) & (slope_16 <= 2.0) & (slope_64_max_16 <= 3.0)
    screen = np.full(rai.shape, 2, dtype=int)
    screen[safe_eng & themis_valid_16 & ((themis_ti_16 < 150.0) | (themis_ti_16 > 400.0))] = 1
    screen[safe_eng & themis_valid_16 & (themis_ti_16 >= 150.0) & (themis_ti_16 <= 400.0)] = 0
    screen[~safe_eng] = 3
    screen[slope_64_max_16 > 10.0] = 4
    lon_g5, lat_g5 = np.meshgrid(lons_5, lats_5)
    df_f5 = pd.DataFrame({
        "Latitude_deg_N": np.round(lat_g5.ravel(), 4),
        "Longitude_deg_E": np.round(lon_g5.ravel(), 4),
        "RAI": np.round(rai.ravel(), 4),
        "Screen_Class": screen.ravel(),
    })
    df_f5.to_csv(os.path.join(out_dir, "SourceData_Fig5_RAI_Screen.csv"), index=False)

    # =========================================================================
    # 5. Figure 6 Scorecard & Table 3 Top-5 Candidate Landing Sites
    # =========================================================================
    top_sites = eval_metrics["top_landing_sites_arcadia"]
    sc_rows = []
    tab3_rows = []
    # Derive the scorecard notes from the current model output, not from fixed
    # numbers stored in this script.
    best_rai_rank = max(top_sites, key=lambda s: s["RAI_score"])["rank"]
    best_p_rank = max(top_sites, key=lambda s: s["predicted_exposure_probability_at_0p5m"])["rank"]
    best_ti_rank = max(top_sites, key=lambda s: s["themis_ti_100m_64ppd_med_tiu"])["rank"]
    lowest_elev_rank = min(top_sites, key=lambda s: s["elevation_m"])["rank"]
    site_notes = []
    for s in top_sites:
        if s["rank"] == best_rai_rank:
            note = (
                f"Highest RAI ({s['RAI_score']:.3f}) among Top-5; smooth northern plain"
            )
        elif s["rank"] == best_p_rank:
            note = (
                f"Highest model-based 0.5 m exposure probability ({s['predicted_exposure_probability_at_0p5m']:.3f}) among Top-5; "
                f"low 16-ppd slope ({s['slope_16_deg']:.3f} deg)"
            )
        elif s["rank"] == best_ti_rank:
            note = (
                f"Highest THEMIS TI among Top-5 "
                f"({s['themis_ti_100m_64ppd_med_tiu']:.1f} tiu)"
            )
        elif s["rank"] == lowest_elev_rank:
            note = (
                f"Lowest elevation ({s['elevation_m']:.0f} m) among Top-5; "
                f"depth interval {s['predicted_ice_depth_p16_m']:.2f}-"
                f"{s['predicted_ice_depth_p84_m']:.2f} m"
            )
        else:
            note = (
                f"0.5 m exposure probability {s['predicted_exposure_probability_at_0p5m']:.3f}; north-central plain"
            )
        site_notes.append(note)
    for s in top_sites:
        slope_fac = float(np.clip(1.0 - s["slope_16_deg"] / 10.0, 0.0, 1.0))
        edl_fac = float(np.clip((-s["elevation_m"] - 1500.0) / 2500.0, 0.0, 1.0))
        sc_rows.append({
            "Rank": s["rank"],
            "Site": f"Site #{s['rank']}",
            "Latitude_deg_N": s["lat"],
            "Longitude_deg_E": s["lon"],
            "Elevation_m": s["elevation_m"],
            "Slope_16_deg": s["slope_16_deg"],
            "Slope_64_Mean_deg": s["slope_64_mean_deg"],
            "Slope_64_Max_deg": s["slope_64_max_deg"],
            "THEMIS_TI_100m_64ppd_Med_tiu": s["themis_ti_100m_64ppd_med_tiu"],
            "THEMIS_TI_100m_16ppd_tiu": s["themis_ti_100m_16ppd_tiu"],
            "P_expose_by_0p5m": s["predicted_exposure_probability_at_0p5m"],
            "Sigma_P_expose_by_0p5m": s["exposure_probability_sigma_at_0p5m"],
            "P_expose_by_0p5m_p05": s["exposure_probability_p05_at_0p5m"],
            "P_expose_by_0p5m_p16": s["exposure_probability_p16_at_0p5m"],
            "P_expose_by_0p5m_p84": s["exposure_probability_p84_at_0p5m"],
            "P_expose_by_0p5m_5th_pct_LCB": s["exposure_probability_lcb95_at_0p5m"],
            "P_expose_by_1p0m": s["predicted_exposure_probability_at_1p0m"],
            "D_med_m": s["predicted_ice_depth_m"],
            "D_p16_m": s["predicted_ice_depth_p16_m"],
            "D_p84_m": s["predicted_ice_depth_p84_m"],
            "Sigma_D_epist_m": s["depth_epistemic_unc_m"],
            "Sigma_D_pred_m": s["depth_uncertainty_m"],
            "D_UCB_m": s["depth_ucb_m"],
            "Slope_Safety_Factor": round(slope_fac, 4),
            "EDL_Margin_Factor": round(edl_fac, 4),
            "RAI_Score": s["RAI_score"],
        })
        tab3_rows.append({
            "Rank": f"#{s['rank']}",
            "Latitude_deg_N": s["lat"],
            "Longitude_deg_E": s["lon"],
            "Elevation_m": s["elevation_m"],
            "Slope_16_deg": s["slope_16_deg"],
            "Slope_64_Mean_Max_deg": f"{s['slope_64_mean_deg']:.3f} / {s['slope_64_max_deg']:.3f}",
            "THEMIS_TI_100m_Med_tiu": s["themis_ti_100m_64ppd_med_tiu"],
            "P_expose_by_0p5m_16_84_pct": f"{s['predicted_exposure_probability_at_0p5m']:.3f} ({s['exposure_probability_p16_at_0p5m']:.3f}–{s['exposure_probability_p84_at_0p5m']:.3f})",
            "P_expose_by_0p5m_p05": s["exposure_probability_p05_at_0p5m"],
            "D_med_m_16_84": f"{s['predicted_ice_depth_m']:.3f} ({s['predicted_ice_depth_p16_m']:.3f}-{s['predicted_ice_depth_p84_m']:.3f})",
            "RAI_Score": s["RAI_score"],
            "Primary_Characteristics": site_notes[s["rank"] - 1],
        })
    df_sc = pd.DataFrame(sc_rows)
    legacy_f5_sc = os.path.join(out_dir, "SourceData_Fig5_Scorecard.csv")
    if os.path.exists(legacy_f5_sc):
        os.remove(legacy_f5_sc)
    df_sc.to_csv(os.path.join(out_dir, "SourceData_Fig6_Scorecard.csv"), index=False)
    df_t3 = pd.DataFrame(tab3_rows)
    df_t3.to_csv(os.path.join(out_dir, "SourceData_Table3_LandingSites.csv"), index=False)

    # =========================================================================
    # 6. Consolidated Master Excel Workbook
    # =========================================================================
    excel_path = os.path.join(out_dir, "SourceData_Master.xlsx")
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        df_bench.to_excel(writer, sheet_name="Fig3_Benchmarks_N109", index=False)
        df_roc.to_excel(writer, sheet_name="Fig3_ROC_Curves", index=False)
        df_rocx.to_excel(writer, sheet_name="Fig3_ROC_Exact", index=False)
        df_ab.to_excel(writer, sheet_name="Fig3_Ablation_Suite", index=False)
        df_sens.to_excel(writer, sheet_name="TableS_PublicationSensitivity", index=False)
        df_tran.to_excel(writer, sheet_name="Fig4_Transects", index=False)
        df_unc_dist.to_excel(writer, sheet_name="Fig4_Uncertainty_Dist", index=False)
        df_pq.to_excel(writer, sheet_name="Fig4_Piqueux_n1068", index=False)
        df_f5.to_excel(writer, sheet_name="Fig5_RAI_Screen", index=False)
        df_sc.to_excel(writer, sheet_name="Fig6_Scorecard", index=False)
        df_t3.to_excel(writer, sheet_name="Table3_LandingSites", index=False)

    print(f"Successfully exported all Source Data tables to {out_dir}/ and {excel_path}!")


if __name__ == "__main__":
    export_all()
