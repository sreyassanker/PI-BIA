#!/usr/bin/env python3
"""
fig3_empirical_validation.py
============================
Generates Figure 3: 2x2 empirical validation, feature and coordinate ablation,
direct depth parity, and censoring-bound violation rates for Primary_Phys64.

Outputs:
- figures/fig3_empirical_validation_curves.pdf (TrueType vector PDF)
- figures/fig3_empirical_validation_curves.png (1000 dpi RGB, >= 7480 px)
- asr-submission/Figure_3.png (byte-identical mirror)

Usage:
    python3 scripts/04_visualization/fig3_empirical_validation.py
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc as roc_auc
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "03_modeling"))
import plot_utils as pu  # noqa: E402
import train_model as tm  # noqa: E402

OUT_PNG = "figures/fig3_empirical_validation_curves.png"
OUT_PDF = "figures/fig3_empirical_validation_curves.pdf"
ASR_PNG = "asr-submission/Figure_3.png"


def generate_figure():
    pu.configure_pub_style()
    print("Loading verified metrics, ablations, and benchmarks for Figure 3...")

    with open("data/processed/evaluation_metrics.json", encoding="utf-8") as f:
        eval_metrics = json.load(f)
    with open("data/processed/ablation_audit_results.json", encoding="utf-8") as f:
        ab_audit = json.load(f)
    model_spec = eval_metrics.get("model_specification") or {}
    fit_kwargs = model_spec.get("fit_kwargs")
    if not fit_kwargs:
        raise KeyError(
            "evaluation_metrics.json has no model_specification.fit_kwargs; "
            "rerun scripts/03_modeling/train_model.py before rendering Figure 3."
        )
    fit_kwargs = dict(fit_kwargs)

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
    y_cr = y[crater_mask]

    fit_c = tm.fit_joint_censored_model(X_norm, obs_all, tm.PRIMARY_FEATURE_NAMES, **fit_kwargs)
    lap = tm.compute_laplace_covariance(fit_c)
    pred_in = tm.predict_joint_with_uncertainty(
        X_norm, fit_c, tm.PRIMARY_FEATURE_NAMES, sd,
        sepi_vals=feat_dict["sepi"], cov_laplace=lap["cov_laplace"], d_cav_log=d_cav_log,
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof5_det = np.full(n, np.nan)
    fpr_grid = np.linspace(0.0, 1.0, 101)
    fold_tprs = []
    for tr, va in skf.split(X, y):
        mf, sf = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-6
        obs_tr = {k: v[tr] for k, v in obs_all.items()}
        rf = tm.fit_joint_censored_model((X[tr] - mf) / sf, obs_tr, tm.PRIMARY_FEATURE_NAMES, **fit_kwargs)
        pv = tm.predict_joint_with_uncertainty((X[va] - mf) / sf, rf, tm.PRIMARY_FEATURE_NAMES, sf, d_cav_log=d_cav_log[va])
        oof5_det[va] = pv["p_expose"]
        cm_v = crater_mask[va]
        f_cv, t_cv, _ = roc_curve(y[va][cm_v], pv["p_expose"][cm_v])
        it = np.interp(fpr_grid, f_cv, t_cv)
        it[0] = 0.0
        fold_tprs.append(it)
    mean_tpr = np.mean(fold_tprs, axis=0)
    mean_tpr[0], mean_tpr[-1] = 0.0, 1.0
    std_tpr = np.std(fold_tprs, axis=0)

    df_roc = pd.read_csv("data/source_data/SourceData_Fig3_ROC.csv")
    df_bench = pd.read_csv("data/source_data/SourceData_Fig3_Benchmarks.csv")

    # Exact (unsmoothed) ROC points. The 101-point grid in SourceData_Fig3_ROC.csv
    # is a smoothed view: a straight-line join between those points loses ~0.001 in
    # area, so the drawn curve would not match the printed AUC. Plot the exact
    # points instead, and refuse to render if they are missing.
    ROC_EXACT = "data/source_data/SourceData_Fig3_ROC_Exact.csv"
    if not os.path.exists(ROC_EXACT):
        raise FileNotFoundError(
            f"{ROC_EXACT} is missing; rerun scripts/04_visualization/export_source_data.py "
            "so the drawn ROC curves match their printed AUCs."
        )
    df_rocx = pd.read_csv(ROC_EXACT)
    roc_exact = {}
    for _curve in ("CV5_Pooled", "LOOCV", "Spatial10x20deg_5degBuffer"):
        _sub = df_rocx[df_rocx["Curve"] == _curve]
        if _sub.empty:
            raise KeyError(f"{ROC_EXACT} has no curve {_curve!r}")
        roc_exact[_curve] = (_sub["FPR"].to_numpy(), _sub["TPR"].to_numpy())

    # 9.2 x 8.4 in @ 1000 dpi -> 9200 x 8400 px (aspect 1.095:1)
    # 7.48 / 9.2 = 0.8130 -> 10.2 pt * 0.85 * 0.8130 = 7.05 pt subscripts >= 7.0 pt!
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.4))
    fig.subplots_adjust(left=0.075, right=0.968, top=0.952, bottom=0.072, wspace=0.48, hspace=0.30)

    ax_roc = axes[0, 0]
    ax_abl = axes[0, 1]
    ax_dir = axes[1, 0]
    ax_cen = axes[1, 1]

    # =========================================================================
    # Panel (a): Crater exposure at the observed excavation depth
    # =========================================================================
    auc_cv5 = eval_metrics["metrics_PI_BIA"]["crater_exposure_at_observed_d_cav_5fold_cv_pooled"]["roc_auc"]
    ece_cv5 = eval_metrics["metrics_PI_BIA"]["crater_exposure_at_observed_d_cav_5fold_cv_pooled"]["quantile_ece_10bin"]
    brier_cv5 = eval_metrics["metrics_PI_BIA"]["crater_exposure_at_observed_d_cav_5fold_cv_pooled"]["brier"]
    auc_loo = ab_audit["ablation_suite"]["Primary_Phys64"]["loocv"]["crater_exposure_at_observed_d_cav"]["roc_auc"]
    auc_sb10 = ab_audit["primary_model_spatial_cv_buffered"]["blocks_10x20deg"]["crater_exposure_at_observed_d_cav"]["roc_auc"]

    fpr_cv5, tpr_cv5, _ = roc_curve(y_cr, oof5_det[crater_mask])

    ax_roc.fill_between(
        fpr_grid, np.maximum(mean_tpr - std_tpr, 0.0), np.minimum(mean_tpr + std_tpr, 1.0),
        color="#56b4e9", alpha=0.22, label="Fold-to-fold SD band",
    )
    f_loo, t_loo = roc_exact["LOOCV"]
    f_sb, t_sb = roc_exact["Spatial10x20deg_5degBuffer"]
    f_cvx, t_cvx = roc_exact["CV5_Pooled"]
    for _drawn, _printed, _name in (
        (roc_auc(f_loo, t_loo), auc_loo, "LOOCV"),
        (roc_auc(f_sb, t_sb), auc_sb10, "Buffered 10x20"),
        (roc_auc(f_cvx, t_cvx), auc_cv5, "5-fold CV"),
    ):
        assert abs(_drawn - _printed) < 1e-9, (
            f"Drawn {_name} area {_drawn:.6f} does not match the printed AUC {_printed:.6f}"
        )

    ax_roc.plot(f_loo, t_loo, color="#009e73", lw=1.7, ls="-.",
                label=f"LOOCV ({auc_loo:.4f})")
    ax_roc.plot(f_sb, t_sb, color="#9f1239", lw=1.7, ls=":",
                label=f"Buffered 10°×20° (≤5°) ({auc_sb10:.4f})")
    ax_roc.plot(f_cvx, t_cvx, color="#d55e00", lw=2.0, ls="--",
                label=f"5-fold CV ({auc_cv5:.4f})")
    ax_roc.plot([0, 1], [0, 1], color="#64748b", lw=1.1, ls=":", label="Chance (0.500)")

    ax_roc.text(
        0.96, 0.42, f"Q-ECE = {ece_cv5:.3f} | Brier = {brier_cv5:.3f}",
        transform=ax_roc.transAxes, fontsize=8.8, ha="right", va="bottom", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.7),
    )

    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.03)
    ax_roc.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=10.0)
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)", fontsize=10.0)
    ax_roc.tick_params(labelsize=9.0)
    ax_roc.set_title("(a) Held-Out Exposure at Excavation Depth", loc="left", fontsize=10.8, fontweight="bold", pad=6)
    ax_roc.legend(loc="lower right", fontsize=10.0, framealpha=0.94, edgecolor="#cbd5e1", borderpad=0.30, labelspacing=0.25, handlelength=1.5, handletextpad=0.5)
    ax_roc.grid(True, alpha=0.25)

    # =========================================================================
    # Panel (b): Exploratory feature/modality ablations. The primary model is fixed
    # in advance; these comparisons do not select features or hyperparameters.
    order_keys = [
        ("Primary_Phys64", "Primary Phys64"),
        ("Phys64_Plus_Lat", "Phys64 + Latitude"),
        ("Phys64_Plus_Lon", "Phys64 + Longitude"),
        ("Phys64_Plus_LatLon", "Phys64 + Lat + Lon"),
        ("Latitude_Only", "Latitude Only"),
        ("Phys16_ScaleMatched", "Phys16 Scale-Matched"),
        ("Thermophysical_Only", "Thermophysical Only"),
        ("MOLA64_GRS_Only", "MOLA64 + GRS"),
        ("Nuclear_Only", "Nuclear Only (CEPI)"),
        ("Topography_Only", "Topography Only"),
    ]
    y_pos = np.arange(len(order_keys))[::-1]
    ax_abl.axhspan(y_pos[0] - 0.42, y_pos[0] + 0.42, color="#e0f2fe", alpha=0.75, zorder=0)
    rep_means, rep_stds, sb10_vals, lopo_vals = [], [], [], []
    for key, _ in order_keys:
        d = ab_audit["ablation_suite"][key]
        rep_means.append(d["cv_5fold_100repeats"]["crater_exposure_auc_mean"])
        rep_stds.append(d["cv_5fold_100repeats"]["crater_exposure_auc_std"])
        sb10_vals.append(d["spatial_block_cv"]["blocks_10x20deg"]["crater_exposure_at_observed_d_cav"]["roc_auc"])
        lopo_vals.append(d["leave_one_province_out"]["pooled_crater_exposure_at_observed_d_cav"]["roc_auc"])

    rep_means = np.asarray(rep_means)
    rep_stds = np.asarray(rep_stds)
    sb10_vals = np.asarray(sb10_vals)
    lopo_vals = np.asarray(lopo_vals)
    ax_abl.axvline(0.5, color="#64748b", ls=":", lw=1.2, label="Chance (0.500)")
    m_rep = np.isfinite(rep_means)
    ax_abl.errorbar(
        rep_means[m_rep], y_pos[m_rep] + 0.15, xerr=rep_stds[m_rep], fmt="o",
        color="#0072b2", ecolor="#0072b2", elinewidth=1.4, capsize=2.8,
        markersize=5.8, zorder=4, label="5-fold ± SD",
    )
    m_sb = np.isfinite(sb10_vals)
    ax_abl.scatter(
        sb10_vals[m_sb], y_pos[m_sb], marker="^", s=40, color="#d55e00",
        edgecolor="#0f172a", linewidth=0.5, zorder=5, label="Unbuffered (optimistic)",
    )
    m_lp = np.isfinite(lopo_vals)
    ax_abl.scatter(
        lopo_vals[m_lp], y_pos[m_lp] - 0.15, marker="s", s=32, color="#9f1239",
        edgecolor="#0f172a", linewidth=0.5, zorder=4, label="Province holdout",
    )
    rmses = [ab_audit["ablation_suite"][k]["direct_depth_loocv_n6"]["rmse_m"] for k, _ in order_keys]
    for idx_r, (yp, rm) in enumerate(zip(y_pos, rmses)):
        ax_abl.text(
            0.992, yp, f"{rm:.3f}", fontsize=8.8,
            fontweight="bold" if idx_r == 0 else "normal",
            color="#0f172a", ha="center", va="center",
        )
    ax_abl.text(
        0.992, y_pos[0] + 0.60, "RMSE (m)", fontsize=8.8, fontweight="bold",
        color="#334155", ha="center", va="bottom",
    )
    # Divider so the RMSE column reads as a table column, not as AUC values.
    # It sits left of the column with clear space on both sides.
    ax_abl.axvline(0.925, color="#94a3b8", lw=1.0, ls=(0, (3, 3)), zorder=1)

    ax_abl.set_yticks(y_pos)
    ax_abl.set_yticklabels([lbl for _, lbl in order_keys], fontsize=8.8)
    ax_abl.get_yticklabels()[0].set_fontweight("bold")
    ax_abl.set_xlim(0.5, 1.06)
    ax_abl.set_ylim(-0.65, len(order_keys) + 0.45)
    # Stop the ticks at 0.9: the right-hand strip is the RMSE column, not AUC space.
    ax_abl.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax_abl.set_xlabel("Crater-exposure ROC-AUC at observed excavation depth", fontsize=9.4)
    ax_abl.tick_params(labelsize=8.8)
    ax_abl.set_title("(b) Ablations and transfer checks", loc="left", fontsize=10.8, fontweight="bold", pad=6)
    ax_abl.legend(loc="upper left", fontsize=10.0, framealpha=0.94, edgecolor="#cbd5e1", borderpad=0.30, labelspacing=0.25, handlelength=1.5, handletextpad=0.5)
    ax_abl.grid(True, axis="x", alpha=0.25)

    # Panel (c): Morphology & Trench Anchor Parity (n = 6 Anchors)
    # =========================================================================
    dir_samples = [s for s in samples if s["obs_type"] == "direct"]
    dir_idx = [i for i, s in enumerate(samples) if s["obs_type"] == "direct"]
    d_meas = np.array([s["direct_depth"] for s in dir_samples])
    d_lo_m = np.array([s["direct_lo"] for s in dir_samples])
    d_hi_m = np.array([s["direct_hi"] for s in dir_samples])
    d_in_med = pred_in["d_med_m"][dir_idx]
    d_in_p16 = pred_in["d_p16_m"][dir_idx]
    d_in_p84 = pred_in["d_p84_m"][dir_idx]
    d_loo_map = {r["site_id"]: r["pred_loocv_m"] for r in eval_metrics["metrics_PI_BIA"]["direct_depth_n6"]["site_predictions"]}
    d_loo = np.array([d_loo_map[s["site_id"]] for s in dir_samples])

    ax_dir.fill_between([0.0, 1.18], [-0.10, 1.08], [0.10, 1.28], color="#e2e8f0", alpha=0.55, label="±0.10 m band")
    ax_dir.plot([0.0, 1.18], [0.0, 1.18], "k--", lw=1.2, label="1:1 parity")

    ax_dir.errorbar(
        d_meas, d_in_med,
        xerr=[d_meas - d_lo_m, d_hi_m - d_meas],
        yerr=[d_in_med - d_in_p16, d_in_p84 - d_in_med],
        fmt="o", color="#0072b2", ecolor="#56b4e9", elinewidth=1.5, capsize=3.0,
        markersize=6.2, zorder=4, label=r"In-sample $D_{\mathrm{med}}$ ([16th, 84th])",
    )
    ax_dir.plot(
        d_meas, d_loo, "D", color="#d55e00", markeredgecolor="#0f172a", markeredgewidth=0.7,
        markersize=6.2, zorder=5,
        label=f"LOOCV (RMSE = {eval_metrics['metrics_PI_BIA']['direct_depth_n6']['loocv_rmse_m']:.3f} m)",
    )

    dir_label_layout = {
        "Phoenix": ((0.035, 0.185), "bottom", "left"),
        "Site 1": ((0.04, 0.68), "bottom", "left"),
        "Site 11": ((0.04, 0.37), "bottom", "left"),
        "Site 7": ((0.71, 0.41), "center", "left"),
        "Site 48": ((0.67, 0.25), "center", "left"),
        "Site 18": ((0.74, 0.56), "top", "left"),
    }
    for j, s in enumerate(dir_samples):
        sid = s["site_id"]
        xytext, va, ha = dir_label_layout[sid]
        xy_anchor = (float(d_meas[j]), float(d_in_med[j]))
        sep = "\n" if sid in ("Phoenix", "Site 11") else " "
        ax_dir.annotate(
            f"{sid}{sep}({d_meas[j]:.2f} m)", xy_anchor,
            xytext=xytext, textcoords="data", fontsize=8.8, fontweight="bold",
            color="#0f172a", va=va, ha=ha, zorder=6,
            arrowprops=dict(arrowstyle="-|>", color="#475569", lw=0.95, shrinkB=4),
        )

    dm6 = eval_metrics["metrics_PI_BIA"]["direct_depth_n6"]
    ax_dir.text(
        0.96, 0.04,
        f"LOOCV (n = 6): RMSE = {dm6['loocv_rmse_m']:.3f} m\nMAE = {dm6['loocv_mae_m']:.3f} m | R² = {dm6['loocv_r2']:.3f}",
        transform=ax_dir.transAxes, fontsize=8.8, va="bottom", ha="right", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.7),
    )

    ax_dir.set_xlim(0.0, 1.18)
    ax_dir.set_ylim(0.0, 1.18)
    ax_dir.set_xlabel("Reference Anchor Ice Depth (m)", fontsize=10.0)
    ax_dir.set_ylabel(r"Predicted Median Depth $D_{\mathrm{med}}$ (m)", fontsize=10.5)
    ax_dir.tick_params(labelsize=9.0)
    ax_dir.set_title("(c) Morphology & Trench Anchors (n = 6)", loc="left", fontsize=10.8, fontweight="bold", pad=6)
    ax_dir.legend(loc="upper left", fontsize=10.0, framealpha=0.94, edgecolor="#cbd5e1", borderpad=0.30, labelspacing=0.25, handlelength=1.5, handletextpad=0.5)
    ax_dir.grid(True, alpha=0.25)

    # =========================================================================
    # Panel (d): in-sample censoring consistency diagnostic
    # =========================================================================
    g = np.array([0.05, 6.0])
    ax_cen.fill_between(g, 0.04, g, color="#eff6ff", alpha=0.82, zorder=0)
    ax_cen.fill_between(g, g, 6.0, color="#fff7ed", alpha=0.72, zorder=0)
    ax_cen.plot(g, g, "k--", lw=1.2, zorder=2, label="1:1 ($D_{\\mathrm{med}} = d_{\\mathrm{cav}}$)")

    m_left = (df_bench["Obs_Type"] == "left").values
    m_int = (df_bench["Obs_Type"] == "interval").values
    m_dir_c = (df_bench["Obs_Type"] == "direct").values & np.isfinite(df_bench["d_exc_icy_m"].values)
    m_right = (df_bench["Obs_Type"] == "right").values

    xr = df_bench.loc[m_right, "d_exc_nonicy_m"].values
    yr = df_bench.loc[m_right, "Predicted_D_med_m"].values
    yr_lo = yr - df_bench.loc[m_right, "Predicted_D_p16_m"].values
    yr_hi = df_bench.loc[m_right, "Predicted_D_p84_m"].values - yr
    ax_cen.errorbar(
        xr, yr, yerr=[yr_lo, yr_hi], fmt="s", color="#d55e00", ecolor="#fdba74",
        elinewidth=0.9, capsize=0, markersize=4.4, alpha=0.88, zorder=3,
        label="Dry right (n=71)",
    )

    xl = df_bench.loc[m_left, "d_exc_icy_m"].values
    yl = df_bench.loc[m_left, "Predicted_D_med_m"].values
    yl_lo = yl - df_bench.loc[m_left, "Predicted_D_p16_m"].values
    yl_hi = df_bench.loc[m_left, "Predicted_D_p84_m"].values - yl
    ax_cen.errorbar(
        xl, yl, yerr=[yl_lo, yl_hi], fmt="v", color="#0072b2", ecolor="#7dd3fc",
        elinewidth=1.0, capsize=0, markersize=5.2, zorder=4,
        label="Icy left (n=25)",
    )

    xi_lo = df_bench.loc[m_int, "d_exc_nonicy_m"].values
    xi_hi = df_bench.loc[m_int, "d_exc_icy_m"].values
    xi_mid = np.sqrt(xi_lo * xi_hi)
    yi = df_bench.loc[m_int, "Predicted_D_med_m"].values
    yi_lo = yi - df_bench.loc[m_int, "Predicted_D_p16_m"].values
    yi_hi = df_bench.loc[m_int, "Predicted_D_p84_m"].values - yi
    ax_cen.errorbar(
        xi_mid, yi, xerr=[xi_mid - xi_lo, xi_hi - xi_mid], yerr=[yi_lo, yi_hi],
        fmt="D", color="#9f1239", ecolor="#9f1239", elinewidth=1.3, capsize=2.2,
        markersize=5.4, zorder=5, label="Interval (n=6)",
    )

    xd = df_bench.loc[m_dir_c, "d_exc_icy_m"].values
    yd = df_bench.loc[m_dir_c, "Predicted_D_med_m"].values
    ax_cen.scatter(
        xd, yd, marker="*", s=80, color="#56b4e9", edgecolor="#0f172a",
        linewidth=0.6, zorder=6, label="Direct (n=5)",
    )

    dry_bound_mask = (df_bench["Ground_Truth_Ice"].values == 0)
    icy_bound_mask = ((df_bench["Ground_Truth_Ice"].values == 1)
                      & np.isfinite(df_bench["d_exc_icy_m"].values))
    dry_med_ok = int(np.sum(df_bench.loc[dry_bound_mask, "Predicted_D_med_m"].values
                            >= df_bench.loc[dry_bound_mask, "d_exc_nonicy_m"].values))
    dry_1s_ok = int(np.sum(df_bench.loc[dry_bound_mask, "Predicted_D_p84_m"].values
                           >= df_bench.loc[dry_bound_mask, "d_exc_nonicy_m"].values))
    icy_med_ok = int(np.sum(df_bench.loc[icy_bound_mask, "Predicted_D_med_m"].values
                            <= df_bench.loc[icy_bound_mask, "d_exc_icy_m"].values))
    icy_1s_ok = int(np.sum(df_bench.loc[icy_bound_mask, "Predicted_D_p16_m"].values
                           <= df_bench.loc[icy_bound_mask, "d_exc_icy_m"].values))
    n_dry_b = int(dry_bound_mask.sum())
    n_icy_b = int(icy_bound_mask.sum())
    ax_cen.text(
        0.058, 4.9,
        "Dry: $D_{\\mathrm{med}} \\geq d_{\\mathrm{dry}}$\n"
        f"{dry_med_ok}/{n_dry_b} ({100*dry_med_ok/n_dry_b:.1f}%)\n"
        f"{dry_1s_ok}/{n_dry_b} ({100*dry_1s_ok/n_dry_b:.1f}% 1σ)",
        fontsize=10.2, color="#9a3412", fontweight="bold", ha="left", va="top", zorder=9,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#fff7ed", alpha=0.95, edgecolor="#fdba74", lw=0.6),
    )
    ax_cen.text(
        4.95, 0.058,
        "Icy: $D_{\\mathrm{med}} \\leq d_{\\mathrm{icy}}$\n"
        f"{icy_med_ok}/{n_icy_b} ({100*icy_med_ok/n_icy_b:.1f}%)\n"
        f"{icy_1s_ok}/{n_icy_b} ({100*icy_1s_ok/n_icy_b:.1f}% 1σ)",
        fontsize=10.2, color="#0c4a6e", fontweight="bold", ha="right", va="bottom", zorder=9,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#eff6ff", alpha=0.95, edgecolor="#93c5fd", lw=0.6),
    )

    ax_cen.set_xscale("log")
    ax_cen.set_yscale("log")
    ax_cen.set_xlim(0.055, 5.4)
    ax_cen.set_ylim(0.052, 5.4)
    ticks = [0.1, 0.2, 0.5, 1.0, 2.0, 4.0]
    ax_cen.set_xticks(ticks)
    ax_cen.set_xticklabels([str(t) for t in ticks], fontsize=8.8)
    ax_cen.set_yticks(ticks)
    ax_cen.set_yticklabels([str(t) for t in ticks], fontsize=8.8)
    ax_cen.set_xlabel("Crater Excavation Probe Depth (m)", fontsize=10.6)
    ax_cen.set_ylabel("Predicted $D_{\\mathrm{med}}$ & [16th, 84th] (m)", fontsize=10.6)
    ax_cen.tick_params(labelsize=8.8)
    ax_cen.set_title("(d) Censoring-bound checks (n = 107)", loc="left", fontsize=10.8, fontweight="bold", pad=6)
    ax_cen.legend(loc="upper right", fontsize=10.0, framealpha=0.94, edgecolor="#cbd5e1", borderpad=0.30, labelspacing=0.25, handlelength=1.5, handletextpad=0.5)
    ax_cen.grid(True, which="major", alpha=0.25)

    # The top-row gap carries panel (b)'s long model names and must stay wide.
    # The bottom-row gap only carries panel (d)'s tick labels and y title, so move
    # panel (d)'s left edge into it and give the extra width to (d).
    pos_c = ax_dir.get_position()
    pos_d = ax_cen.get_position()
    grow = min(0.075, max(0.0, pos_d.x0 - pos_c.x1 - 0.095))
    ax_cen.set_position([pos_d.x0 - grow, pos_d.y0, pos_d.width + grow, pos_d.height])

    pu.save_and_verify_figure(
        fig, OUT_PNG, OUT_PDF, ASR_PNG, dpi=1000, min_font_pt=8.8, pdf_dpi=350, tight=False,
    )


if __name__ == "__main__":
    generate_figure()
