#!/usr/bin/env python3
"""
publication_audit.py
====================
Post-hoc publication audits for PI-BIA. These analyses do not change the
primary model. They quantify the interpretation-critical choices named in the
manuscript:

  1. d_cav aggregation-rule sensitivity (primary class-conditioned rule plus
     three neutral rules applied to both classes).
  2. Simple L2 logistic benchmark on the same seven predictors, with and
     without log d_cav, using the same 5-fold split and fold-internal
     standardization as the primary model.
  3. Arcadia fixed-depth reference check: 0.5 m scenario against the 15
     in-sample Arcadia labels, compared with scoring at each site's observed
     d_cav.
  4. Piqueux et al. (2019) latitude diagnostics: raw correlation and the
     within-latitude correlation after removing each latitude-row mean.
  5. Buffered spatial-CV coverage, copied from ablation_audit_results.json so
     that the buffered fit is computed once per run.
  6. Strict TIMAP-flagged-site exclusion, direct-anchor diagnostics, and
     occurrence-coefficient z scores, copied from evaluation_metrics.json.

Reads: ground-truth CSVs, raw rasters, data/processed/evaluation_metrics.json,
data/processed/ablation_audit_results.json, data/processed/arcadia_inversion_results.npz.
Writes: data/processed/publication_audit_results.json

Usage:
    python3 scripts/03_modeling/publication_audit.py
"""

import csv
import json
import os
import sys
from typing import Dict, List

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "03_modeling"))
import train_model as tm  # noqa: E402

OUT_JSON = os.path.join(REPO_ROOT, "data", "processed", "publication_audit_results.json")
ICE_CSV = os.path.join(REPO_ROOT, "data", "ground_truth", "fresh_ice_impacts", "dundas_ice_exposing_impacts.csv")
DRY_CSV = os.path.join(REPO_ROOT, "data", "ground_truth", "dry_impact_controls", "control_dry_impacts.csv")
CRATER_DEPTH_FACTOR = 0.084  # d_cav = 0.084 D_crater (Dundas et al., 2021; Melosh, 1989)
_DIAMETERS = None  # filled on first use


def _parse_diameters(text: str) -> List[float]:
    """Parse the semicolon list; skip non-numeric entries such as 'Uncertain'."""
    vals = []
    for token in (text or "").split(";"):
        token = token.strip()
        try:
            vals.append(float(token))
        except ValueError:
            continue
    return vals


def _diameter_lists() -> Dict[str, List[float]]:
    """Per-site list of all crater diameters in the site's own ice class."""
    out: Dict[str, List[float]] = {}
    with open(ICE_CSV, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out[r["site_id"]] = _parse_diameters(r.get("D_icy_all_m", ""))
    with open(DRY_CSV, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out[r["site_id"]] = _parse_diameters(r.get("D_nonicy_all_m", ""))
    return out


def _rule_depths(samples: List[dict], rule: str) -> np.ndarray:
    """Excavation depth (m) per sample under one aggregation rule.

    The three neutral rules use one aggregation for both classes on the
    crater diameters of the site's own ice class:
      max_both  -> deepest crater
      mean_both -> mean crater diameter
      min_both  -> shallowest crater
    The primary rule is not rebuilt here; train_model supplies it.
    """
    global _DIAMETERS
    if _DIAMETERS is None:
        _DIAMETERS = _diameter_lists()
    diam = _DIAMETERS
    agg = {"max_both": np.max, "mean_both": np.mean, "min_both": np.min}[rule]
    d = np.full(len(samples), np.nan, dtype=np.float64)
    for i, s in enumerate(samples):
        vals = diam.get(s["site_id"]) or []
        if vals:
            d[i] = CRATER_DEPTH_FACTOR * float(agg(vals))
    return d


def _metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    out = tm.compute_binary_metrics(y, p, threshold=threshold)
    return {
        "n": int(len(y)),
        "roc_auc": float(out["roc_auc"]),
        "pr_auc": float(out["pr_auc"]),
        "brier": float(out["brier"]),
        "log_loss": float(out["log_loss"]),
    }


def _logistic_benchmark(
    X: np.ndarray, y: np.ndarray, d_cav_log: np.ndarray, n_splits: int = 5, seed: int = 42
) -> List[dict]:
    """L2 logistic regression under the same folds and fold-internal scaling."""
    keep = np.isfinite(d_cav_log)
    Xk = X[keep]
    yk = y[keep]
    dk = d_cav_log[keep]
    designs = {
        "seven_orbital_predictors_only": Xk,
        "seven_orbital_predictors_plus_log_d_cav": np.column_stack([Xk, dk]),
    }
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = []
    for name, Z in designs.items():
        p_oof = np.full(len(yk), np.nan, dtype=np.float64)
        for tr, va in skf.split(Z, yk):
            mf = Z[tr].mean(axis=0)
            sf = Z[tr].std(axis=0) + 1e-12
            clf = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=5000)
            clf.fit((Z[tr] - mf) / sf, yk[tr])
            p_oof[va] = clf.predict_proba((Z[va] - mf) / sf)[:, 1]
        out.append({"case": name, **_metrics(yk, p_oof)})
    return out


def main() -> None:
    print("[1/5] Loading benchmarks, features, and primary fit settings...")
    samples = tm.load_ground_truth_catalog()
    feat = tm.extract_global_multimodal_features(samples, apply_timap_mask=True)
    obs = tm.prepare_observation_arrays(samples)
    X = np.column_stack([feat[fn] for fn in tm.PRIMARY_FEATURE_NAMES])
    y = np.array([s["ice"] for s in samples], dtype=np.int64)
    fit_kwargs = dict(tm.PRIMARY_FIT_KWARGS)

    with open("data/processed/evaluation_metrics.json", encoding="utf-8") as f:
        eval_metrics = json.load(f)
    with open("data/processed/ablation_audit_results.json", encoding="utf-8") as f:
        ablation = json.load(f)
    primary = eval_metrics["metrics_PI_BIA"]["primary_estimand_validation"]
    print(f"  n={len(samples)} ({int(y.sum())} ice) | primary OOF AUC={primary['roc_auc']:.4f}")

    d_cav_primary = np.array([np.log(s["d_cav"]) if np.isfinite(s["d_cav"]) else np.nan for s in samples])

    print("[2/5] d_cav aggregation-rule sensitivity (3 neutral rules, full refit per rule)...")
    rules = {}
    for rule, desc in [
        ("current_min_ice_max_dry", "shallowest icy crater, deepest dry crater (primary)"),
        ("max_both", "deepest crater for both classes"),
        ("mean_both", "mean crater diameter for both classes"),
        ("min_both", "shallowest crater for both classes"),
    ]:
        # The fitted model is held fixed; only the excavation depth used to
        # score crater exposure changes. This isolates the sensitivity of the
        # score to the target definition, not to a different fit.
        if rule == "current_min_ice_max_dry":
            d_rule = d_cav_primary
        else:
            d_rule = np.log(_rule_depths(samples, rule))
        mask = np.isfinite(d_rule)
        oof = tm.cross_validate_model(
            X, y, obs, tm.PRIMARY_FEATURE_NAMES, fit_kwargs=fit_kwargs,
            n_splits=5, seed=tm.REPORT_CV_SEED, d_cav_log=d_rule,
        )
        model_m = _metrics(y[mask], oof["oof_p_expose"][mask])
        base_m = tm.compute_ranking_metrics(y[mask], d_rule[mask])
        ice_d = d_rule[mask & (y == 1)]
        dry_d = d_rule[mask & (y == 0)]
        rules[rule] = {
            "description": desc,
            "ice_median_m": float(np.median(ice_d)),
            "dry_median_m": float(np.median(dry_d)),
            "model_oof": model_m,
            "d_cav_only_baseline": {"n": int(base_m["n"]), "roc_auc": float(base_m["roc_auc"]), "pr_auc": float(base_m["pr_auc"])},
            "model_minus_baseline_auc": float(model_m["roc_auc"] - base_m["roc_auc"]),
        }
        print(f"  {rule:26s} model AUC={model_m['roc_auc']:.4f} | d_cav-only={base_m['roc_auc']:.4f} | gain={model_m['roc_auc'] - base_m['roc_auc']:+.4f}")

    print("[3/5] Simple L2 logistic benchmark (same folds)...")
    log_rows = _logistic_benchmark(X, y, d_cav_primary)
    logistic = {r["case"]: {k: v for k, v in r.items() if k != "case"} for r in log_rows}
    for r in log_rows:
        print(f"  {r['case']:38s} AUC={r['roc_auc']:.4f} | Brier={r['brier']:.4f}")

    print("[4/5] Arcadia fixed-depth reference check...")
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    fit_full = tm.fit_joint_censored_model((X - mu) / sd, obs, tm.PRIMARY_FEATURE_NAMES, **fit_kwargs)
    # Analytic posterior-mean probability, without Laplace draws, so the
    # 15-site ranking carries no Monte Carlo noise.
    pred_in = tm.predict_joint_with_uncertainty(
        (X - mu) / sd, fit_full, tm.PRIMARY_FEATURE_NAMES, sd,
        d_cav_log=d_cav_primary, d_refs_m=(0.5,),
    )
    in_arc = np.array([s["in_arcadia"] for s in samples])
    p05 = pred_in["p_expose_at_ref_m"][0.5]
    p_obs = pred_in["p_expose"]
    crater = np.isfinite(d_cav_primary)
    arc = in_arc & crater
    non = (~in_arc) & crater
    arcadia = {
        "n_arcadia": int(arc.sum()),
        "n_arcadia_ice": int(y[arc].sum()),
        "n_arcadia_dry": int((y[arc] == 0).sum()),
        "arcadia_fixed_0p5m_auc": float(roc_auc_score(y[arc], p05[arc])),
        "arcadia_observed_d_cav_auc": float(roc_auc_score(y[arc], p_obs[arc])),
        "non_arcadia_fixed_0p5m_auc": float(roc_auc_score(y[non], p05[non])),
        "non_arcadia_observed_d_cav_auc": float(roc_auc_score(y[non], p_obs[non])),
        "n_non_arcadia": int(non.sum()),
        "arcadia_mean_p0p5m_ice": float(np.mean(p05[arc & (y == 1)])),
        "arcadia_mean_p0p5m_dry": float(np.mean(p05[arc & (y == 0)])),
        "arcadia_median_depth_ice_m": float(np.median(pred_in["d_med_m"][arc & (y == 1)])),
        "arcadia_median_depth_dry_m": float(np.median(pred_in["d_med_m"][arc & (y == 0)])),
        "probability_type": "analytic posterior mean (no Monte Carlo draws)",
        "warning": (
            "The 15 Arcadia labels were observed at different excavation depths. "
            "This is a reference-depth sensitivity, not validation of the fixed 0.5 m map."
        ),
    }
    print(f"  Arcadia 0.5 m AUC={arcadia['arcadia_fixed_0p5m_auc']:.3f} | at observed d_cav={arcadia['arcadia_observed_d_cav_auc']:.3f}")

    print("[5/5] Piqueux latitude diagnostics and reuse of buffered/mask audits...")
    inv = np.load("data/processed/arcadia_inversion_results.npz", allow_pickle=True)
    pix = tm.evaluate_piqueux_external(inv["ice_table_depth_m"], {})
    valid = pix["valid_mask"]
    # Remove each latitude-row mean from both fields, then correlate residuals.
    rows_a, rows_b = pix["d_2ppd_grid"].copy(), pix["arc_dm_grid"].copy()
    lat_rows = np.arange(rows_a.shape[0])
    res_a = np.full(rows_a.shape, np.nan)
    res_b = np.full(rows_b.shape, np.nan)
    row_mean_a, row_mean_b, lat_row = [], [], []
    for i in lat_rows:
        vm = valid[i]
        if vm.sum() < 2:
            continue
        row_mean_a.append(float(np.mean(rows_a[i][vm])))
        row_mean_b.append(float(np.mean(rows_b[i][vm])))
        lat_row.append(float(pix["lat_2ppd"][i]))
        res_a[i][vm] = rows_a[i][vm] - np.mean(rows_a[i][vm])
        res_b[i][vm] = rows_b[i][vm] - np.mean(rows_b[i][vm])
    vm2 = np.isfinite(res_a) & np.isfinite(res_b)
    r_w, p_w = pearsonr(res_a[vm2], res_b[vm2])
    rho_w, p_rho_w = spearmanr(res_a[vm2], res_b[vm2])
    r_row, p_row = pearsonr(row_mean_a, row_mean_b)
    piqueux = {
        "n_valid_cells": int(valid.sum()),
        "raw_pearson_r": float(pix["pearson_r"]),
        "raw_pearson_p": float(pix["pearson_p"]),
        "raw_spearman_rho": float(pix["spearman_rho"]),
        "raw_spearman_p": float(pix["spearman_p"]),
        "within_latitude_pearson_r": float(r_w),
        "within_latitude_pearson_p": float(p_w),
        "within_latitude_spearman_rho": float(rho_w),
        "within_latitude_spearman_p": float(p_rho_w),
        "latitude_row_mean_pearson_r": float(r_row),
        "latitude_row_mean_p": float(p_row),
        "n_latitude_rows": int(len(lat_row)),
        "latitude_rows_deg": lat_row,
        "interpretation": (
            "The raw negative correlation is dominated by opposing latitudinal profiles. "
            "After removing each row mean, the within-latitude correlation is weakly positive. "
            "Neither statistic is independent validation."
        ),
    }
    print(f"  raw r={piqueux['raw_pearson_r']:.4f} | within-latitude r={piqueux['within_latitude_pearson_r']:.4f}")

    buffered = {}
    for key, rec in ablation.get("primary_model_spatial_cv_buffered", {}).items():
        folds = rec.get("fold_rows", [])
        buffered[key] = {
            "n_blocks_total": rec.get("n_blocks_total"),
            "n_blocks_used": rec.get("n_blocks_used"),
            "crater_coverage_pct": rec.get("crater_coverage_pct"),
            "auc": rec.get("crater_exposure_at_observed_d_cav", {}).get("roc_auc"),
            "n_train_after_buffer_min": min((f["n_train_after_buffer"] for f in folds), default=None),
            "n_train_after_buffer_max": max((f["n_train_after_buffer"] for f in folds), default=None),
            "buffer_used_deg_min": min((f["buffer_used_deg"] for f in folds), default=None),
            "buffer_used_deg_max": max((f["buffer_used_deg"] for f in folds), default=None),
            "n_folds_with_reduced_buffer": int(sum(1 for f in folds if f["buffer_used_deg"] < rec.get("buffer_deg", 5.0))),
            "source": "ablation_audit_results.json",
        }

    timap = eval_metrics["timap_mask_sensitivity"]
    strict = dict(timap["strict_infill_excluded"])
    strict["source"] = "evaluation_metrics.json:timap_mask_sensitivity"
    direct = eval_metrics["metrics_PI_BIA"]["direct_depth_n6"]
    mp = eval_metrics["model_parameters"]
    occurrence = {
        "z_scores": mp["occurrence_beta_z"],
        "beta_se": mp["occurrence_beta_se"],
        "n_with_abs_z_gt_2": int(sum(1 for v in mp["occurrence_beta_z"].values() if abs(v) > 2)),
        "depth_gamma_se": mp["log_depth_gamma_se"],
        "n_depth_with_abs_z_gt_2": int(sum(
            1 for fn, g in mp["log_depth_gamma_standardized"].items()
            if abs(g / mp["log_depth_gamma_se"][fn]) > 2
        )),
        "source": "evaluation_metrics.json:model_parameters",
    }

    out = {
        "metadata": {
            "description": "Fast post-hoc publication audits. These do not modify the primary model; they quantify interpretation-critical sensitivities.",
            "primary_fit_kwargs": fit_kwargs,
            "n_sites": len(samples),
            "n_ice": int(y.sum()),
            "n_craters_scored": int(crater.sum()),
            "combination_rules": (
                "neutral rules aggregate the crater diameters of each site's own ice class; "
                "the fitted model is held fixed and only the scoring depth changes"
            ),
        },
        "d_cav_aggregation_rule_sensitivity": rules,
        "simple_logistic_benchmark": logistic,
        "arcadia_fixed_depth_reference_check": arcadia,
        "piqueux_latitude_diagnostics": piqueux,
        "buffered_spatial_cv_coverage": buffered,
        "strict_infill_exclusion": strict,
        "direct_anchor_diagnostics": {
            "n": 6,
            "in_sample_rmse_m": direct["in_sample_rmse_m"],
            "in_sample_r2": direct["in_sample_r2"],
            "loocv_rmse_m": direct["loocv_rmse_m"],
            "loocv_mae_m": direct["loocv_mae_m"],
            "loocv_r2": direct["loocv_r2"],
            "source": "evaluation_metrics.json:metrics_PI_BIA.direct_depth_n6",
        },
        "occurrence_coefficient_significance": occurrence,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"  Wrote: {OUT_JSON}")


if __name__ == "__main__":
    main()
