#!/usr/bin/env python3
"""
fig2_methodology_architecture.py
================================
Exports Figure 2 from fig2_methodology_architecture.drawio via draw.io CLI
into a TrueType vector PDF, then rasterizes via pdftoppm to a >= 7480 px
wide 24-bit RGB PNG tagged at 1000 dpi, verifies zero Type 3 fonts via pdffonts,
checks print legibility (>= 7.0 pt at 7.48 in), and mirrors to asr-submission/Figure_2.png.

The model equations inside panel (c) are TeX-style artwork embedded in the
.drawio file as an SVG data URI. Regenerate them with
`scripts/04_visualization/make_fig2_equations.py` if the maths changes.

Usage:
    python3 scripts/04_visualization/fig2_methodology_architecture.py
"""

import os
import re
import shutil
import subprocess
import sys

from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_utils as pu  # noqa: E402

DRAWIO_BIN = shutil.which("drawio")
PDFTOPPM_BIN = shutil.which("pdftoppm")
IN_DRAWIO = "scripts/04_visualization/fig2_methodology_architecture.drawio"
OUT_PDF = "figures/fig2_methodology_architecture.pdf"
OUT_PNG = "figures/fig2_methodology_architecture.png"
ASR_PNG = "asr-submission/Figure_2.png"

MIN_PRINTED_PT = 7.0
DRAWIO_PAGE_WIDTH_PX = 1240.0


def min_drawio_font_px(path):
    """Return the smallest font size that actually occurs in the .drawio source (px).

    Reads both cell-level `fontSize=` attributes and inline `font-size:Npx` spans
    (subscripts), so the check cannot pass on text that is too small.
    """
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    sizes = [float(v) for v in re.findall(r"fontSize=([0-9]+(?:\.[0-9]+)?)", source)]
    sizes += [float(v) for v in re.findall(r"font-size:([0-9]+(?:\.[0-9]+)?)px", source)]
    if not sizes:
        raise RuntimeError(f"No font sizes found in {path}")
    return min(sizes)


def check_scorecard_matches_metrics():
    """Fail the export if the hand-typed scorecard text has drifted from the results files.

    The scorecard strings live inside the .drawio source, so they are not derived
    from data. This guard compares them with evaluation_metrics.json,
    ablation_audit_results.json and publication_audit_results.json.
    """
    import json

    ev = json.load(open(os.path.join(REPO_ROOT, "data", "processed", "evaluation_metrics.json")))
    ab = json.load(open(os.path.join(REPO_ROOT, "data", "processed", "ablation_audit_results.json")))
    pa = json.load(open(os.path.join(REPO_ROOT, "data", "processed", "publication_audit_results.json")))

    prim = ab["ablation_suite"]["Primary_Phys64"]
    pooled = ev["metrics_PI_BIA"]["primary_estimand_validation"]
    rep = prim["cv_5fold_100repeats"]
    prov = prim["leave_one_province_out"]["pooled_crater_exposure_at_observed_d_cav"]["roc_auc"]
    arc = prim["leave_arcadia_out_n15"]["crater_exposure_at_observed_d_cav"]["roc_auc"]
    rmse = prim["direct_depth_loocv_n6"]["rmse_m"]
    lmin = ev["model_parameters"]["laplace_hessian"]["min_eigenvalue"]
    b5 = pa["buffered_spatial_cv_coverage"]["blocks_5x10deg"]["auc"]
    b10 = pa["buffered_spatial_cv_coverage"]["blocks_10x20deg"]["auc"]
    site = ev["top_landing_sites_arcadia"][0]

    expected = [
        f"{pooled['roc_auc']:.3f} / {pooled['pr_auc']:.3f}",
        f"{rep['crater_exposure_auc_mean']:.3f} \u00b1 {rep['crater_exposure_auc_std']:.3f}",
        f"{b5:.3f} / {b10:.3f}",
        f"AUC {prov:.4f}",
        f"AUC {arc:.3f}",
        f"RMSE {rmse:.3f} m",
        f"= {lmin:.2f}",
        f"RAI = {site['RAI_score']:.3f}",
        f"{site['exposure_probability_p16_at_0p5m']:.3f}\u2013{site['exposure_probability_p84_at_0p5m']:.3f}]",
        f"{site['predicted_ice_depth_m']:.3f} m",
    ]
    source = open(IN_DRAWIO, encoding="utf-8").read()
    stale = [s for s in expected if s not in source]
    if stale:
        raise RuntimeError(
            "Figure 2 scorecard text does not match the results files. Update the .drawio source: " + ", ".join(stale)
        )
    print(f"  Figure 2 scorecard matches results files ({len(expected)} values checked).")


def generate_figure():
    check_scorecard_matches_metrics()
    missing = [name for name, path in (("drawio", DRAWIO_BIN), ("pdftoppm", PDFTOPPM_BIN)) if path is None]
    if missing:
        raise RuntimeError(
            "Figure 2 export requires these command-line tools on PATH: " + ", ".join(missing)
        )
    os.makedirs("figures", exist_ok=True)
    os.makedirs("asr-submission", exist_ok=True)

    print("Exporting Figure 2 TrueType vector PDF via draw.io...")
    subprocess.run(
        [DRAWIO_BIN, "-x", "--crop", "-f", "pdf", "-o", OUT_PDF, IN_DRAWIO],
        check=True,
    )
    pu.check_pdf_no_type3(OUT_PDF)

    # Rasterize the vector PDF at 620 dpi. The output is about 7700 px wide, above
    # the 7480 px minimum, and this avoids Chromium large-canvas tile memory limits.
    dpi = 1000
    render_prefix = OUT_PNG[:-4] + "_render"
    print("Rasterizing verified vector PDF via pdftoppm (>= 7480 px RGB, 1000 dpi tag)...")
    subprocess.run(
        [PDFTOPPM_BIN, "-png", "-r", "620", "-singlefile", OUT_PDF, render_prefix],
        check=True,
    )
    os.replace(render_prefix + ".png", OUT_PNG)

    w_px, h_px = pu.flatten_png_to_rgb(OUT_PNG, dpi=dpi)
    assert w_px >= 7480, f"Figure 2 PNG width {w_px} < 7480 px ASR 1000-dpi minimum"

    shutil.copy2(OUT_PNG, ASR_PNG)
    sha_repo = pu.sha256_file(OUT_PNG)
    sha_asr = pu.sha256_file(ASR_PNG)
    assert sha_repo == sha_asr

    min_px = min_drawio_font_px(IN_DRAWIO)
    min_printed_pt = min_px * (pu.ASR_FULL_WIDTH_IN * 72.0 / DRAWIO_PAGE_WIDTH_PX)
    assert min_printed_pt >= MIN_PRINTED_PT, (
        f"Figure 2 smallest text is {min_px} px = {min_printed_pt:.2f} pt at "
        f"{pu.ASR_FULL_WIDTH_IN} in print width (< {MIN_PRINTED_PT} pt)"
    )

    with Image.open(OUT_PNG) as im:
        assert im.mode == "RGB", f"Expected RGB mode, got {im.mode}"
        im_dpi = im.info.get("dpi")
        assert im_dpi is not None and abs(im_dpi[0] - dpi) < 0.05, f"Unexpected DPI metadata: {im_dpi}"

    print(
        f"  Verified Figure_2.png: {w_px}x{h_px} px RGB @ {dpi} dpi "
        f"({w_px / pu.ASR_FULL_WIDTH_IN:.1f} dpi @ 7.48 in), aspect={w_px/h_px:.3f}:1, "
        f"min_printed_pt={min_printed_pt:.2f} pt ({min_px} px), 0 Type 3 fonts, sha256={sha_repo[:12]}..."
    )


if __name__ == "__main__":
    generate_figure()
