#!/usr/bin/env python3
"""
plot_utils.py
=============
Shared publication styling, TrueType PDF embedding, RGB PNG flattening,
byte-identical ASR submission mirroring, and print-legibility verification.
"""

import hashlib
import os
import shutil
import subprocess
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib._mathtext as _mt
import matplotlib.pyplot as plt
from PIL import Image

ASR_FULL_WIDTH_IN = 7.48  # 190 mm ASR full-page figure width


def configure_pub_style() -> None:
    """Configure Matplotlib for TrueType Type 42 PDFs and crisp sans-serif text."""
    if hasattr(_mt, "SHRINK_FACTOR"):
        _mt.SHRINK_FACTOR = 0.85
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 0.9,
        "axes.edgecolor": "#1e293b",
        "xtick.color": "#1e293b",
        "ytick.color": "#1e293b",
        "text.color": "#0f172a",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def flatten_png_to_rgb(png_path: str, dpi: int) -> Tuple[int, int]:
    """Flatten any RGBA/palette PNG onto pure white 24-bit RGB and embed DPI tag."""
    tmp_path = png_path + ".tmp.png"
    with Image.open(png_path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            rgb = bg
        else:
            rgb = im.convert("RGB")
        rgb.save(tmp_path, format="PNG", dpi=(dpi, dpi), optimize=False)
        size = rgb.size
    os.replace(tmp_path, png_path)
    return size


def check_pdf_no_type3(pdf_path: str) -> None:
    """Verify via pdffonts that zero Type 3 fonts appear in an exported PDF."""
    out = subprocess.check_output(["pdffonts", pdf_path], text=True)
    for line in out.splitlines()[2:]:
        if "Type 3" in line:
            raise RuntimeError(f"Type 3 font detected in {pdf_path}:\n{out}")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def smallest_text(fig: plt.Figure) -> Tuple[float, str]:
    """Return (size, text) of the smallest visible, non-empty text in the figure.

    Scans every Text artist, so tick labels, legends, annotations and titles are
    all included. This is what decides the printed-size check: a caller cannot
    claim a larger minimum than the figure actually uses.
    """
    from matplotlib.text import Text

    candidates = [
        (float(t.get_fontsize()), t.get_text().strip())
        for t in fig.findobj(Text)
        if t.get_visible() and t.get_text().strip()
    ]
    if not candidates:
        raise RuntimeError("No text found in figure; cannot run the print-legibility check")
    return min(candidates, key=lambda item: item[0])


def save_and_verify_figure(
    fig: plt.Figure,
    out_png: str,
    out_pdf: str,
    asr_png: str,
    dpi: int,
    min_font_pt: float = None,
    pdf_dpi: int = 350,
    tight: bool = False,
) -> dict:
    """
    Save vector/TrueType PDF + 24-bit RGB PNG, mirror byte-identically to asr-submission,
    check pdffonts for zero Type 3 fonts, and assert the real smallest printed text >= 7.0 pt
    at the 7.48 in ASR width. The smallest size is measured from the figure, not declared by
    the caller; `min_font_pt` is kept only for backward compatibility and is ignored.
    """
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    os.makedirs(os.path.dirname(asr_png), exist_ok=True)

    smallest_px, smallest_txt = smallest_text(fig)

    save_kwargs = {"facecolor": "white"}
    if tight:
        save_kwargs["bbox_inches"] = "tight"
        save_kwargs["pad_inches"] = 0.06

    fig.savefig(out_pdf, dpi=pdf_dpi, **save_kwargs)
    fig.savefig(out_png, dpi=dpi, **save_kwargs)
    plt.close(fig)

    w_px, h_px = flatten_png_to_rgb(out_png, dpi=dpi)
    shutil.copy2(out_png, asr_png)

    check_pdf_no_type3(out_pdf)

    actual_width_in = w_px / float(dpi)
    actual_height_in = h_px / float(dpi)
    min_printed_pt = smallest_px * (ASR_FULL_WIDTH_IN / actual_width_in)
    printed_dpi = w_px / ASR_FULL_WIDTH_IN
    sha_repo = sha256_file(out_png)
    sha_asr = sha256_file(asr_png)
    assert sha_repo == sha_asr, "SHA-256 mismatch between figures/ and asr-submission/"
    assert min_printed_pt >= 7.0, (
        f"Print legibility check failed for {out_png}: smallest text {smallest_px:.2f} px "
        f"({smallest_txt[:40]!r}) prints at {min_printed_pt:.2f} pt < 7.0 pt "
        f"(figure width {actual_width_in:.2f} in)"
    )

    info = {
        "out_png": out_png,
        "out_pdf": out_pdf,
        "asr_png": asr_png,
        "width_px": w_px,
        "height_px": h_px,
        "dpi": dpi,
        "printed_dpi_at_7_48in": round(printed_dpi, 1),
        "actual_width_in": round(actual_width_in, 3),
        "actual_height_in": round(actual_height_in, 3),
        "aspect_ratio": round(w_px / float(h_px), 3),
        "min_text_px": round(smallest_px, 2),
        "min_text": smallest_txt,
        "min_printed_pt": round(min_printed_pt, 2),
        "sha256": sha_repo,
    }
    print(
        f"  Verified {os.path.basename(asr_png)}: {w_px}x{h_px} px RGB @ {dpi} dpi "
        f"({info['printed_dpi_at_7_48in']} dpi @ 7.48 in), aspect={info['aspect_ratio']}:1, "
        f"min_printed_pt={info['min_printed_pt']} pt ({smallest_px:.1f} px: {smallest_txt[:26]!r}), "
        f"0 Type 3 fonts, sha256={sha_repo[:12]}..."
    )
    return info
