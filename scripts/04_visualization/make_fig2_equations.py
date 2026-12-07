#!/usr/bin/env python3
"""Typeset the Figure 2 model equations with matplotlib's mathtext engine and
place them into the draw.io source as a vector image.

Why an image: draw.io has no math typesetter, so equations typed as HTML text
get flat superscripts, no proper fractions and no relation spacing. mathtext
gives real TeX-style layout (stacked fraction, primed/scripted indices, medium
spaces around relations, upright function names, italic variables).

The rendered SVG is embedded in the .drawio file as a data URI, so the source
stays self-contained and the PDF export keeps the equations as vectors.

Outputs:
  figures/fig2_equations.svg            vector artwork (glyphs as outlines)
  figures/fig2_equations.png            600 dpi raster, for inspection
  scripts/04_visualization/fig2_methodology_architecture.drawio
                                        the "eqImage" cell is replaced in place

Usage:
    python3 scripts/04_visualization/make_fig2_equations.py
"""

import base64
import os
import re
import sys
import urllib.parse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import rcParams  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(REPO_ROOT)

FONT_PX = 16.5          # same size as the surrounding card text
COLOR = "#0F172A"       # same ink colour as the card body
DPI_REF = 72            # 1 pt == 1 px at 72 dpi, so SVG px map 1:1 to draw.io px
PAD_PX = 1.5

OUT_SVG = "figures/fig2_equations.svg"
OUT_PNG = "figures/fig2_equations.png"
DRAWIO = "scripts/04_visualization/fig2_methodology_architecture.drawio"

IMG_X = 28          # left edge inside the model card
IMG_Y = 712         # top edge, just below the card divider

# TeX-style source. Upright words use \mathrm, variables are implicit italics.
EQUATIONS = [
    r"$p(x) = \mathrm{logistic}(\beta_0 + \beta^{\mathsf{T}}x),"
    r"\quad D \mid \mathrm{ice} \sim \mathrm{LogNormal}(\mu_D, \sigma_D)$",
    r"$P(D \leq d \mid x) = p(x)\,\Phi\left[\frac{\ln d - \mu_D}{\sigma_{cr}}\right],"
    r"\quad \Phi = \mathrm{standard\ normal\ CDF}$",
    r"$\sigma_{cr}^{2} = \sigma_D^{2} + \tau_{exc}^{2},"
    r"\quad \tau_{exc} = 0\ \mathrm{(primary)},"
    r"\quad d = \mathrm{excavation\ depth\ (m)}$",
]


def _style():
    rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",  # complete math tables -> correct script placement
            "font.family": "DejaVu Sans",
            "svg.fonttype": "path",            # glyph outlines: no font substitution
        }
    )


def _ink_sizes():
    from PIL import Image

    sizes = []
    for line in EQUATIONS:
        fig = plt.figure(figsize=(0.01, 0.01), dpi=DPI_REF)
        fig.text(0.0, 0.0, line, fontsize=FONT_PX, color=COLOR, va="bottom", ha="left")
        fig.savefig("_eq_tmp.png", dpi=DPI_REF, transparent=True, bbox_inches="tight", pad_inches=0.0)
        plt.close(fig)
        with Image.open("_eq_tmp.png") as im:
            box = im.split()[-1].getbbox()
        sizes.append((box[2] - box[0], box[3] - box[1]))
    os.remove("_eq_tmp.png")
    return sizes


def render():
    _style()
    sizes = _ink_sizes()
    pitch = max(h for _, h in sizes) + 5.0
    width = max(w for w, _ in sizes) + 2 * PAD_PX
    height = pitch * len(EQUATIONS) + 2 * PAD_PX

    fig = plt.figure(figsize=(width / DPI_REF, height / DPI_REF), dpi=DPI_REF)
    fig.patch.set_alpha(0.0)
    for i, line in enumerate(EQUATIONS):
        fig.text(
            PAD_PX / width,
            (height - PAD_PX - (i + 0.5) * pitch) / height,
            line,
            fontsize=FONT_PX,
            color=COLOR,
            ha="left",
            va="center",
        )
    os.makedirs("figures", exist_ok=True)
    fig.savefig(OUT_SVG, dpi=DPI_REF, transparent=True)
    fig.savefig(OUT_PNG, dpi=600, transparent=True)
    plt.close(fig)
    print(f"  wrote {OUT_SVG} and {OUT_PNG}")
    print(f"  on-page size: {width:.1f} x {height:.1f} px (type {FONT_PX} px, leading {pitch:.1f} px)")
    return width, height


def inject(width, height):
    """Replace the eqImage cell in the drawio source with the fresh artwork."""
    with open(OUT_SVG, encoding="utf-8") as fh:
        svg_text = fh.read()
    # percent-encoded SVG keeps ';' out of the style string, which draw.io splits on
    data_uri = "data:image/svg+xml," + urllib.parse.quote(svg_text, safe="")

    cell = (
        f'        <mxCell id="eqImage" value="" '
        f'style="shape=image;html=1;verticalAlign=top;imageAspect=1;image={data_uri}" '
        f'vertex="1" parent="1">\n'
        f'          <mxGeometry x="{IMG_X}" y="{IMG_Y}" width="{width:.1f}" height="{height:.1f}" '
        f'as="geometry" />\n'
        f"        </mxCell>"
    )

    src = open(DRAWIO, encoding="utf-8").read()
    pattern = re.compile(
        r'        <mxCell id="eqImage"[\s\S]*?</mxCell>'
    )
    if pattern.search(src):
        src = pattern.sub(cell, src, count=1)
        how = "replaced"
    else:
        anchor = '        <mxCell id="candidateCard"'
        if anchor not in src:
            sys.exit("ABORT: anchor cell candidateCard not found")
        src = src.replace(anchor, cell + "\n" + anchor, 1)
        how = "inserted"
    with open(DRAWIO, "w", encoding="utf-8") as fh:
        fh.write(src)
    print(f"  {how} eqImage in {DRAWIO} at ({IMG_X}, {IMG_Y}) {width:.1f}x{height:.1f} px")


if __name__ == "__main__":
    w, h = render()
    inject(w, h)
    sys.exit(0)
