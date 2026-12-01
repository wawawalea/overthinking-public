#!/usr/bin/env python3
"""Fig. 0: roadmap of the measurement pipeline (Introduction).

Emits fig0_pipeline.{pdf,svg,png} at exactly 7.0 x 2.60 in (AAAI figure*, two columns).
Text carries nouns only; all numbers live in the caption.

Run:
    python3 make_fig0_pipeline.py
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"        # keep <text> editable in the SVG
matplotlib.rcParams["pdf.fonttype"] = 42            # embed TrueType, no Type-3 warnings
matplotlib.rcParams["font.family"] = "sans-serif"   # switch to "serif" to match Times body
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = pathlib.Path(__file__).parent

# ---------------------------------------------------------------- geometry (inches)
FIG_W, FIG_H = 7.0, 2.60
M, GAP = 0.05, 0.205
BW = (FIG_W - 2 * M - 2 * GAP) / 3                  # box width
COL = [M + i * (BW + GAP) for i in range(3)]        # left edge of each column
CX = [x + BW / 2 for x in COL]                      # column centres

ROW1_Y, ROW1_H = 1.92, 0.60                         # stages 1-3
BAND_Y, BAND_H = 1.00, 0.66                         # regime-map background
REG_Y, REG_H = 1.06, 0.44                           # regime boxes
ROW2_Y, ROW2_H = 0.06, 0.72                         # stages 4-6
BUS1, BUS2 = 1.82, 0.90                             # horizontal routing lines

# ---------------------------------------------------------------- style
ACCENT, GREY, INK = "#1F4E79", "#8C8C8C", "#111111"
BAND_BG, EDGE_LW = "#F2F2F2", 0.7
FS_HEAD, FS_BODY, FS_TAG = 7.5, 7.0, 6.2
LINE_H = 0.103                                      # baseline step, inches
PAD_X, PAD_TOP = 0.075, 0.085

fig = plt.figure(figsize=(FIG_W, FIG_H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.axis("off")


def box(x, y, w, h, head, lines, *, dashed=False, muted=False, sub=None, tail=None):
    """One node. `head` is the bold title, `lines` the body, `sub`/`tail` grey italics."""
    ec = GREY if muted else ACCENT
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0,rounding_size=0.035",
        linewidth=EDGE_LW, edgecolor=ec, facecolor="white",
        linestyle=(0, (2.2, 1.6)) if dashed else "solid", zorder=2))
    ty = y + h - PAD_TOP
    ax.text(x + PAD_X, ty, head, fontsize=FS_HEAD, fontweight="bold",
            color=GREY if muted else ACCENT, ha="left", va="top", zorder=3)
    ty -= LINE_H
    if sub:
        ax.text(x + PAD_X, ty, sub, fontsize=FS_TAG, style="italic",
                color=GREY, ha="left", va="top", zorder=3)
        ty -= LINE_H * 0.88
    for ln in lines:
        ax.text(x + PAD_X, ty, ln, fontsize=FS_BODY,
                color=GREY if muted else INK, ha="left", va="top", zorder=3)
        ty -= LINE_H
    if tail:
        ax.text(x + PAD_X, ty, tail, fontsize=FS_TAG, style="italic",
                color=GREY, ha="left", va="top", zorder=3)


def arrow(p, q, *, dashed=False, color=ACCENT):
    ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle="-|>", mutation_scale=7, linewidth=0.9,
        color=color, linestyle=(0, (2.2, 1.6)) if dashed else "solid",
        shrinkA=0, shrinkB=0, zorder=4))


def line(p, q, *, color=ACCENT, dashed=False):
    ax.plot([p[0], q[0]], [p[1], q[1]], linewidth=0.9, color=color,
            linestyle=(0, (2.2, 1.6)) if dashed else "solid",
            solid_capstyle="butt", zorder=4)


# ---------------------------------------------------------------- row 1
box(COL[0], ROW1_Y, BW, ROW1_H, "1  GENERATE AND GRADE", [
    "grid: models \u00d7 task families",
    "\u00d7 thinking budgets \u00d7 seeds",
    "truncate thinking, force an answer",
    "grade the full output",
])
box(COL[1], ROW1_Y, BW, ROW1_H, "2  PER-INSTANCE LABEL", [
    "marginal utility of extra thinking",
    "overthinking = correct-to-wrong flip",
    "three label constructions: per-seed,",
    "denoised, greedy-flip",
])
box(COL[2], ROW1_Y, BW, ROW1_H, "3  WHICH LABELS TO TRUST", [
    "binomial null, cross-seed overlap,",
    "per-instance exact tests",
    "pre-registered rerun with more",
    "samples per instance",
])
arrow((COL[0] + BW, ROW1_Y + ROW1_H / 2), (COL[1] - 0.012, ROW1_Y + ROW1_H / 2))
arrow((COL[1] + BW, ROW1_Y + ROW1_H / 2), (COL[2] - 0.012, ROW1_Y + ROW1_H / 2))

# ---------------------------------------------------------------- regime band
ax.add_patch(FancyBboxPatch(
    (M - 0.03, BAND_Y), FIG_W - 2 * (M - 0.03), BAND_H,
    boxstyle="round,pad=0,rounding_size=0.03",
    linewidth=0, facecolor=BAND_BG, zorder=1))
ax.text(M + 0.02, BAND_Y + BAND_H - 0.035, "REGIME MAP", fontsize=FS_TAG,
        fontweight="bold", color=GREY, ha="left", va="top", zorder=3)

box(COL[0], REG_Y, BW, REG_H, "NOISE   (retracted)",
    ["logic, counting, regression"], dashed=True, muted=True)
box(COL[1], REG_Y, BW, REG_H, "RELIABLE MID-BAND",
    ["ScienceQA, GSM8K, MATH"])
box(COL[2], REG_Y, BW, REG_H, "DENSE", ["GPQA"])

# stage 3 fans out into the three regimes
line((CX[2], ROW1_Y), (CX[2], BUS1))
line((CX[0], BUS1), (CX[2], BUS1))
arrow((CX[0], BUS1), (CX[0], REG_Y + REG_H + 0.012), color=GREY, dashed=True)
for cx in CX[1:]:
    arrow((cx, BUS1), (cx, REG_Y + REG_H + 0.012))

# ---------------------------------------------------------------- row 2
box(COL[0], ROW2_Y, BW, ROW2_H, "4  SIGNATURE",
    ["univariate signal directions",
     "per (model, task) cell",
     "variance decomposition: task vs model"],
    sub="no detector, no train/test split")
box(COL[1], ROW2_Y, BW, ROW2_H, "5  CONSEQUENCE", [
    "leave-one-out transfer:",
    "across models vs across tasks",
    "signals change meaning across tasks",
    "controls: wrong-answer detection,",
    "cheap difficulty",
])
box(COL[2], ROW2_Y, BW, ROW2_H, "6  UTILITY", [
    "early-stopping simulation",
    "behavioral monitor vs confidence",
    "decision seeds separate from the",
    "scoring seed",
], tail="dense regime: no cheap monitor works")

# mid-band + dense carry the structural claims into stage 4
line((CX[1], REG_Y), (CX[1], BUS2))
line((CX[2], REG_Y), (CX[2], BUS2))
line((CX[0], BUS2), (CX[2], BUS2))
arrow((CX[0], BUS2), (CX[0], ROW2_Y + ROW2_H + 0.012))
arrow((COL[0] + BW, ROW2_Y + ROW2_H / 2), (COL[1] - 0.012, ROW2_Y + ROW2_H / 2))
arrow((COL[1] + BW, ROW2_Y + ROW2_H / 2), (COL[2] - 0.012, ROW2_Y + ROW2_H / 2))

# the boundary: the dense regime is where no cheap monitor pays off
xd = COL[2] + BW - 0.34
arrow((xd, REG_Y), (xd, ROW2_Y + ROW2_H + 0.012), color=GREY, dashed=True)

# ---------------------------------------------------------------- write
fig.savefig(OUT / "fig0_pipeline.pdf")
fig.savefig(OUT / "fig0_pipeline.svg")
fig.savefig(OUT / "fig0_pipeline.png", dpi=320)

svg = (OUT / "fig0_pipeline.svg").read_text()
svg = svg.replace("DejaVu Sans", "Helvetica, Arial, sans-serif")
(OUT / "fig0_pipeline.svg").write_text(svg)
print("wrote fig0_pipeline.{pdf,svg,png} to", OUT)
