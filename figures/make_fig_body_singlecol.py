#!/usr/bin/env python3
"""Single-column body figures, after Fig. 1 (teaser) absorbed the duplicated panels.

Fig. 1(b) already carries the variance decomposition bar and the sign-flip heatmap,
so the body keeps only the halves the teaser does NOT show:

  fig_variance_a.pdf  the *distribution* of signature correlations (violin),
                      within-task vs within-model.  Teaser shows only the means.
  fig_transfer_a.pdf  the *per-family* leave-one-out AUROC.  Teaser shows only
                      the two axis means (0.84 / 0.61).

Both are recomputed from the same sources as analysis/revision/rev2_figs.py and
rev2_fig2a.py under the denoised (k24-strict) label. No re-analysis.

Run from the repo root:
    python3 figures/make_fig_body_singlecol.py
"""
import json
import os
import pathlib
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["font.family"] = "sans-serif"
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
os.chdir(ROOT)                                   # the analysis modules use relative paths
sys.path[:0] = ["analysis/revision", "analysis", "pipeline"]

import _revcommon as RC                          # noqa: E402
import labels as L                               # noqa: E402
import a6_variance_decomp as A6                  # noqa: E402
from rev2_figs import _pairwise                  # noqa: E402

OUT = ROOT / "out" / "tts"
COL_W = 3.30                                     # AAAI single column
BLUE, RED, GREY = "#9EC5E0", "#8C2F26", "#8C8C8C"   # light vs dark: survives B&W
INK = "#1A3A52"

prim = json.loads((OUT / "rev2_k24_primary.json").read_text())["results"]["k24_strict"]


def thin(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.6)


# ------------------------------------------------ (1) signature-correlation violin
def fig_variance_a():
    v = prim["variance_decomp"]
    df = RC.load_instances()
    k24 = L.label_k24(df, strict=True,
                      keys=["model", "task", "family", "base_family", "recipe", "problem_id"])
    sig = A6.cell_signatures(k24, minpos=v["minpos"])
    wt, wm = _pairwise(sig)

    fig, ax = plt.subplots(figsize=(COL_W, 1.95))
    vp = ax.violinplot([wt, wm], showmeans=True, widths=0.75)
    for body, c, h in zip(vp["bodies"], [BLUE, RED], ["", "////"]):
        body.set_facecolor(c); body.set_alpha(0.85); body.set_edgecolor("#333333")
        body.set_linewidth(0.7); body.set_hatch(h)
    for part in ("cbars", "cmins", "cmaxes", "cmeans"):
        vp[part].set_linewidth(0.8); vp[part].set_color("#444444")
    ax.axhline(0, ls=":", c="k", lw=0.7)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["same TASK,\ndifferent MODELS", "same MODEL,\ndifferent TASKS"],
                       fontsize=7)
    ax.set_ylabel("signature correlation", fontsize=7.5)
    ax.tick_params(labelsize=7, length=2, pad=1.5)
    ax.set_ylim(-1.05, 1.15)
    for x, vals in [(1, wt), (2, wm)]:
        ax.text(x, np.mean(vals) + 0.10, f"{np.mean(vals):.2f}", ha="center",
                fontsize=8, fontweight="bold", color="#111111",
                bbox=dict(fc="white", ec="none", pad=0.8))
    thin(ax)
    fig.tight_layout(pad=0.25)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_variance_a.{ext}", dpi=320 if ext == "png" else None)
    plt.close(fig)
    print(f"fig_variance_a: within-task {np.mean(wt):.3f} (JSON {v['within_task_corr']}), "
          f"within-model {np.mean(wm):.3f} (JSON {v['within_model_corr']}), "
          f"{len(wt)}+{len(wm)} pairs, minpos={v['minpos']}")


# ------------------------------------------------ (2) per-family leave-one-out AUROC
def fig_transfer_a():
    t = prim["transfer_asymmetry"]
    indist = json.loads((OUT / "rev2_cheapdiff_k24.json").read_text())["indist"]["signals"]
    fams = [f for f, x in t["task_per_family"].items() if x is not None]
    bases = [b for b, x in t["base_per_family"].items() if x is not None]
    pretty = {"science_mc": "GPQA", "scienceqa": "ScienceQA", "gsm8k": "GSM8K", "math": "MATH"}

    fig, ax = plt.subplots(figsize=(COL_W, 2.05))
    x1 = np.arange(len(fams))
    x2 = np.arange(len(bases)) + len(fams) + 0.8
    ax.bar(x1, [t["task_per_family"][f] for f in fams], color=RED, width=0.75,
           hatch="////", edgecolor="#2A2A2A", linewidth=0.5,
           label="hold out a TASK family")
    ax.bar(x2, [t["base_per_family"][b] for b in bases], color=BLUE, width=0.75,
           edgecolor="#2A2A2A", linewidth=0.5,
           label="hold out a MODEL family")
    ax.axhline(0.5, ls=":", c="k", lw=0.7)
    ax.text(len(fams) + len(bases) + 0.4, 0.5, "chance", fontsize=6, color="#444444",
            ha="right", va="bottom")
    ax.hlines(t["task_mean"], -0.5, len(fams) - 0.5, colors="#2A2A2A", ls=(0,(4,1.6)), lw=1.1)
    ax.hlines(t["base_mean"], x2[0] - 0.6, x2[-1] + 0.6, colors="#2A2A2A", ls=(0,(1.2,1.2)), lw=1.1)
    ax.axhline(indist, ls="-", c=GREY, lw=0.8, alpha=0.8)
    gap = (len(fams) - 0.5 + x2[0] - 0.5) / 2          # empty lane between the two groups
    ax.text(-0.45, indist - 0.055, f"in-distribution {indist:.2f}", fontsize=6,
            color=GREY, ha="left", va="center", zorder=6)
    ax.text(gap, t["task_mean"], f"mean {t['task_mean']:.2f}", color="#111111", fontsize=7,
            fontweight="bold", ha="center", va="center", zorder=6,
            bbox=dict(fc="white", ec="none", pad=0.6))
    ax.text(gap, t["base_mean"], f"mean {t['base_mean']:.2f}", color="#111111", fontsize=7,
            fontweight="bold", ha="center", va="center", zorder=6,
            bbox=dict(fc="white", ec="none", pad=0.6))
    ax.set_xticks(list(x1) + list(x2))
    ax.set_xticklabels([pretty.get(f, f) for f in fams] + bases, rotation=38, ha="right",
                       fontsize=6.5)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("out-of-distribution AUROC", fontsize=7.5)
    ax.tick_params(labelsize=7, length=2, pad=1.5)
    ax.grid(axis="y", alpha=0.20, lw=0.5); ax.set_axisbelow(True)
    thin(ax)
    ax.legend(loc="upper left", fontsize=6, frameon=False, handlelength=1.1,
              borderpad=0.1, labelspacing=0.2, bbox_to_anchor=(-0.02, 1.06))
    fig.tight_layout(pad=0.25)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_transfer_a.{ext}", dpi=320 if ext == "png" else None)
    plt.close(fig)
    print(f"fig_transfer_a: task {[round(t['task_per_family'][f], 3) for f in fams]} "
          f"mean {t['task_mean']}; base {[round(t['base_per_family'][b], 3) for b in bases]} "
          f"mean {t['base_mean']}; in-dist {indist}")


if __name__ == "__main__":
    fig_variance_a()
    fig_transfer_a()
    print("wrote fig_variance_a.{pdf,png}, fig_transfer_a.{pdf,png}")
