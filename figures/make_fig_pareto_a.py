#!/usr/bin/env python3
"""Single-column version of the early-stopping frontier (panel (a) only).

The two-panel fig_o1_pareto.pdf carried a calibration-axis panel that the body
text does not analyse (it is an appendix result), so the body figure keeps only
the compute-accuracy frontier and drops to one column.

Same source JSON as analysis/make_figs_rev.py:fig_o1 -- no re-analysis.

Run from the repo root:
    python3 figures/make_fig_pareto_a.py
"""
import json
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["font.family"] = "sans-serif"
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "out" / "tts"
r = json.loads((OUT / "rev_a1_utility_heldout.json").read_text())

a = r["anchors"]
tl, ts = a["tok_long"]["mean"], a["tok_short"]["mean"]
al, ash = a["acc_long"]["mean"], a["acc_short"]["mean"]

COL_W = 3.30                      # AAAI single column
fig, ax = plt.subplots(figsize=(COL_W, 2.05))

STYLE = {                          # key: (label, colour, linestyle, linewidth)
    "oracle": ("MU-oracle (held out)", "#111111", "-", 1.6),
    "behavioral_global": ("behavioral, 11 signals", "#2E7D4F", (0, (5, 1.4)), 1.4),
    "cheap_difficulty_deployable": ("cheap difficulty", "#E08A1E", (0, (1.4, 1.4)), 1.4),
    "confidence_per_model": ("confidence, per model", "#B4443A", (0, (5, 1.4, 1.2, 1.4)), 1.4),
}
for m, (lab, c, ls, lw) in STYLE.items():
    cur = r["avg_curves"][m]
    ax.plot(np.array(cur["tok"]) / tl * 100, np.array(cur["acc"]),
            linestyle=ls, color=c, lw=lw, label=lab,
            zorder=3 if m == "oracle" else 2)

ax.scatter([100], [al], color="k", marker="s", s=16, zorder=5)
ax.annotate("always-long", (100, al), textcoords="offset points",
            xytext=(-5, -9), ha="right", fontsize=5.8)
ax.scatter([ts / tl * 100], [ash], color="k", marker="D", s=14, zorder=5)
ax.annotate("always-short", (ts / tl * 100, ash), textcoords="offset points",
            xytext=(5, 2), fontsize=5.8)
ax.axhline(al, color="grey", lw=0.6, ls=":", zorder=1)
ax.axvline(50, color="grey", lw=0.6, ls=":", zorder=1)

ax.set_xlabel("expected thinking tokens (% of always-long)", fontsize=7)
ax.set_ylabel("expected accuracy", fontsize=7)
ax.set_xlim(25, 103)
ax.set_ylim(ash - 0.02, 0.90)
ax.tick_params(labelsize=6.5, length=2, pad=1.5)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_linewidth(0.6)
ax.legend(loc="lower right", fontsize=5.8, framealpha=0.95, frameon=True,
          handlelength=1.6, borderpad=0.3, labelspacing=0.25)
fig.tight_layout(pad=0.25)

for ext in ("pdf", "png"):
    fig.savefig(HERE / f"fig_o1_pareto_a.{ext}", dpi=320 if ext == "png" else None)
print("anchors: acc_long", round(al, 4), "acc_short", round(ash, 4),
      "| oracle peak", round(r["summary"]["oracle"]["peak_acc"]["mean"], 4),
      "iso-acc compute", round(r["summary"]["oracle"]["iso_acc_compute_frac"]["mean"], 4))
print("wrote fig_o1_pareto_a.{pdf,png}")
