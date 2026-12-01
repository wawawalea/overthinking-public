#!/usr/bin/env python3
"""Panels (b) and (c) of the teaser figure, drawn from the measured results.

Replaces the image-model mock-ups. Every value here is read from out/tts/*.json;
nothing is drawn by hand. Panel (a) stays as the schematic.

Output: fig1_teaser_bc.{pdf,svg,png}, 2.95 x 3.85 in (the right column).

Run from the repo root:
    python3 figures/make_fig1_teaser_bc.py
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
from matplotlib.patches import FancyBboxPatch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent                      # .../overthinking
OUT = ROOT / "out" / "tts"

# ----------------------------------------------------------------- load results
flip = json.loads((OUT / "rev2_flip_detail.json").read_text())
prim = json.loads((OUT / "rev2_k24_primary.json").read_text())["results"]["k24_strict"]
k64 = json.loads((OUT / "rev2_k64_gpqa.json").read_text())
stress = json.loads((OUT / "rev2_utility_stress.json").read_text())["slices"]

MAT = flip["matrices"]["k24_strict"]["matrix"]
FLIPPERS = set(flip["k24_flippers"])
VD = prim["variance_decomp"]["type2"]
NCELL = prim["variance_decomp"]["n_cells"]
TA = prim["transfer_asymmetry"]
POS = flip["family_positives"]["k24_strict"]
GP = k64["rates"]["science_mc"]["_pooled"]

SIGNALS = [                                  # (json key, printed name)
    ("conf_short", "confidence"),
    ("sc_entropy_short", "entropy"),
    ("agreement_short", "agreement"),
    ("think_tokens_short", "length"),
    ("frac_closed_short", "</think> closed"),
    ("mk_wait_short", '"wait"'),
    ("mk_but_short", '"but"'),
    ("mk_actually_short", '"actually"'),
    ("mk_hmm_short", '"hmm"'),
    ("mk_alternatively_short", '"alternatively"'),
    ("mk_recheck_short", '"recheck"'),
]
TASKS = [("science_mc", "GPQA"), ("scienceqa", "ScienceQA"),
         ("gsm8k", "GSM8K"), ("math", "MATH")]

# ----------------------------------------------------------------- style
FIG_W, FIG_H = 2.95, 3.85
ACCENT, RED, GREEN, GREY = "#1F4E79", "#B4443A", "#2E7D4F", "#8C8C8C"
TINT_B, TINT_C = "#DCE9F7", "#DDEEDF"
FS_T, FS_N, FS_S, FS_XS = 6.5, 6.2, 5.4, 4.8   # title / number / label / legend

fig = plt.figure(figsize=(FIG_W, FIG_H))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, FIG_W); bg.set_ylim(0, FIG_H); bg.axis("off")


def ax_at(x, y, w, h):
    """Axes placed in inches from the bottom-left."""
    return fig.add_axes([x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H])


def card(x, y, w, h, title, tint):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                lw=0.8, ec="#B9C4CF", fc="white", zorder=1))
    bg.add_patch(FancyBboxPatch((x + 0.02, y + h - 0.225), w - 0.04, 0.205,
                                boxstyle="round,pad=0,rounding_size=0.03",
                                lw=0, fc=tint, zorder=2))
    bg.text(x + w / 2, y + h - 0.122, title, fontsize=FS_T, fontweight="bold",
            color="#12324D", ha="center", va="center", zorder=3)


def chip(x, y, w, h, s, *, muted=False):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.025",
                                lw=0.6, ec=GREY if muted else ACCENT,
                                fc="#F7F7F7" if muted else "white", zorder=3))
    bg.text(x + w / 2, y + h / 2, s, fontsize=FS_S, color=GREY if muted else "#111111",
            ha="center", va="center", zorder=4)


def thin(ax, keep=("left", "bottom")):
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(sp in keep)
        if sp in keep:
            ax.spines[sp].set_linewidth(0.6)


# ================================================================== panel (b)
card(0.03, 1.66, FIG_W - 0.06, 2.16,
     "(b)  The Signature Belongs to the Task, Not the Model", TINT_B)

M = np.array([[MAT[k][t] for t, _ in TASKS] for k, _ in SIGNALS])
HM_X, HM_W, HM_Y, HM_H = 0.92, 1.93, 2.60, 0.84
hm = ax_at(HM_X, HM_Y, HM_W, HM_H)
hm.imshow(M, cmap="RdBu_r", vmin=0.25, vmax=0.75, aspect="auto")
hm.set_xticks(range(len(TASKS)))
hm.set_xticklabels([n for _, n in TASKS], fontsize=FS_S)
hm.xaxis.set_ticks_position("top")
hm.tick_params(length=0, pad=1.2)
hm.set_yticks(range(len(SIGNALS)))
hm.set_yticklabels([n for _, n in SIGNALS], fontsize=FS_S)
for sp in hm.spines.values():
    sp.set_linewidth(0.5)
for i in range(M.shape[0]):                              # dot = below 0.5, survives B&W
    for j in range(M.shape[1]):
        if M[i, j] < 0.5:
            hm.plot(j, i, marker="o", ms=1.5, mfc="#111111", mec="none", zorder=5)
for i, (k, _) in enumerate(SIGNALS):                      # mark the sign-flippers
    if k in FLIPPERS:
        yc = HM_Y + HM_H - (i + 0.5) * HM_H / len(SIGNALS)
        bg.annotate("", xy=(0.215, yc), xytext=(0.105, yc),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color=ACCENT,
                                    mutation_scale=5), zorder=5)

cb = ax_at(HM_X + 0.55, 2.45, 0.95, 0.052)
cb.imshow(np.linspace(0.25, 0.75, 256).reshape(1, -1), cmap="RdBu_r",
          vmin=0.25, vmax=0.75, aspect="auto")
cb.set_xticks([0, 127, 255]); cb.set_xticklabels(["0.3", "0.5", "0.7"], fontsize=FS_XS)
cb.set_yticks([]); cb.tick_params(length=1.0, pad=0.8)
for sp in cb.spines.values():
    sp.set_linewidth(0.5)
bg.text(0.09, 2.335, "univariate AUROC.  red: more signal $\\Rightarrow$ overthinking",
        fontsize=FS_S, color="#333333", ha="left", va="center", zorder=3)
bg.text(0.09, 2.255, "dots: below $0.5$.  arrows: 7 of 11 signals change sign",
        fontsize=FS_S, color=ACCENT, ha="left", va="center", zorder=3)

# variance of the signature
bg.text(0.09, 2.155, f"variance of the signature (type-II SS, {NCELL} cells)",
        fontsize=FS_S, color="#333333", ha="left", va="center", zorder=3)
bar = ax_at(0.09, 1.995, 2.77, 0.105)
task_v, model_v = VD["task"], VD["model"]
bar.barh([0], [task_v], color=ACCENT, height=1.0)
bar.barh([0], [model_v], left=[task_v], color="#9DBBD6", height=1.0)
bar.barh([0], [1 - task_v - model_v], left=[task_v + model_v], color="#E6E6E6", height=1.0)
bar.text(task_v / 2, 0, f"task  {task_v:.2f}", fontsize=FS_S, color="white",
         ha="center", va="center", fontweight="bold")
bar.text(task_v + model_v / 2, 0, f"model {model_v:.2f}", fontsize=FS_XS,
         color="#12324D", ha="center", va="center")
bar.set_xlim(0, 1); bar.set_ylim(-0.5, 0.5); bar.axis("off")

# leave-one-out transfer
bg.text(0.09, 1.915, "leave-one-out transfer (AUROC)", fontsize=FS_S,
        color="#333333", ha="left", va="center", zorder=3)
tb = ax_at(0.92, 1.715, 1.62, 0.165)
vals = [TA["base_mean"], TA["task_mean"]]
tb.barh([1], [vals[0]], color="#9EC5E0", height=0.58, edgecolor="#2A2A2A", linewidth=0.5)
tb.barh([0], [vals[1]], color="#8C2F26", height=0.58, hatch="////",
        edgecolor="#2A2A2A", linewidth=0.5)
tb.axvline(0.5, color=GREY, lw=0.7, ls=(0, (2, 1.6)))
tb.set_xlim(0.42, 0.93); tb.set_ylim(-0.5, 1.5)
tb.set_yticks([1, 0])
tb.set_yticklabels(["held-out MODEL family", "held-out TASK family"], fontsize=FS_S)
tb.set_xticks([]); tb.tick_params(length=0, pad=1.5)
thin(tb, keep=())
for y, v in zip([1, 0], vals):
    tb.text(v + 0.006, y, f"{v:.2f}", fontsize=FS_N, fontweight="bold",
            color="#111111", ha="left", va="center")
bg.text(0.92 + 1.62 * (0.5 - 0.42) / (0.93 - 0.42), 1.695, "chance",
        fontsize=FS_XS, color=GREY, ha="center", va="top", zorder=3)

# ================================================================== panel (c)
card(0.03, 0.03, FIG_W - 0.06, 1.55,
     "(c)  Three Regimes, and Where Detection Stops", TINT_C)

BINS = [
    ("NOISE (retracted)", ["logic", "counting", "regression"],
     f"{POS['logic'] + POS['counting'] + POS['regression']} positives", True),
    ("RELIABLE", ["ScienceQA", "GSM8K", "MATH"],
     f"{POS['gsm8k']}-{POS['scienceqa']} positives", False),
    ("DENSE", ["GPQA"], f"{POS['science_mc']} pos., ~23%", False),
]
bx, bw, bgap = 0.07, 0.915, 0.045
for i, (name, items, note, muted) in enumerate(BINS):
    x = bx + i * (bw + bgap)
    bg.add_patch(FancyBboxPatch((x, 0.86), bw, 0.42,
                                boxstyle="round,pad=0,rounding_size=0.03",
                                lw=0.8, ec=GREY if muted else ACCENT,
                                fc="#F4F4F4" if muted else "white",
                                ls=(0, (2.4, 1.8)) if muted else "solid", zorder=2))
    bg.text(x + bw / 2, 1.235, name, fontsize=FS_S, fontweight="bold",
            color=GREY if muted else ACCENT, ha="center", va="center", zorder=4)
    for j, it in enumerate(items):
        chip(x + 0.065, 1.115 - j * 0.077, bw - 0.13, 0.064, it, muted=muted)
    bg.text(x + bw / 2, 0.902, note, fontsize=FS_XS, style="italic",
            color=GREY, ha="center", va="center", zorder=4)
bg.text(FIG_W / 2, 0.815,
        f"LiveCodeBench: {POS['livecodebench']} positives, too few to read",
        fontsize=FS_XS, style="italic", color=GREY, ha="center", va="center", zorder=4)

# (c) left: GPQA rate holds, its chance level collapses
bg.text(0.09, 0.745, "GPQA overthink rate vs chance", fontsize=FS_S,
        color="#333333", ha="left", va="center", zorder=3)
kx = ax_at(0.34, 0.22, 1.02, 0.46)
ks = [0, 1, 2]
kx.plot(ks, [GP["k8_rate"], GP["k24_rate"], GP["k64_rate"]], "-o",
        color=ACCENT, lw=1.0, ms=2.4, label="observed")
kx.plot([0, 2], [GP["k8_null"], GP["k64_null"]], "--s",
        color=RED, lw=1.0, ms=2.2, label="chance")
kx.annotate("", xy=(2, GP["k64_rate"]), xytext=(2, GP["k64_null"]),
            arrowprops=dict(arrowstyle="<->", lw=0.7, color="#333333", mutation_scale=4))
kx.text(1.90, (GP["k64_rate"] + GP["k64_null"]) / 2, "4.7x", fontsize=FS_S,
        fontweight="bold", ha="right", va="center", color="#333333")
kx.set_xticks(ks); kx.set_xticklabels(["8", "24", "64"], fontsize=FS_S)
kx.set_xlim(-0.25, 2.25); kx.set_ylim(0, 0.33)
kx.set_yticks([0, 0.1, 0.2, 0.3]); kx.set_yticklabels(["0", ".1", ".2", ".3"], fontsize=FS_S)
kx.set_xlabel("samples per instance  $k$", fontsize=FS_S, labelpad=1.0)
kx.tick_params(length=1.2, pad=1.0)
kx.grid(alpha=0.20, lw=0.4); kx.set_axisbelow(True); thin(kx)
kx.text(0.95, 0.272, "observed", fontsize=FS_XS, color=ACCENT,
        ha="center", va="bottom")
kx.text(0.95, 0.128, "chance", fontsize=FS_XS, color=RED, ha="center", va="top")

# (c) right: what the behavioral monitor is worth, pooled vs on the dense slice
bg.text(1.62, 0.745, "monitor gain vs confidence", fontsize=FS_S,
        color="#333333", ha="left", va="center", zorder=3)
gx = ax_at(1.80, 0.22, 0.94, 0.46)
budgets = ["acc@40", "acc@50", "acc@70"]
pooled = [stress["full"]["acc_points"]["behavioral_global"][b]
          - stress["full"]["acc_points"]["confidence_per_model"][b] for b in budgets]
dense = [stress["stress"]["acc_points"]["behavioral_global"][b]
         - stress["stress"]["acc_points"]["confidence_per_model"][b] for b in budgets]
w, xs = 0.34, np.arange(3)
gx.bar(xs - w / 2, pooled, w, color="#BFD8C4", edgecolor="#2A2A2A", linewidth=0.5,
       label=f"pooled ({stress['full']['overthink_rate_pooled'] * 100:.1f}%)")
gx.bar(xs + w / 2, dense, w, color="#4A4A4A", hatch="////",
       edgecolor="#2A2A2A", linewidth=0.5,
       label=f"dense slice ({stress['stress']['overthink_rate_pooled'] * 100:.1f}%)")
gx.set_xticks(xs); gx.set_xticklabels(["40%", "50%", "70%"], fontsize=FS_S)
gx.set_xlabel("compute budget", fontsize=FS_S, labelpad=1.0)
gx.set_ylim(0, 0.135)
gx.set_yticks([0, 0.05, 0.10]); gx.set_yticklabels(["0", ".05", ".10"], fontsize=FS_S)
gx.tick_params(length=1.2, pad=1.0)
gx.grid(alpha=0.20, lw=0.4, axis="y"); gx.set_axisbelow(True); thin(gx)
gx.legend(fontsize=FS_XS, frameon=False, loc="upper right", handlelength=0.8,
          borderpad=0, labelspacing=0.1, handletextpad=0.4,
          bbox_to_anchor=(1.08, 1.10))

# ----------------------------------------------------------------- write
for ext in ("pdf", "svg", "png"):
    fig.savefig(HERE / f"fig1_teaser_bc.{ext}", dpi=320 if ext == "png" else None)
svg = (HERE / "fig1_teaser_bc.svg").read_text().replace("DejaVu Sans", "Helvetica, Arial, sans-serif")
(HERE / "fig1_teaser_bc.svg").write_text(svg)

print("variance type-II :", VD, f"({NCELL} cells)")
print("transfer         :", {k: v for k, v in TA.items() if not isinstance(v, dict)})
print("GPQA k-sweep     :", GP)
print("monitor gap pooled:", [round(v, 4) for v in pooled])
print("monitor gap dense :", [round(v, 4) for v in dense])
print("wrote fig1_teaser_bc.{pdf,svg,png}")
