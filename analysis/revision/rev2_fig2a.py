"""FIX 1 -- regenerate Fig 2a (transfer axes) under the DENOISED (k24-strict) label.

The per-seed panel (figs/fig2_transfer_axes.pdf) plots per-seed transfer (in-dist 0.779,
task mean 0.52) while §5.2 prose leads with the denoised 0.84 vs 0.61. This regenerates
panel (a) from out/tts/rev2_k24_primary.json transfer_asymmetry (denoised per-family task
and base legs both exist), writing a NEW file figures/fig2_transfer_axes_k24.pdf. The
per-seed file is left untouched (it becomes an appendix figure).

Every rendered number is read from the JSON; the in-distribution reference line is the
pooled CV logistic under the denoised label (rev2_cheapdiff_k24.json indist.signals =
0.8531, the same value §5.2 cites as "the pooled logistic (0.853)"; rev2_k24_primary.json
stores only the transfer legs). The mapping is printed for the PROGRESS log.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "out/tts"; FIGS = "figures"
plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300,
    "font.family": "sans-serif", "font.size": 11,
    "axes.titlesize": 12, "axes.labelsize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5,
    "axes.grid": True, "grid.alpha": 0.25, "figure.autolayout": True,
})
C_HOLD = "#2c7fb8"; C_FAIL = "#d7301f"


def main():
    t = json.load(open(os.path.join(OUT, "rev2_k24_primary.json")))["results"]["k24_strict"]["transfer_asymmetry"]
    indist = json.load(open(os.path.join(OUT, "rev2_cheapdiff_k24.json")))["indist"]["signals"]

    fams = [f for f, v in t["task_per_family"].items() if v is not None]      # 4 >=8-pos families
    bases = [b for b, v in t["base_per_family"].items() if v is not None]
    task_mean, base_mean = t["task_mean"], t["base_mean"]

    fig, ax = plt.subplots(figsize=(11, 4.6))
    x1 = np.arange(len(fams)); x2 = np.arange(len(bases)) + len(fams) + 1.0
    ax.bar(x1, [t["task_per_family"][f] for f in fams], color=C_FAIL, label="hold out a TASK family")
    ax.bar(x2, [t["base_per_family"][b] for b in bases], color=C_HOLD, label="hold out a MODEL base family")
    ax.axhline(0.5, ls=":", c="k", lw=1)
    ax.hlines(task_mean, -.5, len(fams) - .5, colors=C_FAIL, ls="--", lw=2)
    ax.hlines(base_mean, x2[0] - .6, x2[-1] + .6, colors=C_HOLD, ls="--", lw=2)
    ax.axhline(indist, ls="-", c="grey", lw=1, alpha=.6)
    ax.text(len(fams) / 2, indist + .015, f"in-distribution {indist:.3f}", ha="center", fontsize=8.5, color="grey")
    ax.text(0.0, 0.93, f"hold-out TASK mean {task_mean:.2f}", color=C_FAIL, fontweight="bold")
    ax.text(x2[1] - .3, 0.955, f"hold-out MODEL mean {base_mean:.2f}", color=C_HOLD, fontweight="bold")
    ax.set_xticks(list(x1) + list(x2)); ax.set_xticklabels(fams + bases, rotation=40, ha="right")
    ax.set_ylim(0, .98); ax.set_ylabel("out-of-distribution detector AUROC")
    ax.set_title("Overthinking detection transfers across MODELS, not across TASKS (denoised label)")
    ax.legend(loc="lower right")
    fig.savefig(os.path.join(FIGS, "fig2_transfer_axes_k24.pdf"))
    fig.savefig(os.path.join(FIGS, "fig2_transfer_axes_k24.png"))
    plt.close(fig)

    print("=== FIX 1 Fig 2a denoised: rendered-number mapping ===")
    print(f"  task bars (rev2_k24_primary transfer_asymmetry.task_per_family):")
    for f in fams: print(f"    {f:<12} {t['task_per_family'][f]}")
    print(f"  base bars (.base_per_family):")
    for b in bases: print(f"    {b:<12} {t['base_per_family'][b]}")
    print(f"  task mean {task_mean} (->{task_mean:.2f}), base mean {base_mean} (->{base_mean:.2f})")
    print(f"  in-distribution {indist} (rev2_cheapdiff_k24.json indist.signals; = §5.2 'pooled logistic 0.853')")
    print("wrote figures/fig2_transfer_axes_k24.{pdf,png}")


if __name__ == "__main__":
    main()
