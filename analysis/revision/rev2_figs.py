"""R1 + R3 -- denoised-label figures for the main paper.

R1: Fig 1 (signature variance) under the k24-strict label -- violin of within-task vs
    within-model signature correlations (minpos=10, the a6 setting used by rev2_k24_primary)
    + type-II SS variance bars (task 0.66 / model 0.09 / residual). The existing k8
    figs/fig1_signature_variance.pdf moves to the appendix (caption relabeled in main.tex).
R3: Fig 2b (sign-flip heatmap) as the denoised heatmap over the 4 dense families
    (gsm8k, math, science_mc, scienceqa) -- 7/11 signals cross 0.5, all 7 confirmed by
    the greedy-flip label. The k8 11-family heatmap (fig3_sign_flip.pdf) moves to appendix.

Writes PDFs directly into figures/ (where main.tex \includegraphics reads from):
  figures/fig1_signature_variance_k24.pdf
  figures/fig3_sign_flip_k24.pdf
Gate values are read back from rev2_k24_primary.json so the figures cannot drift from the JSON.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _revcommon as RC
from _revcommon import SIG
import labels as L
import a6_variance_decomp as A6

OUT = "out/tts"
FIGS = "figures"
plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300,
    "font.family": "sans-serif", "font.size": 11,
    "axes.titlesize": 12, "axes.labelsize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5,
    "axes.grid": True, "grid.alpha": 0.25, "figure.autolayout": True,
})
C_HOLD = "#2c7fb8"; C_FAIL = "#d7301f"; C_OK = "#238b45"


def _pairwise(sig_df):
    import itertools
    models = sig_df.index.get_level_values("model").unique()
    fams = sig_df.index.get_level_values("family").unique()
    wt, wm = [], []
    for fam in fams:
        cells = [i for i in sig_df.index if i[1] == fam]
        for a, b in itertools.combinations(cells, 2):
            wt.append(np.corrcoef(sig_df.loc[a], sig_df.loc[b])[0, 1])
    for m in models:
        cells = [i for i in sig_df.index if i[0] == m]
        for a, b in itertools.combinations(cells, 2):
            wm.append(np.corrcoef(sig_df.loc[a], sig_df.loc[b])[0, 1])
    return [x for x in wt if not np.isnan(x)], [x for x in wm if not np.isnan(x)]


def fig1_k24(k24, prim):
    v = prim["variance_decomp"]
    minpos = v["minpos"]  # 10
    sig = A6.cell_signatures(k24, minpos=minpos)
    wt, wm = _pairwise(sig)
    task, model = v["type2"]["task"], v["type2"]["model"]
    resid = max(0.0, 1 - task - model)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    vp = a1.violinplot([wt, wm], showmeans=True)
    for b, c in zip(vp["bodies"], [C_HOLD, C_FAIL]):
        b.set_facecolor(c); b.set_alpha(0.5)
    a1.set_xticks([1, 2]); a1.set_xticklabels(["same TASK,\ndiff. MODELS", "same MODEL,\ndiff. TASKS"])
    a1.axhline(0, ls=":", c="k", lw=1); a1.set_ylabel("overthinking-signature correlation")
    a1.text(1, np.mean(wt) + .05, f"{np.mean(wt):.2f}", ha="center", fontweight="bold", color=C_HOLD)
    a1.text(2, np.mean(wm) + .05, f"{np.mean(wm):.2f}", ha="center", fontweight="bold", color=C_FAIL)
    a1.set_title("(a) Signature clusters by task, not model (denoised)")
    sh = [task, model, resid]
    a2.bar(["task", "model", "residual"], sh, color=[C_OK, C_FAIL, "#bdbdbd"])
    for i, val in enumerate(sh):
        a2.text(i, val + .01, f"{val*100:.0f}%", ha="center", fontweight="bold")
    a2.set_ylim(0, 1); a2.set_ylabel("share of signature variance (type-II SS)")
    a2.set_title("(b) Variance decomposition (k24-strict)")
    fig.savefig(os.path.join(FIGS, "fig1_signature_variance_k24.pdf"))
    fig.savefig(os.path.join(FIGS, "fig1_signature_variance_k24.png"))
    plt.close(fig)
    print(f"wrote fig1_signature_variance_k24 (within-task mean {np.mean(wt):.3f} "
          f"[JSON {v['within_task_corr']}], within-model {np.mean(wm):.3f} [JSON {v['within_model_corr']}]; "
          f"bars task {task} model {model})")
    return round(float(np.mean(wt)), 4), round(float(np.mean(wm)), 4)


def fig3_k24(prim):
    sf = prim["sign_flip"]
    fams = sf["families_used"]        # gsm8k, math, science_mc, scienceqa
    mat = sf["matrix"]; n_flip = sf["n_flip"]
    M = np.array([[mat[s].get(f) if mat[s].get(f) is not None else np.nan for f in fams] for s in SIG], float)
    fig, ax = plt.subplots(figsize=(7.4, 5.8))
    im = ax.imshow(M, cmap="RdBu_r", vmin=0.2, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(fams))); ax.set_xticklabels(fams, rotation=30, ha="right")
    ax.set_yticks(range(len(SIG))); ax.set_yticklabels([s.replace("_short", "") for s in SIG])
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(M[i, j] - .5) > .18 else "black")
    cb = fig.colorbar(im, ax=ax); cb.set_label("univariate AUROC (red: ↑signal→overthink, blue: inverted)")
    ax.set_title(f"Task-polysemy under the denoised label\n({n_flip}/{len(SIG)} flip; all {n_flip} confirmed by the greedy-flip label)")
    fig.savefig(os.path.join(FIGS, "fig3_sign_flip_k24.pdf"))
    fig.savefig(os.path.join(FIGS, "fig3_sign_flip_k24.png"))
    plt.close(fig)
    print(f"wrote fig3_sign_flip_k24 ({n_flip}/11 flip over {len(fams)} families {fams})")


def main():
    prim = json.load(open(os.path.join(OUT, "rev2_k24_primary.json")))["results"]["k24_strict"]
    df = RC.load_instances()
    k24 = L.label_k24(df, strict=True,
                      keys=["model", "task", "family", "base_family", "recipe", "problem_id"])
    fig1_k24(k24, prim)
    fig3_k24(prim)


if __name__ == "__main__":
    main()
