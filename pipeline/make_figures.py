"""Produce the figures listed in the plan from the analysis JSONs + tables."""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "out/tts"
FIG = os.path.join(OUT, "figs")
os.makedirs(FIG, exist_ok=True)


def _load(name):
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        return json.load(open(p))
    return None


def fig_tts_curves():
    """Mean P_correct vs thinking budget, per family and model (overthinking visible
    as a downturn)."""
    p = os.path.join(OUT, "by_budget.parquet")
    if not os.path.exists(p):
        return
    bb = pd.read_parquet(p)
    models = sorted(bb.model.unique())
    fams = sorted(bb.family.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4.2), squeeze=False)
    for mi, model in enumerate(models):
        ax = axes[0][mi]
        gm = bb[bb.model == model]
        for fam in fams:
            gf = gm[gm.family == fam].groupby("budget").P_correct.mean()
            if len(gf):
                ax.plot(gf.index, gf.values, marker="o", label=fam)
        ax.set_title(f"{model}")
        ax.set_xlabel("thinking budget (tokens)")
        ax.set_ylabel("mean P(correct)")
        ax.set_xscale("symlog")
        ax.grid(alpha=0.3)
        if mi == 0:
            ax.legend(fontsize=8)
    fig.suptitle("TTS curves: accuracy vs thinking budget")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "phase0_tts_curves.png"), dpi=130)
    plt.close(fig)


def fig_a_auroc():
    d = _load("a_predict.json")
    if not d:
        return
    names = [k for k in d if "auroc_logistic" in d[k]]
    if not names:
        return
    lr = [d[k]["auroc_logistic"] for k in names]
    gb = [d[k]["auroc_gbt"] for k in names]
    x = np.arange(len(names)); w = 0.35
    fig, ax = plt.subplots(figsize=(1.6 * len(names) + 3, 4.2))
    ax.bar(x - w/2, lr, w, label="logistic")
    ax.bar(x + w/2, gb, w, label="gradient-boosted")
    ax.axhline(0.5, color="k", ls="--", lw=1, label="chance")
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("AUROC (detect overthink)")
    ax.set_ylim(0, 1)
    ax.set_title("Track A: short-budget signals -> overthinking")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "a_auroc_curves.png"), dpi=130)
    plt.close(fig)


def fig_a_difficulty():
    d = _load("a_control_difficulty.json")
    if not d:
        return
    names = [k for k in d if "auroc_signals" in d[k]]
    if not names:
        return
    sig = [d[k]["auroc_signals"] for k in names]
    dif = [d[k]["auroc_difficulty"] for k in names]
    res = [d[k].get("auroc_signals_given_difficulty_residual", np.nan) for k in names]
    strat = [d[k].get("auroc_signals_given_difficulty_strata", np.nan) for k in names]
    x = np.arange(len(names)); w = 0.2
    fig, ax = plt.subplots(figsize=(1.8 * len(names) + 3, 4.5))
    ax.bar(x - 1.5*w, sig, w, label="signals")
    ax.bar(x - 0.5*w, dif, w, label="difficulty alone")
    ax.bar(x + 0.5*w, res, w, label="signals | difficulty (resid)")
    ax.bar(x + 1.5*w, strat, w, label="signals | difficulty (strata)")
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("AUROC"); ax.set_ylim(0, 1)
    ax.set_title("Track A control 1: difficulty disentanglement")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "a_difficulty_control.png"), dpi=130)
    plt.close(fig)


def fig_a_transfer():
    d = _load("a_control_transfer.json")
    if not d or "per_family" not in d:
        return
    fams = list(d["per_family"].keys())
    ood = [d["per_family"][f].get("auroc_ood", np.nan) for f in fams]
    fig, ax = plt.subplots(figsize=(1.5 * len(fams) + 3, 4.3))
    x = np.arange(len(fams))
    ax.bar(x, ood, 0.6, label="OOD (held-out family)")
    ax.axhline(d.get("in_distribution_auroc", np.nan), color="g", ls="-",
               lw=2, label=f"in-distribution ({d.get('in_distribution_auroc'):.2f})")
    ax.axhline(0.5, color="k", ls="--", lw=1, label="chance")
    ax.set_xticks(x); ax.set_xticklabels(fams, rotation=30, ha="right")
    ax.set_ylabel("AUROC"); ax.set_ylim(0, 1)
    ax.set_title("Track A control 2: leave-one-family-out transfer")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "a_transfer.png"), dpi=130)
    plt.close(fig)


def fig_b():
    d = _load("b_predict.json")
    bb_p = os.path.join(OUT, "by_budget.parquet")
    if not d or "per_small" not in d:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    # left: AUROC bars
    ax = axes[0]
    names = [k for k in d["per_small"] if "auroc_smallcurve" in d["per_small"][k]]
    if names:
        auc = [d["per_small"][k]["auroc_smallcurve"] for k in names]
        givd = [d["per_small"][k].get("auroc_smallcurve_given_difficulty", np.nan) for k in names]
        x = np.arange(len(names)); w = 0.35
        ax.bar(x - w/2, auc, w, label="small-curve -> large MU-sign")
        ax.bar(x + w/2, givd, w, label="| difficulty")
        ax.axhline(0.5, color="k", ls="--", lw=1)
        ax.set_xticks(x); ax.set_xticklabels([f"{n}->{d.get('large_model')}" for n in names])
        ax.set_ylim(0, 1); ax.set_ylabel("AUROC"); ax.legend(fontsize=8)
        ax.set_title("Track B: small predicts large overthinking")
        ax.grid(alpha=0.3, axis="y")
    # right: MU scatter (small vs large) if data
    ax2 = axes[1]
    if os.path.exists(bb_p):
        bb = pd.read_parquet(bb_p)
        ax2.set_title("Track B: per-problem MU small vs large")
        ax2.set_xlabel("small-model MU"); ax2.set_ylabel("large-model MU")
        ax2.axhline(0, color="k", lw=0.7); ax2.axvline(0, color="k", lw=0.7)
        ax2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "b_small_vs_large.png"), dpi=130)
    plt.close(fig)


def fig_c():
    d = _load("c_error.json")
    if not d:
        return
    models = [k for k in d if "auroc_disagreement" in d[k]]
    if not models:
        return
    metrics = [("auroc_disagreement", "disagreement"),
               ("auroc_confidence_long", "confidence (long)"),
               ("auroc_confidence_short", "confidence (short)"),
               ("auroc_sc_entropy", "self-consistency entropy")]
    x = np.arange(len(models)); w = 0.2
    fig, ax = plt.subplots(figsize=(2 * len(models) + 4, 4.3))
    for i, (key, lab) in enumerate(metrics):
        vals = [d[m].get(key, np.nan) for m in models]
        ax.bar(x + (i - 1.5) * w, vals, w, label=lab)
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylabel("AUROC (detect wrong long answer)"); ax.set_ylim(0, 1)
    ax.set_title("Track C: error detectors")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "c_detectors.png"), dpi=130)
    plt.close(fig)


def main():
    for fn in [fig_tts_curves, fig_a_auroc, fig_a_difficulty, fig_a_transfer, fig_b, fig_c]:
        try:
            fn()
            print(f"ok {fn.__name__}")
        except Exception as e:
            print(f"ERR {fn.__name__}: {e}")


if __name__ == "__main__":
    main()
