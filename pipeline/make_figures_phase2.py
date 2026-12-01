"""Phase 2 figures: signal-sign heatmap (mechanism), normalized transfer, tau robustness,
budget allocation, combined detector, cross-architecture transfer."""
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


def _load(n):
    p = os.path.join(OUT, n)
    return json.load(open(p)) if os.path.exists(p) else None


def fig_signal_signs():
    d = _load("a_signal_signs.json")
    if not d:
        return
    fams = d["families"]
    sigs = list(d["univariate_auroc_by_family"].keys())
    M = np.array([[d["univariate_auroc_by_family"][s].get(f, np.nan) for f in fams] for s in sigs])
    fig, ax = plt.subplots(figsize=(1.1 * len(fams) + 4, 0.5 * len(sigs) + 2))
    im = ax.imshow(M, cmap="RdBu_r", vmin=0.2, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(fams))); ax.set_xticklabels(fams, rotation=30, ha="right")
    ax.set_yticks(range(len(sigs))); ax.set_yticklabels([s.replace("_short", "") for s in sigs])
    for i in range(len(sigs)):
        for j in range(len(fams)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(M[i, j] - 0.5) > 0.18 else "black")
    fig.colorbar(im, ax=ax, label="univariate AUROC (overthink)")
    ax.set_title("Signal→overthink direction FLIPS across families\n(red>0.5, blue<0.5: same signal, opposite meaning)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "a_signal_signs.png"), dpi=130)
    plt.close(fig)


def fig_transfer_norm():
    d = _load("a_transfer_norm.json")
    if not d:
        return
    fams = list(d["raw"]["per_family"].keys())
    x = np.arange(len(fams)); w = 0.27
    fig, ax = plt.subplots(figsize=(1.5 * len(fams) + 3, 4.4))
    ax.bar(x - w, [d["raw"]["per_family"][f] for f in fams], w, label="raw signals")
    ax.bar(x, [d["znorm"]["per_family"][f] for f in fams], w, label="within-family z-norm")
    ax.bar(x + w, [d["z_plus_difficulty"]["per_family"][f] for f in fams], w, label="z-norm + difficulty")
    ax.axhline(d["in_distribution_auroc"], color="g", ls="-", lw=2,
               label=f"in-dist ({d['in_distribution_auroc']:.2f})")
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(fams, rotation=30, ha="right")
    ax.set_ylim(0, 1); ax.set_ylabel("OOD AUROC (held-out family)")
    ax.set_title("Recovering transfer: difficulty is the transferable component")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "a_transfer_norm.png"), dpi=130)
    plt.close(fig)


def fig_budget_alloc():
    d = _load("b_budget_allocation.json")
    if not d or "policies" not in d:
        return
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for sm, r in d["policies"].items():
        if "policy_acc" not in r:
            continue
        ax.scatter(r["always_short_budget"], r["always_short_acc"], marker="v", s=80, color="gray")
        ax.scatter(r["always_long_budget"], r["always_long_acc"], marker="^", s=80, color="black")
        ax.scatter(r["policy_mean_budget"], r["policy_acc"], s=110, label=f"{sm}->32B policy")
    ax.annotate("always-short", (512, list(d["policies"].values())[0].get("always_short_acc", 0.5)))
    ax.annotate("always-long", (8192, list(d["policies"].values())[0].get("always_long_acc", 0.7)))
    ax.set_xlabel("mean 32B thinking budget (tokens)"); ax.set_ylabel("32B accuracy")
    ax.set_title("Track B payoff: small-curve budget allocation (tokens vs accuracy)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "b_budget_allocation.png"), dpi=130)
    plt.close(fig)


def fig_combo():
    d = _load("c_combo.json")
    if not d:
        return
    models = [m for m in d if "auroc_combined" in d[m]]
    if not models:
        return
    metrics = [("auroc_disagreement", "disagreement"), ("auroc_conf_short", "confidence(short)"),
               ("auroc_sc_entropy", "self-consistency"), ("auroc_combined", "COMBINED")]
    x = np.arange(len(models)); w = 0.2
    fig, ax = plt.subplots(figsize=(2 * len(models) + 4, 4.3))
    for i, (k, lab) in enumerate(metrics):
        ax.bar(x + (i - 1.5) * w, [d[m].get(k, np.nan) for m in models], w, label=lab)
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(models); ax.set_ylim(0, 1)
    ax.set_ylabel("AUROC (detect wrong long answer)")
    ax.set_title("Track C: combined error detector")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "c_combo.png"), dpi=130)
    plt.close(fig)


def fig_transfer_arch():
    d = _load("a_control_transfer_arch.json")
    if not d or "per_heldout" not in d:
        return
    held = [h for h in d["per_heldout"] if "ood_auroc" in d["per_heldout"][h]]
    if not held:
        return
    x = np.arange(len(held)); w = 0.35
    fig, ax = plt.subplots(figsize=(2 * len(held) + 3, 4.3))
    ax.bar(x - w/2, [d["per_heldout"][h]["ood_auroc"] for h in held], w, label="signals OOD")
    ax.bar(x + w/2, [d["per_heldout"][h]["difficulty_only_auroc"] for h in held], w, label="difficulty only")
    ax.axhline(d.get("in_distribution_auroc", np.nan), color="g", lw=2,
               label=f"in-dist ({d.get('in_distribution_auroc', float('nan')):.2f})")
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels([f"held-out\n{h}" for h in held]); ax.set_ylim(0, 1)
    ax.set_ylabel("AUROC"); ax.set_title("Cross-architecture transfer (leave-one-model-out)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "a_transfer_arch.png"), dpi=130)
    plt.close(fig)


def main():
    for fn in [fig_signal_signs, fig_transfer_norm, fig_budget_alloc, fig_combo, fig_transfer_arch]:
        try:
            fn(); print(f"ok {fn.__name__}")
        except Exception as e:
            print(f"ERR {fn.__name__}: {e}")


if __name__ == "__main__":
    main()
