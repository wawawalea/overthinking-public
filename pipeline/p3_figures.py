"""Phase 3 figures. Reads out/tts/p3_results.json, p3_instances.parquet,
p3_by_budget.parquet, and the probe JSONs. Each figure is wrapped so one failure
does not abort the rest."""
import glob
import json
import os
import traceback
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "out/tts"
FIG = os.path.join(OUT, "figs")
os.makedirs(FIG, exist_ok=True)


def _safe(fn):
    try:
        fn()
    except Exception:
        print(f"[fig ERROR] {fn.__name__}\n{traceback.format_exc()}")


def fig_answer_cap():
    files = sorted(glob.glob(os.path.join(OUT, "probe_answer_cap__*.json")))
    if not files:
        return
    data = [json.load(open(f)) for f in files]
    fams = sorted({f for d in data for f in d["caps"]})
    n = len(fams)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
    for i, fam in enumerate(fams):
        ax = axes[i // cols][i % cols]
        for d in data:
            if fam in d["caps"]:
                caps = sorted(int(c) for c in d["caps"][fam])
                accs = [d["caps"][fam][str(c)] for c in caps]
                ax.plot(caps, accs, marker="o", label=d["model"])
        ax.set_title(fam); ax.set_xscale("log", base=2)
        ax.set_xlabel("answer cap (tok)"); ax.set_ylabel("greedy acc"); ax.grid(alpha=.3)
        ax.legend(fontsize=6)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle("Task 0: answer-token saturation (per family) — calibrates ANSWER_MAX_TOKENS")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p3_answer_cap_saturation.png"), dpi=110)
    plt.close(fig)
    print("wrote p3_answer_cap_saturation.png")


def fig_predictor():
    r = json.load(open(os.path.join(OUT, "p3_results.json")))
    pred = r["aggregate"]["predictor"]
    models = [m for m in ["7B", "14B", "Llama-8B", "Phi4-14B", "QwQ-32B", "pooled"]
              if pred.get(m, {}).get("logistic")]
    means = [pred[m]["logistic"]["mean"] for m in models]
    stds = [pred[m]["logistic"]["std"] for m in models]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(models, means, yerr=stds, capsize=4, color="steelblue")
    ax.axhline(0.5, ls="--", c="grey")
    ax.set_ylabel("CV AUROC (mean±std over seeds)")
    ax.set_title("Track A overthinking predictor (per model)")
    ax.set_ylim(0, 1)
    for i, (mu, sd) in enumerate(zip(means, stds)):
        ax.text(i, mu + sd + .01, f"{mu:.2f}", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "p3_predictor.png"), dpi=110); plt.close(fig)
    print("wrote p3_predictor.png")


def fig_transfer():
    r = json.load(open(os.path.join(OUT, "p3_results.json")))
    bf = r["aggregate"]["base_family_transfer"]
    dc = r["aggregate"]["difficulty_control"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    # base-family transfer
    bases = [b for b in bf if bf[b]]
    ax = axes[0]
    ax.bar(bases, [bf[b]["mean"] for b in bases], yerr=[bf[b]["std"] for b in bases],
           capsize=4, color="indianred")
    ax.axhline(0.5, ls="--", c="grey"); ax.set_ylim(0, 1)
    ax.set_title("Cross-BASE-family transfer (leave-one-base-out OOD)")
    ax.set_ylabel("OOD AUROC")
    # difficulty control
    ax = axes[1]
    ks = ["signals", "difficulty", "residualized"]
    ax.bar(ks, [dc[k]["mean"] for k in ks if dc[k]], yerr=[dc[k]["std"] for k in ks if dc[k]],
           capsize=4, color="seagreen")
    ax.axhline(0.5, ls="--", c="grey"); ax.set_ylim(0, 1)
    ax.set_title("Difficulty control (pooled Track-A)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "p3_transfer_control.png"), dpi=110); plt.close(fig)
    print("wrote p3_transfer_control.png")


def fig_tts_curves():
    bb = pd.read_parquet(os.path.join(OUT, "p3_by_budget.parquet"))
    bb = bb[bb.model.isin(["7B", "14B"])]
    fams = sorted(bb.family.unique())
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), squeeze=False)
    for i, fam in enumerate(fams[:8]):
        ax = axes[i // 4][i % 4]
        for m in ["7B", "14B"]:
            g = bb[(bb.family == fam) & (bb.model == m)].groupby("budget").P_correct.mean()
            if len(g):
                ax.plot(g.index, g.values, marker="o", label=m)
        ax.set_title(fam); ax.set_xlabel("think budget"); ax.set_ylabel("P_correct")
        ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.suptitle("TTS curves (seed 1234)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "p3_tts_curves.png"), dpi=110); plt.close(fig)
    print("wrote p3_tts_curves.png")


def fig_family_aware():
    r = json.load(open(os.path.join(OUT, "p3_results.json")))
    t5 = r["task5_family_aware"]
    nan = float("nan")
    def _v(x):
        return nan if x is None else x
    fams = t5["families"]
    best = [_v(t5["best_method_per_family"][f]["auroc"]) for f in fams]
    worst = [_v(t5["worst_method_per_family"][f]["auroc"]) for f in fams]
    glob = [_v(t5["global_per_family"].get(f)) for f in fams]
    x = np.arange(len(fams))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x - .25, best, .25, label="specialty (best)", color="green")
    ax.bar(x, glob, .25, label="global", color="grey")
    ax.bar(x + .25, worst, .25, label="anti (worst)", color="red")
    ax.set_xticks(x); ax.set_xticklabels(fams, rotation=30, ha="right")
    ax.axhline(0.5, ls="--", c="black"); ax.set_ylim(0, 1)
    ax.set_ylabel("within-family CV AUROC"); ax.legend()
    ax.set_title("Task 5: specialty vs global vs anti-specialty (per family)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "p3_family_aware.png"), dpi=110); plt.close(fig)
    print("wrote p3_family_aware.png")


def main():
    for fn in [fig_answer_cap, fig_predictor, fig_transfer, fig_tts_curves, fig_family_aware]:
        _safe(fn)


if __name__ == "__main__":
    main()
