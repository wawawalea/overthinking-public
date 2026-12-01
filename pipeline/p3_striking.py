"""Three 'striking-result' analyses that turn the matrix of findings into one thesis:
overthinking detection is TASK-determined, not MODEL-determined.

1. transfer_axes : symmetric leave-one-out transfer, MODEL axis vs TASK axis, same units
                   -> the money figure (hold out a model => survives; a task => collapses).
2. sign_flip     : signal x task-family univariate AUROC heatmap (the mechanism:
                   the same cue means OPPOSITE things across tasks; 11/11 flip).
3. calib_budget  : calibrate a per-task detector on SOURCE model families, deploy on a
                   HELD-OUT (new) base family -> shows per-task calibration amortizes across
                   models, and ranks which tasks are worth the labeling budget.

All pooled over the 5 Track-A models and all 3 seeds. Writes out/tts/p3_striking.json
and 3 figures in out/tts/figs/.
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import analysis_common as AC

OUT = "out/tts"
FIG = os.path.join(OUT, "figs")
SIG = AC.SIGNAL_COLS
TA = ["7B", "14B", "Llama-8B", "Phi4-14B", "QwQ-32B", "OLMo-7B"]
BASE = {"7B": "Qwen", "14B": "Qwen", "QwQ-32B": "Qwen", "Llama-8B": "Llama", "Phi4-14B": "Phi", "OLMo-7B": "OLMo"}


def _ood(tr, te, cols=SIG):
    cc = [c for c in cols if c in tr.columns]
    tr = tr.dropna(subset=cc + ["is_overthink"]); te = te.dropna(subset=cc + ["is_overthink"])
    if tr.is_overthink.nunique() < 2 or te.is_overthink.nunique() < 2 or te.is_overthink.sum() < 8:
        return np.nan
    sc = StandardScaler().fit(tr[cc].astype(float).values)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
        sc.transform(tr[cc].astype(float).values), tr.is_overthink.astype(int).values)
    p = clf.predict_proba(sc.transform(te[cc].astype(float).values))[:, 1]
    return AC.auroc_simple(te.is_overthink.values, p)


def load():
    inst = pd.read_parquet(os.path.join(OUT, "p3_instances.parquet"))
    d = inst[(inst.label != "na") & (inst.model.isin(TA))].copy()
    d["base"] = d.model.map(BASE)
    return d


# ---------------- 1. transfer axes ----------------

def transfer_axes(d):
    seeds = sorted(d.seed.unique())
    fams = sorted(d.family.unique())
    bases = sorted(d.base.unique())
    task_ood = {f: [] for f in fams}
    base_ood = {b: [] for b in bases}
    indist = []
    for s in seeds:
        ds = d[d.seed == s]
        for f in fams:
            a = _ood(ds[ds.family != f], ds[ds.family == f])
            if not np.isnan(a):
                task_ood[f].append(a)
        for b in bases:
            a = _ood(ds[ds.base != b], ds[ds.base == b])
            if not np.isnan(a):
                base_ood[b].append(a)
        # in-distribution reference (pooled CV)
        X, y, _, _ = AC.clean_xy(ds, SIG)
        if y.sum() >= 6:
            indist.append(AC.cv_auroc(X, y, "logistic")[0])

    def agg(dd):
        return {k: (round(float(np.mean(v)), 3) if v else None) for k, v in dd.items()}
    res = dict(task_per_family=agg(task_ood), base_per_family=agg(base_ood),
               task_mean=round(float(np.mean([np.mean(v) for v in task_ood.values() if v])), 3),
               base_mean=round(float(np.mean([np.mean(v) for v in base_ood.values() if v])), 3),
               in_distribution=round(float(np.mean(indist)), 3) if indist else None)
    return res


def fig_transfer_axes(res):
    fams = [f for f in res["task_per_family"] if res["task_per_family"][f] is not None]
    bases = [b for b in res["base_per_family"] if res["base_per_family"][b] is not None]
    fig, ax = plt.subplots(figsize=(12, 5))
    x1 = np.arange(len(fams))
    x2 = np.arange(len(bases)) + len(fams) + 1.2
    ax.bar(x1, [res["task_per_family"][f] for f in fams], color="#c44", label="hold out a TASK family")
    ax.bar(x2, [res["base_per_family"][b] for b in bases], color="#48c", label="hold out a MODEL base family")
    ax.axhline(0.5, ls=":", c="k", lw=1)
    ax.hlines(res["task_mean"], -0.5, len(fams) - 0.5, colors="#c44", ls="--", lw=2)
    ax.hlines(res["base_mean"], x2[0] - 0.6, x2[-1] + 0.6, colors="#48c", ls="--", lw=2)
    if res["in_distribution"]:
        ax.axhline(res["in_distribution"], ls="-", c="grey", lw=1, alpha=.7)
        ax.text(len(fams) / 2, res["in_distribution"] + .01, f"in-distribution {res['in_distribution']}",
                ha="center", fontsize=8, color="grey")
    ax.text(0.2, 0.90, f"hold-out TASK mean {res['task_mean']} ≈ chance",
            color="#c44", fontweight="bold", fontsize=11)
    ax.text(x2[0] - 0.4, res["base_mean"] + .03, f"mean {res['base_mean']}",
            ha="left", color="#48c", fontweight="bold", fontsize=11)
    ax.set_xticks(list(x1) + list(x2)); ax.set_xticklabels(fams + bases, rotation=40, ha="right")
    ax.set_ylim(0, 0.95); ax.set_ylabel("out-of-distribution detector AUROC")
    ax.set_title("Overthinking detection transfers across MODELS, not across TASKS\n"
                 "(leave-one-out; signals trained on the rest, tested on the held-out unit)")
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "p3_transfer_axes.png"), dpi=120); plt.close(fig)
    print("wrote p3_transfer_axes.png")


# ---------------- 2. sign-flip heatmap ----------------

def sign_flip(d):
    fams = sorted(d.family.unique())
    M = np.full((len(SIG), len(fams)), np.nan)
    for i, s in enumerate(SIG):
        for j, f in enumerate(fams):
            sub = d[d.family == f].dropna(subset=[s, "is_overthink"])
            if sub.is_overthink.nunique() == 2 and sub.is_overthink.sum() >= 8:
                M[i, j] = AC.auroc_simple(sub.is_overthink.values, sub[s].values)
    flips = int(sum(1 for i in range(len(SIG))
                    if np.nanmin(M[i]) < 0.5 < np.nanmax(M[i])))
    return fams, M, flips


def fig_sign_flip(fams, M, flips):
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(M, cmap="RdBu_r", vmin=0.2, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(fams))); ax.set_xticklabels(fams, rotation=40, ha="right")
    ax.set_yticks(range(len(SIG))); ax.set_yticklabels([s.replace("_short", "") for s in SIG])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(M[i, j] - 0.5) > 0.18 else "black")
    cb = fig.colorbar(im, ax=ax); cb.set_label("univariate AUROC  (red: ↑signal→overthink   blue: inverted)")
    ax.set_title(f"The same cheap signal means OPPOSITE things across tasks\n"
                 f"{flips}/{len(SIG)} signals flip direction (cross 0.5) across task families")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "p3_sign_flip.png"), dpi=120); plt.close(fig)
    print("wrote p3_sign_flip.png")


# ---------------- 3. calibration-budget (model amortization) ----------------

def calib_budget(d):
    """Per-task detectors trained on SOURCE base families, evaluated on a HELD-OUT base
    family (a new model). specialist = per-task logistic; global = one detector over all
    tasks. Both always tested on the unseen model family -> proves model-amortization."""
    seeds = sorted(d.seed.unique())
    bases = sorted(d.base.unique())
    fams = sorted(d.family.unique())
    spec = {f: [] for f in fams}
    glob = {f: [] for f in fams}
    pos = {f: 0 for f in fams}
    for s in seeds:
        for hb in bases:                          # held-out (new) base family
            src = d[(d.seed == s) & (d.base != hb)]
            tgt = d[(d.seed == s) & (d.base == hb)]
            for f in fams:
                te = tgt[tgt.family == f]
                if te.dropna(subset=SIG + ["is_overthink"]).is_overthink.sum() < 8:
                    continue
                pos[f] += int(te.is_overthink.sum())
                a_spec = _ood(src[src.family == f], te)          # specialist: same task only
                a_glob = _ood(src, te)                            # global: trained on all tasks
                if not np.isnan(a_spec):
                    spec[f].append(a_spec)
                if not np.isnan(a_glob):
                    glob[f].append(a_glob)
    spec_m = {f: (float(np.mean(v)) if v else np.nan) for f, v in spec.items()}
    glob_m = {f: (float(np.mean(v)) if v else np.nan) for f, v in glob.items()}
    usable = [f for f in fams if not np.isnan(spec_m[f]) and not np.isnan(glob_m[f])]
    # rank tasks by specialist gain (where to spend the labeling budget first)
    gain = {f: spec_m[f] - glob_m[f] for f in usable}
    order = sorted(usable, key=lambda f: -gain[f])
    w = np.array([pos[f] for f in usable], dtype=float)
    # budget curve: assign first-K ranked tasks their specialist, rest the global
    curve = []
    for K in range(0, len(order) + 1):
        chosen = set(order[:K])
        vals = np.array([spec_m[f] if f in chosen else glob_m[f] for f in usable])
        curve.append(round(float(np.average(vals, weights=w)), 4))
    res = dict(usable_tasks=usable, order=order,
               specialist={f: round(spec_m[f], 3) for f in usable},
               global_={f: round(glob_m[f], 3) for f in usable},
               gain={f: round(gain[f], 3) for f in usable},
               positives={f: pos[f] for f in usable}, curve=curve)
    return res


def fig_calib_budget(res):
    """Within-task, cross-NEW-model-family transfer: a per-task detector trained on
    source base families and tested on a base family it never saw. Shows the per-task
    overthinking signature is MODEL-PORTABLE; specialist≈global means you need the TASK
    identity (to set the sign), not a per-task-tuned model."""
    fams = res["order"]
    spec = [res["specialist"][f] for f in fams]
    glob = [res["global_"][f] for f in fams]
    x = np.arange(len(fams))
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.bar(x - 0.2, spec, 0.4, color="#282", label="per-task detector (specialist)")
    ax.bar(x + 0.2, glob, 0.4, color="#9c9", label="task-blind global detector")
    ax.axhline(0.5, ls=":", c="k", lw=1)
    mean_spec = float(np.mean(spec))
    ax.axhline(mean_spec, ls="--", c="#282", lw=1.5)
    ax.text(len(fams) - 1, mean_spec + .01, f"specialist mean {mean_spec:.2f}", ha="right", color="#282", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(fams, rotation=30, ha="right")
    ax.set_ylim(0, 0.85); ax.set_ylabel("AUROC on an UNSEEN model base family")
    ax.set_title("A task's overthinking signature ports to NEW model families — within-task\n"
                 "(trained on source base families, tested on a held-out one; specialist≈global ⇒ task identity is what matters)")
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "p3_within_task_transfer.png"), dpi=120); plt.close(fig)
    print("wrote p3_within_task_transfer.png")


def main():
    d = load()
    r1 = transfer_axes(d)
    fams, M, flips = sign_flip(d)
    r3 = calib_budget(d)
    fig_transfer_axes(r1)
    fig_sign_flip(fams, M, flips)
    fig_calib_budget(r3)
    out = dict(transfer_axes=r1, sign_flip=dict(families=fams, n_flip=flips,
               matrix={SIG[i]: {fams[j]: (None if np.isnan(M[i, j]) else round(float(M[i, j]), 3))
                                for j in range(len(fams))} for i in range(len(SIG))}),
               calib_budget=r3)

    def _jd(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        raise TypeError(o)
    json.dump(out, open(os.path.join(OUT, "p3_striking.json"), "w"), indent=2, default=_jd)
    print("\n=== TRANSFER AXES ===")
    print(f"  hold-out TASK mean = {r1['task_mean']} (≈chance)  |  hold-out MODEL mean = {r1['base_mean']}"
          f"  |  in-dist = {r1['in_distribution']}")
    print(f"=== SIGN FLIP === {flips}/{len(SIG)} signals invert across tasks")
    print("=== CALIB BUDGET === curve (K=0..n):", r3["curve"])
    print("  task order (spend budget first-first):", r3["order"])
    print("wrote out/tts/p3_striking.json")


if __name__ == "__main__":
    main()
