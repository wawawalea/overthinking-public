"""A3 -- Matched-population transfer. Closes T2.

THE CONFOUND (T2): the 0.77 cross-model leg is evaluated on a POOLED task mixture (where
the T1 base-rate shortcut transfers trivially), the 0.52 cross-task leg is within a single
task. Not apples-to-apples. Matched, the 0.25 gap shrinks to ~0.03 (still significant).

DELIVERABLES:
  (a) train-derived task-prior transfer to held-out base families  (expected ~0.824, BEATS 0.766)
  (b) within-task held-out-base AUROC per family  (expected mean ~0.60; science_mc ~0.46-0.52 = chance)
  (c) paired cell-level comparison, SAME eval populations both axes
      (expected x-model 0.618 vs x-task 0.587 macro; Wilcoxon p~6e-5)

Output: out/tts/rev_a3_matched_transfer.json
"""
import numpy as np, pandas as pd
import _revcommon as RC
from _revcommon import SIG
import analysis_common as AC
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _ood(train, test):
    """Fit balanced logistic(SIG) on train, predict on test, pooled AUROC (o2's ood recipe)."""
    cc = [c for c in SIG if c in train.columns and c in test.columns]
    tr = train.dropna(subset=cc + ["is_overthink"]); te = test.dropna(subset=cc + ["is_overthink"])
    if tr.is_overthink.nunique() < 2 or te.is_overthink.nunique() < 2:
        return float("nan")
    sc = StandardScaler().fit(tr[cc].astype(float).values)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(sc.transform(tr[cc].astype(float).values), tr.is_overthink.astype(int).values)
    p = clf.predict_proba(sc.transform(te[cc].astype(float).values))[:, 1]
    return AC.auroc_simple(te.is_overthink.astype(int).values, p)


def taskprior_transfer_to_heldout_base(df):
    """(a) leave-one-base-family-out: rate_map from train base families, score held-out family's
    instances by task prior only (zero behavioral signal). Also the signals detector for contrast."""
    prior, signals = {}, {}
    for bf in sorted(df.base_family.unique()):
        train = df[df.base_family != bf]; test = df[df.base_family == bf]
        if test.is_overthink.nunique() < 2:
            continue
        rate = RC.family_rate_map(train)
        prior[bf] = round(float(AC.auroc_simple(test.is_overthink.values,
                                                RC.task_prior_score(test, rate))), 4)
        signals[bf] = round(float(_ood(train, test)), 4)
    return {"task_prior_per_base": prior, "task_prior_mean": round(float(np.mean(list(prior.values()))), 4),
            "signals_per_base": signals, "signals_mean": round(float(np.mean(list(signals.values()))), 4)}


def within_task_heldout_base(df):
    """(b) behavioral detector trained on source base families, tested WITHIN each task on the
    held-out base family. Matched to the cross-task evaluation population (a single task at a time)."""
    per_fam = {}
    for fam in sorted(df.family.unique()):
        sub = df[df.family == fam]; aucs = []
        for bf in sorted(sub.base_family.unique()):
            tr = sub[sub.base_family != bf]; te = sub[sub.base_family == bf]
            if te.is_overthink.sum() >= 4 and tr.is_overthink.nunique() > 1:
                a = _ood(tr, te)
                if not np.isnan(a):
                    aucs.append(a)
        if aucs:
            per_fam[fam] = round(float(np.mean(aucs)), 4)
    return {"per_family": per_fam, "mean": round(float(np.mean(list(per_fam.values()))), 4)}


def paired_cell_comparison(df):
    """(c) matched cells (model, task family, seed): for each cell compute x-model (train other BASE
    families, SAME task -- true cross-base-family) and x-task (train the SAME model, OTHER tasks --
    within-model cross-task) OOD AUROC on the SAME eval population; paired macro means + Wilcoxon.
    Eval instances never appear in either train set (train differs in base family or in task)."""
    xm, xt, cells = [], [], []
    for (model, fam, seed), cell in df.groupby(["model", "family", "seed"]):
        if cell.is_overthink.nunique() < 2 or cell.is_overthink.sum() < 4:
            continue
        bf = cell.base_family.iloc[0]
        tr_xm = df[(df.family == fam) & (df.base_family != bf)]     # cross-base-family, task fixed
        tr_xt = df[(df.model == model) & (df.family != fam)]        # cross-task, same model
        a_xm, a_xt = _ood(tr_xm, cell), _ood(tr_xt, cell)
        if np.isnan(a_xm) or np.isnan(a_xt):
            continue
        xm.append(a_xm); xt.append(a_xt); cells.append((bf, fam, int(seed)))
    xm, xt = np.array(xm), np.array(xt)
    stat, p = wilcoxon(xm, xt)
    # per-family breakdown (where is the gap concentrated?)
    per_fam = {}
    fams = [c[1] for c in cells]
    for fam in sorted(set(fams)):
        idx = [i for i, f in enumerate(fams) if f == fam]
        per_fam[fam] = {"x_model": round(float(xm[idx].mean()), 4), "x_task": round(float(xt[idx].mean()), 4),
                        "n": len(idx)}
    return {"n_cells": len(cells), "x_model_macro": round(float(xm.mean()), 4),
            "x_task_macro": round(float(xt.mean()), 4), "gap": round(float(xm.mean() - xt.mean()), 4),
            "wilcoxon_stat": float(stat), "wilcoxon_p": float(p), "per_family": per_fam}


def main():
    df = RC.load_instances()
    a = taskprior_transfer_to_heldout_base(df)
    b = within_task_heldout_base(df)
    c = paired_cell_comparison(df)
    out = {"taskprior_transfer": a, "within_task_heldout_base": b, "paired_matched": c,
           "note": "reframe transfer as a CONSEQUENCE of the thesis: what transfers across models "
                   "is the task-level overthink propensity itself (task-specificity), not behavioral signal."}
    RC.write_json("a3_matched_transfer", out)
    print(f"(a) task-prior transfer to held-out base: mean {a['task_prior_mean']} "
          f"(signals {a['signals_mean']}); per-base {a['task_prior_per_base']}")
    print(f"(b) within-task held-out-base mean {b['mean']}; per-family {b['per_family']}")
    print(f"(c) matched paired ({c['n_cells']} cells): x-model {c['x_model_macro']} vs "
          f"x-task {c['x_task_macro']} (gap {c['gap']}), Wilcoxon p={c['wilcoxon_p']:.2e}")
    for fam, r in c["per_family"].items():
        print(f"    {fam:<14} x-model {r['x_model']:.3f}  x-task {r['x_task']:.3f}  (n={r['n']})")


if __name__ == "__main__":
    main()
