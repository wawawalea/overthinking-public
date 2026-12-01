"""A5 extension — cross-ARCHITECTURE transfer (leave-one-model-out).

Does the overthinking predictor transfer across model architectures? All of
{7B, 14B, QwQ-32B} have full budgets (=> MU labels). Train on n-1 models, test on the
held-out model. QwQ-32B is a different-architecture reasoning model (not an R1-Distill),
so 7B/14B -> QwQ is the cleanest cross-architecture test.
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import analysis_common as AC

OUT = "out/tts"


def _fit_pred(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xte))[:, 1]


def run(models=("7B", "14B", "QwQ-32B")):
    inst = pd.read_parquet(os.path.join(OUT, "instances.parquet"))
    inst = inst[(inst.label != "na") & (inst.model.isin(models))].copy()
    have = sorted(inst.model.unique())
    sigs = [c for c in AC.SIGNAL_COLS if c in inst.columns]
    result = dict(models_available=have, per_heldout={})
    for held in have:
        tr = inst[inst.model != held]
        te = inst[inst.model == held]
        Xtr, ytr, cols, _ = AC.clean_xy(tr, sigs)
        sub_te = te.dropna(subset=cols + ["is_overthink"])
        if len(sub_te) == 0 or sub_te.is_overthink.nunique() < 2 or ytr.sum() < 5:
            result["per_heldout"][held] = {"note": "degenerate", "n_test": int(len(sub_te))}
            continue
        Xte = sub_te[cols].values
        yte = sub_te.is_overthink.values.astype(int)
        scores = _fit_pred(Xtr, ytr, Xte)
        # difficulty-only baseline on the held-out model
        dd = te.dropna(subset=["difficulty", "is_overthink"])
        result["per_heldout"][held] = dict(
            n_test=int(len(yte)), n_overthink=int(yte.sum()),
            ood_auroc=AC.auroc_simple(yte, scores),
            difficulty_only_auroc=AC.auroc_simple(dd.is_overthink.values, -dd.difficulty.values),
        )
        print(f"[held-out {held}] n={len(yte)} overthink={int(yte.sum())} "
              f"OOD_AUROC={result['per_heldout'][held]['ood_auroc']:.3f} "
              f"(difficulty-only {result['per_heldout'][held]['difficulty_only_auroc']:.3f})")
    # in-distribution reference (pooled CV over available models)
    X, y, cols, _ = AC.clean_xy(inst, sigs)
    result["in_distribution_auroc"], _ = AC.cv_auroc(X, y, "logistic")
    json.dump(result, open(os.path.join(OUT, "a_control_transfer_arch.json"), "w"), indent=2)
    print(f"in-distribution (pooled CV) AUROC = {result['in_distribution_auroc']}")
    print("wrote a_control_transfer_arch.json")
    return result


if __name__ == "__main__":
    run()
