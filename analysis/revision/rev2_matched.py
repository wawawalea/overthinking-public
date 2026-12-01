"""R4 (OPTIONAL) -- matched-population transfer under the DENOISED (k24-strict) label.

a3_matched_transfer.py runs the paired cell comparison under the per-seed k8 label, where a
cell is (model, family, seed). Under the pooled k24-strict label there is no seed, so a cell is
(model, family); positives concentrate in ~4 families, so far fewer cells survive.

Gate (PAPER_REWRITE R4): run only if >= 40 matched cells survive the full OOD requirement
(each cell has >= 4 positives and 2 classes, and BOTH an x-model train set -- same task, other
base families -- and an x-task train set -- same model, other tasks -- are non-degenerate).
If fewer than 40, KEEP the per-seed analysis and record the skip.

Writes out/tts/rev2_matched_k24.json.
"""
import json, os
import numpy as np
import _revcommon as RC
from _revcommon import SIG
import analysis_common as AC
import labels as L
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

OUT = "out/tts"


def _ood(train, test):
    cc = [c for c in SIG if c in train.columns and c in test.columns]
    tr = train.dropna(subset=cc + ["is_overthink"]); te = test.dropna(subset=cc + ["is_overthink"])
    if tr.is_overthink.nunique() < 2 or te.is_overthink.nunique() < 2:
        return float("nan")
    sc = StandardScaler().fit(tr[cc].astype(float).values)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(sc.transform(tr[cc].astype(float).values), tr.is_overthink.astype(int).values)
    p = clf.predict_proba(sc.transform(te[cc].astype(float).values))[:, 1]
    return AC.auroc_simple(te.is_overthink.astype(int).values, p)


def main():
    df = RC.load_instances()
    d = L.label_k24(df, strict=True,
                    keys=["model", "task", "family", "base_family", "recipe", "problem_id"])

    xm, xt, cells = [], [], []
    for (model, fam), cell in d.groupby(["model", "family"]):
        if cell.is_overthink.nunique() < 2 or cell.is_overthink.sum() < 4:
            continue
        bf = cell.base_family.iloc[0]
        tr_xm = d[(d.family == fam) & (d.base_family != bf)]   # cross-base-family, task fixed
        tr_xt = d[(d.model == model) & (d.family != fam)]       # cross-task, same model
        a_xm, a_xt = _ood(tr_xm, cell), _ood(tr_xt, cell)
        if np.isnan(a_xm) or np.isnan(a_xt):
            continue
        xm.append(a_xm); xt.append(a_xt); cells.append((bf, fam, model))

    n = len(cells)
    ran = n >= 40
    out = {"label": "k24_strict", "n_matched_cells": n, "gate_threshold": 40, "ran": ran,
           "decision": ("ran under k24 (>=40 matched cells)" if ran
                        else f"SKIP -- only {n} matched (model,family) cells survive under k24-strict "
                             f"(< 40); keep the per-seed matched-population analysis "
                             f"(a3_matched_transfer.py / rev_a3_matched_transfer.json) and say so"),
           "cells": [{"base": b, "family": f, "model": m} for b, f, m in cells]}
    if n:
        xm, xt = np.array(xm), np.array(xt)
        out["x_model_macro"] = round(float(xm.mean()), 4)
        out["x_task_macro"] = round(float(xt.mean()), 4)
        out["gap"] = round(float(xm.mean() - xt.mean()), 4)
    json.dump(out, open(os.path.join(OUT, "rev2_matched_k24.json"), "w"), indent=2)

    print("=== R4 matched-population under k24-strict ===")
    print(f"  matched (model,family) cells with >=4 pos, 2 classes, non-degenerate OOD trains: {n}")
    if n:
        print(f"  x-model macro {out['x_model_macro']}  x-task macro {out['x_task_macro']}  gap {out['gap']}")
    print(f"  GATE (>=40): {'RUN' if ran else 'SKIP'}")
    print(f"  DECISION: {out['decision']}")
    print("wrote out/tts/rev2_matched_k24.json")


if __name__ == "__main__":
    main()
