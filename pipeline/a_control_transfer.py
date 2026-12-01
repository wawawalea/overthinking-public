"""Track A5 — cross-task-family transfer. Leave-one-family-out CV: train on
n-1 families, test on the held-out family. A genuine overthinking predictor
transfers; a task-specific artifact does not. Reports in-distribution vs OOD AUROC.
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import analysis_common as AC

OUT = "out/tts"


def _fit_predict(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(sc.transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xte))[:, 1]


def run(models=("7B", "14B")):
    inst = pd.read_parquet(os.path.join(OUT, "instances.parquet"))
    inst = inst[inst.label != "na"].copy()
    inst = inst[inst.model.isin(models)]
    X, y, cols, sub = AC.clean_xy(inst, AC.SIGNAL_COLS)
    sub = sub.reset_index(drop=True)
    fams = sorted(sub.family.unique())
    per_family = {}
    oof_all = np.full(len(sub), np.nan)
    for fam in fams:
        te = (sub.family == fam).values
        tr = ~te
        ytr, yte = y[tr], y[te]
        if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
            per_family[fam] = dict(n_test=int(te.sum()), n_overthink=int(yte.sum()),
                                   auroc_ood=float("nan"),
                                   note="degenerate train/test labels")
            continue
        scores = _fit_predict(X[tr], ytr, X[te])
        oof_all[te] = scores
        auc = AC.auroc_simple(yte, scores)
        per_family[fam] = dict(n_test=int(te.sum()), n_overthink=int(yte.sum()),
                               auroc_ood=auc)
        print(f"[LOFO test={fam}] n={te.sum()} overthink={int(yte.sum())} OOD_AUROC={auc}")
    ood_aucs = [v["auroc_ood"] for v in per_family.values() if not np.isnan(v["auroc_ood"])]
    # in-distribution baseline (standard stratified CV, ignores family)
    id_auc, _ = AC.cv_auroc(X, y, "logistic")
    pooled_ood = AC.auroc_simple(y, oof_all)
    result = dict(
        models=list(models), n=int(len(y)), families=fams,
        in_distribution_auroc=id_auc,
        ood_auroc_pooled=pooled_ood,
        ood_auroc_mean=float(np.mean(ood_aucs)) if ood_aucs else float("nan"),
        per_family=per_family,
    )
    with open(os.path.join(OUT, "a_control_transfer.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"in-dist AUROC={id_auc}  OOD pooled={pooled_ood}  OOD mean={result['ood_auroc_mean']}")
    print("wrote a_control_transfer.json")
    return result


if __name__ == "__main__":
    run()
