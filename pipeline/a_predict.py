"""Track A3 — predictor: short-budget signals -> P(overthink). Headline AUROC."""
import json
import os
import numpy as np
import pandas as pd

import analysis_common as AC

OUT = "out/tts"


def run(models=("7B", "14B")):
    inst = pd.read_parquet(os.path.join(OUT, "instances.parquet"))
    inst = inst[inst.label != "na"].copy()
    results = {}
    pools = {m: inst[inst.model == m] for m in models}
    pools["pooled"] = inst[inst.model.isin(models)]
    for name, df in pools.items():
        if len(df) == 0:
            continue
        X, y, cols, sub = AC.clean_xy(df, AC.SIGNAL_COLS)
        n_pos = int(y.sum()) if len(y) else 0
        entry = dict(n=int(len(y)), n_overthink=n_pos, features=cols)
        if n_pos >= 5 and len(y) - n_pos >= 5:
            auc_lr, _ = AC.cv_auroc(X, y, "logistic")
            auc_gb, _ = AC.cv_auroc(X, y, "gbt")
            entry["auroc_logistic"] = auc_lr
            entry["auroc_gbt"] = auc_gb
            # per-signal univariate AUROC
            uni = {}
            for c in cols:
                a, ci = AC.auroc_ci(y, sub[c].values)
                uni[c] = dict(auroc=a, ci=ci)
            entry["univariate"] = uni
        else:
            entry["note"] = "too few overthink instances for AUROC"
        results[name] = entry
        print(f"[{name}] n={entry['n']} overthink={n_pos} "
              f"AUROC_lr={entry.get('auroc_logistic')} AUROC_gbt={entry.get('auroc_gbt')}")
    with open(os.path.join(OUT, "a_predict.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("wrote a_predict.json")
    return results


if __name__ == "__main__":
    run()
