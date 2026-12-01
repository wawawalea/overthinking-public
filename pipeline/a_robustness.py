"""A2.3 — robustness of Track A: continuous MU (no thresholding) + tau sweep.

1. Continuous: predict the continuous MU. Report Spearman(OOF predicted overthink
   score, MU) and a CV linear-regression R^2 of MU on signals. Uses ALL instances
   (no minority-class issue).
2. tau sweep: recompute the overthink label at tau in {0.05,0.10,0.15,0.20} and report
   predictor AUROC + difficulty-controlled AUROC + n_overthink at each.
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

import analysis_common as AC

OUT = "out/tts"


def run(models=("7B", "14B")):
    inst = pd.read_parquet(os.path.join(OUT, "instances.parquet"))
    inst = inst[inst.model.isin(models)].copy()
    inst = inst.dropna(subset=["MU"])
    sigs = [c for c in AC.SIGNAL_COLS if c in inst.columns]
    sub = inst.dropna(subset=sigs + ["MU"]).reset_index(drop=True)
    X = sub[sigs].values
    mu = sub["MU"].values

    # continuous regression of MU on signals (CV)
    reg = make_pipeline(StandardScaler(), LinearRegression())
    pred_mu = cross_val_predict(reg, X, mu, cv=KFold(5, shuffle=True, random_state=0))
    r2 = 1 - np.sum((mu - pred_mu) ** 2) / np.sum((mu - mu.mean()) ** 2)
    rho = float(spearmanr(pred_mu, mu).correlation)

    result = dict(models=list(models), n=int(len(sub)),
                  continuous=dict(cv_r2_MU=float(r2), spearman_pred_vs_MU=rho),
                  tau_sweep={})
    for tau in [0.05, 0.10, 0.15, 0.20]:
        y = (sub["MU"].values < -tau).astype(int)
        npos = int(y.sum())
        entry = dict(n_overthink=npos)
        if npos >= 8 and len(y) - npos >= 8:
            auc, _ = AC.cv_auroc(X, y, "logistic")
            entry["auroc_signals"] = auc
            # difficulty control via residualization
            tmp = sub.copy(); tmp["is_overthink"] = y
            resid, yr, rc, _ = AC.residualize(tmp, sigs, ("difficulty",))
            if yr.sum() >= 8:
                entry["auroc_signals_given_difficulty"], _ = AC.cv_auroc(resid, yr, "logistic")
            dd = sub.dropna(subset=["difficulty"])
            entry["auroc_difficulty"] = AC.auroc_simple(
                (dd["MU"].values < -tau).astype(int), -dd["difficulty"].values)
        else:
            entry["note"] = "too few positives"
        result["tau_sweep"][f"{tau:.2f}"] = entry

    json.dump(result, open(os.path.join(OUT, "a_robustness.json"), "w"), indent=2)
    print(f"continuous MU: CV R^2={r2:.3f}  Spearman(pred,MU)={rho:.3f}  (n={len(sub)})")
    print("tau   n_over  AUROC(sig)  AUROC(sig|diff)  AUROC(diff)")
    for tau, e in result["tau_sweep"].items():
        print(f"{tau}   {e['n_overthink']:>5}   "
              f"{e.get('auroc_signals', float('nan')):>9}  "
              f"{e.get('auroc_signals_given_difficulty', float('nan'))}  "
              f"{e.get('auroc_difficulty', float('nan'))}")
    print("wrote a_robustness.json")
    return result


if __name__ == "__main__":
    run()
