"""A2.2 — can within-family normalization recover cross-family transfer?

Two leave-one-family-out variants vs the raw baseline:
  raw       : signals as-is (the original failing predictor)
  znorm     : signals z-scored WITHIN each family (removes family-level offsets/scales)
  z+diff    : within-family z-scored signals + difficulty (the per-problem difficulty)

If znorm/z+diff lifts OOD AUROC toward in-distribution, the signal is real but needs
per-family calibration; if it stays at chance, the signal is irreducibly family-specific.
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import analysis_common as AC

OUT = "out/tts"


def _znorm_within_family(df, cols):
    out = df.copy()
    for fam, idx in df.groupby("family").groups.items():
        sub = df.loc[idx, cols]
        mu = sub.mean(); sd = sub.std().replace(0, 1.0)
        out.loc[idx, cols] = (sub - mu) / sd
    return out


def _lofo(df, feat_cols):
    """Leave-one-family-out OOD AUROC, pooled."""
    sub = df.dropna(subset=feat_cols + ["is_overthink"]).reset_index(drop=True)
    y = sub.is_overthink.values.astype(int)
    oof = np.full(len(sub), np.nan)
    for fam in sorted(sub.family.unique()):
        te = (sub.family == fam).values
        tr = ~te
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        sc = StandardScaler().fit(sub.loc[tr, feat_cols].values)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(sc.transform(sub.loc[tr, feat_cols].values), y[tr])
        oof[te] = clf.predict_proba(sc.transform(sub.loc[te, feat_cols].values))[:, 1]
    per_fam = {}
    for fam in sorted(sub.family.unique()):
        m = (sub.family == fam).values
        per_fam[fam] = AC.auroc_simple(y[m], oof[m])
    return AC.auroc_simple(y, oof), per_fam


def run(models=("7B", "14B")):
    inst = pd.read_parquet(os.path.join(OUT, "instances.parquet"))
    inst = inst[(inst.label != "na") & (inst.model.isin(models))].copy()
    sigs = [c for c in AC.SIGNAL_COLS if c in inst.columns]

    raw_pool, raw_fam = _lofo(inst, sigs)
    zdf = _znorm_within_family(inst, sigs)
    z_pool, z_fam = _lofo(zdf, sigs)
    zd = zdf.copy()
    z2_pool, z2_fam = _lofo(zd, sigs + ["difficulty"])

    # in-distribution reference
    X, y, cols, _ = AC.clean_xy(inst, sigs)
    id_auc, _ = AC.cv_auroc(X, y, "logistic")

    result = dict(
        models=list(models),
        in_distribution_auroc=id_auc,
        raw=dict(ood_pooled=raw_pool, per_family=raw_fam),
        znorm=dict(ood_pooled=z_pool, per_family=z_fam),
        z_plus_difficulty=dict(ood_pooled=z2_pool, per_family=z2_fam),
    )
    json.dump(result, open(os.path.join(OUT, "a_transfer_norm.json"), "w"), indent=2)
    print(f"in-distribution AUROC      : {id_auc:.3f}")
    print(f"LOFO OOD raw       (pooled): {raw_pool:.3f}")
    print(f"LOFO OOD z-normed  (pooled): {z_pool:.3f}")
    print(f"LOFO OOD z+difficulty(pool): {z2_pool:.3f}")
    print("per-family OOD (raw -> znorm -> z+diff):")
    for fam in raw_fam:
        print(f"  {fam:<12} {raw_fam[fam]:.2f} -> {z_fam.get(fam, float('nan')):.2f} "
              f"-> {z2_fam.get(fam, float('nan')):.2f}")
    print("wrote a_transfer_norm.json")
    return result


if __name__ == "__main__":
    run()
