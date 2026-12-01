"""Method x family grid: which predictor/measurement best forecasts overthinking
in which task family. Within-family 5-fold CV AUROC (each method learns its own
direction), pooled over the full-budget models {7B,14B,QwQ-32B} for more positives.

Methods:
  - each single short-budget signal (used as a 1-feature logistic = "measurement")
  - difficulty alone
  - ALL signals -> logistic
  - ALL signals -> gradient-boosted trees
  - ALL signals + difficulty -> logistic
"""
import json
import os
import numpy as np
import pandas as pd

import analysis_common as AC

OUT = "out/tts"
MODELS = ("7B", "14B", "QwQ-32B")


def run():
    inst = pd.read_parquet(os.path.join(OUT, "instances.parquet"))
    inst = inst[(inst.label != "na") & (inst.model.isin(MODELS))].copy()
    sigs = [c for c in AC.SIGNAL_COLS if c in inst.columns]
    fams = sorted(inst.family.unique())

    methods = {}
    for s in sigs:
        methods[s] = ([s], "logistic")
    methods["difficulty"] = (["difficulty"], "logistic")
    methods["ALL=logistic"] = (sigs, "logistic")
    methods["ALL=GBT"] = (sigs, "gbt")
    methods["ALL+diff=logistic"] = (sigs + ["difficulty"], "logistic")

    grid = {m: {} for m in methods}
    npos = {}
    for fam in fams:
        sub = inst[inst.family == fam]
        npos[fam] = int(sub.is_overthink.sum())
        for m, (cols, kind) in methods.items():
            cc = [c for c in cols if c in sub.columns]
            d = sub.dropna(subset=cc + ["is_overthink"])
            X = d[cc].astype(float).values
            y = d.is_overthink.astype(int).values
            if y.sum() < 6 or (len(y) - y.sum()) < 6:
                grid[m][fam] = np.nan
            else:
                auc, _ = AC.cv_auroc(X, y, kind)
                grid[m][fam] = auc

    df = pd.DataFrame(grid).T[fams]  # rows=methods, cols=families
    out = dict(models=list(MODELS), families=fams, n_overthink=npos,
               grid={m: {f: (None if pd.isna(v) else round(float(v), 3))
                         for f, v in row.items()} for m, row in grid.items()})
    # best method per family + best family per method
    best_method = {f: (df[f].idxmax() if df[f].notna().any() else None) for f in fams}
    best_family = {m: (df.loc[m].idxmax() if df.loc[m].notna().any() else None) for m in df.index}
    out["best_method_per_family"] = {f: (None if best_method[f] is None else
                                         dict(method=best_method[f], auroc=round(float(df.loc[best_method[f], f]), 3)))
                                     for f in fams}
    out["best_family_per_method"] = {m: (None if best_family[m] is None else
                                         dict(family=best_family[m], auroc=round(float(df.loc[m, best_family[m]]), 3)))
                                     for m in df.index}
    json.dump(out, open(os.path.join(OUT, "a_method_family_grid.json"), "w"), indent=2)

    # pretty print
    pd.set_option("display.width", 200, "display.max_columns", 20)
    hdr = f"{'method':<20}" + "".join(f"{f[:9]:>10}" for f in fams)
    print(hdr); print("-" * len(hdr))
    print(f"{'n_overthink':<20}" + "".join(f"{npos[f]:>10}" for f in fams))
    print("-" * len(hdr))
    for m in df.index:
        row = "".join((f"{df.loc[m,f]:>10.2f}" if pd.notna(df.loc[m,f]) else f"{'-':>10}") for f in fams)
        print(f"{m:<20}{row}")
    print("\nBest method per family:")
    for f in fams:
        bm = out["best_method_per_family"][f]
        print(f"  {f:<12} -> {bm['method'] if bm else '(too few positives)'}"
              + (f"  (AUROC {bm['auroc']})" if bm else ""))
    print("wrote a_method_family_grid.json")
    return out


if __name__ == "__main__":
    run()
