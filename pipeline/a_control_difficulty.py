"""Track A4 — difficulty disentanglement [load-bearing].

Reports: AUROC(signals), AUROC(difficulty alone), AUROC(signals | difficulty)
via (a) residualization of signals on difficulty (+ difficulty^2) and (b)
difficulty-matched strata. If signal power collapses once difficulty is fixed,
the signal was a difficulty detector, not an overthinking detector.
"""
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
        entry = dict(n=int(len(y)), n_overthink=n_pos)
        if n_pos < 5 or len(y) - n_pos < 5:
            entry["note"] = "too few overthink instances"
            results[name] = entry
            continue
        # 1) signals alone
        entry["auroc_signals"], _ = AC.cv_auroc(X, y, "logistic")
        # 2) difficulty alone (CV logistic on single feature, plus raw rank AUROC)
        dsub = df.dropna(subset=["difficulty", "is_overthink"])
        Xd = dsub[["difficulty"]].astype(float).values
        yd = dsub["is_overthink"].astype(int).values
        entry["auroc_difficulty"], _ = AC.cv_auroc(Xd, yd, "logistic")
        entry["auroc_difficulty_rank"] = AC.auroc_simple(yd, -dsub["difficulty"].values)
        # 3a) signals residualized on difficulty
        resid, yr, rcols, rsub = AC.residualize(df, AC.SIGNAL_COLS, ("difficulty",))
        if len(np.unique(yr)) == 2 and yr.sum() >= 5:
            entry["auroc_signals_given_difficulty_residual"], _ = AC.cv_auroc(resid, yr, "logistic")
        else:
            entry["auroc_signals_given_difficulty_residual"] = float("nan")
        # 3b) difficulty-matched strata on the best single signal AND on a combined score
        #     combined score = OOF logistic prob from signals
        auc_comb, oof = AC.cv_auroc(X, y, "logistic")
        sub = sub.copy()
        sub["_combined_score"] = oof
        sub["difficulty"] = df.loc[sub.index, "difficulty"].values
        entry["auroc_signals_given_difficulty_strata"] = AC.stratified_auroc(
            sub, "_combined_score", strat="difficulty", n_bins=5)
        # also report strat AUROC for sc_entropy and conf alone (the practitioner signals)
        for s in ["sc_entropy_short", "conf_short", "agreement_short"]:
            if s in df.columns:
                dd = df.dropna(subset=[s, "difficulty", "is_overthink"])
                entry[f"strata_{s}"] = AC.stratified_auroc(dd, s, strat="difficulty")
                entry[f"raw_{s}"] = AC.auroc_simple(dd.is_overthink.values, dd[s].values)
        results[name] = entry
        print(f"[{name}] signals={entry['auroc_signals']:.3f} "
              f"difficulty={entry['auroc_difficulty']:.3f} "
              f"signals|diff(resid)={entry['auroc_signals_given_difficulty_residual']} "
              f"signals|diff(strata)={entry['auroc_signals_given_difficulty_strata']}")
    with open(os.path.join(OUT, "a_control_difficulty.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("wrote a_control_difficulty.json")
    return results


if __name__ == "__main__":
    run()
