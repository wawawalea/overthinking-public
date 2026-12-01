"""Track B — small-model TTS curve predicts large-model overthinking.

B1: per-(size, problem) P_correct(budget) curves (from by_budget.parquet).
B2: does a small model's curve shape predict the LARGE model's sign(MU) on the
    SAME problem? Report threshold correlation across sizes + AUROC small->large MU-sign.
B3: difficulty control — AUROC(small-curve | large-model difficulty).

Uses the subset budgets {0,512,2048,8192}. short=512, long=8192 here (the subset's
long budget), MU_large = P_correct_large(8192) - P_correct_large(512).
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

import analysis_common as AC

OUT = "out/tts"
SUB_BUDGETS = [0, 512, 2048, 8192]
SHORT, LONG = 512, 8192


def curve_features(g, budgets):
    """Feature vector from one (size, problem) curve over budgets."""
    gb = g.set_index("budget")["P_correct"]
    feats = {}
    for b in budgets:
        feats[f"p{b}"] = float(gb.get(b, np.nan))
    ps = [feats[f"p{b}"] for b in budgets]
    feats["p_max"] = np.nanmax(ps)
    feats["p_min"] = np.nanmin(ps)
    feats["p_range"] = np.nanmax(ps) - np.nanmin(ps)
    feats["slope_short_long"] = feats[f"p{LONG}"] - feats[f"p{SHORT}"]
    feats["mu_small"] = feats[f"p{LONG}"] - feats[f"p{SHORT}"]
    # overthreshold: does mean P start declining? approx via last-minus-peak
    feats["decline_from_peak"] = feats[f"p{LONG}"] - feats["p_max"]
    return feats


def build_size_curves(bb):
    out = {}
    for model, gm in bb.groupby("model"):
        rows = {}
        for pid, g in gm.groupby("problem_id"):
            rows[pid] = curve_features(g, SUB_BUDGETS)
            rows[pid]["family"] = g.family.iloc[0]
            rows[pid]["difficulty"] = float(g.set_index("budget")["P_correct"].get(2048, np.nan))
        out[model] = pd.DataFrame(rows).T
    return out


def run(small_models=("1.5B", "7B", "14B"), large_model="32B"):
    bb = pd.read_parquet(os.path.join(OUT, "by_budget.parquet"))
    bb = bb[bb.budget.isin(SUB_BUDGETS)]
    curves = build_size_curves(bb)
    if large_model not in curves:
        result = {"note": f"no {large_model} data; Track B not computable"}
        json.dump(result, open(os.path.join(OUT, "b_predict.json"), "w"), indent=2)
        print(result["note"]); return result

    large = curves[large_model]
    large["mu_large"] = large["mu_small"]  # = p_long - p_short for the large model
    large["sign_overthink_large"] = (large["mu_large"] < -0.10).astype(int)
    result = {"large_model": large_model, "short": SHORT, "long": LONG, "per_small": {}}

    for sm in small_models:
        if sm not in curves:
            continue
        small = curves[sm]
        common = sorted(set(small.index) & set(large.index))
        if len(common) < 20:
            result["per_small"][sm] = {"note": f"only {len(common)} common problems"}
            continue
        S = small.loc[common]
        L = large.loc[common]
        feat_cols = [f"p{b}" for b in SUB_BUDGETS] + ["p_range", "slope_short_long",
                                                      "decline_from_peak", "mu_small"]
        X = S[feat_cols].astype(float).values
        y = L["sign_overthink_large"].astype(int).values
        msk = ~np.isnan(X).any(axis=1)
        X, y = X[msk], y[msk]
        entry = dict(n_common=int(len(common)), n=int(len(y)),
                     n_overthink_large=int(y.sum()))
        # threshold/MU correlation across sizes
        mu_s = S["mu_small"].astype(float).values[msk]
        mu_l = L["mu_large"].astype(float).values[msk]
        ok = ~(np.isnan(mu_s) | np.isnan(mu_l))
        if ok.sum() > 5:
            entry["mu_pearson"] = float(np.corrcoef(mu_s[ok], mu_l[ok])[0, 1])
            from scipy.stats import spearmanr
            try:
                entry["mu_spearman"] = float(spearmanr(mu_s[ok], mu_l[ok]).correlation)
            except Exception:
                entry["mu_spearman"] = None
        # AUROC small-curve -> large MU-sign
        if y.sum() >= 5 and len(y) - y.sum() >= 5:
            entry["auroc_smallcurve"], _ = AC.cv_auroc(X, y, "logistic")
            entry["auroc_smallcurve_gbt"], _ = AC.cv_auroc(X, y, "gbt")
            # difficulty control: large-model difficulty alone, and small-curve | difficulty
            diff_large = L["difficulty"].astype(float).values[msk]
            entry["auroc_difficulty_large"] = AC.auroc_simple(y, -diff_large)
            # residualize small features on large difficulty
            dd = pd.DataFrame(X, columns=feat_cols)
            dd["is_overthink"] = y
            dd["difficulty"] = diff_large
            resid, yr, rc, _ = AC.residualize(dd, feat_cols, ("difficulty",))
            if yr.sum() >= 5:
                entry["auroc_smallcurve_given_difficulty"], _ = AC.cv_auroc(resid, yr, "logistic")
        else:
            entry["note"] = "too few large-model overthink instances"
        result["per_small"][sm] = entry
        print(f"[{sm}->{large_model}] n={entry['n']} overthink={entry.get('n_overthink_large')} "
              f"AUROC={entry.get('auroc_smallcurve')} mu_spearman={entry.get('mu_spearman')}")

    json.dump(result, open(os.path.join(OUT, "b_predict.json"), "w"), indent=2)
    # also write b_control.json (difficulty control extract)
    ctrl = {sm: {k: v for k, v in e.items()
                 if "difficulty" in k or k in ("auroc_smallcurve",)}
            for sm, e in result["per_small"].items() if isinstance(e, dict)}
    json.dump(ctrl, open(os.path.join(OUT, "b_control.json"), "w"), indent=2)
    print("wrote b_predict.json, b_control.json")
    return result


if __name__ == "__main__":
    run()
