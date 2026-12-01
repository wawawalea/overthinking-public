"""B2 — practical payoff of Track B: use a small model's curve to allocate the LARGE
model's thinking budget per problem, and measure accuracy vs tokens saved.

Policy: for each problem, predict (out-of-fold, from the small model's curve features)
whether the LARGE model (32B) will overthink. If predicted-overthink -> give 32B the
SHORT budget (512); else the LONG budget (8192). Compare realized 32B accuracy and mean
budget against the always-short and always-long baselines.

Ground truth = 32B's measured P_correct at 512 and 8192.
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

import b_predict as BP

OUT = "out/tts"
SHORT, LONG = 512, 8192


def run(small_models=("1.5B", "7B"), large_model="32B"):
    bb = pd.read_parquet(os.path.join(OUT, "by_budget.parquet"))
    bb = bb[bb.budget.isin(BP.SUB_BUDGETS)]
    curves = BP.build_size_curves(bb)
    if large_model not in curves:
        json.dump({"note": "no large model"}, open(os.path.join(OUT, "b_budget_allocation.json"), "w"))
        return
    large = curves[large_model]
    large["mu_large"] = large["mu_small"]
    large["overthink"] = (large["mu_large"] < -0.10).astype(int)

    result = {"large_model": large_model, "short": SHORT, "long": LONG, "policies": {}}
    # baselines (computed on the large model's own problems)
    p_short = large[f"p{SHORT}"].astype(float)
    p_long = large[f"p{LONG}"].astype(float)

    for sm in small_models:
        if sm not in curves:
            continue
        small = curves[sm]
        common = sorted(set(small.index) & set(large.index))
        S = small.loc[common]; L = large.loc[common]
        feat_cols = [f"p{b}" for b in BP.SUB_BUDGETS] + ["p_range", "slope_short_long",
                                                          "decline_from_peak", "mu_small"]
        X = S[feat_cols].astype(float).values
        y = L["overthink"].astype(int).values
        msk = ~np.isnan(X).any(axis=1)
        X, y = X[msk], y[msk]
        Lc = L[msk]
        ps = Lc[f"p{SHORT}"].astype(float).values
        pl = Lc[f"p{LONG}"].astype(float).values
        if y.sum() < 5 or len(y) - y.sum() < 5:
            result["policies"][sm] = {"note": "too few positives"}
            continue
        # out-of-fold overthink prediction
        oof = np.full(len(y), np.nan)
        skf = StratifiedKFold(min(5, int(y.sum())), shuffle=True, random_state=0)
        for tr, te in skf.split(X, y):
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
            oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        pred_over = oof >= 0.5
        # policy: predicted overthink -> SHORT else LONG
        chosen_acc = np.where(pred_over, ps, pl)
        chosen_budget = np.where(pred_over, SHORT, LONG)
        # baselines on the same problems
        always_long_acc = pl.mean(); always_short_acc = ps.mean()
        # oracle: pick the better of short/long per problem
        oracle_acc = np.maximum(ps, pl).mean()
        result["policies"][sm] = dict(
            n=int(len(y)), n_pred_overthink=int(pred_over.sum()),
            policy_acc=float(chosen_acc.mean()),
            policy_mean_budget=float(chosen_budget.mean()),
            always_long_acc=float(always_long_acc), always_long_budget=float(LONG),
            always_short_acc=float(always_short_acc), always_short_budget=float(SHORT),
            oracle_acc=float(oracle_acc),
            tokens_saved_vs_long=float(1 - chosen_budget.mean() / LONG),
            acc_gap_vs_long=float(chosen_acc.mean() - always_long_acc),
        )
        r = result["policies"][sm]
        print(f"[{sm}->{large_model}] policy acc={r['policy_acc']:.3f} @ mean budget "
              f"{r['policy_mean_budget']:.0f} ({r['tokens_saved_vs_long']*100:.0f}% tokens saved vs always-long); "
              f"always-long acc={r['always_long_acc']:.3f}, always-short acc={r['always_short_acc']:.3f}, "
              f"oracle acc={r['oracle_acc']:.3f}")
    json.dump(result, open(os.path.join(OUT, "b_budget_allocation.json"), "w"), indent=2)
    print("wrote b_budget_allocation.json")
    return result


if __name__ == "__main__":
    run()
