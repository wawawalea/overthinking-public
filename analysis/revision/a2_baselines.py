"""A2 -- Task-identity base-rate baseline + within-task detection. Closes T1.

THE CONFOUND (T1): 69% of overthink positives sit in 2 tasks (science_mc 26.3%,
scienceqa 13.3%); a detector that reads ONLY the task name already ranks well.
This script reports that baseline and the honest within-task numbers, so the paper
can restate detection as (a) within-task and (b) delta over the task prior.

Expected (agent-verified, for regression):
  task-identity detector pooled AUROC ~0.833  (BEATS the paper's 0.779 signal logistic)
  within-task in-dist AUROC: science_mc ~0.53, counting ~0.59, math ~0.69, gsm8k ~0.70,
                             livecodebench ~0.71, scienceqa ~0.78, logic ~0.79
  signals + task one-hot pooled ~0.852  (the honest 'delta over task prior')

Output: out/tts/rev_a2_baselines.json
Run:  python3 analysis/revision/a2_baselines.py
"""
import numpy as np, pandas as pd
import _revcommon as RC
from _revcommon import SIG, SEEDS
import analysis_common as AC


def task_identity_auroc(df):
    """Cross-fitted (leave-one-seed-out) task-prior score, pooled AUROC over all seeds."""
    y, s = [], []
    for seed in SEEDS:
        train = df[df.seed != seed]; test = df[df.seed == seed]
        rate = RC.family_rate_map(train)
        s.append(RC.task_prior_score(test, rate)); y.append(test.is_overthink.values)
    return AC.auroc_simple(np.concatenate(y), np.concatenate(s))


def within_task_indist(df):
    """Per-family in-distribution CV AUROC of the 11 behavioral signals (pooled over seeds)."""
    import analysis_common as AC
    rows = {}
    for fam, g in df.groupby("family"):
        X, yv, _, _ = AC.clean_xy(g, SIG)
        auc, _ = AC.cv_auroc(X, yv, model="logistic")
        rows[fam] = {"auroc": round(float(auc), 4), "n_pos": int(g.is_overthink.sum()), "n": int(len(g))}
    return rows


def within_task_modelprior(df, group="model", min_n=10):
    """Phase 4 -- per family, within-task detectors that isolate how much is MODEL identity:
      signal            : the 11 behavioral signals (class-balanced logistic) == within_task_indist
      model_prior       : rank each instance by its model's within-family overthink rate -- the
                          ceiling of a detector that reads ONLY which model produced the instance
                          (a 6-valued step function; the paper's model-prior recon uses this rate).
      model_prior_oof   : the same prior re-estimated out-of-fold on the shared 5-fold splits
                          (leakage-honest; differs from model_prior only where the between-model
                          spread is so small that fold noise reorders the models, e.g. counting).
      signals+model     : the 11 signals plus a model one-hot.
    Also reports the per-model overthink-rate spread (pp). Folds are the exact
    StratifiedKFold(random_state=0) AC.cv_auroc uses, so signal AUROC matches the paper's."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rows = {}
    for fam, g in df.groupby("family"):
        X, y, cols, sub = AC.clean_xy(g, SIG)
        n = len(y); npos = int(y.sum())
        spread = None
        if group in g.columns and g[group].nunique() > 1:
            mr = g.groupby(group).is_overthink.mean()
            spread = round(float((mr.max() - mr.min()) * 100), 2)
        insuff = {"n": n, "n_pos": npos, "signal_auroc": "insufficient",
                  "model_prior_auroc": "insufficient", "model_prior_oof_auroc": "insufficient",
                  "signals_plus_model_auroc": "insufficient", "per_model_rate_spread_pp": spread}
        if len(np.unique(y)) < 2 or n < max(min_n, 10):
            rows[fam] = insuff; continue
        n_splits = min(5, int(np.bincount(y).min()))
        if n_splits < 2:
            rows[fam] = insuff; continue
        grp = sub[group].values
        # in-sample model-prior: rank by the model's full within-family overthink rate (the recon)
        full_rate = pd.Series(y).groupby(pd.Series(grp).values).mean()
        auc_prior = AC.auroc_simple(y, np.array([full_rate[m] for m in grp], dtype=float))
        # shared 5-fold splits: signal detector + out-of-fold model prior
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        oof_sig = np.full(n, np.nan); oof_prior = np.full(n, np.nan)
        for tr, te in skf.split(X, y):
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
            oof_sig[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
            tr_rate = pd.Series(y[tr]).groupby(pd.Series(grp[tr]).values).mean()
            gmean = float(y[tr].mean())
            oof_prior[te] = [tr_rate.get(m, gmean) for m in grp[te]]
        auc_sig = AC.auroc_simple(y, oof_sig)
        auc_prior_oof = AC.auroc_simple(y, oof_prior)
        oh = pd.get_dummies(sub[group], prefix="mdl")
        d = pd.concat([sub[SIG].reset_index(drop=True), oh.reset_index(drop=True)], axis=1)
        d["is_overthink"] = y
        Xb, yb, _, _ = AC.clean_xy(d, SIG + list(oh.columns))
        auc_both, _ = AC.cv_auroc(Xb, yb, model="logistic")
        rows[fam] = {"n": n, "n_pos": npos,
                     "signal_auroc": round(float(auc_sig), 4),
                     "model_prior_auroc": round(float(auc_prior), 4),
                     "model_prior_oof_auroc": round(float(auc_prior_oof), 4),
                     "signals_plus_model_auroc": round(float(auc_both), 4),
                     "per_model_rate_spread_pp": spread}
    return rows


def signals_plus_taskonehot(df):
    """Pooled CV AUROC of 11 signals + family one-hot -> the honest 'delta over task prior'."""
    import analysis_common as AC
    oh = pd.get_dummies(df.family, prefix="fam")
    d = pd.concat([df[SIG + ["is_overthink"]].reset_index(drop=True), oh.reset_index(drop=True)], axis=1)
    cols = SIG + list(oh.columns)
    X, yv, _, _ = AC.clean_xy(d, cols)
    auc, _ = AC.cv_auroc(X, yv, model="logistic")
    return round(float(auc), 4)


def main():
    df = RC.load_instances()
    out = {
        "task_identity_auroc_pooled": round(float(task_identity_auroc(df)), 4),
        "within_task_indist": within_task_indist(df),
        "signals_plus_taskonehot_pooled": signals_plus_taskonehot(df),
    }
    RC.write_json("a2_baselines", out)
    print("task-identity baseline pooled AUROC:", out["task_identity_auroc_pooled"])
    print("signals+task one-hot pooled AUROC :", out["signals_plus_taskonehot_pooled"])
    for fam, r in sorted(out["within_task_indist"].items(), key=lambda kv: kv[1]["auroc"]):
        print(f"  within {fam:<14} {r['auroc']:.3f}  (n_pos={r['n_pos']})")


if __name__ == "__main__":
    main()
