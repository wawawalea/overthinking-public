"""O2 — CHEAP difficulty defense (re-analysis over existing generations).

The paper's `difficulty` = P_correct(2048). That is NOT cheap: estimating it costs
the 2048-token budget that early stopping is trying to save. This script builds
difficulty proxies estimable from the SHORT (<=512) prefix only and asks:

  (1) cheap-difficulty AUROC for overthinking (in-dist, pooled CV),
  (2) its transfer across BOTH axes (leave-one-task-family-out, leave-one-base-out),
  (3) the INCREMENTAL AUROC of the 11 behavioral signals over cheap difficulty,

so we can state the tightest defense the data supports. No new generation.

Cheap proxies:
  cheap_Pshort : P_correct(512) itself  (cheapest; note partial definitional tie to
                 is_overthink = 1[P_long-P_short<-tau], flagged in prose)
  cheap_pred   : difficulty(2048) regressed from the 11 short signals (OOF), then
                 used as a single feature  (uses ONLY short-prefix info)

Outputs out/tts/o2_cheap_difficulty.json
"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline"))
import analysis_common as AC
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, KFold

OUT = "out/tts"
SIG = AC.SIGNAL_COLS
TA = ["7B", "14B", "Llama-8B", "Phi4-14B", "QwQ-32B", "OLMo-7B"]
BASE_FAMILY = {"1.5B":"Qwen","7B":"Qwen","14B":"Qwen","32B":"Qwen","QwQ-32B":"Qwen",
               "Llama-8B":"Llama","Phi4-14B":"Phi","OLMo-7B":"OLMo"}


def cv_pred_difficulty(df):
    """OOF prediction of difficulty(2048) from the 11 short signals (regression).
    Returns a cheap difficulty estimate that uses ONLY short-prefix info."""
    sub = df.dropna(subset=SIG + ["difficulty"]).copy()
    X = sub[SIG].astype(float).values
    y = sub["difficulty"].astype(float).values
    oof = np.full(len(sub), np.nan)
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in kf.split(X):
        sc = StandardScaler().fit(X[tr])
        lr = LinearRegression().fit(sc.transform(X[tr]), y[tr])
        oof[te] = lr.predict(sc.transform(X[te]))
    sub["cheap_pred"] = oof
    return sub[["seed", "model", "family", "task", "problem_id", "cheap_pred"]]


def ood(train, test, cols):
    cc = [c for c in cols if c in train.columns and c in test.columns]
    tr = train.dropna(subset=cc + ["is_overthink"]); te = test.dropna(subset=cc + ["is_overthink"])
    if tr.is_overthink.nunique() < 2 or te.is_overthink.nunique() < 2:
        return float("nan")
    sc = StandardScaler().fit(tr[cc].astype(float).values)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(sc.transform(tr[cc].astype(float).values), tr.is_overthink.astype(int).values)
    p = clf.predict_proba(sc.transform(te[cc].astype(float).values))[:, 1]
    return AC.auroc_simple(te.is_overthink.astype(int).values, p)


def transfer(pool, cols):
    """leave-one-task-family-out and leave-one-base-family-out OOD AUROC (mean)."""
    fam = []
    for f in sorted(pool.family.unique()):
        te = pool[pool.family == f]
        if te.is_overthink.sum() >= 4:
            a = ood(pool[pool.family != f], te, cols)
            if not np.isnan(a): fam.append(a)
    pool = pool.copy(); pool["base"] = pool.model.map(BASE_FAMILY)
    base = []
    for b in sorted(pool.base.dropna().unique()):
        te = pool[pool.base == b]
        if te.is_overthink.sum() >= 4:
            a = ood(pool[pool.base != b], te, cols)
            if not np.isnan(a): base.append(a)
    return (float(np.mean(fam)) if fam else float("nan"),
            float(np.mean(base)) if base else float("nan"))


def main():
    inst = pd.read_parquet(os.path.join(OUT, "p3_instances.parquet"))
    inst = inst[(inst.label != "na") & (inst.model.isin(TA))].copy()
    seeds = sorted(inst.seed.unique())
    res = {"per_seed": {}, "_note": "cheap_Pshort=P_correct(512); cheap_pred=difficulty(2048) "
           "regressed from 11 short signals (OOF). expensive_diff=P_correct(2048) [paper baseline, NOT cheap]."}
    for s in seeds:
        d = inst[inst.seed == s].copy()
        d = d.merge(cv_pred_difficulty(d), on=["seed", "model", "family", "task", "problem_id"], how="left")
        d["cheap_Pshort"] = d["P_short"]
        row = {}
        # in-dist pooled CV AUROC for each feature set
        def cv(cols):
            X, y, _, _ = AC.clean_xy(d, cols)
            return float(AC.cv_auroc(X, y, "logistic")[0]) if y.sum() >= 6 else float("nan")
        row["indist"] = {
            "signals": cv(SIG),
            "expensive_diff_2048": cv(["difficulty"]),
            "cheap_Pshort": cv(["cheap_Pshort"]),
            "cheap_pred": cv(["cheap_pred"]),
            "signals_plus_cheap_Pshort": cv(SIG + ["cheap_Pshort"]),
        }
        # incremental: signals residualized on cheap difficulty
        for ctrl_name, ctrl in [("cheap_Pshort", ("cheap_Pshort",)), ("cheap_pred", ("cheap_pred",)),
                                ("expensive_diff", ("difficulty",))]:
            Xr, yr, _, _ = AC.residualize(d, SIG, ctrl)
            row["indist"][f"signals_resid_{ctrl_name}"] = (
                float(AC.cv_auroc(Xr, yr, "logistic")[0]) if yr.sum() >= 6 else float("nan"))
        # transfer across both axes for each detector
        row["transfer"] = {}
        for name, cols in [("signals", SIG), ("expensive_diff_2048", ["difficulty"]),
                           ("cheap_Pshort", ["cheap_Pshort"]), ("cheap_pred", ["cheap_pred"])]:
            xt, xm = transfer(d, cols)
            row["transfer"][name] = {"x_task": xt, "x_model": xm}
        res["per_seed"][int(s)] = row

    # aggregate mean±std over seeds
    def agg(path):
        vals = []
        for s in seeds:
            o = res["per_seed"][int(s)]
            for k in path: o = o[k]
            if o is not None and not (isinstance(o, float) and np.isnan(o)): vals.append(o)
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4), "n": len(vals)} if vals else None
    A = {"indist": {}, "transfer": {}}
    for k in res["per_seed"][seeds[0]]["indist"]:
        A["indist"][k] = agg(["indist", k])
    for k in res["per_seed"][seeds[0]]["transfer"]:
        A["transfer"][k] = {ax: agg(["transfer", k, ax]) for ax in ["x_task", "x_model"]}
    res["aggregate"] = A
    json.dump(res, open(os.path.join(OUT, "o2_cheap_difficulty.json"), "w"), indent=2)

    def f(m): return "n/a" if m is None else f"{m['mean']:.3f}±{m['std']:.3f}"
    print("=== O2 in-dist pooled CV AUROC (overthinking) ===")
    for k, v in A["indist"].items(): print(f"  {k:<28} {f(v)}")
    print("=== O2 transfer (OOD AUROC, mean over held-out groups) ===")
    print(f"  {'detector':<22}{'x-task':>14}{'x-model':>14}")
    for k, v in A["transfer"].items():
        print(f"  {k:<22}{f(v['x_task']):>14}{f(v['x_model']):>14}")
    print("wrote out/tts/o2_cheap_difficulty.json")


if __name__ == "__main__":
    main()
