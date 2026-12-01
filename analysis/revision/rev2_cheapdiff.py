"""R5 -- §4.4 cheap-difficulty defense under the DENOISED (k24-strict) label.

The paper's §4.4 (sec:cause) is computed under the per-seed k8 label (analysis/
o2_cheap_difficulty.py). R5 reruns the same comparisons on the pooled k24-strict frame
(one row per instance, is_overthink = label_k24(strict=True)) so the two bullet
conclusions can be verified under denoising:

  Bullet 1 -- "Cheap difficulty is weak and itself task-locked."
     cheap proxies (P512, cheap_pred) lose the EXPENSIVE P2048's cross-task transfer.
     direction: x_task(cheap) < x_task(expensive_diff_2048).
  Bullet 2 -- "Behavioral signals are not redundant with cheap difficulty."
     residualizing the 11 signals on cheap difficulty stays strong.
     direction: signals_resid_cheap_Pshort >> cheap_Pshort (in-dist).

Pooled frame has no seed -> single run with 5-fold CV (the k8 path averaged over 3
per-seed runs). Writes out/tts/rev2_cheapdiff_k24.json and prints the k8-vs-k24
comparison + a PASS/STOP verdict on both bullets.
"""
import json, os
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

import _revcommon as RC
from _revcommon import SIG
import analysis_common as AC
import labels as L

OUT = "out/tts"
BASE_FAMILY = RC.BASE_FAMILY


def build_k24_frame():
    df = RC.load_instances()
    k24 = L.label_k24(df, strict=True,
                      keys=["model", "task", "family", "base_family", "recipe", "problem_id"])
    return k24


def add_cheap_pred(d):
    """OOF prediction of difficulty(2048) from the 11 short signals (a cheap, label-free
    difficulty proxy using only short-prefix info). Pooled 5-fold (no seed to leave out)."""
    sub = d.dropna(subset=SIG + ["difficulty"]).copy()
    X = sub[SIG].astype(float).values
    y = sub["difficulty"].astype(float).values
    oof = np.full(len(sub), np.nan)
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in kf.split(X):
        sc = StandardScaler().fit(X[tr])
        lr = LinearRegression().fit(sc.transform(X[tr]), y[tr])
        oof[te] = lr.predict(sc.transform(X[te]))
    sub = sub.copy(); sub["cheap_pred"] = oof
    return d.merge(sub[["model", "family", "task", "problem_id", "cheap_pred"]],
                   on=["model", "family", "task", "problem_id"], how="left")


def ood(train, test, cols):
    cc = [c for c in cols if c in train.columns and c in test.columns]
    tr = train.dropna(subset=cc + ["is_overthink"]); te = test.dropna(subset=cc + ["is_overthink"])
    if tr.is_overthink.nunique() < 2 or te.is_overthink.nunique() < 2:
        return float("nan")
    from sklearn.linear_model import LogisticRegression
    sc = StandardScaler().fit(tr[cc].astype(float).values)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(sc.transform(tr[cc].astype(float).values), tr.is_overthink.astype(int).values)
    p = clf.predict_proba(sc.transform(te[cc].astype(float).values))[:, 1]
    return AC.auroc_simple(te.is_overthink.astype(int).values, p)


def transfer(pool, cols, min_test_pos=4):
    """leave-one-task-family-out and leave-one-base-family-out OOD AUROC (mean)."""
    fam = []
    for f in sorted(pool.family.unique()):
        te = pool[pool.family == f]
        if te.is_overthink.sum() >= min_test_pos:
            a = ood(pool[pool.family != f], te, cols)
            if not np.isnan(a): fam.append(a)
    pool = pool.copy(); pool["base"] = pool.model.map(BASE_FAMILY)
    base = []
    for b in sorted(pool.base.dropna().unique()):
        te = pool[pool.base == b]
        if te.is_overthink.sum() >= min_test_pos:
            a = ood(pool[pool.base != b], te, cols)
            if not np.isnan(a): base.append(a)
    return (round(float(np.mean(fam)), 4) if fam else None,
            round(float(np.mean(base)), 4) if base else None,
            len(fam), len(base))


def cv(d, cols):
    X, y, _, _ = AC.clean_xy(d, cols)
    return round(float(AC.cv_auroc(X, y, "logistic")[0]), 4) if y.sum() >= 6 else None


def main():
    d = build_k24_frame()
    d["cheap_Pshort"] = d["P_short"]
    d = add_cheap_pred(d)
    n_pos = int(d.is_overthink.sum())

    indist = {
        "signals": cv(d, SIG),
        "expensive_diff_2048": cv(d, ["difficulty"]),
        "cheap_Pshort": cv(d, ["cheap_Pshort"]),
        "cheap_pred": cv(d, ["cheap_pred"]),
        "signals_plus_cheap_Pshort": cv(d, SIG + ["cheap_Pshort"]),
    }
    for name, ctrl in [("cheap_Pshort", ("cheap_Pshort",)), ("cheap_pred", ("cheap_pred",)),
                       ("expensive_diff", ("difficulty",))]:
        Xr, yr, _, _ = AC.residualize(d, SIG, ctrl)
        indist[f"signals_resid_{name}"] = (round(float(AC.cv_auroc(Xr, yr, "logistic")[0]), 4)
                                           if yr.sum() >= 6 else None)

    tr = {}
    for name, cols in [("signals", SIG), ("expensive_diff_2048", ["difficulty"]),
                       ("cheap_Pshort", ["cheap_Pshort"]), ("cheap_pred", ["cheap_pred"])]:
        xt, xm, nt, nm = transfer(d, cols)
        tr[name] = {"x_task": xt, "x_model": xm, "n_task_folds": nt, "n_base_folds": nm}

    # ---- bullet-direction checks vs the k8 baseline ----
    k8 = json.load(open(os.path.join(OUT, "o2_cheap_difficulty.json")))["aggregate"]

    def g(o, *ks):
        for k in ks: o = o[k] if o is not None else None
        return (o or {}).get("mean") if isinstance(o, dict) and "mean" in (o or {}) else o

    # Bullet 1: cheap proxies transfer worse across tasks than expensive P2048.
    b1_exp = tr["expensive_diff_2048"]["x_task"]
    b1_p512 = tr["cheap_Pshort"]["x_task"]
    b1_pred = tr["cheap_pred"]["x_task"]
    b1_ok = (b1_exp is not None and b1_p512 is not None and b1_pred is not None
             and b1_p512 < b1_exp and b1_pred < b1_exp)
    # Bullet 2: residualized signals stay well above cheap-difficulty-alone.
    b2_resid = indist["signals_resid_cheap_Pshort"]
    b2_cheap = indist["cheap_Pshort"]
    b2_union = indist["signals_plus_cheap_Pshort"]
    b2_ok = (b2_resid is not None and b2_cheap is not None
             and b2_resid > b2_cheap and (b2_union or 0) >= (indist["signals"] or 0) - 0.02)

    verdict = {
        "bullet1_cheap_difficulty_task_locked": {
            "x_task_expensive_P2048": b1_exp, "x_task_cheap_P512": b1_p512,
            "x_task_cheap_pred": b1_pred, "direction_holds": bool(b1_ok),
            "k8_ref": {"exp": g(k8, "transfer", "expensive_diff_2048", "x_task"),
                       "p512": g(k8, "transfer", "cheap_Pshort", "x_task"),
                       "pred": g(k8, "transfer", "cheap_pred", "x_task")}},
        "bullet2_signals_not_redundant": {
            "signals_resid_cheap_Pshort": b2_resid, "cheap_Pshort_alone": b2_cheap,
            "union": b2_union, "signals_alone": indist["signals"],
            "direction_holds": bool(b2_ok),
            "k8_ref": {"resid": k8["indist"]["signals_resid_cheap_Pshort"]["mean"],
                       "cheap": k8["indist"]["cheap_Pshort"]["mean"],
                       "union": k8["indist"]["signals_plus_cheap_Pshort"]["mean"]}},
        "both_bullets_hold": bool(b1_ok and b2_ok),
    }

    res = {"label": "k24_strict", "n_rows": int(len(d)), "n_positive": n_pos,
           "indist": indist, "transfer": tr, "verdict": verdict,
           "_note": "R5: §4.4 cheap-difficulty defense under the denoised (k24-strict) label. "
                    "Pooled single run (no seed); k8 baseline from o2_cheap_difficulty.json."}
    json.dump(res, open(os.path.join(OUT, "rev2_cheapdiff_k24.json"), "w"), indent=2)

    print(f"=== R5 cheap-difficulty under k24-strict (n_pos={n_pos}) ===")
    print("-- in-dist pooled CV AUROC (k24  |  k8 ref) --")
    kmap = {"signals": "signals", "expensive_diff_2048": "expensive_diff_2048",
            "cheap_Pshort": "cheap_Pshort", "cheap_pred": "cheap_pred",
            "signals_plus_cheap_Pshort": "signals_plus_cheap_Pshort",
            "signals_resid_cheap_Pshort": "signals_resid_cheap_Pshort",
            "signals_resid_cheap_pred": "signals_resid_cheap_pred",
            "signals_resid_expensive_diff": "signals_resid_expensive_diff"}
    for k, v in indist.items():
        kref = k8["indist"].get(kmap.get(k, ""), {})
        print(f"  {k:<30} {str(v):>7}  |  {kref.get('mean') if kref else 'n/a'}")
    print("-- transfer OOD AUROC (k24) --")
    print(f"  {'detector':<22}{'x-task':>9}{'x-model':>9}  (folds t/b)")
    for k, v in tr.items():
        print(f"  {k:<22}{str(v['x_task']):>9}{str(v['x_model']):>9}  ({v['n_task_folds']}/{v['n_base_folds']})")
    print("-- VERDICT --")
    print(f"  bullet1 (cheap diff task-locked): {'HOLDS' if b1_ok else 'FLIPPED'} "
          f"(P512 {b1_p512} , pred {b1_pred}  vs expensive {b1_exp})")
    print(f"  bullet2 (signals not redundant):  {'HOLDS' if b2_ok else 'FLIPPED'} "
          f"(resid {b2_resid} vs cheap {b2_cheap}; union {b2_union})")
    print(f"  BOTH BULLETS HOLD: {b1_ok and b2_ok}  "
          f"({'proceed to appendix table' if b1_ok and b2_ok else 'STOP + FLAG'})")
    print("wrote out/tts/rev2_cheapdiff_k24.json")


if __name__ == "__main__":
    main()
