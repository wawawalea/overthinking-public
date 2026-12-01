"""Phase 3 analysis (all tracks, per-seed -> mean +/- std). Reads p3_instances.parquet.

Emits out/tts/p3_results.json and prints headline tables. Robust to whichever
models/seeds/families have landed (computes on what's present).

Tracks:
  A  per-instance overthinking predictor (logistic + GBT), difficulty control,
     cross-FAMILY transfer (leave-one-family-out), cross-BASE-FAMILY transfer
     (leave-one-base-family-out over {Qwen,Llama,Phi}) + within-Qwen recipe transfer.
  B  small-model curve -> 32B overthink.
  C  error detection (disagreement / confidence / self-consistency / fusion).
  5  specialty (best method per family) vs anti-specialty (worst) vs global predictor.
"""
import json
import os
import numpy as np
import pandas as pd

import analysis_common as AC

OUT = "out/tts"
SIG = AC.SIGNAL_COLS

BASE_FAMILY = {
    "1.5B": "Qwen", "7B": "Qwen", "14B": "Qwen", "32B": "Qwen", "QwQ-32B": "Qwen",
    "Llama-8B": "Llama", "Llama-70B": "Llama", "Phi4-14B": "Phi", "OLMo-7B": "OLMo",
}
RECIPE = {
    "1.5B": "distill", "7B": "distill", "14B": "distill", "32B": "distill",
    "Llama-8B": "distill", "Llama-70B": "distill",
    "QwQ-32B": "RL", "Phi4-14B": "RL", "OLMo-7B": "RL",
}
# full-budget Track-A models (have short signals + MU); used for the predictor/transfer
TRACK_A_MODELS = ["7B", "14B", "Llama-8B", "Phi4-14B", "QwQ-32B", "OLMo-7B"]


def _ms(vals):
    """mean +/- std over seeds, dropping nan."""
    v = [x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return None
    return {"mean": round(float(np.mean(v)), 4),
            "std": round(float(np.std(v)), 4), "n_seeds": len(v), "per_seed": [round(float(x), 4) for x in v]}


def _logit_ood(train, test, cols):
    """Train logistic on train, return AUROC on test (held-out)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    cc = [c for c in cols if c in train.columns and c in test.columns]
    tr = train.dropna(subset=cc + ["is_overthink"])
    te = test.dropna(subset=cc + ["is_overthink"])
    if tr.is_overthink.nunique() < 2 or te.is_overthink.nunique() < 2:
        return float("nan")
    sc = StandardScaler().fit(tr[cc].astype(float).values)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(sc.transform(tr[cc].astype(float).values), tr.is_overthink.astype(int).values)
    p = clf.predict_proba(sc.transform(te[cc].astype(float).values))[:, 1]
    return AC.auroc_simple(te.is_overthink.astype(int).values, p)


# ---------------- Track A ----------------

def track_a(inst_seed):
    """All Track-A metrics for ONE seed's instances."""
    d = inst_seed[(inst_seed.label != "na")].copy()
    res = {}
    # A3 predictor per model + pooled
    res["predictor"] = {}
    for m in TRACK_A_MODELS + ["pooled"]:
        sub = d[d.model.isin(TRACK_A_MODELS)] if m == "pooled" else d[d.model == m]
        if len(sub) == 0:
            continue
        X, y, cols, _ = AC.clean_xy(sub, SIG)
        if len(np.unique(y)) < 2 or y.sum() < 6:
            res["predictor"][m] = dict(n=int(len(sub)), overthink=int(sub.is_overthink.sum()),
                                       logistic=None, gbt=None)
            continue
        lo, _ = AC.cv_auroc(X, y, "logistic")
        gb, _ = AC.cv_auroc(X, y, "gbt")
        res["predictor"][m] = dict(n=int(len(sub)), overthink=int(sub.is_overthink.sum()),
                                   logistic=round(lo, 4), gbt=round(gb, 4))
    # A4 difficulty control (pooled over Track-A models)
    pool = d[d.model.isin(TRACK_A_MODELS)]
    X, y, cols, _ = AC.clean_xy(pool, SIG)
    sig_auc = AC.cv_auroc(X, y, "logistic")[0] if y.sum() >= 6 else float("nan")
    Xd, yd, _, _ = AC.clean_xy(pool, ["difficulty"])
    diff_auc = AC.cv_auroc(Xd, yd, "logistic")[0] if yd.sum() >= 6 else float("nan")
    Xr, yr, _, _ = AC.residualize(pool, SIG, ("difficulty",))
    resid_auc = AC.cv_auroc(Xr, yr, "logistic")[0] if yr.sum() >= 6 else float("nan")
    res["difficulty_control"] = dict(signals=round(sig_auc, 4), difficulty=round(diff_auc, 4),
                                     residualized=round(resid_auc, 4))
    # A5a cross-FAMILY transfer (leave-one-family-out), pooled over Track-A models
    fams = sorted(pool.family.unique())
    fam_ood = {}
    for f in fams:
        tr = pool[pool.family != f]; te = pool[pool.family == f]
        npos = int(te.is_overthink.sum())
        auc = _logit_ood(tr, te, SIG) if npos >= 4 else float("nan")
        fam_ood[f] = dict(n=int(len(te)), overthink=npos, ood=(None if np.isnan(auc) else round(auc, 4)))
    valid = [v["ood"] for v in fam_ood.values() if v["ood"] is not None]
    res["family_transfer"] = dict(per_family=fam_ood,
                                  ood_mean=(round(float(np.mean(valid)), 4) if valid else None))
    # A5b cross-BASE-FAMILY transfer (leave-one-base-family-out)
    pool = pool.copy()
    pool["base"] = pool.model.map(BASE_FAMILY)
    bases = sorted(pool.base.dropna().unique())
    base_ood = {}
    for b in bases:
        tr = pool[pool.base != b]; te = pool[pool.base == b]
        npos = int(te.is_overthink.sum())
        auc = _logit_ood(tr, te, SIG) if npos >= 4 else float("nan")
        base_ood[b] = dict(models=sorted(te.model.unique().tolist()), n=int(len(te)),
                           overthink=npos, ood=(None if np.isnan(auc) else round(auc, 4)))
    res["base_family_transfer"] = base_ood
    # recipe transfer within Qwen (distill -> RL and back)
    q = pool[pool.base == "Qwen"].copy()
    q["recipe"] = q.model.map(RECIPE)
    rec = {}
    for held in ["distill", "RL"]:
        tr = q[q.recipe != held]; te = q[q.recipe == held]
        npos = int(te.is_overthink.sum())
        auc = _logit_ood(tr, te, SIG) if npos >= 4 else float("nan")
        rec[f"held_out_{held}"] = dict(models=sorted(te.model.unique().tolist()),
                                       overthink=npos, ood=(None if np.isnan(auc) else round(auc, 4)))
    res["recipe_transfer_qwen"] = rec
    return res


# ---------------- Track B ----------------

def track_b(inst_seed):
    # 32B runs SUBSET budgets {0,512,2048,8192} (no 4096) -> define its MU from
    # 8192 (long) vs 512 (short); the instance-level MU column (4096-512) is NaN for it.
    d = inst_seed
    if "P_correct_b8192" not in d.columns or "P_correct_b512" not in d.columns:
        return None
    large = d[d.model == "32B"][["family", "task", "problem_id",
                                 "P_correct_b8192", "P_correct_b512", "P_correct_b2048"]].copy()
    large = large.dropna(subset=["P_correct_b8192", "P_correct_b512"])
    if len(large) == 0:
        return None
    large["MU_large"] = large.P_correct_b8192 - large.P_correct_b512
    large["diff_large"] = large.P_correct_b2048
    large["ot_large"] = (large.MU_large < -0.10).astype(int)
    out = {}
    for sm in ["1.5B", "7B", "14B"]:
        s = inst_seed[(inst_seed.model == sm)][["family", "task", "problem_id"] + SIG + ["difficulty", "MU"]]
        m = large.merge(s, on=["family", "task", "problem_id"], how="inner")
        if m.ot_large.nunique() < 2 or m.ot_large.sum() < 6:
            out[sm] = None
            continue
        X = m[[c for c in SIG if c in m.columns]].astype(float)
        ok = X.notna().all(axis=1)
        auc, _ = AC.cv_auroc(X[ok].values, m.ot_large[ok].values, "logistic")
        out[sm] = dict(n=int(ok.sum()), overthink_large=int(m.ot_large[ok].sum()), auroc=round(auc, 4))
    return out


# ---------------- Track C ----------------

def track_c(inst_seed):
    out = {}
    for m in ["7B", "14B", "Llama-8B"]:
        d = inst_seed[(inst_seed.model == m)].dropna(subset=["P_correct_greedy_long"]).copy()
        if len(d) == 0:
            continue
        d["err"] = (d.P_correct_greedy_long < 0.5).astype(int)
        if d.err.nunique() < 2:
            continue
        y = d.err.values
        row = {}
        # cross-budget greedy-answer disagreement (512 vs 4096) — the Phase-2 definition
        if "disagree_sl" in d.columns and d.disagree_sl.notna().any():
            dd = d.dropna(subset=["disagree_sl"])
            row["disagreement"] = round(AC.auroc_simple(dd.err.values, dd.disagree_sl.values), 4)
        for name, col, sign in [("conf_long", "conf_long", -1), ("conf_short", "conf_short", -1),
                                ("sc_entropy_long", "sc_entropy_long", 1), ("agreement_long", "agreement_long", -1)]:
            if col in d:
                row[name] = round(AC.auroc_simple(y, sign * d[col].values), 4)
        # fusion: logistic over available signals
        feats = [c for c in ["conf_long", "conf_short", "sc_entropy_long", "agreement_long"] if c in d]
        dd = d.dropna(subset=feats)
        if len(dd) > 20 and dd.err.nunique() == 2:
            auc, _ = AC.cv_auroc(dd[feats].astype(float).values, dd.err.values, "logistic")
            row["combined"] = round(auc, 4)
        row["n"], row["errors"] = int(len(d)), int(d.err.sum())
        out[m] = row
    return out


# ---------------- Task 5: specialty / anti-specialty ----------------

def family_aware(inst_all):
    """Pooled over Track-A models + ALL seeds (max positives). Per family, compute
    CV AUROC of each single-signal method; specialty=best, anti=worst. Compare to a
    single GLOBAL predictor (all signals, pooled across families)."""
    d = inst_all[(inst_all.label != "na") & (inst_all.model.isin(TRACK_A_MODELS))].copy()
    fams = sorted(d.family.unique())
    methods = list(SIG) + ["difficulty"]
    grid = {}
    for f in fams:
        sub = d[d.family == f]
        grid[f] = {}
        for mth in methods:
            cc = [mth]
            dd = sub.dropna(subset=cc + ["is_overthink"])
            y = dd.is_overthink.astype(int).values
            if y.sum() < 6 or (len(y) - y.sum()) < 6:
                grid[f][mth] = None
                continue
            auc, _ = AC.cv_auroc(dd[cc].astype(float).values, y, "logistic")
            grid[f][mth] = None if np.isnan(auc) else round(auc, 4)
    # global predictor: pooled all-signal logistic, per-family OOF then read AUROC per family
    Xg, yg, cols, subg = AC.clean_xy(d, SIG)
    _, oof = AC.cv_auroc(Xg, yg, "logistic")
    subg = subg.copy(); subg["_oof"] = oof
    glob = {}
    for f in fams:
        gg = subg[subg.family == f]
        glob[f] = round(AC.auroc_simple(gg.is_overthink.values, gg._oof.values), 4) if gg.is_overthink.nunique() == 2 else None
    # specialty / anti per family + pooled (weighted by family n positives)
    spec, anti, npos = {}, {}, {}
    for f in fams:
        vals = {k: v for k, v in grid[f].items() if v is not None}
        npos[f] = int(d[d.family == f].is_overthink.sum())
        spec[f] = (max(vals, key=vals.get), max(vals.values())) if vals else (None, None)
        anti[f] = (min(vals, key=vals.get), min(vals.values())) if vals else (None, None)
    wfams = [f for f in fams if spec[f][1] is not None and glob.get(f) is not None]
    w = np.array([npos[f] for f in wfams], dtype=float)
    pooled = None
    if len(wfams):
        pooled = dict(
            specialty=round(float(np.average([spec[f][1] for f in wfams], weights=w)), 4),
            anti_specialty=round(float(np.average([anti[f][1] for f in wfams], weights=w)), 4),
            global_pred=round(float(np.average([glob[f] for f in wfams], weights=w)), 4),
        )
    return dict(families=fams, n_overthink=npos,
                best_method_per_family={f: dict(method=spec[f][0], auroc=spec[f][1]) for f in fams},
                worst_method_per_family={f: dict(method=anti[f][0], auroc=anti[f][1]) for f in fams},
                global_per_family=glob, pooled=pooled)


def main():
    inst = pd.read_parquet(os.path.join(OUT, "p3_instances.parquet"))
    seeds = sorted(inst.seed.unique())
    print(f"seeds present: {seeds}; models: {sorted(inst.model.unique())}; "
          f"families: {sorted(inst.family.unique())}")

    per_seed = {int(s): {} for s in seeds}
    for s in seeds:
        isd = inst[inst.seed == s]
        per_seed[int(s)]["track_a"] = track_a(isd)
        per_seed[int(s)]["track_b"] = track_b(isd)
        per_seed[int(s)]["track_c"] = track_c(isd)

    # A seed counts toward mean±std only when its core Track-A models have landed
    # (>=20 overthink positives each for the 4 headline models). Partial seeds stay
    # in per_seed but are excluded from the aggregate so they don't pollute it.
    HEADLINE = ["7B", "14B", "Llama-8B", "QwQ-32B"]
    vv = inst[inst.label != "na"]
    complete = []
    for s in seeds:
        cnt = vv[vv.seed == s].groupby("model").is_overthink.sum()
        if all(cnt.get(m, 0) >= 20 for m in HEADLINE):
            complete.append(int(s))
    if not complete:
        complete = [int(seeds[0])]
    print(f"complete seeds (used for mean±std): {complete}")
    agg_seeds = complete

    # ---- aggregate mean +/- std over seeds ----
    agg = {}
    # predictor per model
    agg["predictor"] = {}
    for m in TRACK_A_MODELS + ["pooled"]:
        agg["predictor"][m] = {
            "logistic": _ms([per_seed[s]["track_a"]["predictor"].get(m, {}).get("logistic") for s in agg_seeds]),
            "gbt": _ms([per_seed[s]["track_a"]["predictor"].get(m, {}).get("gbt") for s in agg_seeds]),
        }
    agg["difficulty_control"] = {
        k: _ms([per_seed[s]["track_a"]["difficulty_control"][k] for s in agg_seeds])
        for k in ["signals", "difficulty", "residualized"]}
    # family transfer ood mean
    agg["family_transfer_ood_mean"] = _ms([per_seed[s]["track_a"]["family_transfer"]["ood_mean"] for s in agg_seeds])
    # base-family transfer per base
    allbases = sorted({b for s in agg_seeds for b in per_seed[s]["track_a"]["base_family_transfer"]})
    agg["base_family_transfer"] = {
        b: _ms([per_seed[s]["track_a"]["base_family_transfer"].get(b, {}).get("ood") for s in agg_seeds])
        for b in allbases}
    agg["recipe_transfer_qwen"] = {
        h: _ms([per_seed[s]["track_a"]["recipe_transfer_qwen"].get(h, {}).get("ood") for s in agg_seeds])
        for h in ["held_out_distill", "held_out_RL"]}
    # track B
    agg["track_b"] = {sm: _ms([((per_seed[s]["track_b"] or {}).get(sm) or {}).get("auroc") for s in agg_seeds])
                      for sm in ["1.5B", "7B", "14B"]}
    # track C
    cmodels = sorted({m for s in agg_seeds for m in (per_seed[s]["track_c"] or {})})
    agg["track_c"] = {}
    for m in cmodels:
        keys = set()
        for s in agg_seeds:
            keys |= set((per_seed[s]["track_c"] or {}).get(m, {}).keys())
        keys -= {"n", "errors"}
        agg["track_c"][m] = {k: _ms([(per_seed[s]["track_c"] or {}).get(m, {}).get(k) for s in agg_seeds]) for k in sorted(keys)}

    task5 = family_aware(inst)

    out = dict(seeds=[int(s) for s in seeds], models=sorted(inst.model.unique().tolist()),
               families=sorted(inst.family.unique().tolist()),
               per_seed=per_seed, aggregate=agg, task5_family_aware=task5)

    def _jd(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"not serializable: {type(o)}")
    json.dump(out, open(os.path.join(OUT, "p3_results.json"), "w"), indent=2, default=_jd)
    print("wrote out/tts/p3_results.json")

    # ---- headline print ----
    def fmt(ms):
        return "n/a" if ms is None else f"{ms['mean']:.3f}±{ms['std']:.3f}(n={ms['n_seeds']})"
    print("\n=== Track A predictor (logistic, mean±std over seeds) ===")
    for m in TRACK_A_MODELS + ["pooled"]:
        print(f"  {m:<10} {fmt(agg['predictor'][m]['logistic'])}")
    print("=== Difficulty control ===")
    for k in ["signals", "difficulty", "residualized"]:
        print(f"  {k:<14} {fmt(agg['difficulty_control'][k])}")
    print("=== Cross-family transfer OOD mean:", fmt(agg["family_transfer_ood_mean"]))
    print("=== Cross-BASE-family transfer (leave-one-base-out) ===")
    for b in allbases:
        print(f"  hold out {b:<6} {fmt(agg['base_family_transfer'][b])}")
    print("=== Recipe transfer (within Qwen) ===")
    for h in ["held_out_distill", "held_out_RL"]:
        print(f"  {h:<18} {fmt(agg['recipe_transfer_qwen'][h])}")
    print("=== Track B (small->32B) ===")
    for sm in ["1.5B", "7B", "14B"]:
        print(f"  {sm:<6} {fmt(agg['track_b'][sm])}")
    print("=== Track C ===")
    for m in cmodels:
        print(f"  {m}: " + ", ".join(f"{k}={fmt(v)}" for k, v in agg["track_c"][m].items()))
    print("=== Task 5 family-aware (pooled) ===", task5["pooled"])


if __name__ == "__main__":
    main()
