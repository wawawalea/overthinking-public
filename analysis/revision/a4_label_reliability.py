"""A4 -- Label reliability + denoised (k=24) labels. Closes T4.

THE CONFOUND (T4): k=8 -> MU quantized at 1/8, tau=0.10 = 'one net sample flip', so the
label is largely binomial noise on the dominant tasks (cross-seed Jaccard ~0.29 pooled;
0.00-0.01 on logic/counting). The showcase logic sign-flips are measured against noise.

DELIVERABLES (all show the thesis SURVIVES denoising):
  (1) per-family cross-seed Jaccard of positives + binomial noise null       [IMPLEMENTED below]
  (2) held-out-seed MU of flagged instances vs family baseline               [TODO A4.2]
  (3) per-instance Fisher exact BH-FDR on 3-seed-pooled 24v24 counts         [TODO A4.3]
  (4) rebuild the headline transfer asymmetry on the k=24 POOLED label       [TODO A4.4]
      (expected: x-task ~0.526 vs x-model ~0.792 -- survives, slightly stronger)

Output: out/tts/rev_a4_label_reliability.json
"""
import itertools
import numpy as np, pandas as pd
import _revcommon as RC
from _revcommon import SIG, SEEDS
import analysis_common as AC
from scipy.stats import binom, fisher_exact, false_discovery_control
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

K = 8          # DEFAULT samples per budget per seed (P_short/P_long are exact multiples of 1/8);
               # now threaded as a parameter so the null/Fisher reconstruction can be evaluated
               # at other budgets (k=24 pooled, k=64 top-up) without changing the K=8 results.
TAU = 0.10


def cross_seed_jaccard(df):
    """(1) Jaccard of the positive SETS across each seed pair, pooled and per family."""
    key = ["model", "task", "problem_id"]

    def jac(a, b):
        pa = set(map(tuple, a[a.is_overthink == 1][key].values.tolist()))
        pb = set(map(tuple, b[b.is_overthink == 1][key].values.tolist()))
        u = pa | pb
        return (len(pa & pb) / len(u)) if u else float("nan")

    def pooled(sub):
        js = [jac(sub[sub.seed == s1], sub[sub.seed == s2]) for s1, s2 in itertools.combinations(SEEDS, 2)]
        js = [j for j in js if not np.isnan(j)]
        return round(float(np.mean(js)), 4) if js else None

    out = {"pooled": pooled(df)}
    out["per_family"] = {fam: pooled(g) for fam, g in df.groupby("family")}
    return out


def _null_prob(p, need, k=K):
    """P(X_short - X_long >= need) under iid Binom(k,p) (equal-p null: thinking changes nothing)."""
    pmf = binom.pmf(np.arange(k + 1), k, p)
    d = np.arange(k + 1)[:, None] - np.arange(k + 1)[None, :]
    return float((pmf[:, None] * pmf[None, :])[d >= need].sum())


def binomial_null_rates(df, k=K):
    """(1b) equal-p binomial null overthink rate per family: at each instance's plug-in accuracy
    p=(P_short+P_long)/2, P(observed MU<-tau under no-effect null); avg per family vs observed rate.
    need = smallest net-correct (short-long) that exceeds tau (for k=8, 1/8=0.125>0.10 => need=1)."""
    need = int(np.floor(TAU * k)) + 1
    cache = {}

    def np_(p):
        key = round(float(p), 6)
        if key not in cache:
            cache[key] = _null_prob(key, need, k=k)
        return cache[key]

    rows = {}
    for fam, g in df.groupby("family"):
        p = ((g.P_short + g.P_long) / 2).clip(0, 1).values
        null = np.array([np_(pi) for pi in p])
        rows[fam] = {"observed_rate": round(float(g.is_overthink.mean()), 4),
                     "binomial_null_rate": round(float(null.mean()), 4), "n": int(len(g))}
    return rows


def heldout_mu_of_flagged(df):
    """(2) instances flagged overthink in one seed: their MU measured on the OTHER seeds, vs the
    family baseline MU. Genuinely negative held-out MU => the label captures real signal, not noise."""
    key = ["model", "task", "problem_id"]
    rows = {}
    for fam, g in df.groupby("family"):
        held = []
        for s_flag in SEEDS:
            pos = g[(g.seed == s_flag) & (g.is_overthink == 1)][key]
            if len(pos):
                held.extend(g[g.seed != s_flag].merge(pos, on=key, how="inner").MU.values)
        rows[fam] = {"heldout_mu_flagged": round(float(np.mean(held)), 4) if held else None,
                     "baseline_mu": round(float(g.MU.mean()), 4), "n_flagged_obs": len(held)}
    return rows


def fisher_bh_fdr(df, alpha=0.05, k=K):
    """(3) per-instance one-sided Fisher exact on 3-seed-pooled (3k)-vs-(3k) correct counts
    (short>long), BH-FDR across all instances; count significant per family."""
    key = ["model", "task", "family", "problem_id"]
    g = df.copy()
    g["cs"] = np.rint(g.P_short * k).astype(int)
    g["cl"] = np.rint(g.P_long * k).astype(int)
    agg = g.groupby(key, as_index=False).agg(cs=("cs", "sum"), cl=("cl", "sum"), ns=("seed", "count"))
    agg = agg[agg.ns == len(SEEDS)].copy()          # instances present in all 3 seeds
    tot = len(SEEDS) * k                             # 3k samples per budget
    pvals = np.array([fisher_exact([[cs, tot - cs], [cl, tot - cl]], alternative="greater")[1]
                      for cs, cl in zip(agg.cs.values, agg.cl.values)])
    rej = false_discovery_control(pvals, method="bh") < alpha
    agg = agg.assign(sig=rej)
    per_fam = {fam: int(sub.sig.sum()) for fam, sub in agg.groupby("family")}
    return {"n_instances_tested": int(len(agg)), "n_sig_total": int(rej.sum()),
            "samples_per_budget": tot, "per_family_sig": per_fam}


def _ood(train, test):
    cc = [c for c in SIG if c in train.columns and c in test.columns]
    tr = train.dropna(subset=cc + ["is_overthink"]); te = test.dropna(subset=cc + ["is_overthink"])
    if tr.is_overthink.nunique() < 2 or te.is_overthink.nunique() < 2:
        return float("nan")
    sc = StandardScaler().fit(tr[cc].astype(float).values)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(sc.transform(tr[cc].astype(float).values), tr.is_overthink.astype(int).values)
    p = clf.predict_proba(sc.transform(te[cc].astype(float).values))[:, 1]
    return AC.auroc_simple(te.is_overthink.astype(int).values, p)


def transfer_on_pooled_label(pooled):
    """(4) rebuild the headline transfer asymmetry on the k=24 pooled label + pooled signals."""
    xt = {}
    for fam in sorted(pooled.family.unique()):
        te = pooled[pooled.family == fam]
        if te.is_overthink.sum() >= 4:
            a = _ood(pooled[pooled.family != fam], te)
            if not np.isnan(a):
                xt[fam] = round(float(a), 4)
    xm = {}
    for bf in sorted(pooled.base_family.unique()):
        te = pooled[pooled.base_family == bf]
        if te.is_overthink.sum() >= 4:
            a = _ood(pooled[pooled.base_family != bf], te)
            if not np.isnan(a):
                xm[bf] = round(float(a), 4)
    return {"x_task_per_family": xt, "x_task_mean": round(float(np.mean(list(xt.values()))), 4),
            "x_model_per_base": xm, "x_model_mean": round(float(np.mean(list(xm.values()))), 4)}


def main():
    df = RC.load_instances()
    pooled = RC.pool_over_seeds(df, value_cols=["P_short", "P_long", "difficulty"] + SIG)
    out = {"cross_seed_jaccard": cross_seed_jaccard(df),
           "pooled_label_positives": int(pooled.is_overthink.sum()),
           "binomial_null_rates": binomial_null_rates(df),
           "heldout_mu_of_flagged": heldout_mu_of_flagged(df),
           "fisher_bh_fdr": fisher_bh_fdr(df),
           "transfer_on_pooled_label": transfer_on_pooled_label(pooled)}
    RC.write_json("a4_label_reliability", out)
    print("cross-seed Jaccard pooled:", out["cross_seed_jaccard"]["pooled"])
    print("k=24 pooled-label positives:", out["pooled_label_positives"])
    print("\n(1b) equal-p binomial null vs observed rate:")
    for f, r in sorted(out["binomial_null_rates"].items(), key=lambda kv: -kv[1]["observed_rate"]):
        print(f"  {f:<14} obs {r['observed_rate']:.3f}  null {r['binomial_null_rate']:.3f}")
    print("\n(2) held-out-seed MU of flagged vs baseline:")
    for f, r in sorted(out["heldout_mu_of_flagged"].items()):
        print(f"  {f:<14} flagged {r['heldout_mu_flagged']}  baseline {r['baseline_mu']}")
    fb = out["fisher_bh_fdr"]
    print(f"\n(3) Fisher BH-FDR (24v24): {fb['n_sig_total']} sig / {fb['n_instances_tested']} tested; "
          f"per-family {fb['per_family_sig']}")
    t = out["transfer_on_pooled_label"]
    print(f"\n(4) transfer on k=24 label: x-task {t['x_task_mean']} vs x-model {t['x_model_mean']}")


if __name__ == "__main__":
    main()
