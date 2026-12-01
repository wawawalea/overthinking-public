"""A6 -- Defensible variance decomposition + re-commit the missing Fig-1 script. Closes ANOVA nit.

WHY: the 65/10 split uses marginal SS on an unbalanced grid after an UNDISCLOSED >=20-positive
cell filter, no interaction, no CI; and p3_signature_variance.json's producing script is ABSENT
from the repo (commit 70aadb3 added only JSON+PNG) -- a reproducibility hole in the flagship figure.

DELIVERABLES:
  (1) type-II (partial) SS decomposition of the 11-signal signature over (model,task) cells
      (expected task 0.61-0.63 vs model 0.08-0.10 -- barely moves from marginal)
  (2) minpos sensitivity sweep {1,3,5,10,20} -> show task-share 0.55-0.63, model ~0.10 throughout
  (3) cell-level bootstrap CI (expected task [0.53,0.83], model [0.14,0.43]; P(task<=model)=0)
  (4) THIS script IS the re-committed Fig-1 generator: regenerate out/tts/rev_signature_variance.json
      with n_cells + filter disclosed, so figure and text share one provenance.

Signature per (model,task) cell = vector of 11 univariate signal AUROCs (the same object the
paper decomposes). Output: out/tts/rev_a6_variance_decomp.json
"""
import itertools
import numpy as np, pandas as pd
import _revcommon as RC
from _revcommon import SIG
import analysis_common as AC


def cell_signatures(df, minpos=20):
    """Per (model, task-family) cell with >=minpos positives: the 11-dim vector of univariate signal
    AUROCs (the same descriptive object the paper decomposes). DataFrame indexed by (model, family)."""
    rows, idx = [], []
    for (m, fam), g in df.groupby(["model", "family"]):
        if g.is_overthink.sum() < minpos or g.is_overthink.nunique() < 2:
            continue
        v, ok = [], True
        for s in SIG:
            ss = g.dropna(subset=[s, "is_overthink"])
            if ss.is_overthink.nunique() < 2:
                ok = False; break
            v.append(AC.auroc_simple(ss.is_overthink.values, ss[s].values))
        if ok:
            rows.append(v); idx.append((m, fam))
    sig = pd.DataFrame(rows, columns=SIG,
                       index=pd.MultiIndex.from_tuples(idx, names=["model", "family"]))
    return sig


def signature_correlations(sig_df):
    """Mean signature correlation: same task/diff model (within-task) vs same model/diff task."""
    models = sig_df.index.get_level_values("model")
    fams = sig_df.index.get_level_values("family")
    wt, wm = [], []
    for fam in fams.unique():
        cells = [i for i in sig_df.index if i[1] == fam]
        for a, b in itertools.combinations(cells, 2):
            wt.append(np.corrcoef(sig_df.loc[a], sig_df.loc[b])[0, 1])
    for m in models.unique():
        cells = [i for i in sig_df.index if i[0] == m]
        for a, b in itertools.combinations(cells, 2):
            wm.append(np.corrcoef(sig_df.loc[a], sig_df.loc[b])[0, 1])
    return round(float(np.nanmean(wt)), 4), round(float(np.nanmean(wm)), 4)


def _ssr(y, *factors):
    """Residual SS of additive OLS y ~ 1 + dummy(factors) via lstsq."""
    n = len(y); cols = [np.ones((n, 1))]
    for f in factors:
        d = pd.get_dummies(pd.Series(list(f)), drop_first=True).values.astype(float)
        if d.shape[1]:
            cols.append(d)
    X = np.hstack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(((y - X @ beta) ** 2).sum())


def variance_shares(sig_df):
    """Marginal AND type-II SS shares for task vs model, pooled over the 11 signal dims.
    marginal(A) = (SST - SSR(A alone))/SST ; type-II(A) = (SSR(other) - SSR(full))/SST."""
    fam = sig_df.index.get_level_values("family").values
    mod = sig_df.index.get_level_values("model").values
    sst = ss_t_marg = ss_m_marg = ss_t_t2 = ss_m_t2 = 0.0
    for s in SIG:
        y = sig_df[s].values
        yt = float(((y - y.mean()) ** 2).sum())
        ssr_f, ssr_m, ssr_full = _ssr(y, fam), _ssr(y, mod), _ssr(y, fam, mod)
        sst += yt
        ss_t_marg += yt - ssr_f; ss_m_marg += yt - ssr_m
        ss_t_t2 += ssr_m - ssr_full; ss_m_t2 += ssr_f - ssr_full
    return {"marginal": {"task": round(ss_t_marg / sst, 4), "model": round(ss_m_marg / sst, 4)},
            "type2": {"task": round(ss_t_t2 / sst, 4), "model": round(ss_m_t2 / sst, 4)},
            "n_cells": int(len(sig_df))}


def minpos_sweep(df, minposes=(1, 3, 5, 10, 20)):
    out = {}
    for mp in minposes:
        sig = cell_signatures(df, minpos=mp)
        vs = variance_shares(sig)
        out[mp] = {"n_cells": vs["n_cells"], "task_type2": vs["type2"]["task"],
                   "model_type2": vs["type2"]["model"], "task_marginal": vs["marginal"]["task"],
                   "model_marginal": vs["marginal"]["model"]}
    return out


def bootstrap_ci(sig_df, n_boot=1000, seed=0):
    """(3) cell-level bootstrap CI on the type-II task/model shares; report P(task<=model)."""
    rng = np.random.RandomState(seed)
    n = len(sig_df); ts, ms = [], []
    for _ in range(n_boot):
        samp = sig_df.iloc[rng.randint(0, n, n)]
        # need both factors to retain >=2 levels for the decomposition to be defined
        if samp.index.get_level_values("family").nunique() < 2 or samp.index.get_level_values("model").nunique() < 2:
            continue
        try:
            vs = variance_shares(samp)
            ts.append(vs["type2"]["task"]); ms.append(vs["type2"]["model"])
        except Exception:
            continue
    ts, ms = np.array(ts), np.array(ms)
    return {"task_ci": [round(float(np.percentile(ts, 2.5)), 4), round(float(np.percentile(ts, 97.5)), 4)],
            "model_ci": [round(float(np.percentile(ms, 2.5)), 4), round(float(np.percentile(ms, 97.5)), 4)],
            "p_task_le_model": round(float(np.mean(ts <= ms)), 4), "n_boot": int(len(ts))}


def main():
    df = RC.load_instances()
    MINPOS = 20
    sig = cell_signatures(df, minpos=MINPOS)
    wt, wm = signature_correlations(sig)
    vs = variance_shares(sig)
    sweep = minpos_sweep(df)
    ci = bootstrap_ci(sig)
    n_fams = sig.index.get_level_values("family").nunique()
    n_models = sig.index.get_level_values("model").nunique()

    out = {"minpos": MINPOS, "n_cells": vs["n_cells"], "n_families": int(n_fams), "n_models": int(n_models),
           "within_task_corr": wt, "within_model_corr": wm, "variance_shares": vs,
           "minpos_sweep": {str(k): v for k, v in sweep.items()}, "bootstrap_ci": ci,
           "disclose": f">={MINPOS}-positive (model, task-family) cell filter: {vs['n_cells']} of 48 cells, "
                       f"{n_fams} of 8 families, {n_models} of 6 models represented."}
    RC.write_json("a6_variance_decomp", out)

    # re-committed Fig-1 provenance (replaces the JSON whose generator was absent from the repo)
    prov = {"within_task_corr": wt, "within_model_corr": wm,
            "task_var_share": vs["type2"]["task"], "model_var_share": vs["type2"]["model"],
            "task_var_share_marginal": vs["marginal"]["task"], "model_var_share_marginal": vs["marginal"]["model"],
            "n_cells": vs["n_cells"], "minpos": MINPOS, "n_families": int(n_fams), "n_models": int(n_models),
            "method": "type-II (partial) SS pooled over 11 signal dims; marginal reported for continuity",
            "_provenance": "analysis/revision/a6_variance_decomp.py (re-commits the missing Fig-1 script)"}
    RC.write_json("signature_variance", prov)

    print(f"cells={vs['n_cells']} (minpos>={MINPOS}, {n_fams}/8 families, {n_models}/6 models)")
    print(f"signature corr: within-task {wt}  within-model {wm}")
    print(f"variance shares  marginal: task {vs['marginal']['task']} / model {vs['marginal']['model']}")
    print(f"                 type-II : task {vs['type2']['task']} / model {vs['type2']['model']}")
    print(f"bootstrap type-II CI: task {ci['task_ci']}  model {ci['model_ci']}  P(task<=model)={ci['p_task_le_model']}")
    print("minpos sweep (type-II task/model, n_cells):")
    for mp, r in sweep.items():
        print(f"  minpos>={mp:<3} task {r['task_type2']:.3f} / model {r['model_type2']:.3f}  (n={r['n_cells']})")


if __name__ == "__main__":
    main()
