"""A1 -- Utility simulation with decision/evaluation DECOUPLED. Closes T3 + T5.

THE CONFOUND (T3): analysis/o1_utility.py decides stop-short/pay-long AND scores the
resulting accuracy from the SAME k=8 estimates (frontier() uses d.P_short/d.P_long for both
the decision rank and the payoff). Lucky-high P_hat gets both chosen and credited -> optimistic.
Worst offender: the 'cheap-difficulty router' whose decision score IS graded P_short (a label).

THE FIX: decide on seed A, SCORE on an independent seed B (the 3 seeds share the same
(model,task,problem_id) grid). Average over the 6 ordered seed pairs. Then:
  (1) replace the label-leaking cheap router with a DEPLOYABLE one: OOF-predicted P_short
      from the 11 short signals (o2's cheap_pred), no gold labels.
  (2) add the missing cell 'per-task signature fit + ONE GLOBAL threshold' (decouples
      per-task FIT from the per-task equal-stop QUOTA that made per-task look worst).

Expected (agent-verified, for regression):
  oracle held-out: peak ~+0.7 pt over always-long (not +1.4); iso-compute ~0.77 (not 0.66)
  deployable cheap router: iso ~0.945 (saves ~nothing) and LOSES to behavioral at every budget <=70%
  behavioral_global still beats confidence at every point; claims 1 & 3 survive, claim 4 REVERSES
  per-task-fit + global-threshold: >= global fit at 50%, BEATS it at 40% (~0.7305 vs 0.7123)

Output: out/tts/rev_a1_utility_heldout.json  (+ regenerate Fig fig:pareto, Table tab:utility from it)
Run:  python3 analysis/revision/a1_utility_heldout.py
"""
import os, sys, itertools
import numpy as np, pandas as pd
import _revcommon as RC
from _revcommon import SIG, SEEDS
import analysis_common as AC
import labels as L
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

# import o1's fitters (oof_proba, zscore_within, summarize) so decision scores match the paper
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import o1_utility as O1  # noqa: E402

GRID = np.linspace(0.0, 1.0, 51)


def frontier_heldout(rank_score, P_short_eval, P_long_eval, tok_s, tok_l, group_key):
    """Same single-knob frontier as o1, but DECISION uses rank_score (computed on the decide-seed)
    while ACCURACY/COST use *_eval (from the independent score-seed). group_key ranks within group.
    Returns (tok_frac_curve, acc_curve)."""
    df = pd.DataFrame({"_s": rank_score, "g": group_key})
    df["_rank"] = df.groupby("g")["_s"].rank(pct=True, method="first", ascending=True).fillna(0.0)
    rank = df["_rank"].values
    toks, accs = [], []
    for f in GRID:
        stop = rank > (1.0 - f)
        accs.append(float(np.where(stop, P_short_eval, P_long_eval).mean()))
        toks.append(float(np.where(stop, tok_s, tok_l).mean()))
    return np.array(toks), np.array(accs)


def deployable_cheap_pred(d):
    """T3 fix (1): label-free cheap difficulty = OOF regression of P_short on the 11 short signals
    (mirror analysis/o2_cheap_difficulty.py cheap_pred, but predicting the short-budget accuracy
    the router keys on). Uses ONLY short-prefix signals -- no gold P_short at decision time.
    Returns array aligned to d.index (high predicted P_short => more inclined to stop short)."""
    sub = d.dropna(subset=SIG + ["P_short"]).copy()
    X = sub[SIG].astype(float).values
    y = sub["P_short"].astype(float).values
    oof = np.full(len(sub), np.nan)
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in kf.split(X):
        scl = StandardScaler().fit(X[tr])
        lr = LinearRegression().fit(scl.transform(X[tr]), y[tr])
        oof[te] = lr.predict(scl.transform(X[te]))
    out = pd.Series(np.nan, index=d.index)
    out.loc[sub.index] = oof
    return out.values


def decision_scores(d_decide):
    """Compute each monitor's DECISION score on the decide-seed frame. Returns
    {monitor: (score_array_aligned_to_d, group_col)} where group_col in {model,family,_one}.
    per_task_fit_global_thresh: fit per family (o1's oof_proba group='family') but rank GLOBALLY."""
    d = d_decide.copy()
    d["_one"] = 0
    p_task = O1.oof_proba(d, SIG, "family")
    return {
        "confidence_per_model": (O1.zscore_within(d, "conf_short", "model"), "model"),
        "confidence_per_task":  (O1.zscore_within(d, "conf_short", "family"), "family"),
        "behavioral_per_task":  (p_task, "family"),
        "behavioral_per_model": (O1.oof_proba(d, SIG, "model"), "model"),
        "behavioral_global":    (O1.oof_proba(d, SIG, "_one"), "_one"),
        "per_task_fit_global_thresh": (p_task, "_one"),   # per-task FIT, GLOBAL allocation
        "cheap_difficulty_deployable": (deployable_cheap_pred(d), "_one"),
        "cheap_difficulty_leaky": (d.P_short.values, "_one"),  # T3's label-leaking router, decoupled
        "oracle":               ((d.P_short - d.P_long).values, "_one"),
    }


def pool_decide(frames):
    """2-seed-pooled decide frame: average signals/P_short/P_long over the calibration seeds
    (k=16 estimate) and recompute the pooled overthink label (tau=0.10). One row per instance."""
    d = pd.concat(frames, ignore_index=True)
    keys = ["model", "task", "family", "problem_id"]
    valcols = list(dict.fromkeys(SIG + ["conf_short", "P_short", "P_long", "difficulty"]))
    return L.label_k24(d, tau=0.10, strict=False, value_cols=valcols, keys=keys)


def run_pair(d_decide, d_eval):
    """Decide on d_decide (2-seed-pooled calibration frame), score on the held-out d_eval seed
    (aligned by (model,task,problem_id))."""
    key = ["model", "task", "problem_id"]
    scores = decision_scores(d_decide)
    dec = d_decide[key].copy()
    for name, (arr, grp) in scores.items():
        dec[f"__{name}"] = arr
    ev = d_eval[key + ["family", "P_short", "P_long", "tok_short", "tok_long"]].copy()
    m = dec.merge(ev, on=key, how="inner").dropna(subset=["P_short", "P_long", "tok_short", "tok_long"])
    m["_one"] = 0
    anchors = dict(acc_long=float(m.P_long.mean()), acc_short=float(m.P_short.mean()),
                   tok_long=float(m.tok_long.mean()), tok_short=float(m.tok_short.mean()), n=int(len(m)))
    curves = {}
    for name, (arr, grp) in scores.items():
        gk = m[grp].values
        tok, acc = frontier_heldout(m[f"__{name}"].values, m.P_short.values, m.P_long.values,
                                    m.tok_short.values, m.tok_long.values, gk)
        curves[name] = (tok, acc)
    return anchors, curves


def load_workload(workload=None):
    """Load the full Track-A utility frame, then optionally restrict to a workload slice.
    `workload` is a callable df -> boolean mask over (model, family) rows (None = full)."""
    d = RC.load_instances(with_tokens=True).dropna(subset=["P_short", "P_long", "tok_short", "tok_long"])
    if workload is not None:
        d = d[workload(d)].copy()
    return d


def compute(d):
    by_seed = {int(s): d[d.seed == s].copy() for s in SEEDS}
    # leave-one-seed-out: decide on the 2-seed-pooled (k=16) frame, score on the held-out seed
    pairs = [(tuple(a for a in SEEDS if a != b), b) for b in SEEDS]

    pair_anchors, pair_curves = [], []
    for decide_seeds, b in pairs:
        d_decide = pool_decide([by_seed[int(s)] for s in decide_seeds])
        anc, cur = run_pair(d_decide, by_seed[int(b)])
        pair_anchors.append(anc); pair_curves.append(cur)

    monitors = list(pair_curves[0].keys())
    # average curves over the 6 pairs
    avg_curves = {}
    for mo in monitors:
        tok = np.mean([pc[mo][0] for pc in pair_curves], axis=0)
        acc = np.mean([pc[mo][1] for pc in pair_curves], axis=0)
        avg_curves[mo] = {"tok": list(tok), "acc": list(acc)}

    # workload anchors: over the 3 seeds' own populations (matches o1)
    def seed_anchor(k):
        vals = [float({"acc_long": g.P_long.mean(), "acc_short": g.P_short.mean(),
                       "tok_long": g.tok_long.mean(), "tok_short": g.tok_short.mean()}[k])
                for g in by_seed.values()]
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
    anchors = {k: seed_anchor(k) for k in ["acc_long", "acc_short", "tok_long", "tok_short"]}

    # acc at fixed compute fraction, per pair (normalize by that pair's eval tok_long), averaged
    def acc_at(mo, frac):
        vals = []
        for anc, cur in zip(pair_anchors, pair_curves):
            tok = np.array(cur[mo][0]) / anc["tok_long"]; acc = np.array(cur[mo][1])
            o = np.argsort(tok); vals.append(float(np.interp(frac, tok[o], acc[o])))
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
    acc_points = {mo: {f"acc@{int(f*100)}": acc_at(mo, f) for f in (0.4, 0.5, 0.6, 0.7)} for mo in monitors}

    # summary scalars (peak/iso) per pair via o1's summarize, averaged
    def summ(mo):
        rows = []
        for anc, cur in zip(pair_anchors, pair_curves):
            rows.append(O1.summarize(np.array(cur[mo][0]), np.array(cur[mo][1]),
                                     anc["tok_long"], anc["tok_short"], anc["acc_long"]))
        agg = {}
        for k in rows[0]:
            v = [r[k] for r in rows if r[k] is not None and not (isinstance(r[k], float) and np.isnan(r[k]))]
            agg[k] = {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)} if v else None
        return agg
    summary = {mo: summ(mo) for mo in monitors}

    out = {"grid": list(GRID), "anchors": anchors, "avg_curves": avg_curves,
           "acc_points": acc_points, "summary": summary, "monitors": monitors,
           "n_pairs": len(pairs), "overthink_rate_pooled": round(float(d.is_overthink.mean()), 4),
           "_note": "DECOUPLED: decide on seed A, score accuracy/cost on independent seed B; mean over "
                    "6 ordered seed pairs. cheap_difficulty_deployable = OOF P_short regressed from 11 "
                    "signals (label-free); cheap_difficulty_leaky = graded P_short (T3's leaking router, "
                    "shown decoupled for contrast); oracle uses decide-seed MU (held out from eval seed)."}
    return out


def print_summary(out):
    anchors = out["anchors"]; acc_points = out["acc_points"]; summary = out["summary"]
    al = anchors["acc_long"]["mean"]
    print(f"workload: acc_long={al:.4f} acc_short={anchors['acc_short']['mean']:.4f} "
          f"tok_short={anchors['tok_short']['mean']/anchors['tok_long']['mean']*100:.0f}% of long")
    print(f"overthink rate pooled = {out['overthink_rate_pooled']:.3f}")
    print(f"\n{'monitor':<30}{'acc@40':>9}{'acc@50':>9}{'acc@60':>9}{'acc@70':>9}{'peak':>9}{'iso%':>7}")
    for mo in out["monitors"]:
        ap = acc_points[mo]; s = summary[mo]
        iso = s["iso_acc_compute_frac"]["mean"] if s["iso_acc_compute_frac"] else float("nan")
        print(f"{mo:<30}{ap['acc@40']['mean']:>9.4f}{ap['acc@50']['mean']:>9.4f}"
              f"{ap['acc@60']['mean']:>9.4f}{ap['acc@70']['mean']:>9.4f}"
              f"{s['peak_acc']['mean']:>9.4f}{iso*100:>6.0f}%")
    print(f"\noracle peak vs always-long: +{(summary['oracle']['peak_acc']['mean']-al)*100:.2f} pt")


def main(workload=None, out_name="a1_utility_heldout", write=True):
    d = load_workload(workload)
    out = compute(d)
    if write:
        RC.write_json(out_name, out)
    print_summary(out)
    return out


if __name__ == "__main__":
    main()
