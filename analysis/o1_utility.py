"""O1 — utility / early-stopping simulation (re-analysis over existing generations).

Turns AUROC into a compute-vs-accuracy result. For each instance a monitor decides
STOP-AT-SHORT (take the 512-budget answer, pay tok_short) vs PAY-FOR-LONG (take the
4096 answer, pay tok_long). We evaluate expected accuracy and expected thinking-token
cost over the pooled Track-A workload (and per task family) for:

  always-long, always-short,
  per-MODEL confidence monitor (conf_short, z-scored within model; one knob per model),
  per-TASK behavioral monitor (paper's proposal: per-family logistic on 11 short signals,
      OOF; one knob per task family),
  cheap-difficulty router (stop-short when short-budget accuracy P_short is high; the
      O2 cheap proxy; one global knob),
  ORACLE (knows true MU sign; stops short in order of true benefit P_short - P_long).

Frontier construction: a single knob f = fraction of instances stopped short; within each
calibration GROUP (tasks / models / global) we stop the top-f by the monitor's score.
This realises "one threshold per group" with one degree of freedom, so every monitor —
including the oracle — gets the same single-knob treatment and the comparison is fair.

Accuracy = mean P_correct of the chosen budget (P_correct in [0,1] is the success rate
over k=8 samples + greedy). Cost = mean thinking tokens of the chosen budget.

Outputs out/tts/o1_utility.json and the per-seed-averaged Pareto curves for plotting.
"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline"))
import analysis_common as AC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

OUT = "out/tts"
SIG = AC.SIGNAL_COLS
TA = ["7B", "14B", "Llama-8B", "Phi4-14B", "QwQ-32B", "OLMo-7B"]
GRID = np.linspace(0.0, 1.0, 51)  # fraction stopped short


def oof_proba(d, cols, group):
    """OOF logistic P(overthink) fit independently within each `group` value
    (=per-task calibration when group='family'). Returns array aligned to d.index."""
    out = pd.Series(np.nan, index=d.index)
    for _, g in d.groupby(group):
        gg = g.dropna(subset=cols + ["is_overthink"])
        y = gg.is_overthink.astype(int).values
        if len(gg) < 20 or gg.is_overthink.nunique() < 2 or y.sum() < 5:
            # too few to fit per-group: fall back to base rate (uninformative score)
            out.loc[gg.index] = float(y.mean()) if len(y) else 0.0
            continue
        X = gg[cols].astype(float).values
        ns = min(5, np.bincount(y).min())
        if ns < 2:
            out.loc[gg.index] = float(y.mean()); continue
        skf = StratifiedKFold(n_splits=ns, shuffle=True, random_state=0)
        p = np.full(len(gg), np.nan)
        for tr, te in skf.split(X, y):
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
            p[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        out.loc[gg.index] = p
    return out.values


def zscore_within(d, col, group):
    """z-score `col` within each group (per-model calibration)."""
    out = pd.Series(np.nan, index=d.index)
    for _, g in d.groupby(group):
        v = g[col].astype(float)
        s = v.std(ddof=0)
        out.loc[g.index] = (v - v.mean()) / (s if s > 1e-9 else 1.0)
    return out.values


def frontier(d, score, group_for_rank):
    """Sweep f over GRID; within each group stop top-f by `score` (NaN score -> never stop).
    Returns (tokens[51], acc[51]) pooled over the workload.
    Higher score => more inclined to stop short."""
    d = d.copy(); d["_s"] = score
    # within-group percentile rank of score (1=highest score=first to stop)
    d["_rank"] = d.groupby(group_for_rank)["_s"].rank(pct=True, method="first", ascending=True)
    # NaN scores: rank stays NaN -> treat as never-stop (rank 0 so threshold never selects)
    d["_rank"] = d["_rank"].fillna(0.0)
    P_short = d.P_short.values; P_long = d.P_long.values
    tok_s = d.tok_short.values; tok_l = d.tok_long.values
    rank = d["_rank"].values
    toks, accs = [], []
    for f in GRID:
        stop = rank > (1.0 - f)  # stop the top-f highest-score instances within each group
        acc = np.where(stop, P_short, P_long).mean()
        tok = np.where(stop, tok_s, tok_l).mean()
        toks.append(float(tok)); accs.append(float(acc))
    return np.array(toks), np.array(accs)


def summarize(toks, accs, tok_long, tok_short, acc_long):
    """Headline scalars from a frontier."""
    tok_frac = toks / tok_long
    # peak accuracy and the compute fraction where it is reached
    i_pk = int(np.argmax(accs))
    peak_acc, peak_frac = float(accs[i_pk]), float(tok_frac[i_pk])
    # min compute fraction that still matches always-long accuracy (iso-accuracy savings)
    ok = np.where(accs >= acc_long - 1e-9)[0]
    iso_frac = float(tok_frac[ok].min()) if len(ok) else float("nan")
    # accuracy achievable at a 50% always-long-compute budget (interp)
    order = np.argsort(tok_frac)
    acc_at_50 = float(np.interp(0.50, tok_frac[order], accs[order]))
    return dict(peak_acc=round(peak_acc, 4), peak_compute_frac=round(peak_frac, 4),
                iso_acc_compute_frac=round(iso_frac, 4), acc_at_50pct_compute=round(acc_at_50, 4))


def run_seed(d):
    d = d.dropna(subset=["P_short", "P_long", "tok_short", "tok_long"]).copy()
    acc_long = float(d.P_long.mean()); acc_short = float(d.P_short.mean())
    tok_long = float(d.tok_long.mean()); tok_short = float(d.tok_short.mean())
    # scores
    d["_one"] = 0
    conf_z = zscore_within(d, "conf_short", "model")          # confidence: high conf -> stop short
    p_task = oof_proba(d, SIG, "family")                      # per-task behavioral monitor
    p_task_cheap = oof_proba(d, SIG + ["P_short"], "family")  # per-task behavioral + cheap difficulty
    cheap = d.P_short.values                                   # cheap-difficulty router (high P_short -> stop)
    oracle = (d.P_short - d.P_long).values                     # true benefit of stopping short
    # --- N1: isolate the CALIBRATION axis. Same behavioral features (11 signals); vary ONLY the
    # calibration grouping (per task family / per model / global). And confidence per task vs per model.
    p_behav_model = oof_proba(d, SIG, "model")                # behavioral, calibrated per MODEL
    p_behav_global = oof_proba(d, SIG, "_one")                # behavioral, one global detector
    conf_task_z = zscore_within(d, "conf_short", "family")    # confidence, calibrated per TASK
    monitors = {
        "confidence_per_model": frontier(d, conf_z, "model"),
        "confidence_per_task":  frontier(d, conf_task_z, "family"),
        "behavioral_per_task":  frontier(d, p_task, "family"),
        "behavioral_per_model": frontier(d, p_behav_model, "model"),
        "behavioral_global":    frontier(d, p_behav_global, "_one"),
        "behavioral_plus_cheap_per_task": frontier(d, p_task_cheap, "family"),
        "cheap_difficulty":     frontier(d, cheap, d._one),    # global group
        "oracle":               frontier(d, oracle, d._one),
    }
    out = {"anchors": dict(acc_long=acc_long, acc_short=acc_short, tok_long=tok_long, tok_short=tok_short),
           "curves": {k: {"tok": list(v[0]), "acc": list(v[1])} for k, v in monitors.items()},
           "summary": {k: summarize(v[0], v[1], tok_long, tok_short, acc_long) for k, v in monitors.items()}}
    # per-task breakdown of the headline iso-accuracy savings (behavioral vs confidence vs oracle)
    pt = {}
    for fam, g in d.groupby("family"):
        if len(g) < 30 or g.is_overthink.sum() < 3:
            continue
        al = float(g.P_long.mean()); tl = float(g.tok_long.mean()); ts = float(g.tok_short.mean())
        sub = {}
        # reuse global scores restricted to this family, re-rank within family
        for name, sc, grp in [("behavioral_per_task", p_task, None), ("confidence_per_model", conf_z, None),
                              ("oracle", oracle, None), ("cheap_difficulty", cheap, None)]:
            gd = g.copy(); gd["_sc"] = pd.Series(sc, index=d.index).loc[g.index].values
            t, a = frontier(gd, gd["_sc"].values, gd.assign(_one=0)["_one"])
            sub[name] = summarize(t, a, tl, ts, al)
        pt[fam] = {"acc_long": round(al, 4), "n": int(len(g)), "monitors": sub}
    out["per_task"] = pt
    return out


def main():
    inst = pd.read_parquet(os.path.join(OUT, "p3_instances.parquet"))
    inst = inst[(inst.label != "na") & (inst.model.isin(TA))].copy()
    bb = pd.read_parquet(os.path.join(OUT, "p3_by_budget.parquet"))
    tl = bb[bb.budget == 4096][["seed", "model", "task", "problem_id", "mean_think_tokens"]].rename(
        columns={"mean_think_tokens": "tok_long"})
    ts = bb[bb.budget == 512][["seed", "model", "task", "problem_id", "mean_think_tokens"]].rename(
        columns={"mean_think_tokens": "tok_short"})
    inst = inst.merge(tl, on=["seed", "model", "task", "problem_id"], how="left").merge(
        ts, on=["seed", "model", "task", "problem_id"], how="left")
    seeds = sorted(inst.seed.unique())
    per_seed = {int(s): run_seed(inst[inst.seed == s]) for s in seeds}

    # N3: high-overthink regime. Restrict to (model,task) cells whose overthink rate is above the
    # pooled median, i.e. the settings where overthinking is actually common (smaller models /
    # distractor-heavy tasks). The behavioral monitor should buy more here.
    cell_rate = inst.groupby(["model", "task"]).is_overthink.mean()
    med = float(cell_rate.median())
    hi_cells = set(cell_rate[cell_rate > med].index)
    hi = inst[inst.set_index(["model", "task"]).index.isin(hi_cells)].copy()
    hi_overall = float(hi.is_overthink.mean())
    per_seed_hi = {int(s): run_seed(hi[hi.seed == s]) for s in seeds}

    # average curves and summaries over seeds
    monitors = list(per_seed[seeds[0]]["curves"].keys())
    avg_curves = {}
    for m in monitors:
        tok = np.mean([per_seed[s]["curves"][m]["tok"] for s in seeds], axis=0)
        acc = np.mean([per_seed[s]["curves"][m]["acc"] for s in seeds], axis=0)
        avg_curves[m] = {"tok": list(tok), "acc": list(acc)}
    def agg(getter):
        v = [getter(per_seed[s]) for s in seeds]
        v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
        return {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)} if v else None
    anchors = {k: agg(lambda r, k=k: r["anchors"][k]) for k in per_seed[seeds[0]]["anchors"]}
    summary = {m: {k: agg(lambda r, m=m, k=k: r["summary"][m][k]) for k in per_seed[seeds[0]]["summary"][m]}
               for m in monitors}
    # acc at a fixed compute fraction, averaged over seeds (per-seed-normalised), per monitor
    def acc_at(ps, m, frac):
        vals = []
        for s in seeds:
            c = ps[int(s)]["curves"][m]; tl_s = ps[int(s)]["anchors"]["tok_long"]
            tok = np.array(c["tok"]) / tl_s; acc = np.array(c["acc"]); o = np.argsort(tok)
            vals.append(float(np.interp(frac, tok[o], acc[o])))
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
    acc_points = {m: {f"acc@{int(f*100)}": acc_at(per_seed, m, f) for f in (0.4, 0.5, 0.6, 0.7, 0.8)}
                  for m in monitors}
    # high-overthink regime: acc points + oracle ceiling
    anchors_hi = {k: round(float(np.mean([per_seed_hi[int(s)]["anchors"][k] for s in seeds])), 4)
                  for k in per_seed_hi[seeds[0]]["anchors"]}
    acc_points_hi = {m: {f"acc@{int(f*100)}": acc_at(per_seed_hi, m, f) for f in (0.5, 0.7)}
                     for m in monitors}

    out = {"grid": list(GRID), "anchors": anchors, "avg_curves": avg_curves, "summary": summary,
           "acc_points": acc_points, "per_seed": per_seed,
           "overthink_rate_pooled": round(float(inst[inst.model.isin(TA)].is_overthink.mean()), 4),
           "high_overthink": {"median_cell_rate": round(med, 4), "n_cells": len(hi_cells),
                              "overthink_rate": round(hi_overall, 4), "anchors": anchors_hi,
                              "acc_points": acc_points_hi},
           "_note": "tokens=mean thinking tokens; acc=mean P_correct of chosen budget; "
                    "compute_frac relative to always-long tokens. calibration-axis monitors share the "
                    "same 11 behavioral features; only the calibration grouping differs."}
    json.dump(out, open(os.path.join(OUT, "o1_utility.json"), "w"), indent=2)

    a = anchors
    print(f"workload: acc_long={a['acc_long']['mean']:.4f} acc_short={a['acc_short']['mean']:.4f} "
          f"tok_long={a['tok_long']['mean']:.0f} tok_short={a['tok_short']['mean']:.0f} "
          f"(short={a['tok_short']['mean']/a['tok_long']['mean']*100:.0f}% of long compute)")
    print(f"\noverthink rate pooled = {out['overthink_rate_pooled']:.3f}")
    print(f"\n{'monitor':<32}{'acc@50%':>12}{'acc@70%':>12}{'iso-acc%':>10}")
    for m in monitors:
        s = summary[m]
        print(f"{m:<32}{acc_points[m]['acc@50']['mean']:>12.4f}{acc_points[m]['acc@70']['mean']:>12.4f}"
              f"{(s['iso_acc_compute_frac']['mean'] if s['iso_acc_compute_frac'] else float('nan'))*100:>9.0f}%")
    print("\n--- N1 calibration axis (same 11 features; vary calibration only) ---")
    for feat, names in [("behavioral", ["behavioral_per_task", "behavioral_per_model", "behavioral_global"]),
                        ("confidence", ["confidence_per_task", "confidence_per_model"])]:
        print(f"  {feat}: " + " | ".join(f"{n.split('_')[-1]} {acc_points[n]['acc@50']['mean']:.3f}" for n in names))
    print(f"\n--- N3 high-overthink regime (rate {out['high_overthink']['overthink_rate']:.3f}, "
          f"{out['high_overthink']['n_cells']} cells; always-long acc {anchors_hi['acc_long']:.3f}) ---")
    for m in ["oracle", "behavioral_per_task", "cheap_difficulty", "confidence_per_model"]:
        print(f"  {m:<24} acc@50={acc_points_hi[m]['acc@50']['mean']:.3f}  acc@70={acc_points_hi[m]['acc@70']['mean']:.3f}")
    print("wrote out/tts/o1_utility.json")


if __name__ == "__main__":
    main()
