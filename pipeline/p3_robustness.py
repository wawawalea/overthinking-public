"""Robustness + cause-vs-symptom, all re-analysis (no new generation).

R1 tau-sweep   : is the model-vs-task transfer ASYMMETRY (and the 65/10 variance
                 split) stable as the overthink threshold tau varies {.05,.10,.15,.20}?
R2 continuous  : threshold-free — Spearman(signal-composite, MU), cross-model vs cross-task.
R3 high-pos    : restrict to tasks with >=40 positives — does cross-task still collapse?
R4 cause/sympt : cross-task & cross-model transfer of difficulty-only vs signals-only vs both.
                 difficulty (the 'cause') is task-universal; the behavioral signature
                 (the 'symptom') is task-specific.
R5 bootstrap   : 95% CIs on the pooled model-mean and task-mean transfer.
"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
import analysis_common as AC

OUT = "out/tts"; FIG = os.path.join(OUT, "figs")
SIG = AC.SIGNAL_COLS
TA = ["7B", "14B", "Llama-8B", "Phi4-14B", "QwQ-32B", "OLMo-7B"]
BASE = {"7B": "Qwen", "14B": "Qwen", "QwQ-32B": "Qwen", "Llama-8B": "Llama", "Phi4-14B": "Phi", "OLMo-7B": "OLMo"}
C_HOLD, C_FAIL, C_OK = "#2c7fb8", "#d7301f", "#238b45"


def label(inst, tau):
    d = inst[(inst.model.isin(TA))].dropna(subset=["MU"]).copy()
    d["base"] = d.model.map(BASE)
    d["is_ot"] = (d.MU < -tau).astype(int)
    return d


def _ood(tr, te, feats, target="is_ot"):
    cc = [c for c in feats if c in tr.columns]
    tr = tr.dropna(subset=cc + [target]); te = te.dropna(subset=cc + [target])
    if tr[target].nunique() < 2 or te[target].nunique() < 2 or te[target].sum() < 8:
        return np.nan
    sc = StandardScaler().fit(tr[cc].astype(float).values)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
        sc.transform(tr[cc].astype(float).values), tr[target].astype(int).values)
    p = clf.predict_proba(sc.transform(te[cc].astype(float).values))[:, 1]
    return AC.auroc_simple(te[target].values, p)


def axis_means(d, feats, target="is_ot"):
    tasks = sorted(d.family.unique()); bases = sorted(d.base.unique())
    t = [a for f in tasks if not np.isnan(a := _ood(d[d.family != f], d[d.family == f], feats, target))]
    m = [a for b in bases if not np.isnan(a := _ood(d[d.base != b], d[d.base == b], feats, target))]
    return (float(np.mean(m)) if m else np.nan), (float(np.mean(t)) if t else np.nan)


def var_split(d, target="is_ot"):
    """task% vs model% of variance in the 11-dim univariate-AUROC signature."""
    fams = sorted(d.family.unique()); rows = []
    for m in TA:
        for f in fams:
            sub = d[(d.model == m) & (d.family == f)]
            if sub[target].sum() < 10:
                continue
            for s in SIG:
                ss = sub.dropna(subset=[s, target])
                if ss[target].nunique() == 2:
                    rows.append((m, f, s, AC.auroc_simple(ss[target].values, ss[s].values)))
    df = pd.DataFrame(rows, columns=["model", "task", "signal", "a"])
    ts, ms = [], []
    for s, g in df.groupby("signal"):
        gm = g.a.mean(); tot = ((g.a - gm) ** 2).sum()
        if tot < 1e-9:
            continue
        ts.append(g.groupby("task").a.apply(lambda x: len(x) * (x.mean() - gm) ** 2).sum() / tot)
        ms.append(g.groupby("model").a.apply(lambda x: len(x) * (x.mean() - gm) ** 2).sum() / tot)
    return float(np.mean(ts)), float(np.mean(ms))


def main():
    inst = pd.read_parquet(os.path.join(OUT, "p3_instances.parquet"))
    res = {}

    # ---- R1: tau-sweep of the asymmetry + variance split ----
    taus = [0.05, 0.10, 0.15, 0.20]
    r1 = {}
    for tau in taus:
        d = label(inst, tau)
        mm, tm = axis_means(d, SIG)
        tv, mv = var_split(d)
        r1[tau] = dict(model_mean=round(mm, 3), task_mean=round(tm, 3),
                       n_pos=int(d.is_ot.sum()), task_var=round(tv, 3), model_var=round(mv, 3))
        print(f"[R1 tau={tau}] model={mm:.3f} task={tm:.3f} | var task={tv:.0%} model={mv:.0%} | pos={int(d.is_ot.sum())}")
    res["R1_tau_sweep"] = r1

    # ---- R2: continuous MU (threshold-free) ----
    d10 = label(inst, 0.10)
    # composite signal = OOF logistic prob from a within-cell fit is overkill; use Spearman of
    # each signal vs MU, then report cross-model vs cross-task stability of the BEST signal's rho.
    def rho_cross(by):
        vals = {}
        for g in sorted(d10[by].dropna().unique()):
            sub = d10[d10[by] == g]
            best = max((abs(spearmanr(sub[s], sub.MU, nan_policy="omit").correlation) for s in SIG))
            vals[g] = best
        return vals
    res["R2_continuous_bestrho"] = dict(by_model=rho_cross("model"), by_task=rho_cross("family"))
    print("[R2] best |rho(signal,MU)| by model:", {k: round(v, 2) for k, v in res["R2_continuous_bestrho"]["by_model"].items()})
    print("[R2] best |rho(signal,MU)| by task :", {k: round(v, 2) for k, v in res["R2_continuous_bestrho"]["by_task"].items()})

    # ---- R3: high-positive tasks only ----
    pos_by_task = d10.groupby("family").is_ot.sum()
    keep = pos_by_task[pos_by_task >= 40].index.tolist()
    d3 = d10[d10.family.isin(keep)]
    mm3, tm3 = axis_means(d3, SIG)
    res["R3_high_positive_only"] = dict(tasks=keep, model_mean=round(mm3, 3), task_mean=round(tm3, 3))
    print(f"[R3 high-pos {keep}] model={mm3:.3f} task={tm3:.3f}")

    # ---- R4: cause (difficulty) vs symptom (signals) ----
    r4 = {}
    for name, feats in [("difficulty_only", ["difficulty"]), ("signals_only", SIG), ("both", SIG + ["difficulty"])]:
        mm, tm = axis_means(d10, feats)
        indist = AC.cv_auroc(*AC.clean_xy(d10, feats)[:2], "logistic")[0] if d10.is_ot.sum() >= 6 else np.nan
        r4[name] = dict(in_dist=round(float(indist), 3), x_model=round(mm, 3), x_task=round(tm, 3))
        print(f"[R4 {name:<16}] in={indist:.3f} x_model={mm:.3f} x_task={tm:.3f}")
    res["R4_cause_vs_symptom"] = r4

    # ---- R5: bootstrap CI on pooled model-mean and task-mean ----
    def boot_axis(d, feats, B=200):
        mms, tms = [], []
        rng = np.random.RandomState(0)
        idx = d.index.values
        for _ in range(B):
            samp = d.loc[rng.choice(idx, len(idx), replace=True)]
            mm, tm = axis_means(samp, feats)
            if not np.isnan(mm): mms.append(mm)
            if not np.isnan(tm): tms.append(tm)
        ci = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
        return ci(mms), ci(tms)
    mci, tci = boot_axis(d10, SIG, B=200)
    res["R5_bootstrap95"] = dict(model_mean_ci=mci, task_mean_ci=tci)
    print(f"[R5] model-mean 95% CI {mci} | task-mean 95% CI {tci}")

    json.dump(res, open(os.path.join(OUT, "p3_robustness.json"), "w"), indent=2,
              default=lambda o: float(o) if isinstance(o, np.floating) else int(o))

    # ---- figures ----
    # R1 tau-robustness
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3))
    a1.plot(taus, [r1[t]["model_mean"] for t in taus], "o-", color=C_HOLD, lw=2, label="hold out MODEL")
    a1.plot(taus, [r1[t]["task_mean"] for t in taus], "s--", color=C_FAIL, lw=2, label="hold out TASK")
    a1.axhline(0.5, ls=":", c="k"); a1.set_xlabel("overthink threshold τ"); a1.set_ylabel("OOD AUROC")
    a1.set_ylim(0.4, 0.85); a1.legend(); a1.set_title("(a) Transfer asymmetry is τ-robust")
    a2.plot(taus, [r1[t]["task_var"] for t in taus], "o-", color=C_OK, lw=2, label="task %")
    a2.plot(taus, [r1[t]["model_var"] for t in taus], "s--", color=C_FAIL, lw=2, label="model %")
    a2.set_xlabel("overthink threshold τ"); a2.set_ylabel("share of signature variance")
    a2.set_ylim(0, 0.8); a2.legend(); a2.set_title("(b) Variance split is τ-robust")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "p3_robust_tau.png"), dpi=120); plt.close(fig)
    print("wrote p3_robust_tau.png")

    # R4 cause vs symptom
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    names = ["difficulty_only", "signals_only", "both"]; x = np.arange(3)
    ax.bar(x - .2, [r4[n]["x_model"] for n in names], .4, color=C_HOLD, label="hold out MODEL")
    ax.bar(x + .2, [r4[n]["x_task"] for n in names], .4, color=C_FAIL, label="hold out TASK")
    ax.axhline(0.5, ls=":", c="k")
    for i, n in enumerate(names):
        ax.text(i - .2, r4[n]["x_model"] + .01, f"{r4[n]['x_model']:.2f}", ha="center", fontsize=9)
        ax.text(i + .2, r4[n]["x_task"] + .01, f"{r4[n]['x_task']:.2f}", ha="center", fontsize=9, color=C_FAIL)
    ax.set_xticks(x); ax.set_xticklabels(["difficulty only\n(the CAUSE)", "behavioral signals\n(the SYMPTOM)", "both"])
    ax.set_ylim(0, .85); ax.set_ylabel("OOD AUROC"); ax.legend()
    ax.set_title("Cause vs symptom: difficulty transfers across tasks; the behavioral signature does not")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "p3_cause_symptom.png"), dpi=120); plt.close(fig)
    print("wrote p3_cause_symptom.png + p3_robustness.json")


if __name__ == "__main__":
    main()
