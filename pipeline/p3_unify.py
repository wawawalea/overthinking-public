"""Unify Track A/B/C under one law: cheap proxies predict reasoning failure;
prediction holds across the MODEL axis but collapses across the TASK axis.

For each track compute, on a common footing:
  in_dist  : pooled 5-fold CV AUROC (same model(s), same tasks)
  x_model  : transfer to a held-out model (or intrinsic, for B)
  x_task   : leave-one-task-family-out OOD AUROC

A : short-budget signals -> the SAME model's overthinking          (reuse p3_results)
B : a SMALL model's signals -> a LARGE model's overthinking        (cross-model is intrinsic)
C : the model's own cheap measurements -> its answer being WRONG    (error detection)
"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import analysis_common as AC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

OUT = "out/tts"; FIG = os.path.join(OUT, "figs")
SIG = AC.SIGNAL_COLS
TA = ["7B", "14B", "Llama-8B", "Phi4-14B", "QwQ-32B", "OLMo-7B"]
C_SIG = ["conf_long", "conf_short", "agreement_long", "sc_entropy_long", "disagree_sl"]


def _cv(df, feats, target):
    d = df.dropna(subset=[c for c in feats if c in df] + [target])
    X = d[[c for c in feats if c in d]].astype(float).values
    y = d[target].astype(int).values
    if y.sum() < 8 or (len(y) - y.sum()) < 8:
        return np.nan
    return AC.cv_auroc(X, y, "logistic")[0]


def _oods(df, feats, target, by):
    """leave-one-`by`-out mean OOD AUROC."""
    feats = [c for c in feats if c in df]
    aucs = []
    for g in sorted(df[by].dropna().unique()):
        tr = df[df[by] != g].dropna(subset=feats + [target])
        te = df[df[by] == g].dropna(subset=feats + [target])
        if tr[target].nunique() < 2 or te[target].nunique() < 2 or te[target].sum() < 8:
            continue
        sc = StandardScaler().fit(tr[feats].astype(float).values)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
            sc.transform(tr[feats].astype(float).values), tr[target].astype(int).values)
        p = clf.predict_proba(sc.transform(te[feats].astype(float).values))[:, 1]
        aucs.append(AC.auroc_simple(te[target].values, p))
    return float(np.mean(aucs)) if aucs else np.nan


def build_B(inst, small, large):
    L = inst[(inst.model == large) & (inst.label != "na")][["seed", "family", "task", "problem_id", "MU"]].copy()
    L["ot"] = (L.MU < -0.10).astype(int)
    S = inst[inst.model == small][["seed", "family", "task", "problem_id"] + SIG].copy()
    return L.merge(S, on=["seed", "family", "task", "problem_id"])


def main():
    inst = pd.read_parquet(os.path.join(OUT, "p3_instances.parquet"))
    res = json.load(open(os.path.join(OUT, "p3_results.json")))
    ag = res["aggregate"]
    rows = {}

    # ---- A: reuse the headline numbers ----
    rows["A: short-budget → same model overthink"] = dict(
        in_dist=ag["predictor"]["pooled"]["logistic"]["mean"],
        x_model=ag["base_family_transfer"]["Llama"]["mean"],   # representative held-out model family
        x_task=ag["family_transfer_ood_mean"]["mean"])

    # ---- B: small model signals -> large model overthink ----
    dB = inst.copy()
    B = {}
    for small, large in [("1.5B", "QwQ-32B"), ("7B", "QwQ-32B"), ("7B", "14B")]:
        m = build_B(dB, small, large)
        if len(m) == 0:
            continue
        B[f"{small}->{large}"] = dict(
            in_dist=round(_cv(m, SIG, "ot"), 3),
            x_task=round(_oods(m, SIG, "ot", "family"), 3))
    # headline B row = 1.5B->QwQ (max model gap; cross-model is intrinsic)
    b0 = B.get("1.5B->QwQ-32B") or list(B.values())[0]
    rows["B: small model → large model overthink"] = dict(
        in_dist=b0["in_dist"], x_model="intrinsic", x_task=b0["x_task"])

    # ---- C: self-measurements -> error (greedy long wrong) ----
    dC = inst[(inst.model.isin(TA))].dropna(subset=["P_correct_greedy_long"]).copy()
    dC["err"] = (dC.P_correct_greedy_long < 0.5).astype(int)
    rows["C: self-measurement → answer is wrong"] = dict(
        in_dist=round(_cv(dC, C_SIG, "err"), 3),
        x_model=round(_oods(dC, C_SIG, "err", "model"), 3),
        x_task=round(_oods(dC, C_SIG, "err", "family"), 3))

    # C error-target sign flip (does the best error signal flip across tasks?)
    fams = sorted(dC.family.unique())
    flip = 0
    for s in C_SIG:
        vals = []
        for f in fams:
            sub = dC[dC.family == f].dropna(subset=[s, "err"])
            if sub.err.nunique() == 2 and sub.err.sum() >= 8:
                vals.append(AC.auroc_simple(sub.err.values, sub[s].values))
        if vals and min(vals) < 0.5 < max(vals):
            flip += 1

    out = dict(table=rows, B_detail=B, C_signal_flips=f"{flip}/{len(C_SIG)}")
    json.dump(out, open(os.path.join(OUT, "p3_unify.json"), "w"),
              indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else int(o))

    # ---- print ----
    print(f"{'proxy':<46}{'in-dist':>9}{'x-model':>10}{'x-task':>9}")
    for k, v in rows.items():
        xm = v["x_model"] if isinstance(v["x_model"], str) else f"{v['x_model']:.3f}"
        print(f"{k:<46}{v['in_dist']:>9.3f}{xm:>10}{v['x_task']:>9.3f}")
    print(f"\nTrack C error-detection signals that flip sign across tasks: {flip}/{len(C_SIG)}")
    print("Track B detail:", B)

    # ---- unified figure: same-task vs cross-task, for all three proxies ----
    labels = ["A: short\nbudget", "B: small\nmodel", "C: self-\nmeasurement"]
    same = [rows["A: short-budget → same model overthink"]["in_dist"],
            rows["B: small model → large model overthink"]["in_dist"],
            rows["C: self-measurement → answer is wrong"]["in_dist"]]
    xtask = [rows["A: short-budget → same model overthink"]["x_task"],
             rows["B: small model → large model overthink"]["x_task"],
             rows["C: self-measurement → answer is wrong"]["x_task"]]
    labels = ["A: short budget\n→ overthink", "B: small model\n→ overthink",
              "C [control]: self-meas.\n→ error (not overthink)"]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.bar(x - 0.2, same, 0.4, color="#48c", label="same task (in-distribution)")
    ax.bar(x + 0.2, xtask, 0.4, color="#c44", label="held-out TASK family")
    ax.axhline(0.5, ls=":", c="k")
    for i in range(3):
        ax.text(i - 0.2, same[i] + .01, f"{same[i]:.2f}", ha="center", fontsize=9)
        ax.text(i + 0.2, xtask[i] + .01, f"{xtask[i]:.2f}", ha="center", fontsize=9, color="#c44")
    ax.annotate("", xy=(0 + 0.2, xtask[0] + .03), xytext=(0 + 0.2, same[0] - .03),
                arrowprops=dict(arrowstyle="->", color="#c44", lw=2))
    ax.annotate("", xy=(1 + 0.2, xtask[1] + .03), xytext=(1 + 0.2, same[1] - .03),
                arrowprops=dict(arrowstyle="->", color="#c44", lw=2))
    ax.text(0.5, 0.13, "OVERTHINKING detection\ncollapses across tasks", ha="center",
            color="#c44", fontweight="bold", fontsize=10)
    ax.text(2, 0.86, "ERROR detection does NOT\n(task-locking is specific\nto overthinking)",
            ha="center", color="#284", fontweight="bold", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 0.95); ax.set_ylabel("failure-detection AUROC")
    ax.set_title("The two OVERTHINKING proxies (A,B) collapse across tasks;\n"
                 "ordinary ERROR detection (C, control) does not → task-locking is specific to overthinking")
    ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "p3_unify_tracks.png"), dpi=120); plt.close(fig)
    print("wrote p3_unify_tracks.png + p3_unify.json")


if __name__ == "__main__":
    main()
