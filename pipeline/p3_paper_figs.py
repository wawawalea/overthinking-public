"""Render the 6 thesis figures (+ A0) in one unified paper style, to
out/tts/figs/paper/ as 300-dpi PNG and vector PDF. Reads the saved JSONs for bar
charts; recomputes only the signature-correlation distributions from the (small)
p3_instances.parquet.
"""
import glob, itertools, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import analysis_common as AC

OUT = "out/tts"; PAP = os.path.join(OUT, "figs", "paper")
os.makedirs(PAP, exist_ok=True)
SIG = AC.SIGNAL_COLS
TA = ["7B", "14B", "Llama-8B", "Phi4-14B", "QwQ-32B", "OLMo-7B"]

# ---- unified style ----
plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300,
    "font.family": "sans-serif", "font.size": 11,
    "axes.titlesize": 12, "axes.labelsize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5,
    "axes.grid": True, "grid.alpha": 0.25, "figure.autolayout": True,
})
C_HOLD = "#2c7fb8"   # holds (blue)
C_FAIL = "#d7301f"   # collapses (red)
C_OK = "#238b45"     # green / positive


def save(fig, name):
    fig.savefig(os.path.join(PAP, name + ".png"))
    fig.savefig(os.path.join(PAP, name + ".pdf"))
    plt.close(fig)
    print("wrote", name + ".{png,pdf}")


def jload(p):
    return json.load(open(os.path.join(OUT, p)))


# ---------- Fig 1: signature variance ----------
def fig1():
    inst = pd.read_parquet(os.path.join(OUT, "p3_instances.parquet"))
    d = inst[(inst.label != "na") & (inst.model.isin(TA))]
    fams = sorted(d.family.unique())
    vec = {}
    for m in TA:
        for f in fams:
            sub = d[(d.model == m) & (d.family == f)]
            if sub.is_overthink.sum() < 20:   # disclosed >=20-positive cell filter (A6)
                continue
            v, ok = [], True
            for s in SIG:
                ss = sub.dropna(subset=[s, "is_overthink"])
                if ss.is_overthink.nunique() < 2:
                    ok = False; break
                v.append(AC.auroc_simple(ss.is_overthink.values, ss[s].values))
            if ok:
                vec[(m, f)] = np.array(v)
    wt = [np.corrcoef(vec[(a, f)], vec[(b, f)])[0, 1] for f in fams
          for a, b in itertools.combinations([m for m in TA if (m, f) in vec], 2)]
    wm = [np.corrcoef(vec[(m, a)], vec[(m, b)])[0, 1] for m in TA
          for a, b in itertools.combinations([f for f in fams if (m, f) in vec], 2)]
    sv = jload("rev_signature_variance.json")   # re-committed provenance (A6): type-II SS, >=20 filter
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    vp = a1.violinplot([wt, wm], showmeans=True)
    for b, c in zip(vp["bodies"], [C_HOLD, C_FAIL]):
        b.set_facecolor(c); b.set_alpha(0.5)
    a1.set_xticks([1, 2]); a1.set_xticklabels(["same TASK,\ndiff. MODELS", "same MODEL,\ndiff. TASKS"])
    a1.axhline(0, ls=":", c="k", lw=1); a1.set_ylabel("overthinking-signature correlation")
    a1.text(1, np.mean(wt) + .05, f"{np.mean(wt):.2f}", ha="center", fontweight="bold", color=C_HOLD)
    a1.text(2, np.mean(wm) + .05, f"{np.mean(wm):.2f}", ha="center", fontweight="bold", color=C_FAIL)
    a1.set_title("(a) Signature clusters by task, not model")
    sh = [sv["task_var_share"], sv["model_var_share"], 1 - sv["task_var_share"] - sv["model_var_share"]]
    a2.bar(["task", "model", "residual"], sh, color=[C_OK, C_FAIL, "#bdbdbd"])
    for i, v in enumerate(sh):
        a2.text(i, v + .01, f"{v*100:.0f}%", ha="center", fontweight="bold")
    a2.set_ylim(0, 1); a2.set_ylabel("share of signature variance")
    a2.set_title("(b) Variance decomposition")
    save(fig, "fig1_signature_variance")


# ---------- Fig 2: transfer axes ----------
def fig2():
    r = jload("p3_striking.json")["transfer_axes"]
    fams = [f for f, v in r["task_per_family"].items() if v is not None]
    bases = [b for b, v in r["base_per_family"].items() if v is not None]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x1 = np.arange(len(fams)); x2 = np.arange(len(bases)) + len(fams) + 1.0
    ax.bar(x1, [r["task_per_family"][f] for f in fams], color=C_FAIL, label="hold out a TASK family")
    ax.bar(x2, [r["base_per_family"][b] for b in bases], color=C_HOLD, label="hold out a MODEL base family")
    ax.axhline(0.5, ls=":", c="k", lw=1)
    ax.hlines(r["task_mean"], -.5, len(fams) - .5, colors=C_FAIL, ls="--", lw=2)
    ax.hlines(r["base_mean"], x2[0] - .6, x2[-1] + .6, colors=C_HOLD, ls="--", lw=2)
    ax.axhline(r["in_distribution"], ls="-", c="grey", lw=1, alpha=.6)
    ax.text(len(fams) / 2, r["in_distribution"] + .015, f"in-distribution {r['in_distribution']}", ha="center", fontsize=8.5, color="grey")
    ax.text(0.0, 0.92, f"hold-out TASK mean {r['task_mean']} ≈ chance", color=C_FAIL, fontweight="bold")
    ax.text(x2[0] - .4, r["base_mean"] + .03, f"mean {r['base_mean']}", color=C_HOLD, fontweight="bold")
    ax.set_xticks(list(x1) + list(x2)); ax.set_xticklabels(fams + bases, rotation=40, ha="right")
    ax.set_ylim(0, .95); ax.set_ylabel("out-of-distribution detector AUROC")
    ax.set_title("Overthinking detection transfers across MODELS, not across TASKS")
    ax.legend(loc="upper right")
    save(fig, "fig2_transfer_axes")


# ---------- Fig 3: sign flip ----------
def fig3():
    sf = jload("p3_striking.json")["sign_flip"]
    fams = sf["families"]; mat = sf["matrix"]
    M = np.array([[mat[s].get(f) if mat[s].get(f) is not None else np.nan for f in fams] for s in SIG], float)
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    im = ax.imshow(M, cmap="RdBu_r", vmin=0.2, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(fams))); ax.set_xticklabels(fams, rotation=40, ha="right")
    ax.set_yticks(range(len(SIG))); ax.set_yticklabels([s.replace("_short", "") for s in SIG])
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(M[i, j] - .5) > .18 else "black")
    cb = fig.colorbar(im, ax=ax); cb.set_label("univariate AUROC (red: ↑signal→overthink, blue: inverted)")
    ax.set_title(f"The same cheap signal means opposite things across tasks ({sf['n_flip']}/{len(SIG)} flip)")
    save(fig, "fig3_sign_flip")


# ---------- Fig 4: unify (A,B vs C control) ----------
def fig4():
    t = jload("p3_unify.json")["table"]
    A = t["A: short-budget → same model overthink"]; B = t["B: small model → large model overthink"]
    C = t["C: self-measurement → answer is wrong"]
    labels = ["A: short budget\n→ overthink", "B: small model\n→ overthink", "C [control]:\n→ wrong answer"]
    same = [A["in_dist"], B["in_dist"], C["in_dist"]]
    xt = [A["x_task"], B["x_task"], C["x_task"]]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - .2, same, .4, color=C_HOLD, label="same task (in-distribution)")
    ax.bar(x + .2, xt, .4, color=C_FAIL, label="held-out TASK family")
    ax.axhline(0.5, ls=":", c="k")
    for i in range(3):
        ax.text(i - .2, same[i] + .01, f"{same[i]:.2f}", ha="center", fontsize=9)
        ax.text(i + .2, xt[i] + .01, f"{xt[i]:.2f}", ha="center", fontsize=9, color=C_FAIL)
    for i in (0, 1):
        ax.annotate("", xy=(i + .2, xt[i] + .03), xytext=(i + .2, same[i] - .03),
                    arrowprops=dict(arrowstyle="->", color=C_FAIL, lw=2))
    ax.text(2, .87, "control does NOT collapse\n(task-locking is\noverthinking-specific)", ha="center", color=C_OK, fontweight="bold", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, .95); ax.set_ylabel("failure-detection AUROC")
    ax.set_title("Two overthinking proxies (A,B) collapse across tasks; error control (C) does not")
    ax.legend(loc="upper left")
    save(fig, "fig4_unify_tracks")


# ---------- Fig 5: within-task cross-model portability ----------
def fig5():
    cb = jload("p3_striking.json")["calib_budget"]
    fams = cb["order"]
    spec = [cb["specialist"][f] for f in fams]; glob = [cb["global_"][f] for f in fams]
    x = np.arange(len(fams))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(x - .2, spec, .4, color=C_OK, label="per-task detector")
    ax.bar(x + .2, glob, .4, color="#a1d99b", label="task-blind global detector")
    ax.axhline(0.5, ls=":", c="k")
    ms = float(np.mean(spec)); ax.axhline(ms, ls="--", c=C_OK, lw=1.3)
    ax.text(len(fams) - 1, ms + .01, f"mean {ms:.2f}", ha="right", color=C_OK, fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(fams, rotation=30, ha="right")
    ax.set_ylim(0, .85); ax.set_ylabel("AUROC on an UNSEEN model base family")
    ax.set_title("A task's overthinking signature ports to new model families (within-task)")
    ax.legend(loc="upper right")
    save(fig, "fig5_within_task_transfer")


# ---------- Fig 6: family-aware cost ----------
def fig6():
    t5 = jload("p3_results.json")["task5_family_aware"]
    fams = [f for f in t5["families"] if t5["best_method_per_family"][f]["auroc"] is not None]
    best = [t5["best_method_per_family"][f]["auroc"] for f in fams]
    worst = [t5["worst_method_per_family"][f]["auroc"] for f in fams]
    glob = [t5["global_per_family"].get(f) or np.nan for f in fams]
    x = np.arange(len(fams))
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.bar(x - .26, best, .26, color=C_OK, label="specialty (best per task)")
    ax.bar(x, glob, .26, color="#9e9e9e", label="global (one detector)")
    ax.bar(x + .26, worst, .26, color=C_FAIL, label="anti (worst per task)")
    ax.axhline(0.5, ls=":", c="k"); ax.set_ylim(0, 1)
    p = t5["pooled"]
    ax.set_title(f"Cost of the task signal: pooled best {p['specialty']} / global {p['global_pred']} / worst {p['anti_specialty']}")
    ax.set_xticks(x); ax.set_xticklabels(fams, rotation=30, ha="right")
    ax.set_ylabel("within-task CV AUROC"); ax.legend(loc="upper right", ncol=3)
    save(fig, "fig6_family_aware")


# ---------- Fig A0: answer-cap saturation ----------
def figA0():
    files = sorted(glob.glob(os.path.join(OUT, "probe_answer_cap__*.json")))
    if not files:
        return
    data = [json.load(open(f)) for f in files]
    fams = sorted({f for d in data for f in d["caps"]})
    cols = 4; rows = (len(fams) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.7 * rows), squeeze=False)
    for i, fam in enumerate(fams):
        ax = axes[i // cols][i % cols]
        for d in data:
            if fam in d["caps"]:
                caps = sorted(int(c) for c in d["caps"][fam])
                ax.plot(caps, [d["caps"][fam][str(c)] for c in caps], marker="o", label=d["model"])
        ax.set_title(fam); ax.set_xscale("log", base=2)
        ax.set_xlabel("answer cap"); ax.set_ylabel("greedy acc")
    for j in range(len(fams), rows * cols):
        axes[j // cols][j % cols].axis("off")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Per-task answer-token saturation (calibration of ANSWER_MAX_TOKENS)", fontweight="bold")
    save(fig, "figA0_answer_cap_saturation")


# ---------- Fig 7: cause vs symptom ----------
def fig7():
    r = jload("p3_robustness.json")["R4_cause_vs_symptom"]
    names = ["difficulty_only", "signals_only", "both"]
    labels = ["difficulty only\n(the CAUSE)", "behavioral signals\n(the SYMPTOM)", "both"]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.bar(x - .2, [r[n]["x_model"] for n in names], .4, color=C_HOLD, label="hold out MODEL")
    ax.bar(x + .2, [r[n]["x_task"] for n in names], .4, color=C_FAIL, label="hold out TASK")
    ax.axhline(0.5, ls=":", c="k")
    for i, n in enumerate(names):
        ax.text(i - .2, r[n]["x_model"] + .01, f"{r[n]['x_model']:.2f}", ha="center", fontsize=9)
        ax.text(i + .2, r[n]["x_task"] + .01, f"{r[n]['x_task']:.2f}", ha="center", fontsize=9, color=C_FAIL)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, .85)
    ax.set_ylabel("OOD AUROC"); ax.legend(loc="upper right")
    ax.set_title("Cause vs symptom: difficulty transfers across tasks, the behavioral signature does not")
    save(fig, "fig7_cause_symptom")


# ---------- Fig 8: tau-robustness ----------
def fig8():
    r = jload("p3_robustness.json")["R1_tau_sweep"]
    taus = sorted(float(t) for t in r)
    g = lambda k: [r[str(t) if str(t) in r else f"{t}"][k] for t in taus]
    def get(t, k):
        return r.get(str(t), r.get(f"{t:g}", r.get(f"{t}")))[k]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.plot(taus, [get(t, "model_mean") for t in taus], "o-", color=C_HOLD, lw=2, label="hold out MODEL")
    a1.plot(taus, [get(t, "task_mean") for t in taus], "s--", color=C_FAIL, lw=2, label="hold out TASK")
    a1.axhline(0.5, ls=":", c="k"); a1.set_xlabel("overthink threshold τ"); a1.set_ylabel("OOD AUROC")
    a1.set_ylim(0.4, 0.88); a1.legend(); a1.set_title("(a) Transfer asymmetry is τ-robust")
    a2.plot(taus, [get(t, "task_var") for t in taus], "o-", color=C_OK, lw=2, label="task %")
    a2.plot(taus, [get(t, "model_var") for t in taus], "s--", color=C_FAIL, lw=2, label="model %")
    a2.set_xlabel("overthink threshold τ"); a2.set_ylabel("share of signature variance")
    a2.set_ylim(0, 0.8); a2.legend(); a2.set_title("(b) Variance split is τ-robust")
    save(fig, "fig8_robust_tau")


def main():
    for fn in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, figA0]:
        try:
            fn()
        except Exception as e:
            import traceback; print(f"[ERR] {fn.__name__}: {traceback.format_exc()[-400:]}")
    print("\npaper figures in", PAP)


if __name__ == "__main__":
    main()
