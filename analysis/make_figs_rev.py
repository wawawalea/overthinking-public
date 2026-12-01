"""Figures for the O1 utility (Pareto) and O2 cheap-difficulty experiments.
Writes vector PDFs into figs_rev/ and copies to figures/."""
import json, os, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
OUT = "out/tts"; FIG = "figs_rev"; os.makedirs(FIG, exist_ok=True)


def fig_o1():
    # A1: DECOUPLED decide/score held-out utility (rev_a1_utility_heldout.json) replaces the
    # same-seed o1_utility.json that scored each policy on the estimates its decisions used (T3).
    r = json.load(open(os.path.join(OUT, "rev_a1_utility_heldout.json")))
    a = r["anchors"]; tl = a["tok_long"]["mean"]
    al, ash, ts = a["acc_long"]["mean"], a["acc_short"]["mean"], a["tok_short"]["mean"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), gridspec_kw={"width_ratios": [1.45, 1]})
    # panel (a): compute-accuracy frontier
    style = {
        "oracle": ("held-out MU-oracle", "#111111", "-", 2.2),
        "behavioral_global": ("behavioral monitor (11 signals)", "#2ca02c", "-", 2.0),
        "cheap_difficulty_deployable": ("cheap-difficulty router (deployable)", "#ff7f0e", "--", 2.0),
        "confidence_per_model": ("confidence monitor, per model (baseline)", "#d62728", "--", 2.0),
    }
    for m, (lab, c, ls, lw) in style.items():
        cur = r["avg_curves"][m]
        tok = np.array(cur["tok"]) / tl * 100; acc = np.array(cur["acc"])
        ax.plot(tok, acc, ls, color=c, lw=lw, label=lab, zorder=3 if "oracle" in m else 2)
    ax.scatter([100], [al], color="k", marker="s", s=55, zorder=5)
    ax.annotate("always-long", (100, al), textcoords="offset points", xytext=(-8, -14), ha="right", fontsize=8.5)
    ax.scatter([ts / tl * 100], [ash], color="k", marker="D", s=45, zorder=5)
    ax.annotate("always-short", (ts / tl * 100, ash), textcoords="offset points", xytext=(8, 4), fontsize=8.5)
    ax.axhline(al, color="grey", lw=0.7, ls=":", zorder=1); ax.axvline(50, color="grey", lw=0.7, ls=":", zorder=1)
    ax.set_xlabel("expected thinking tokens (% of always-long compute)")
    ax.set_ylabel("expected accuracy")
    ax.set_xlim(25, 103); ax.set_ylim(ash - 0.02, 0.90)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.95)
    ax.set_title("(a) Compute--accuracy frontier (pooled, 3 seeds)", fontsize=10)
    # panel (b): calibration axis at 50% compute (same features, vary calibration)
    ap = r["acc_points"]
    groups = [("behavioral\n(11 signals)", ["behavioral_per_task", "behavioral_per_model", "behavioral_global"],
               ["#a1d99b", "#41ab5d", "#005a32"]),
              ("confidence\n(1 signal)", ["confidence_per_task", "confidence_per_model"], ["#fcae91", "#cb181d"])]
    xs, vals, errs, cols, lbls, ticks, tickpos = [], [], [], [], [], [], []
    x = 0
    for gname, mons, gc in groups:
        for m, c in zip(mons, gc):
            xs.append(x); vals.append(ap[m]["acc@50"]["mean"]); errs.append(ap[m]["acc@50"]["std"])
            cols.append(c); lbls.append(m.split("_")[-1]); x += 1
        tickpos.append(np.mean(xs[-len(mons):])); ticks.append(gname); x += 0.7
    ax2.bar(xs, vals, yerr=errs, color=cols, capsize=2, width=0.8)
    for xi, v in zip(xs, vals): ax2.text(xi, v + 0.004, f"{v:.3f}", ha="center", fontsize=7.5)
    for xi, l in zip(xs, lbls): ax2.text(xi, ash - 0.005, l, ha="center", va="top", fontsize=7.5, rotation=0)
    ax2.set_xticks(tickpos); ax2.set_xticklabels(ticks, fontsize=9)
    ax2.set_ylim(ash - 0.03, 0.80); ax2.set_ylabel("accuracy @ 50% compute")
    ax2.axhline(ap["confidence_per_model"]["acc@50"]["mean"], color="grey", lw=0.7, ls=":")
    ax2.set_title("(b) Calibration axis (features fixed)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_o1_pareto.pdf"))
    plt.close(fig)


def fig_o2():
    r = json.load(open(os.path.join(OUT, "o2_cheap_difficulty.json")))
    A = r["aggregate"]
    # panel a: in-dist AUROC bars; panel b: transfer x-task vs x-model
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.0))
    items = [("behavioral\nsignals (11)", "signals", "#2ca02c"),
             ("expensive\ndiff $P_{2048}$", "expensive_diff_2048", "#7f7f7f"),
             ("cheap diff\n$P_{512}$", "cheap_Pshort", "#ff7f0e"),
             ("cheap diff\n(regr.)", "cheap_pred", "#ffbb78")]
    labs = [i[0] for i in items]
    ind = A["indist"]
    means = [ind[i[1]]["mean"] for i in items]; errs = [ind[i[1]]["std"] for i in items]
    ax1.bar(range(len(items)), means, yerr=errs, color=[i[2] for i in items], capsize=3)
    ax1.axhline(0.5, color="k", lw=0.7, ls=":")
    ax1.set_xticks(range(len(items))); ax1.set_xticklabels(labs, fontsize=8)
    ax1.set_ylabel("in-dist AUROC (overthinking)"); ax1.set_ylim(0.45, 0.85)
    for i, v in enumerate(means): ax1.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax1.set_title("(a) Detecting overthinking", fontsize=10)
    tr = A["transfer"]; x = np.arange(len(items)); w = 0.38
    xt = [tr[i[1]]["x_task"]["mean"] for i in items]; xte = [tr[i[1]]["x_task"]["std"] for i in items]
    xm = [tr[i[1]]["x_model"]["mean"] for i in items]; xme = [tr[i[1]]["x_model"]["std"] for i in items]
    ax2.bar(x - w/2, xt, w, yerr=xte, color="#d62728", capsize=3, label="held-out task family")
    ax2.bar(x + w/2, xm, w, yerr=xme, color="#1f77b4", capsize=3, label="held-out base family")
    ax2.axhline(0.5, color="k", lw=0.7, ls=":")
    ax2.set_xticks(x); ax2.set_xticklabels(labs, fontsize=8)
    ax2.set_ylabel("OOD AUROC"); ax2.set_ylim(0.45, 0.85)
    ax2.legend(fontsize=8, loc="upper right"); ax2.set_title("(b) Transfer across axes", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_o2_cheap_diff.pdf"))
    plt.close(fig)


def main():
    fig_o1(); fig_o2()
    for f in ["fig_o1_pareto.pdf", "fig_o2_cheap_diff.pdf"]:
        shutil.copy(os.path.join(FIG, f), os.path.join("figures", f))
    print("wrote + copied fig_o1_pareto.pdf, fig_o2_cheap_diff.pdf")


if __name__ == "__main__":
    main()
