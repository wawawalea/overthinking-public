#!/usr/bin/env python3
"""Generate every table in the supplement straight from out/tts/*.json.

Nothing in supp_tables.tex is typed by hand, so the supplement cannot drift
from the results the main paper cites.

Run from the repo root:
    python3 figures/make_supp_tables.py
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "out" / "tts"


def J(name):
    return json.loads((OUT / f"{name}.json").read_text())


matched = J("rev_a3_matched_transfer")
matched24 = J("rev2_matched_k24")
flip = J("rev2_flip_detail")
unify = J("p3_unify")
ctrl = J("a_control_transfer")
rob = J("p3_robustness")

PRETTY = {"science_mc": "GPQA", "scienceqa": "ScienceQA", "gsm8k": "GSM8K",
          "math": "MATH", "livecodebench": "LiveCodeBench", "logic": "logic",
          "counting": "counting", "regression": "regression"}
SIG = {"conf_short": "confidence", "sc_entropy_short": "entropy",
       "agreement_short": "agreement", "think_tokens_short": "length",
       "frac_closed_short": r"\verb|</think>| closed", "mk_wait_short": '``wait\'\'',
       "mk_but_short": '``but\'\'', "mk_actually_short": '``actually\'\'',
       "mk_hmm_short": '``hmm\'\'', "mk_alternatively_short": '``alternatively\'\'',
       "mk_recheck_short": '``recheck\'\''}

L = []
add = L.append

# ---------------------------------------------------------------- S1 matched
pm = matched["paired_matched"]
add(r"\begin{table*}[t]\centering")
add(r"\caption{\textbf{Matched-population transfer} (per-seed label). Each row is a")
add(r"(model, family) cell scored both ways, so the two legs are evaluated on the")
add(rf"same population. Macro means over {pm['n_cells']} cells: cross-model")
add(rf"$\mathbf{{{pm['x_model_macro']:.3f}}}$ vs cross-task $\mathbf{{{pm['x_task_macro']:.3f}}}$,")
add(rf"gap $\mathbf{{{pm['gap']:.3f}}}$ (Wilcoxon signed-rank $W={pm['wilcoxon_stat']:.0f}$,")
_m, _e = f"{pm['wilcoxon_p']:.1e}".split("e")
add(rf"$p={_m}\times 10^{{{int(_e)}}}$).}}")
add(r"\label{tab:supp-matched}")
add(r"{\small\begin{tabular}{lccc}")
add(r"\toprule")
add(r"family & cross-model & cross-task & $n$ \\")
add(r"\midrule")
for f, v in sorted(pm["per_family"].items(), key=lambda kv: -kv[1]["n"]):
    add(f"{PRETTY.get(f, f)} & {v['x_model']:.3f} & {v['x_task']:.3f} & {v['n']} \\\\")
add(r"\midrule")
add(rf"macro mean & {pm['x_model_macro']:.3f} & {pm['x_task_macro']:.3f} & {pm['n_cells']} \\")
add(r"\bottomrule")
add(r"\end{tabular}}")
add(r"\end{table*}")
add("")

# ---------------------------------------------------------------- S2 flip pairs
add(r"\begin{table*}[t]\centering")
add(r"\caption{\textbf{The seven signals that change sign} under the denoised")
add(r"($k{=}24$) label. For each, the task family where it points one way and the")
add(r"family where it points the other, with the univariate \auroc{} at each end.")
add(r"A value below $0.5$ means more signal predicts \emph{less} overthinking.}")
add(r"\label{tab:supp-flip}")
add(r"{\small\begin{tabular}{lcccc}")
add(r"\toprule")
add(r"signal & family & \auroc{} & family & \auroc{} \\")
add(r"\midrule")
for k, v in flip["k24_flip_pairs"].items():
    add(f"{SIG.get(k, k)} & {PRETTY.get(v['family_low'], v['family_low'])} & "
        f"{v['auroc_low']:.3f} & {PRETTY.get(v['family_high'], v['family_high'])} & "
        f"{v['auroc_high']:.3f} \\\\")
add(r"\bottomrule")
add(r"\end{tabular}}")
add(r"\end{table*}")
add("")

# ---------------------------------------------------------------- S3 control arms
t = unify["table"]
add(r"\begin{table*}[t]\centering")
add(r"\caption{\textbf{The same pipeline on three prediction targets.} Only the")
add(r"overthinking target collapses across tasks. Arm C is the wrong-answer control:")
add(rf"{unify['C_signal_flips']} of its cues still flip across families, but the dominant")
add(r"confidence signal does not, so the multivariate detector ports anyway.}")
add(r"\label{tab:supp-control}")
add(r"{\small\begin{tabular}{lccc}")
add(r"\toprule")
add(r"target & in-dist. & cross-model & cross-task \\")
add(r"\midrule")
for name, v in t.items():
    lab = name.split(":")[0]
    desc = name.split(":", 1)[1].strip().replace("→", r"$\to$").replace("→", r"$\to$")
    xm = v["x_model"]
    xm = f"{xm:.3f}" if isinstance(xm, (int, float)) else str(xm)
    add(f"{lab}: {desc} & {v['in_dist']:.3f} & {xm} & {v['x_task']:.3f} \\\\")
add(r"\bottomrule")
add(r"\end{tabular}}")
add(r"\end{table*}")
add("")

# ---------------------------------------------------------------- S4 control per-family
add(r"\begin{table*}[t]\centering")
add(r"\caption{\textbf{Wrong-answer control, family by family} (leave-one-task-out).")
add(rf"Pooled OOD \auroc{{}} ${ctrl['ood_auroc_pooled']:.3f}$, macro-averaged")
add(rf"${ctrl['ood_auroc_mean']:.3f}$, in-distribution ${ctrl['in_distribution_auroc']:.3f}$")
add(rf"over $n={ctrl['n']}$ instances and {len(ctrl['models'])} models.")
add(r"The macro mean is the number the main text compares against, because pooling")
add(r"lets the large families carry the score.}")
add(r"\label{tab:supp-control-fam}")
add(r"{\small\begin{tabular}{lccc}")
add(r"\toprule")
add(r"family & $n_{\text{test}}$ & positives & OOD \auroc{} \\")
add(r"\midrule")
for f, v in ctrl["per_family"].items():
    a = v["auroc_ood"]
    cell = "--" if a != a else f"{a:.3f}"          # NaN check
    note = r"$^{\dagger}$" if a != a else ""
    add(f"{PRETTY.get(f, f)}{note} & {v['n_test']} & {v['n_overthink']} & {cell} \\\\")
add(r"\bottomrule")
add(r"\end{tabular}}")
add(r"\par\smallskip{\footnotesize $^{\dagger}$degenerate train/test labels: no positives.}")
add(r"\end{table*}")
add("")

# ---------------------------------------------------------------- S5 robustness
r1, r4, r5 = rob["R1_tau_sweep"], rob["R4_cause_vs_symptom"], rob["R5_bootstrap95"]
add(r"\begin{table*}[t]\centering")
add(r"\caption{\textbf{Robustness suite} (per-seed label; all re-analysis, no new")
add(r"generation). \textbf{Top:} the model-vs-task gap under four thresholds $\tau$.")
add(r"\textbf{Bottom:} decomposing the detector into difficulty and behavioral")
add(r"signals. Difficulty transfers on both axes but costs the budget early stopping")
add(r"is trying to save.}")
add(r"\label{tab:supp-robust}")
add(r"{\small\begin{tabular}{lcccc}")
add(r"\toprule")
add(r"$\tau$ & cross-model & cross-task & task var. & model var. \\")
add(r"\midrule")
for tau, v in sorted(r1.items(), key=lambda kv: float(kv[0])):
    add(f"{float(tau):.2f} & {v['model_mean']:.3f} & {v['task_mean']:.3f} & "
        f"{v['task_var']:.2f} & {v['model_var']:.2f} \\\\")
add(r"\midrule")
add(r"features & in-dist. & cross-model & cross-task & \\")
add(r"\midrule")
for name, key in [("difficulty only", "difficulty_only"), ("signals only", "signals_only"),
                  ("both", "both")]:
    v = r4[key]
    add(f"{name} & {v['in_dist']:.3f} & {v['x_model']:.3f} & {v['x_task']:.3f} & \\\\")
add(r"\bottomrule")
add(r"\end{tabular}}")
add(r"\end{table*}")
add("")

# ---------------------------------------------------------------- S6 threshold-free
r2 = rob["R2_continuous_bestrho"]
add(r"\begin{table*}[t]\centering")
add(r"\caption{\textbf{Threshold-free check.} Best")
add(r"$|\mathrm{Spearman}(\text{signal},\mathrm{MU})|$ per model and per task, with no")
add(r"label and no threshold. Across models the value is uniform; across tasks it")
add(r"swings by a factor of six. The task-vs-model asymmetry is therefore not an")
add(r"artifact of thresholding $\mathrm{MU}$ at $\tau$.}")
add(r"\label{tab:supp-rho}")
add(r"{\small\begin{tabular}{lc@{\hspace{2em}}lc}")
add(r"\toprule")
add(r"model & $|\rho|$ & task & $|\rho|$ \\")
add(r"\midrule")
bm = sorted(r2["by_model"].items(), key=lambda kv: -kv[1])
bt = sorted(r2["by_task"].items(), key=lambda kv: -kv[1])
for i in range(max(len(bm), len(bt))):
    lm = f"{bm[i][0]} & {bm[i][1]:.3f}" if i < len(bm) else " & "
    lt = f"{PRETTY.get(bt[i][0], bt[i][0])} & {bt[i][1]:.3f}" if i < len(bt) else " & "
    add(f"{lm} & {lt} \\\\")
add(r"\midrule")
add(rf"range & {min(v for _, v in bm):.2f}--{max(v for _, v in bm):.2f} & range & "
    rf"{min(v for _, v in bt):.2f}--{max(v for _, v in bt):.2f} \\")
add(r"\bottomrule")
add(r"\end{tabular}}")
add(r"\end{table*}")

(HERE / "supp_tables.tex").write_text("\n".join(L) + "\n")

print(f"matched cells (per-seed) : {pm['n_cells']}  gap {pm['gap']:.4f}  p={pm['wilcoxon_p']:.2e}")
print(f"matched cells (denoised) : {matched24['n_matched_cells']} < gate {matched24['gate_threshold']} -> skipped")
print(f"flip pairs               : {len(flip['k24_flip_pairs'])}")
print(f"control arms             : {list(unify['table'])}")
print(f"control per-family       : pooled {ctrl['ood_auroc_pooled']:.4f} macro {ctrl['ood_auroc_mean']:.4f}")
print(f"bootstrap CIs            : model {r5['model_mean_ci']}  task {r5['task_mean_ci']}")
print("wrote supp_tables.tex")
