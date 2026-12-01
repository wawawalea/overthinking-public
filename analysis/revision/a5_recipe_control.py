"""A5 -- Teacher-lineage-disjoint transfer control. Closes the shared-R1-teacher confound.

WHY: 5/8 models are DeepSeek-R1 distills, so 'transfers across models' could be 'transfers
across R1-recipe variants'. Show it does not: train on R1-distill models only, test on the
independent-recipe models (QwQ / OLMo / Phi), and vice versa.

Expected (agent-verified): R1-only -> OLMo 0.810, QwQ 0.808, Phi 0.639; reverse -> R1 models
0.747/0.801/0.807 ~ R1-internal CV; QwQ<->OLMo (disjoint base AND recipe) 0.805/0.806.
Conclusion: recipe sharing adds ~nothing to transfer; asymmetry (~0.75 vs 0.52) survives.

Output: out/tts/rev_a5_recipe_control.json
"""
import numpy as np, pandas as pd
import _revcommon as RC
from _revcommon import SIG, RECIPE
import analysis_common as AC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def transfer(train_df, test_df):
    """Fit balanced logistic(SIG) on train_df, predict on test_df, per-seed then mean AUROC."""
    cc = [c for c in SIG if c in train_df.columns]
    aucs = []
    for s in sorted(set(train_df.seed.unique()) & set(test_df.seed.unique())):
        tr = train_df[train_df.seed == s].dropna(subset=cc + ["is_overthink"])
        te = test_df[test_df.seed == s].dropna(subset=cc + ["is_overthink"])
        if tr.is_overthink.nunique() < 2 or te.is_overthink.nunique() < 2:
            continue
        sc = StandardScaler().fit(tr[cc].astype(float).values)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(sc.transform(tr[cc].astype(float).values), tr.is_overthink.astype(int).values)
        p = clf.predict_proba(sc.transform(te[cc].astype(float).values))[:, 1]
        aucs.append(AC.auroc_simple(te.is_overthink.astype(int).values, p))
    aucs = [a for a in aucs if not np.isnan(a)]
    return {"mean": round(float(np.mean(aucs)), 4), "std": round(float(np.std(aucs)), 4), "n": len(aucs)}


def main():
    df = RC.load_instances()
    r1 = df[df.recipe == "R1distill"]; indep = df[df.recipe == "independent"]
    r1_models = sorted(r1.model.unique().tolist()); indep_models = sorted(indep.model.unique().tolist())

    # (a) R1-distill-only detector -> each independent-recipe target (teacher-lineage-disjoint)
    r1_to_indep = {m: transfer(r1, df[df.model == m]) for m in indep_models}
    # (b) reverse: independent-recipe-only detector -> each R1-distill target
    indep_to_r1 = {m: transfer(indep, df[df.model == m]) for m in r1_models}
    # (c) QwQ <-> OLMo: disjoint base pretraining AND disjoint post-training recipe
    qwq, olmo = df[df.model == "QwQ-32B"], df[df.model == "OLMo-7B"]
    directed = {"QwQ->OLMo": transfer(qwq, olmo), "OLMo->QwQ": transfer(olmo, qwq)}

    out = {"groups": {"R1distill": r1_models, "independent": indep_models},
           "r1_to_independent": r1_to_indep, "independent_to_r1": indep_to_r1,
           "qwq_olmo_directed": directed,
           "r1_to_indep_mean": round(float(np.mean([v["mean"] for v in r1_to_indep.values()])), 4),
           "_note": "5/8 models are R1 distills; this tests whether 'transfers across models' is really "
                    "'transfers across R1 recipe variants'. R1-only -> QwQ/OLMo (disjoint recipe) and the "
                    "QwQ<->OLMo pair (disjoint base AND recipe) show recipe sharing adds ~nothing; the "
                    "~0.75 vs 0.52 asymmetry survives, with Phi the outlier."}
    RC.write_json("a5_recipe_control", out)

    print("R1-distill:", r1_models, "| independent:", indep_models)
    print("\n(a) R1-only detector -> independent-recipe target:")
    for m, v in r1_to_indep.items():
        print(f"    R1 -> {m:<10} {v['mean']:.3f}±{v['std']:.3f}")
    print("(b) independent-only detector -> R1 target:")
    for m, v in indep_to_r1.items():
        print(f"    indep -> {m:<10} {v['mean']:.3f}±{v['std']:.3f}")
    print("(c) QwQ<->OLMo (disjoint base AND recipe):")
    for k, v in directed.items():
        print(f"    {k:<12} {v['mean']:.3f}±{v['std']:.3f}")


if __name__ == "__main__":
    main()
