"""Phase 2 -- the four headline analyses under the greedy sign-flip label (an independent
second label), plus greedy-vs-k24 concordance. Track-A only.

The greedy-flip label is decode-level (greedy right at 512, wrong at 4096, in >=2 of 3 seeds)
and carries no sampled-rate information, so agreement with k24 is a genuine cross-label check.
Analyses run on the k=24-averaged signal features paired with the greedy label. Families with
< 10 greedy-flip positives are marked "insufficient" instead of reporting an AUROC.

Output: out/tts/rev2_greedy_flip.json
"""
import json, os
import numpy as np, pandas as pd
import _revcommon as RC
import labels as L
import rev2_common as RV

OUT = "out/tts/rev2_greedy_flip.json"
MIN_POS = 10


def build_greedy_frame():
    df = RC.load_instances()
    df = df[df.model.isin(L.TA)].copy()
    feat = L.label_k24(df, strict=True)          # pooled k=24 features (signals averaged) + k24 label
    feat["base"] = feat["base_family"]
    bb = pd.read_parquet("out/tts/p3_by_budget.parquet")
    gf = L.label_greedy_flip(bb, min_seeds=2)
    key = ["model", "task", "family", "problem_id"]
    g = (feat.drop(columns=["is_overthink", "MU"])
             .merge(gf[key + ["is_overthink", "n_flip_seeds"]], on=key, how="inner"))
    return g, feat, gf


def mark_insufficient(within, min_pos=MIN_POS):
    out = {}
    for fam, r in within["per_family"].items():
        if r["n_pos"] < min_pos:
            out[fam] = {"auroc": "insufficient", "n_pos": r["n_pos"], "n": r["n"]}
        else:
            out[fam] = r
    within = dict(within); within["per_family"] = out
    return within


def concordance(feat, gf):
    """Per family + pooled: Jaccard and conditional probabilities between greedy-flip positives
    and k24-strict positives, over the shared (model,task,problem_id) instance grid."""
    key = ["model", "task", "problem_id"]
    k = feat[["family"] + key + ["is_overthink"]].rename(columns={"is_overthink": "k24"})
    g = gf[["family"] + key + ["is_overthink"]].rename(columns={"is_overthink": "greedy"})
    m = k.merge(g, on=["family"] + key, how="inner")

    def stats(sub):
        a = set(map(tuple, sub[sub.k24 == 1][key].values.tolist()))
        b = set(map(tuple, sub[sub.greedy == 1][key].values.tolist()))
        inter = len(a & b); union = len(a | b)
        return {"n_k24": len(a), "n_greedy": len(b), "n_both": inter,
                "jaccard": round(inter / union, 4) if union else None,
                "p_k24_given_greedy": round(inter / len(b), 4) if b else None,
                "p_greedy_given_k24": round(inter / len(a), 4) if a else None}

    per_family = {fam: stats(sub) for fam, sub in m.groupby("family")}
    return {"pooled": stats(m), "per_family": per_family, "n_instances": int(len(m))}


def main():
    g, feat, gf = build_greedy_frame()
    print(f"greedy frame rows={len(g)} positives={int(g.is_overthink.sum())}", flush=True)
    res = {
        "n_rows": int(len(g)), "n_positive": int(g.is_overthink.sum()),
        "transfer_asymmetry": RV.transfer_asymmetry(g, min_pos=MIN_POS),
        "variance_decomp": RV.variance_decomp(g),
        "sign_flip": RV.sign_flip_analysis(g, min_fam_pos=MIN_POS),
        "within_task": mark_insufficient(RV.within_task_analysis(g)),
        "concordance_greedy_vs_k24strict": concordance(feat, gf),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"label": "greedy_flip", "min_pos_for_report": MIN_POS, "results": res},
              open(OUT, "w"), indent=2,
              default=lambda o: float(o) if isinstance(o, np.floating) else int(o))
    ta = res["transfer_asymmetry"]; sf = res["sign_flip"]; wt = res["within_task"]
    print(f"transfer: task={ta['task_mean']} base={ta['base_mean']} asym={ta['asymmetry_base_minus_task']}")
    print(f"variance type2: task={res['variance_decomp'].get('type2',{}).get('task')} "
          f"model={res['variance_decomp'].get('type2',{}).get('model')} (minpos={res['variance_decomp'].get('minpos')})")
    print(f"sign_flip: {sf['n_flip']}/{sf['n_signals']} over {sf['n_families_used']} families ({sf['families_used']})")
    print(f"within task_identity={wt['task_identity_pooled']} signals+onehot={wt['signals_plus_taskonehot_pooled']}")
    print("concordance pooled:", res["concordance_greedy_vs_k24strict"]["pooled"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
