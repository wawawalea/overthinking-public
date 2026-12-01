"""Phase 7d -- k=64 GPQA top-up analysis.

Reads the separately-aggregated k=64 parquets (out/tts/k64_instances.parquet,
out/tts/k64_by_budget.parquet -- produced by running a_aggregate_p3.py with P3_GEN_DIR=
data/tts/gen_k64) and, per family and model on the k64 cells, reports the tau=0.10 overthink
rate at k=64 alongside the k=8 and k=24 rates on the SAME (model, family) subset, plus the
equal-p binomial null at k=8 and k=64 (Phase-3 parameterized code).

Pre-registered reading (recorded verbatim in the log):
  if the GPQA (science_mc) rate collapses toward its null under k=64, the noise-dominated
  classification is confirmed; if the rate is stable, GPQA is a dense-but-undetectable regime
  and the within-task 0.54 is an open problem, not a failure.

Output: out/tts/rev2_k64_gpqa.json
"""
import json, os
import numpy as np, pandas as pd
import _revcommon as RC
import a4_label_reliability as A4
import labels as L

OUT = "out/tts/rev2_k64_gpqa.json"
K64_INST = "out/tts/k64_instances.parquet"
K64_BB = "out/tts/k64_by_budget.parquet"
K64_MODELS = ["7B", "14B", "OLMo-7B"]
K64_FAMS = ["science_mc", "scienceqa"]
TAU = 0.10


def per_seed_rate(df):
    """tau=0.10 overthink rate on a per-seed instance frame (mean of is_overthink over instances,
    averaged across seeds present)."""
    d = df.dropna(subset=["P_short", "P_long"]).copy()
    d["is_overthink"] = L.label_k8(d)
    return round(float(d.groupby("seed").is_overthink.mean().mean()), 4), int(len(d))


def null_rate(df, k):
    """Mean equal-p binomial null overthink rate over the instances in df, at sample count k."""
    d = df.dropna(subset=["P_short", "P_long"]).copy()
    bn = A4.binomial_null_rates(d.assign(family="_all"), k=k)
    return round(float(bn["_all"]["binomial_null_rate"]), 4)


def main():
    if not (os.path.exists(K64_INST) and os.path.exists(K64_BB)):
        raise SystemExit(f"missing {K64_INST} / {K64_BB}; run a_aggregate_p3.py on gen_k64 first")
    k64 = pd.read_parquet(K64_INST)
    k64bb = pd.read_parquet(K64_BB)
    # p3 reference frames restricted to the k64 subset (same models x families)
    p3 = RC.load_instances()  # per-seed, na-filtered, Track-A
    p3sub = p3[p3.model.isin(K64_MODELS) & p3.family.isin(K64_FAMS)].copy()

    n_by_k = int(k64bb.n_sampled.mode().iloc[0]) if len(k64bb) else None
    covered = k64.groupby(["family", "model"]).size().reset_index(name="n").query("n>0")

    rows = {}
    for fam in K64_FAMS:
        fam_cells = {}
        k64_f = k64[k64.family == fam]
        p3_f = p3sub[p3sub.family == fam]
        if len(k64_f):
            r64, n64 = per_seed_rate(k64_f)
            r8, n8 = per_seed_rate(p3_f)
            r24 = round(float(L.label_k24(p3_f, strict=True).is_overthink.mean()), 4) if len(p3_f) else None
            null8 = null_rate(p3_f, 8) if len(p3_f) else None
            null64 = null_rate(k64_f, 64)
            fam_cells["_pooled"] = {"k8_rate": r8, "k24_rate": r24, "k64_rate": r64,
                                    "k8_null": null8, "k64_null": null64,
                                    "n_k64_inst": n64, "n_k8_inst": n8}
        for m in K64_MODELS:
            k64_c = k64_f[k64_f.model == m]; p3_c = p3_f[p3_f.model == m]
            if not len(k64_c):
                continue
            r64, n64 = per_seed_rate(k64_c)
            r8, n8 = per_seed_rate(p3_c) if len(p3_c) else (None, 0)
            r24 = round(float(L.label_k24(p3_c, strict=True).is_overthink.mean()), 4) if len(p3_c) else None
            fam_cells[m] = {"k8_rate": r8, "k24_rate": r24, "k64_rate": r64,
                            "k64_null": null_rate(k64_c, 64), "n_k64_inst": n64}
        rows[fam] = fam_cells

    # pre-registered reading for GPQA (science_mc)
    reading = None
    if "science_mc" in rows and "_pooled" in rows["science_mc"]:
        c = rows["science_mc"]["_pooled"]
        if c["k64_rate"] is not None and c["k64_null"] is not None:
            ratio = round(c["k64_rate"] / c["k64_null"], 3) if c["k64_null"] > 0 else None
            collapsed = (ratio is not None and ratio <= 1.1)
            reading = {
                "gpqa_k8_rate": c["k8_rate"], "gpqa_k24_rate": c["k24_rate"], "gpqa_k64_rate": c["k64_rate"],
                "gpqa_k64_null": c["k64_null"], "gpqa_k64_obs_null_ratio": ratio,
                "verdict": ("noise-dominated confirmed: GPQA rate collapses toward its null under k=64"
                            if collapsed else
                            "GPQA is a dense-but-undetectable regime; within-task 0.54 is an open problem, not a failure"),
                "collapsed_toward_null": bool(collapsed)}

    out = {"k64_n_sampled_mode": n_by_k, "cells_covered": covered.to_dict(orient="records"),
           "rates": rows, "preregistered_reading": reading,
           "_note": "k64 uses budgets {512,4096} only; MU=P(4096)-P(512), tau=0.10. k8/k24 computed "
                    "on the same (model,family) subset from p3_instances. Nulls are equal-p binomial "
                    "at the stated k via the Phase-3 parameterized a4 code."}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=2, default=float)
    print("wrote", OUT)
    print("k64 n_sampled mode:", n_by_k)
    for fam in rows:
        if "_pooled" in rows[fam]:
            c = rows[fam]["_pooled"]
            print(f"  {fam:<12} k8={c['k8_rate']} k24={c['k24_rate']} k64={c['k64_rate']}  "
                  f"null8={c['k8_null']} null64={c['k64_null']}")
    if reading:
        print("\nPREREGISTERED READING:", reading["verdict"])


if __name__ == "__main__":
    main()
