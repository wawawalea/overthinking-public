"""A7 -- Per-task positive counts + dense-family sign-flip recount. Closes breadth overstatement.

WHY: the paper says 'eight task families' but regression has 2 positives and several
flips run through tiny cells (counting 29). Disclose the counts, and recount the
'11/11 sign flips' over only the families with enough positives to be reliable.

Expected (agent-verified): 6 of 8 families have >=70 positives; recounting the flip
over those dense families gives ~9-10/11 (not 11/11); regression is null (2 pos).

Output: out/tts/rev_a7_positive_counts.json
"""
import numpy as np, pandas as pd
import _revcommon as RC
from _revcommon import SIG, SEEDS
import analysis_common as AC

DENSE_MIN = 70   # families with >= this many pooled positives are 'reliable'


def per_family_counts(df):
    rows = {}
    for fam, g in df.groupby("family"):
        per_seed = {int(s): int(g[g.seed == s].is_overthink.sum()) for s in SEEDS}
        rows[fam] = {"n_pos_total": int(g.is_overthink.sum()), "n": int(len(g)),
                     "rate": round(float(g.is_overthink.mean()), 4), "per_seed": per_seed}
    return rows


def sign_flip_recount(df, families):
    """For each signal, univariate AUROC within each family (pooled models+seeds);
    a signal 'flips' if min<0.5<max across the given families. Returns per-signal detail."""
    aucs = {sig: {} for sig in SIG}
    for fam in families:
        g = df[df.family == fam]
        for sig in SIG:
            aucs[sig][fam] = AC.auroc_simple(g.is_overthink.values, g[sig].values)
    detail, n_flip = {}, 0
    for sig in SIG:
        vals = np.array([aucs[sig][f] for f in families], dtype=float)
        vals = vals[~np.isnan(vals)]
        flips = bool(vals.min() < 0.5 < vals.max()) if len(vals) else False
        n_flip += int(flips)
        detail[sig] = {"flips": flips, "min": round(float(vals.min()), 3) if len(vals) else None,
                       "max": round(float(vals.max()), 3) if len(vals) else None}
    return n_flip, detail


def main():
    df = RC.load_instances()
    counts = per_family_counts(df)
    dense = sorted([f for f, r in counts.items() if r["n_pos_total"] >= DENSE_MIN])
    all_fams = sorted(counts)
    n_all, det_all = sign_flip_recount(df, all_fams)
    n_dense, det_dense = sign_flip_recount(df, dense)
    out = {"per_family": counts, "dense_families": dense, "dense_min_positives": DENSE_MIN,
           "n_flip_all_families": n_all, "n_flip_dense_only": n_dense,
           "flip_detail_dense": det_dense}
    RC.write_json("a7_positive_counts", out)
    print(f"dense families (>={DENSE_MIN} pos): {dense}")
    print(f"sign-flip count: all families {n_all}/11  |  dense only {n_dense}/11")
    for f, r in sorted(counts.items(), key=lambda kv: -kv[1]["n_pos_total"]):
        print(f"  {f:<14} n_pos={r['n_pos_total']:<5} rate={r['rate']}")


if __name__ == "__main__":
    main()
