"""Phase 3 aggregation (seed-aware). Reads data/tts/gen_p3/*.parquet and produces:
  out/tts/p3_by_budget.parquet  — one row per (seed, model, family, task, problem_id, budget)
  out/tts/p3_instances.parquet  — one row per (seed, model, family, task, problem_id)

Same Track-A definitions as a_aggregate (short=512, long=4096, diff=2048, tau=0.10),
but keyed by seed and carrying the new families + correct_answer_only audit field.
"""
import glob
import os
import numpy as np
import pandas as pd

from a_aggregate import _norm_answer, _entropy, MARKERS, SHORT, LONG, DIFF_B, TAU

GEN_DIR = os.environ.get("P3_GEN_DIR", "data/tts/gen_p3")
OUT_DIR = "out/tts"
BY_BUDGET_NAME = os.environ.get("P3_BY_BUDGET_NAME", "p3_by_budget.parquet")
INSTANCES_NAME = os.environ.get("P3_INSTANCES_NAME", "p3_instances.parquet")


# Only the columns aggregation needs — EXCLUDES the heavy answer_text/thinking_text
# blobs (~8 KB/row) so 2.5k shards / ~2M rows fit in login-node memory.
_NEEDED = ["seed", "model", "task", "family", "problem_id", "budget", "sample_idx",
           "answer", "correct", "correct_answer_only", "answer_type", "answer_logprob",
           "thinking_tokens_used", "closed_think", "forced_answer",
           "mk_wait", "mk_but", "mk_actually", "mk_hmm", "mk_alternatively", "mk_recheck"]


def load_all():
    import pyarrow.parquet as pq
    files = sorted(glob.glob(os.path.join(GEN_DIR, "*.parquet")))
    if not files:
        raise SystemExit(f"no gen_p3 parquet shards found in {GEN_DIR}")
    dfs = []
    for f in files:
        try:
            avail = set(pq.ParquetFile(f).schema.names)
            cols = [c for c in _NEEDED if c in avail]
            d = pd.read_parquet(f, columns=cols)
            if "correct_answer_only" not in d.columns:
                d["correct_answer_only"] = d["correct"]
            dfs.append(d)
        except Exception as e:
            print(f"[warn] skip unreadable {f}: {e}")
    df = pd.concat(dfs, ignore_index=True)
    if "seed" not in df.columns:
        df["seed"] = 1234
    print(f"loaded {len(df)} rows from {len(files)} shards; seeds={sorted(df.seed.unique())}")
    return df


def per_budget(df):
    from collections import Counter
    rows = []
    keys = ["seed", "model", "family", "task", "problem_id", "budget"]
    for key, g in df.groupby(keys):
        samp = g[g.sample_idx > 0]
        greedy = g[g.sample_idx == 0]
        atype = g.answer_type.iloc[0]
        norm = [_norm_answer(a, atype) for a in samp.answer.tolist()]
        cnt = Counter(norm)
        n = len(norm)
        ent = _entropy(list(cnt.values()))
        agreement = (max(cnt.values()) / n) if n else float("nan")
        greedy_ans = _norm_answer(greedy.answer.iloc[0], atype) if len(greedy) else None
        rec = dict(zip(keys, key))
        rec.update(
            n_sampled=n,
            greedy_ans=greedy_ans,
            P_correct=float(samp.correct.mean()) if n else float("nan"),
            P_correct_greedy=float(greedy.correct.mean()) if len(greedy) else float("nan"),
            P_correct_ao=float(samp.correct_answer_only.mean()) if (n and "correct_answer_only" in samp) else float("nan"),
            conf_mean=float(samp.answer_logprob.dropna().mean()) if n else float("nan"),
            sc_entropy=ent,
            agreement=agreement,
            mean_think_tokens=float(samp.thinking_tokens_used.mean()) if n else float("nan"),
            frac_closed=float(samp.closed_think.mean()) if n else float("nan"),
            frac_forced=float(samp.forced_answer.mean()) if n else float("nan"),
        )
        for mk in MARKERS:
            rec[mk] = float(samp[mk].mean()) if (n and mk in samp) else float("nan")
        rows.append(rec)
    return pd.DataFrame(rows)


def build_instances(bb):
    inst_rows = []
    keys = ["seed", "model", "family", "task", "problem_id"]
    budgets = sorted(bb.budget.unique())
    for key, g in bb.groupby(keys):
        gb = g.set_index("budget")
        rec = dict(zip(keys, key))
        for b in budgets:
            rec[f"P_correct_b{b}"] = float(gb.loc[b, "P_correct"]) if b in gb.index else np.nan
        p_short = rec.get(f"P_correct_b{SHORT}", np.nan)
        p_long = rec.get(f"P_correct_b{LONG}", np.nan)
        rec["P_short"] = p_short
        rec["P_long"] = p_long
        rec["difficulty"] = rec.get(f"P_correct_b{DIFF_B}", np.nan)
        rec["MU"] = (p_long - p_short) if (not np.isnan(p_short) and not np.isnan(p_long)) else np.nan
        mu = rec["MU"]
        if np.isnan(mu):
            rec["label"] = "na"
        elif mu < -TAU:
            rec["label"] = "overthink"
        elif mu > TAU:
            rec["label"] = "helpful"
        else:
            rec["label"] = "neutral"
        rec["is_overthink"] = int(rec["label"] == "overthink")
        if SHORT in gb.index:
            srow = gb.loc[SHORT]
            rec["conf_short"] = float(srow["conf_mean"])
            rec["sc_entropy_short"] = float(srow["sc_entropy"])
            rec["agreement_short"] = float(srow["agreement"])
            rec["think_tokens_short"] = float(srow["mean_think_tokens"])
            rec["frac_closed_short"] = float(srow["frac_closed"])
            for mk in MARKERS:
                rec[f"{mk}_short"] = float(srow[mk]) if mk in srow else np.nan
        # long-budget signals for Track C
        if LONG in gb.index:
            lrow = gb.loc[LONG]
            rec["conf_long"] = float(lrow["conf_mean"])
            rec["agreement_long"] = float(lrow["agreement"])
            rec["sc_entropy_long"] = float(lrow["sc_entropy"])
            rec["P_correct_greedy_long"] = float(lrow["P_correct_greedy"])
        # cross-budget greedy-answer disagreement (short 512 vs long 4096), Track C
        if SHORT in gb.index and LONG in gb.index:
            a_s = gb.loc[SHORT, "greedy_ans"]; a_l = gb.loc[LONG, "greedy_ans"]
            rec["disagree_sl"] = (int(a_s != a_l) if (a_s is not None and a_l is not None)
                                  else np.nan)
        inst_rows.append(rec)
    return pd.DataFrame(inst_rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_all()
    bb = per_budget(df)
    bb.to_parquet(os.path.join(OUT_DIR, BY_BUDGET_NAME), index=False)
    print(f"wrote {BY_BUDGET_NAME}: {len(bb)} rows")
    inst = build_instances(bb)
    inst.to_parquet(os.path.join(OUT_DIR, INSTANCES_NAME), index=False)
    print(f"wrote {INSTANCES_NAME}: {len(inst)} rows")
    for (seed, model), g in inst.groupby(["seed", "model"]):
        valid = g[g.label != "na"]
        print(f"  seed{seed} {model}: {len(g)} inst, {len(valid)} w/MU, "
              f"overthink={int(valid.is_overthink.sum())}")


if __name__ == "__main__":
    main()
