"""Aggregate raw generation shards into:
  out/tts/by_budget.parquet  — one row per (model, family, task, problem_id, budget)
  out/tts/instances.parquet  — one row per (model, family, task, problem_id),
                               with pivoted P_correct[budget], difficulty, MU, label,
                               and SHORT-budget (512) cheap signals.

Definitions (Track A):
  short=512, long=4096
  MU = P_correct(long) - P_correct(short)
  difficulty = P_correct(2048)
  label: overthink if MU < -tau, helpful if MU > +tau, else neutral (tau=0.10)
Signals are computed at the SHORT budget (512) only.
"""
import glob
import math
import os
import re

import numpy as np
import pandas as pd

GEN_DIR = "data/tts/generations"
OUT_DIR = "out/tts"
SHORT, LONG, DIFF_B = 512, 4096, 2048
TAU = 0.10
MARKERS = ["mk_wait", "mk_but", "mk_actually", "mk_hmm", "mk_alternatively", "mk_recheck"]


def _norm_answer(ans, atype):
    if ans is None or (isinstance(ans, float) and math.isnan(ans)):
        return "<none>"
    s = str(ans).strip()
    if atype == "mc":
        m = re.search(r"[ABCD]", s.upper())
        return m.group(0) if m else s.upper()
    if atype == "math":
        s2 = s.replace(",", "").replace("$", "").replace("\\", "")
        m = re.search(r"-?\d+\.?\d*", s2)
        return m.group(0) if m else s2.strip().lower()
    return s.strip().lower()


def _entropy(counts):
    n = sum(counts)
    if n == 0:
        return 0.0
    p = np.array(counts, dtype=float) / n
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def load_all():
    files = sorted(glob.glob(os.path.join(GEN_DIR, "*.parquet")))
    if not files:
        raise SystemExit("no generation parquet shards found")
    dfs = []
    for f in files:
        try:
            dfs.append(pd.read_parquet(f))
        except Exception as e:
            print(f"[warn] skip unreadable {f}: {e}")
    df = pd.concat(dfs, ignore_index=True)
    print(f"loaded {len(df)} rows from {len(files)} shards")
    return df


def per_budget(df):
    rows = []
    keys = ["model", "family", "task", "problem_id", "budget"]
    for key, g in df.groupby(keys):
        samp = g[g.sample_idx > 0]
        greedy = g[g.sample_idx == 0]
        atype = g.answer_type.iloc[0]
        # self-consistency over the k sampled answers
        norm = [_norm_answer(a, atype) for a in samp.answer.tolist()]
        from collections import Counter
        cnt = Counter(norm)
        n = len(norm)
        ent = _entropy(list(cnt.values()))
        agreement = (max(cnt.values()) / n) if n else float("nan")
        rec = dict(zip(keys, key))
        rec.update(
            n_sampled=n,
            P_correct=float(samp.correct.mean()) if n else float("nan"),
            P_correct_greedy=float(greedy.correct.mean()) if len(greedy) else float("nan"),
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
    out = pd.DataFrame(rows)
    return out


def build_instances(bb):
    inst_rows = []
    keys = ["model", "family", "task", "problem_id"]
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
        # SHORT-budget signals
        if SHORT in gb.index:
            srow = gb.loc[SHORT]
            rec["conf_short"] = float(srow["conf_mean"])
            rec["sc_entropy_short"] = float(srow["sc_entropy"])
            rec["agreement_short"] = float(srow["agreement"])
            rec["think_tokens_short"] = float(srow["mean_think_tokens"])
            rec["frac_closed_short"] = float(srow["frac_closed"])
            for mk in MARKERS:
                rec[f"{mk}_short"] = float(srow[mk]) if mk in srow else np.nan
        inst_rows.append(rec)
    inst = pd.DataFrame(inst_rows)
    return inst


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_all()
    bb = per_budget(df)
    bb.to_parquet(os.path.join(OUT_DIR, "by_budget.parquet"), index=False)
    print(f"wrote by_budget.parquet: {len(bb)} rows")
    inst = build_instances(bb)
    inst.to_parquet(os.path.join(OUT_DIR, "instances.parquet"), index=False)
    print(f"wrote instances.parquet: {len(inst)} rows")
    # quick summary
    for model, g in inst.groupby("model"):
        valid = g[g.label != "na"]
        print(f"  {model}: {len(g)} instances, {len(valid)} with MU; "
              f"label dist = {valid.label.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
