"""Canonical overthinking-label module (repo root; importable by p3_* and analysis/*).

One place that defines every overthink label the paper uses, so the per-seed k=8 rule,
the pooled k=24 rule, and the greedy sign-flip rule can never drift between call sites.

Definitions (all on the short=512 / long=4096 budget pair, tau=0.10):
  * label_k8       : per-seed rule.  MU = P_long - P_short ; overthink iff MU < -tau.
                     Reproduces the p3_instances.parquet `is_overthink` column exactly.
  * label_k24      : pool the 3 seeds into one k=24 estimate per (model,task,problem_id),
                     average P_short/P_long/signals, relabel on the pooled MU.
                     strict=True keeps only instances present in ALL 3 seeds (true k=24);
                     strict=False keeps every instance with >=1 seed (mixes k=16/k=8) and
                     reproduces the legacy pool_over_seeds average-of-available behaviour.
  * label_greedy_flip : a decode-level label independent of the sampled rate -- greedy
                     correct at 512 AND greedy wrong at 4096, in >= min_seeds of the 3 seeds.

The functions take DataFrames and return either a boolean/int Series (label_k8) or a
one-row-per-instance pooled frame carrying MU + is_overthink (label_k24 / label_greedy_flip).
"""
import numpy as np
import pandas as pd

from analysis_common import SIGNAL_COLS

TA = ["7B", "14B", "Llama-8B", "Phi4-14B", "QwQ-32B", "OLMo-7B"]  # Track-A models
SEEDS = [31, 1234, 2026]
TAU = 0.10

# columns averaged when pooling seeds (only those present in the frame are used)
POOL_VALUE_COLS = ["P_short", "P_long", "difficulty"] + SIGNAL_COLS


def apply_overthink_label(g, tau=TAU):
    """Attach MU = P_long - P_short and is_overthink = (MU < -tau) to a frame that already
    carries P_short/P_long (per-seed or pooled). The single source of the tau rule."""
    g = g.copy()
    g["MU"] = g["P_long"] - g["P_short"]
    g["is_overthink"] = (g["MU"] < -tau).astype(int)
    return g


def label_k8(df, tau=TAU):
    """Per-seed k=8 label as an int Series aligned to df.index. NaN MU (missing budget) -> 0,
    matching the parquet convention (label 'na' => is_overthink 0)."""
    mu = df["P_long"] - df["P_short"]
    return (mu < -tau).fillna(False).astype(int)


def _pool_keys(df):
    base = ["model", "task", "family"]
    carry = [c for c in ("base_family", "recipe") if c in df.columns]
    return base + carry + ["problem_id"]


def label_k24(df, tau=TAU, strict=True, value_cols=None, keys=None):
    """Pool seeds into a k=24 estimate and relabel on the pooled MU.
    Returns one row per (keys) instance with the averaged value_cols + MU + is_overthink.
    strict=True requires all 3 seeds present; strict=False keeps whatever is available."""
    if keys is None:
        keys = _pool_keys(df)
    if value_cols is None:
        value_cols = [c for c in POOL_VALUE_COLS if c in df.columns]
    else:
        value_cols = [c for c in value_cols if c in df.columns]
    agg = {c: "mean" for c in value_cols}
    g = df.groupby(keys, as_index=False).agg(agg)
    if strict:
        if "seed" not in df.columns:
            raise ValueError("label_k24(strict=True) needs a 'seed' column to count seeds")
        cnt = (df.groupby(keys, as_index=False)["seed"].nunique()
               .rename(columns={"seed": "_nseed"}))
        g = g.merge(cnt, on=keys)
        g = g[g["_nseed"] == len(SEEDS)].drop(columns="_nseed").reset_index(drop=True)
    return apply_overthink_label(g, tau=tau)


def label_greedy_flip(by_budget_df, min_seeds=2, short=512, long=4096, models=TA):
    """Greedy sign-flip label: greedy correct at `short` AND greedy wrong at `long`, holding in
    >= min_seeds of the 3 seeds. Returns one row per (model,task,family,problem_id) with columns
    n_flip_seeds and is_overthink (1 iff n_flip_seeds >= min_seeds). Track-A models only."""
    bb = by_budget_df[by_budget_df.model.isin(models)]
    key = ["seed", "model", "task", "family", "problem_id"]
    gs = bb[bb.budget == short][key + ["P_correct_greedy"]].rename(columns={"P_correct_greedy": "g_short"})
    gl = bb[bb.budget == long][key + ["P_correct_greedy"]].rename(columns={"P_correct_greedy": "g_long"})
    m = gs.merge(gl, on=key, how="inner")
    m["flip"] = ((m.g_short == 1) & (m.g_long == 0)).astype(int)
    ikey = ["model", "task", "family", "problem_id"]
    out = m.groupby(ikey, as_index=False)["flip"].sum().rename(columns={"flip": "n_flip_seeds"})
    out["is_overthink"] = (out["n_flip_seeds"] >= min_seeds).astype(int)
    return out


def positives_by_family(labeled):
    """{family: is_overthink positive count} from a labelled one-row-per-instance frame."""
    return labeled[labeled.is_overthink == 1].family.value_counts().sort_index().to_dict()
