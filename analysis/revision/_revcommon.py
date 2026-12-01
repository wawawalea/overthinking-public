"""Shared helpers for the A1-A8 revision re-analyses (all over EXISTING generations).

Every revision script imports from here so the data-loading, model taxonomy, and the
two confound-control primitives (task-prior scorer, seed-split) are defined once.

Design rules (match the paper's integrity policy):
  * read-only on out/tts/*.parquet; never regenerate.
  * outputs go to out/tts/rev_<name>.json (new files; do not overwrite existing JSONs).
  * every produced number must come from a function run here, not a literal.
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "pipeline"))
import analysis_common as AC  # noqa: E402

OUT = "out/tts"
SIG = AC.SIGNAL_COLS                       # the 11 short-prefix behavioral signals
TA = ["7B", "14B", "Llama-8B", "Phi4-14B", "QwQ-32B", "OLMo-7B"]  # Track-A models (paper's set)
SEEDS = [31, 1234, 2026]

# base pretraining family (the leave-one-base-family-out axis)
BASE_FAMILY = {"1.5B": "Qwen", "7B": "Qwen", "14B": "Qwen", "32B": "Qwen", "QwQ-32B": "Qwen",
               "Llama-8B": "Llama", "Phi4-14B": "Phi", "OLMo-7B": "OLMo"}
# post-training lineage: R1-distill teacher vs. an independent recipe (for the A5 teacher control)
RECIPE = {"1.5B": "R1distill", "7B": "R1distill", "14B": "R1distill", "32B": "R1distill",
          "Llama-8B": "R1distill", "QwQ-32B": "independent", "Phi4-14B": "independent",
          "OLMo-7B": "independent"}


def load_instances(with_tokens=False, models=TA):
    """Track-A per-instance frame (label!=na), with base_family/recipe columns added.
    with_tokens=True merges tok_short/tok_long from p3_by_budget (needed for A1 utility)."""
    df = pd.read_parquet(os.path.join(OUT, "p3_instances.parquet"))
    df = df[(df.label != "na") & (df.model.isin(models))].copy()
    df["base_family"] = df.model.map(BASE_FAMILY)
    df["recipe"] = df.model.map(RECIPE)
    if with_tokens:
        bb = pd.read_parquet(os.path.join(OUT, "p3_by_budget.parquet"))
        key = ["seed", "model", "task", "problem_id"]
        tl = bb[bb.budget == 4096][key + ["mean_think_tokens"]].rename(columns={"mean_think_tokens": "tok_long"})
        ts = bb[bb.budget == 512][key + ["mean_think_tokens"]].rename(columns={"mean_think_tokens": "tok_short"})
        df = df.merge(tl, on=key, how="left").merge(ts, on=key, how="left")
    return df


def family_rate_map(train_df):
    """The task-identity 'detector': family -> overthink base rate estimated on TRAIN only.
    Used as the T1/T2 baseline (a detector that reads ONLY which task it is)."""
    return train_df.groupby("family").is_overthink.mean().to_dict()


def task_prior_score(eval_df, rate_map, default=None):
    """Score each eval instance by its family's TRAIN overthink rate (zero behavioral signal)."""
    d = default if default is not None else float(np.mean(list(rate_map.values())))
    return eval_df.family.map(rate_map).fillna(d).values


def pool_over_seeds(df, value_cols):
    """Collapse the 3 seeds into one k=24 estimate per (model,task,problem_id).
    Averages P_correct_b*/signals; recomputes MU and a pooled is_overthink label.
    Returns a one-row-per-instance frame (the A4 denoised ground truth).

    Thin wrapper over labels.label_k24 (the canonical pooled label). strict=False keeps the
    legacy average-of-available behaviour (mixes k=16 where a seed is missing); on the current
    na-filtered Track-A frame every instance has all 3 seeds, so it equals the true-k24 label."""
    import labels as L
    keys = ["model", "task", "family", "base_family", "recipe", "problem_id"]
    return L.label_k24(df, tau=0.10, strict=False, value_cols=value_cols, keys=keys)


def write_json(name, obj):
    import json
    path = os.path.join(OUT, f"rev_{name}.json")
    json.dump(obj, open(path, "w"), indent=2, default=float)
    print(f"wrote {path}")
    return path
