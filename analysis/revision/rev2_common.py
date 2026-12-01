"""Shared driver for the revision's four headline analyses under a SWAPPABLE label.

Each analysis is written once and takes a frame whose `is_overthink` column has already been
set to the label under study (k8 per-seed, k24-strict/loose pooled, or greedy-flip pooled). This
is what lets Phases 1 and 2 report the SAME four numbers side by side across labels:

  (i)   transfer_asymmetry  : leave-one-task-family-out vs leave-one-base-family-out mean OOD AUROC
  (ii)  variance_decomp     : task vs model share of the 11-signal signature (+ bootstrap CI)
  (iii) sign_flip_analysis  : per (signal, family) univariate AUROC matrix + #signals that flip
  (iv)  within_task_analysis: per-family in-distribution CV AUROC, task-identity prior, +task one-hot

Per-seed frames (k8) carry a `seed` column and every transfer/CV cross-fits leave-one-seed-out;
pooled frames (k24, greedy) have one row per instance and cross-fit with 5-fold splits instead.
"""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

import _revcommon as RC
from _revcommon import SIG, SEEDS
import analysis_common as AC
import labels as L
import a2_baselines as A2
import a6_variance_decomp as A6


def _ood(tr, te, cols=SIG, min_pos=8):
    """Train a class-balanced logistic on `tr`, score `te`, return AUROC (nan if degenerate
    or the test set has < min_pos positives)."""
    cc = [c for c in cols if c in tr.columns and c in te.columns]
    tr = tr.dropna(subset=cc + ["is_overthink"]); te = te.dropna(subset=cc + ["is_overthink"])
    if tr.is_overthink.nunique() < 2 or te.is_overthink.nunique() < 2 or te.is_overthink.sum() < min_pos:
        return np.nan
    sc = StandardScaler().fit(tr[cc].astype(float).values)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
        sc.transform(tr[cc].astype(float).values), tr.is_overthink.astype(int).values)
    p = clf.predict_proba(sc.transform(te[cc].astype(float).values))[:, 1]
    return AC.auroc_simple(te.is_overthink.astype(int).values, p)


def _has_seeds(frame):
    return "seed" in frame.columns and frame.seed.nunique() > 1


# ---------------- (i) transfer asymmetry ----------------

def transfer_asymmetry(frame, min_pos=8):
    fams = sorted(frame.family.unique()); bases = sorted(frame.base.unique())

    def loo(col, vals):
        res = {}
        for v in vals:
            if _has_seeds(frame):
                aucs = []
                for s in sorted(frame.seed.unique()):
                    ds = frame[frame.seed == s]
                    a = _ood(ds[ds[col] != v], ds[ds[col] == v], min_pos=min_pos)
                    if not np.isnan(a):
                        aucs.append(a)
                res[v] = float(np.mean(aucs)) if aucs else None
            else:
                a = _ood(frame[frame[col] != v], frame[frame[col] == v], min_pos=min_pos)
                res[v] = None if np.isnan(a) else float(a)
        return res

    task = loo("family", fams); base = loo("base", bases)
    tv = [x for x in task.values() if x is not None]
    bv = [x for x in base.values() if x is not None]
    tmean = round(float(np.mean(tv)), 4) if tv else None
    bmean = round(float(np.mean(bv)), 4) if bv else None
    return {
        "task_per_family": {k: (round(v, 4) if v is not None else None) for k, v in task.items()},
        "base_per_family": {k: (round(v, 4) if v is not None else None) for k, v in base.items()},
        "task_mean": tmean, "base_mean": bmean,
        "asymmetry_base_minus_task": (round(bmean - tmean, 4) if (tmean is not None and bmean is not None) else None),
    }


# ---------------- (ii) variance decomposition ----------------

def variance_decomp(frame):
    """type-II/marginal task vs model shares of the 11-signal signature + bootstrap CI.
    Picks the largest minpos in {20,10,5,3} yielding >=3 families and >=2 models: the task-vs-
    model partition is degenerate with only 2 task levels (the sparser k24/greedy labels only
    clear 2 families at minpos=20, which collapses the type-II task share to 0)."""
    chosen = None
    for mp in (20, 10, 5, 3):
        sig = A6.cell_signatures(frame, minpos=mp)
        if (sig.index.get_level_values("family").nunique() >= 3
                and sig.index.get_level_values("model").nunique() >= 2):
            chosen = (mp, sig); break
    if chosen is None:
        return {"minpos": None, "note": "no minpos yields >=2 families and >=2 models"}
    mp, sig = chosen
    vs = A6.variance_shares(sig)
    ci = A6.bootstrap_ci(sig, n_boot=1000)
    wt, wm = A6.signature_correlations(sig)
    sweep = A6.minpos_sweep(frame)
    return {"minpos": mp, "n_cells": vs["n_cells"],
            "n_families": int(sig.index.get_level_values("family").nunique()),
            "n_models": int(sig.index.get_level_values("model").nunique()),
            "marginal": vs["marginal"], "type2": vs["type2"],
            "within_task_corr": wt, "within_model_corr": wm,
            "bootstrap_ci": ci, "minpos_sweep": {str(k): v for k, v in sweep.items()}}


# ---------------- (iii) sign flip ----------------

def sign_flip_analysis(frame, min_fam_pos=20):
    """Per (signal, family) univariate AUROC. Flip count is taken over families with
    >= min_fam_pos positives (a family enters the flip vote only if the label is dense there)."""
    pos = frame.groupby("family").is_overthink.sum()
    fams = sorted([f for f in frame.family.unique() if pos.get(f, 0) >= min_fam_pos])
    M = {}
    for s in SIG:
        row = {}
        for f in fams:
            sub = frame[frame.family == f].dropna(subset=[s, "is_overthink"])
            if sub.is_overthink.nunique() == 2 and sub.is_overthink.sum() >= min_fam_pos:
                row[f] = round(float(AC.auroc_simple(sub.is_overthink.values, sub[s].values)), 4)
            else:
                row[f] = None
        M[s] = row
    flips = 0
    for s in SIG:
        vals = [v for v in M[s].values() if v is not None]
        if vals and min(vals) < 0.5 < max(vals):
            flips += 1
    return {"families_used": fams, "min_fam_pos": min_fam_pos,
            "n_families_used": len(fams), "n_signals": len(SIG),
            "n_flip": flips, "matrix": M,
            "family_positives": {f: int(pos.get(f, 0)) for f in sorted(frame.family.unique())}}


# ---------------- (iv) within-task detection ----------------

def _task_identity_pooled(frame):
    """5-fold cross-fit task-prior score (pooled frames have no seed to leave out)."""
    y = frame.is_overthink.astype(int).values
    fam = frame.family.values
    if len(np.unique(y)) < 2:
        return float("nan")
    skf = StratifiedKFold(n_splits=min(5, np.bincount(y).min()), shuffle=True, random_state=0)
    if skf.n_splits < 2:
        return float("nan")
    score = np.full(len(y), np.nan)
    for tr, te in skf.split(frame, y):
        rate = pd.Series(y[tr]).groupby(pd.Series(fam[tr]).values).mean()
        gmean = float(y[tr].mean())
        score[te] = [rate.get(f, gmean) for f in fam[te]]
    return AC.auroc_simple(y, score)


def within_task_analysis(frame):
    per_family = A2.within_task_indist(frame)
    if _has_seeds(frame):
        ti = A2.task_identity_auroc(frame)          # leave-one-seed-out (reproduces the k8 anchor)
        ti_method = "leave_one_seed_out"
    else:
        ti = _task_identity_pooled(frame)           # 5-fold cross-fit (pooled label)
        ti_method = "5fold_crossfit"
    sto = A2.signals_plus_taskonehot(frame)
    return {"per_family": per_family,
            "task_identity_pooled": round(float(ti), 4),
            "task_identity_method": ti_method,
            "signals_plus_taskonehot_pooled": round(float(sto), 4)}


# ---------------- orchestration ----------------

def run_all(frame, min_fam_pos=20):
    return {
        "n_rows": int(len(frame)),
        "n_positive": int(frame.is_overthink.sum()),
        "transfer_asymmetry": transfer_asymmetry(frame),
        "variance_decomp": variance_decomp(frame),
        "sign_flip": sign_flip_analysis(frame, min_fam_pos=min_fam_pos),
        "within_task": within_task_analysis(frame),
    }


def build_label_frames():
    """The three canonical label frames used by Phase 1, all Track-A / label!=na.
      k8          : per-seed frame (has seed), is_overthink = label_k8
      k24_strict  : pooled true-k24 frame, is_overthink = label_k24(strict=True)
      k24_loose   : pooled avg-of-available frame, is_overthink = label_k24(strict=False)
    Each frame carries the 11 signals, difficulty, base (=base_family) and is_overthink."""
    df = RC.load_instances()
    df = df[df.model.isin(L.TA)].copy()
    df["base"] = df["base_family"]

    k8 = df.copy()
    k8["is_overthink"] = L.label_k8(k8)

    k24s = L.label_k24(df, strict=True)
    k24s["base"] = k24s["base_family"]
    k24l = L.label_k24(df, strict=False)
    k24l["base"] = k24l["base_family"]
    return {"k8": k8, "k24_strict": k24s, "k24_loose": k24l}
