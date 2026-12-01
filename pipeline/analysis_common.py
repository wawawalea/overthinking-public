"""Shared analysis helpers: AUROC with bootstrap CI, CV AUROC for logistic /
gradient-boosted predictors, residualization for the difficulty control."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

RNG = np.random.RandomState(0)

SIGNAL_COLS = [
    "conf_short", "sc_entropy_short", "agreement_short", "think_tokens_short",
    "frac_closed_short", "mk_wait_short", "mk_but_short", "mk_actually_short",
    "mk_hmm_short", "mk_alternatively_short", "mk_recheck_short",
]


def clean_xy(df, feat_cols, target="is_overthink"):
    cols = [c for c in feat_cols if c in df.columns]
    sub = df.dropna(subset=cols + [target]).copy()
    X = sub[cols].astype(float).values
    y = sub[target].astype(int).values
    return X, y, cols, sub


def auroc_simple(y, score):
    """AUROC of a single score vector; returns nan if degenerate."""
    y = np.asarray(y); score = np.asarray(score, dtype=float)
    ok = ~np.isnan(score)
    y, score = y[ok], score[ok]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def auroc_ci(y, score, n_boot=1000):
    y = np.asarray(y); score = np.asarray(score, dtype=float)
    ok = ~np.isnan(score)
    y, score = y[ok], score[ok]
    if len(np.unique(y)) < 2:
        return float("nan"), (float("nan"), float("nan"))
    base = roc_auc_score(y, score)
    n = len(y)
    boots = []
    rng = np.random.RandomState(0)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(roc_auc_score(y[idx], score[idx]))
    if not boots:
        return float(base), (float("nan"), float("nan"))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(base), (float(lo), float(hi))


def cv_auroc(X, y, model="logistic", n_splits=5, seed=0):
    """Cross-validated AUROC (out-of-fold predictions pooled)."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2 or len(y) < n_splits * 2:
        return float("nan"), None
    n_splits = min(n_splits, np.bincount(y).min())
    if n_splits < 2:
        return float("nan"), None
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    for tr, te in skf.split(X, y):
        if model == "logistic":
            clf = LogisticRegression(max_iter=2000, class_weight="balanced")
            sc = StandardScaler()
            Xtr = sc.fit_transform(X[tr]); Xte = sc.transform(X[te])
        else:
            clf = GradientBoostingClassifier(random_state=seed)
            Xtr, Xte = X[tr], X[te]
        clf.fit(Xtr, y[tr])
        oof[te] = clf.predict_proba(Xte)[:, 1]
    return auroc_simple(y, oof), oof


def residualize(df, feat_cols, ctrl_cols=("difficulty",)):
    """Return feature matrix where each feature is residualized on the control
    columns (plus their squares), via OLS. Used for AUROC(signals | difficulty)."""
    ctrl_cols = [c for c in ctrl_cols if c in df.columns]
    feat_cols = [c for c in feat_cols if c in df.columns]
    sub = df.dropna(subset=feat_cols + ctrl_cols + ["is_overthink"]).copy()
    C = sub[ctrl_cols].astype(float).values
    C = np.hstack([C, C**2])
    resid = np.zeros((len(sub), len(feat_cols)))
    for j, f in enumerate(feat_cols):
        y = sub[f].astype(float).values
        lr = LinearRegression().fit(C, y)
        resid[:, j] = y - lr.predict(C)
    yv = sub["is_overthink"].astype(int).values
    return resid, yv, feat_cols, sub


def stratified_auroc(df, score_col, target="is_overthink", strat="difficulty", n_bins=5):
    """Within difficulty-matched strata: pooled within-stratum rank AUROC."""
    sub = df.dropna(subset=[score_col, target, strat]).copy()
    if len(sub) < n_bins * 4:
        return float("nan")
    try:
        sub["_bin"] = pd.qcut(sub[strat], n_bins, duplicates="drop")
    except Exception:
        return float("nan")
    aucs, weights = [], []
    for _, g in sub.groupby("_bin", observed=True):
        if len(np.unique(g[target])) < 2:
            continue
        a = auroc_simple(g[target].values, g[score_col].values)
        if not np.isnan(a):
            aucs.append(a); weights.append(len(g))
    if not aucs:
        return float("nan")
    return float(np.average(aucs, weights=weights))
