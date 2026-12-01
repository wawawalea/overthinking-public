"""C1+C2 — fuse the error detectors and evaluate as an early-stop / selective-answer rule.

Reuses c_error's per-problem features (disagreement, conf_short, conf_long, sc_entropy).
1. Fused detector: logistic(disagreement, conf_short, sc_entropy) via CV -> combined AUROC.
2. Selective answering: sweep a threshold on the best detector; report the
   error-rate / coverage tradeoff (how much you'd save by abstaining/extending on flagged
   problems).
"""
import glob
import json
import math
import os
import re
from collections import Counter

import numpy as np
import pandas as pd

import analysis_common as AC

GEN_DIR = "data/tts/generations"
OUT = "out/tts"
SHORT, LONG = 512, 4096


def _norm(ans, atype):
    if ans is None or (isinstance(ans, float) and math.isnan(ans)):
        return "<none>"
    s = str(ans).strip()
    if atype == "mc":
        m = re.search(r"[ABCD]", s.upper()); return m.group(0) if m else s.upper()
    if atype == "math":
        s2 = s.replace(",", "").replace("$", "").replace("\\", "")
        m = re.search(r"-?\d+\.?\d*", s2); return m.group(0) if m else s2.lower()
    return s.lower()


def _features(models):
    files = sorted(glob.glob(os.path.join(GEN_DIR, "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df[df.model.isin(models)]
    rows = []
    for (model, fam, pid), g in df.groupby(["model", "family", "problem_id"]):
        atype = g.answer_type.iloc[0]
        lg = g[(g.budget == LONG) & (g.sample_idx == 0)]
        ss = g[(g.budget == SHORT) & (g.sample_idx > 0)]
        if len(lg) == 0 or len(ss) == 0:
            continue
        lg = lg.iloc[0]
        long_ans = _norm(lg.answer, atype)
        sn = [_norm(a, atype) for a in ss.answer.tolist()]
        disagree = float(np.mean([a != long_ans for a in sn]))
        cnt = Counter(sn); p = np.array(list(cnt.values()), float) / len(sn)
        sc_ent = float(-(p * np.log2(p)).sum())
        rows.append(dict(model=model, family=fam, problem_id=pid,
                         wrong=int(not bool(lg.correct)), disagree=disagree,
                         sc_entropy=sc_ent, conf_short=float(ss.answer_logprob.dropna().mean()),
                         conf_long=float(lg.answer_logprob) if lg.answer_logprob is not None else np.nan))
    return pd.DataFrame(rows)


def run(models=("7B", "14B")):
    d = _features(models)
    result = {}
    for model, g in d.groupby("model"):
        g = g.dropna(subset=["disagree", "sc_entropy", "conf_short", "wrong"])
        y = g.wrong.values.astype(int)
        if len(np.unique(y)) < 2:
            result[model] = {"note": "degenerate"}; continue
        feats = ["disagree", "conf_short", "sc_entropy"]
        X = g[feats].copy()
        X["conf_short"] = -X["conf_short"]  # orient so higher = more error-prone
        auc_combo, oof = AC.cv_auroc(X.values, y, "logistic")
        entry = dict(n=int(len(y)), n_wrong=int(y.sum()),
                     auroc_disagreement=AC.auroc_simple(y, g.disagree.values),
                     auroc_conf_short=AC.auroc_simple(y, -g.conf_short.values),
                     auroc_sc_entropy=AC.auroc_simple(y, g.sc_entropy.values),
                     auroc_combined=auc_combo)
        # selective answering using the combined score: sweep coverage
        order = np.argsort(-oof)  # flag highest-risk first
        sweep = []
        for cov_drop in [0.1, 0.2, 0.3]:
            k = int(len(y) * cov_drop)
            flagged = order[:k]
            kept = np.ones(len(y), bool); kept[flagged] = False
            err_all = y.mean()
            err_kept = y[kept].mean() if kept.sum() else float("nan")
            recall = y[flagged].sum() / y.sum() if y.sum() else float("nan")
            sweep.append(dict(flag_frac=cov_drop, err_all=float(err_all),
                              err_after_flagging=float(err_kept),
                              frac_errors_caught=float(recall)))
        entry["selective"] = sweep
        result[model] = entry
        print(f"[{model}] combined AUROC={auc_combo:.3f} "
              f"(disagree {entry['auroc_disagreement']:.3f}, conf_short {entry['auroc_conf_short']:.3f}, "
              f"sc_ent {entry['auroc_sc_entropy']:.3f}); "
              f"flag top 20% -> catch {sweep[1]['frac_errors_caught']*100:.0f}% of errors, "
              f"residual err {sweep[1]['err_after_flagging']:.3f} vs {sweep[1]['err_all']:.3f}")
    json.dump(result, open(os.path.join(OUT, "c_combo.json"), "w"), indent=2)
    print("wrote c_combo.json")
    return result


if __name__ == "__main__":
    run()
