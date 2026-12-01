"""Track C — cross-budget disagreement vs confidence as an error detector.

Ground truth = is the LONG-budget (4096) answer actually wrong (measured, greedy).
Detectors compared by AUROC (score oriented so higher = more likely wrong):
  (a) short-vs-long disagreement: fraction of the k short (512) samples whose answer
      differs from the long greedy answer.
  (b) confidence: negative mean answer-token logprob of the long greedy answer
      (also report short-budget confidence variant).
  (c) short-budget self-consistency entropy (entropy over the k=512 samples).
Reuses Track A data; no new generation.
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
    if ans is None or (isinstance(ans, float) and (isinstance(ans, float) and math.isnan(ans))):
        return "<none>"
    s = str(ans).strip()
    if atype == "mc":
        m = re.search(r"[ABCD]", s.upper()); return m.group(0) if m else s.upper()
    if atype == "math":
        s2 = s.replace(",", "").replace("$", "").replace("\\", "")
        m = re.search(r"-?\d+\.?\d*", s2); return m.group(0) if m else s2.lower()
    return s.lower()


def run(models=("7B", "14B")):
    files = sorted(glob.glob(os.path.join(GEN_DIR, "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df[df.model.isin(models)]
    results = {}
    for model, gm in df.groupby("model"):
        rows = []
        for (fam, pid), g in gm.groupby(["family", "problem_id"]):
            atype = g.answer_type.iloc[0]
            long_greedy = g[(g.budget == LONG) & (g.sample_idx == 0)]
            short_samp = g[(g.budget == SHORT) & (g.sample_idx > 0)]
            if len(long_greedy) == 0 or len(short_samp) == 0:
                continue
            lg = long_greedy.iloc[0]
            wrong = int(not bool(lg.correct))
            long_ans = _norm(lg.answer, atype)
            short_norm = [_norm(a, atype) for a in short_samp.answer.tolist()]
            disagree = float(np.mean([a != long_ans for a in short_norm]))
            # short self-consistency entropy
            cnt = Counter(short_norm); n = len(short_norm)
            p = np.array(list(cnt.values()), dtype=float) / n
            sc_ent = float(-(p * np.log2(p)).sum())
            conf_long = lg.answer_logprob
            conf_short = float(short_samp.answer_logprob.dropna().mean()) if len(short_samp) else np.nan
            rows.append(dict(family=fam, problem_id=pid, wrong=wrong,
                             disagree=disagree, sc_entropy_short=sc_ent,
                             conf_long=conf_long, conf_short=conf_short))
        d = pd.DataFrame(rows)
        if len(d) == 0 or d.wrong.nunique() < 2:
            results[model] = {"note": "insufficient data", "n": len(d)}
            continue
        entry = dict(n=int(len(d)), n_wrong=int(d.wrong.sum()))
        a, ci = AC.auroc_ci(d.wrong.values, d.disagree.values)
        entry["auroc_disagreement"] = a; entry["ci_disagreement"] = ci
        a, ci = AC.auroc_ci(d.wrong.values, -d.conf_long.values.astype(float))
        entry["auroc_confidence_long"] = a; entry["ci_confidence_long"] = ci
        a, ci = AC.auroc_ci(d.wrong.values, -d.conf_short.values.astype(float))
        entry["auroc_confidence_short"] = a; entry["ci_confidence_short"] = ci
        a, ci = AC.auroc_ci(d.wrong.values, d.sc_entropy_short.values)
        entry["auroc_sc_entropy"] = a; entry["ci_sc_entropy"] = ci
        results[model] = entry
        print(f"[{model}] n={entry['n']} wrong={entry['n_wrong']} "
              f"disagree={entry['auroc_disagreement']:.3f} "
              f"conf_long={entry['auroc_confidence_long']:.3f} "
              f"sc_entropy={entry['auroc_sc_entropy']:.3f}")
    json.dump(results, open(os.path.join(OUT, "c_error.json"), "w"), indent=2)
    print("wrote c_error.json")
    return results


if __name__ == "__main__":
    run()
