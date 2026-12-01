"""R7 -- family-aware specialty / anti-specialty under the DENOISED (k24-strict) label.

The paper's Fig.~\\ref{fig:family} (and the §6 sentence citing 0.73 / 0.57 / 0.48)
comes from p3_analyze.family_aware under the per-seed k8 label pooled over all seeds
(p3_results.json[task5_family_aware][pooled]: specialty 0.7316, global_pred 0.5722,
anti_specialty 0.4801). R7 recomputes the same three pooled numbers on the k24-strict
frame (one row per instance) over the dense families that carry a usable positive count.

Gate: if the anti-specialty (worst single feature per task, deploy-the-wrong-cue) pooled
number is < 0.5 under k24, the below-chance claim survives denoising and §6 can cite the
denoised value; otherwise keep the k8 number with a per-seed-label note.

Reimplements family_aware for a pre-filtered pooled frame (no 'label'/'seed' columns).
Writes out/tts/rev2_familyaware_k24.json.
"""
import json, os
import numpy as np
import _revcommon as RC
from _revcommon import SIG
import analysis_common as AC
import labels as L

OUT = "out/tts"
MIN_CLASS = 6  # a family enters the grid only with >=6 positives AND >=6 negatives


def family_aware_pooled(d):
    """Per family: CV AUROC of each single feature (11 signals + difficulty); specialty=best,
    anti=worst. Global predictor = one pooled all-signal logistic, OOF AUROC read per family.
    Pooled specialty/anti/global weighted by per-family positives (the p3_analyze recipe)."""
    fams = sorted(d.family.unique())
    methods = list(SIG) + ["difficulty"]
    grid, npos = {}, {}
    for f in fams:
        sub = d[d.family == f]
        npos[f] = int(sub.is_overthink.sum())
        grid[f] = {}
        for mth in methods:
            dd = sub.dropna(subset=[mth, "is_overthink"])
            y = dd.is_overthink.astype(int).values
            if y.sum() < MIN_CLASS or (len(y) - y.sum()) < MIN_CLASS:
                grid[f][mth] = None; continue
            auc, _ = AC.cv_auroc(dd[[mth]].astype(float).values, y, "logistic")
            grid[f][mth] = None if np.isnan(auc) else round(auc, 4)
    # global predictor: one pooled all-signal logistic, OOF, read AUROC per family
    Xg, yg, cols, subg = AC.clean_xy(d, SIG)
    _, oof = AC.cv_auroc(Xg, yg, "logistic")
    subg = subg.copy(); subg["_oof"] = oof
    glob = {}
    for f in fams:
        gg = subg[subg.family == f]
        glob[f] = (round(AC.auroc_simple(gg.is_overthink.values, gg._oof.values), 4)
                   if gg.is_overthink.nunique() == 2 else None)
    spec, anti = {}, {}
    for f in fams:
        vals = {k: v for k, v in grid[f].items() if v is not None}
        spec[f] = (max(vals, key=vals.get), max(vals.values())) if vals else (None, None)
        anti[f] = (min(vals, key=vals.get), min(vals.values())) if vals else (None, None)
    def _pool(fam_filter):
        wfams = [f for f in fams if spec[f][1] is not None and glob.get(f) is not None and fam_filter(f)]
        if not wfams:
            return None
        w = np.array([npos[f] for f in wfams], dtype=float)
        return dict(
            specialty=round(float(np.average([spec[f][1] for f in wfams], weights=w)), 4),
            anti_specialty=round(float(np.average([anti[f][1] for f in wfams], weights=w)), 4),
            global_pred=round(float(np.average([glob[f] for f in wfams], weights=w)), 4),
            families_used=wfams)
    # primary: the 4 dense families carrying >=20 positives (the k24 density bar used
    # throughout §4); the all-qualifying variant is kept for reference (adds livecodebench
    # at 6 positives, whose positive-weighted contribution is negligible).
    pooled = _pool(lambda f: npos[f] >= 20)
    pooled_all = _pool(lambda f: True)
    return dict(families=fams, n_overthink=npos, pooled_all_qualifying=pooled_all,
                best_method_per_family={f: dict(method=spec[f][0], auroc=spec[f][1]) for f in fams},
                worst_method_per_family={f: dict(method=anti[f][0], auroc=anti[f][1]) for f in fams},
                global_per_family=glob, pooled=pooled)


def main():
    df = RC.load_instances()
    d = L.label_k24(df, strict=True,
                    keys=["model", "task", "family", "base_family", "recipe", "problem_id"])
    res = family_aware_pooled(d)
    res["label"] = "k24_strict"
    res["k8_reference"] = {"specialty": 0.7316, "global_pred": 0.5722, "anti_specialty": 0.4801,
                           "source": "p3_results.json[task5_family_aware][pooled]"}
    p = res["pooled"]
    gate_val = p["anti_specialty"] if p else None
    res["gate"] = {
        "anti_specialty_pooled_k24": gate_val,
        "worst_per_task_below_chance": bool(gate_val is not None and gate_val < 0.5),
        "decision": ("cite denoised anti-specialty in §6 (below-chance survives denoising)"
                     if (gate_val is not None and gate_val < 0.5)
                     else "keep k8 0.48 with a per-seed-label note"),
    }
    json.dump(res, open(os.path.join(OUT, "rev2_familyaware_k24.json"), "w"), indent=2)

    print("=== R7 family-aware under k24-strict ===")
    print(f"  primary pooled families (>=20 pos): {p['families_used'] if p else None}")
    print(f"  all-qualifying families (>= {MIN_CLASS} pos & {MIN_CLASS} neg): {res['pooled_all_qualifying']['families_used'] if res['pooled_all_qualifying'] else None}")
    print(f"  {'family':<14}{'pos':>5}  {'best(feat)':<24}{'anti(feat)':<24}{'global':>8}")
    for f in res["families"]:
        b = res["best_method_per_family"][f]; a = res["worst_method_per_family"][f]
        g = res["global_per_family"].get(f)
        print(f"  {f:<14}{res['n_overthink'][f]:>5}  "
              f"{str(b['method'])+' '+str(b['auroc']):<24}{str(a['method'])+' '+str(a['auroc']):<24}{str(g):>8}")
    pa = res["pooled_all_qualifying"]
    print(f"  POOLED (k24, 4 dense): specialty {p['specialty']}  global {p['global_pred']}  anti {p['anti_specialty']}")
    print(f"  POOLED (k24, +lcb):    specialty {pa['specialty']}  global {pa['global_pred']}  anti {pa['anti_specialty']}")
    print(f"  POOLED (k8, all seeds): specialty 0.7316        global 0.5722       anti 0.4801")
    print(f"  GATE: anti-specialty {gate_val} {'< 0.5 -> BELOW CHANCE survives' if res['gate']['worst_per_task_below_chance'] else '>= 0.5 -> keep k8'}")
    print(f"  DECISION: {res['gate']['decision']}")
    print("wrote out/tts/rev2_familyaware_k24.json")


if __name__ == "__main__":
    main()
