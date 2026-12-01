"""Flip-detail + mid-band k24 re-analysis (read-and-report support).

Recomputes the per-(signal, family) univariate AUROC matrix under k8 and k24-strict (each
restricted to families with >= 20 positives for that label, the Phase-1 sign_flip path), plus the
greedy-flip matrix (>= 10 positives, as in Phase 2), and derives:
  - per-signal flip status at k8 / k24 / greedy;
  - each k8 flip's two anchor families (largest |AUROC-0.5| on each side of 0.5);
  - whether a k8 anchor sits in a family that loses its positives under k24 denoising
    (logic / counting / regression / livecodebench, all < 20 k24 positives);
  - the k24 min/max family AUROC per signal and the k24 flip pairs;
  - the k24-AND-greedy flip intersection.
Also pulls the Task-3 stress-slice frontier (40/50/70%) and the per-model k64 GPQA/ScienceQA
obs/null. Writes out/tts/rev2_flip_detail.json.
"""
import json, os
import numpy as np
import rev2_common as RV
import rev2_greedy as RG
from analysis_common import SIGNAL_COLS as SIG

OUT = "out/tts/rev2_flip_detail.json"
NOISE_K24 = {"logic", "counting", "regression", "livecodebench"}  # < 20 k24 positives


def flips(row):
    vals = [v for v in row.values() if v is not None]
    return bool(vals and min(vals) < 0.5 < max(vals))


def anchors(row):
    items = [(f, v) for f, v in row.items() if v is not None]
    low = min((x for x in items if x[1] < 0.5), key=lambda x: x[1], default=None)
    high = max((x for x in items if x[1] > 0.5), key=lambda x: x[1], default=None)
    return low, high


def minmax(row):
    items = [(f, v) for f, v in row.items() if v is not None]
    if not items:
        return None, None
    return min(items, key=lambda x: x[1]), max(items, key=lambda x: x[1])


def main():
    frames = RV.build_label_frames()
    gframe, _, _ = RG.build_greedy_frame()
    k8 = RV.sign_flip_analysis(frames["k8"], min_fam_pos=20)
    k24 = RV.sign_flip_analysis(frames["k24_strict"], min_fam_pos=20)
    greedy = RV.sign_flip_analysis(gframe, min_fam_pos=10)

    per_signal = {}
    for s in SIG:
        r8, r24, rg = k8["matrix"][s], k24["matrix"][s], greedy["matrix"][s]
        f8, f24, fg = flips(r8), flips(r24), flips(rg)
        lo, hi = anchors(r8)
        anchor_noise = bool((lo and lo[0] in NOISE_K24) or (hi and hi[0] in NOISE_K24))
        k24min, k24max = minmax(r24)
        per_signal[s] = {
            "flip_k8": f8, "flip_k24": f24, "flip_greedy": fg,
            "k8_anchor_low": lo, "k8_anchor_high": hi,
            "k8_anchor_in_noise_family": anchor_noise,
            "k24_min": k24min, "k24_max": k24max,
        }

    k24_flippers = [s for s in SIG if per_signal[s]["flip_k24"]]
    greedy_flippers = [s for s in SIG if per_signal[s]["flip_greedy"]]
    dead = [s for s in SIG if per_signal[s]["flip_k8"] and not per_signal[s]["flip_k24"]]
    k24_and_greedy = [s for s in k24_flippers if s in greedy_flippers]

    k24_flip_pairs = {s: {"family_low": per_signal[s]["k24_min"][0], "auroc_low": per_signal[s]["k24_min"][1],
                          "family_high": per_signal[s]["k24_max"][0], "auroc_high": per_signal[s]["k24_max"][1]}
                      for s in k24_flippers}

    # Task 3a: stress-slice frontier at 40/50/70 for behavioral vs confidence
    U = json.load(open("out/tts/rev2_utility_stress.json"))["slices"]["stress"]["acc_points"]
    frontier = {mo: {k: U[mo][k] for k in ("acc@40", "acc@50", "acc@70")}
                for mo in ("behavioral_global", "confidence_per_model")}
    frontier["gap_behavioral_minus_confidence"] = {
        k: round(U["behavioral_global"][k] - U["confidence_per_model"][k], 4)
        for k in ("acc@40", "acc@50", "acc@70")}

    # Task 3b: per-model k64 obs/null for the two science families
    K64 = json.load(open("out/tts/rev2_k64_gpqa.json"))["rates"]
    per_model = {}
    for fam in ("science_mc", "scienceqa"):
        per_model[fam] = {}
        for m in ("7B", "14B", "OLMo-7B"):
            c = K64[fam].get(m)
            if c:
                rate, null = c["k64_rate"], c["k64_null"]
                per_model[fam][m] = {"k64_rate": rate, "k64_null": null,
                                     "obs_null": round(rate / null, 3) if null else None}

    out = {
        "matrices": {"k8": {"families_used": k8["families_used"], "matrix": k8["matrix"]},
                     "k24_strict": {"families_used": k24["families_used"], "matrix": k24["matrix"]},
                     "greedy": {"families_used": greedy["families_used"], "matrix": greedy["matrix"]}},
        "family_positives": {"k8": k8["family_positives"], "k24_strict": k24["family_positives"],
                             "greedy": greedy["family_positives"]},
        "per_signal": per_signal,
        "n_flip": {"k8": k8["n_flip"], "k24_strict": k24["n_flip"], "greedy": greedy["n_flip"]},
        "k24_flippers": k24_flippers, "greedy_flippers": greedy_flippers,
        "dead_flips_k8_not_k24": dead, "k24_flip_pairs": k24_flip_pairs,
        "k24_and_greedy_intersection": k24_and_greedy,
        "task3a_stress_frontier": frontier,
        "task3b_k64_per_model": per_model,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=2,
              default=lambda o: float(o) if isinstance(o, np.floating) else int(o))
    print("wrote", OUT)
    print("n_flip:", out["n_flip"])
    print("dead flips (k8 not k24):", dead)
    print("  each dead flip -- k8 anchor in a <20-k24-positive family?")
    for s in dead:
        p = per_signal[s]
        print(f"    {s:<20} low={p['k8_anchor_low']} high={p['k8_anchor_high']} "
              f"anchor_in_noise={p['k8_anchor_in_noise_family']}")
    print("k24 flippers (7):", k24_flippers)
    print("greedy flippers (9):", greedy_flippers)
    print("k24 AND greedy:", k24_and_greedy, f"(n={len(k24_and_greedy)})")


if __name__ == "__main__":
    main()
