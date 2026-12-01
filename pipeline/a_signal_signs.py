"""A2.1 — per-family signal analysis: WHY the overthinking predictor fails to transfer.

For each task family, compute the univariate AUROC of each short-budget signal for
detecting overthink (pooled over 7B+14B). If a signal's AUROC is >0.5 in some families
and <0.5 in others, its sign FLIPS across families -> a single global predictor cannot
transfer. This turns the negative transfer result into a mechanism.
"""
import json
import os
import numpy as np
import pandas as pd

import analysis_common as AC

OUT = "out/tts"


def run(models=("7B", "14B")):
    inst = pd.read_parquet(os.path.join(OUT, "instances.parquet"))
    inst = inst[(inst.label != "na") & (inst.model.isin(models))].copy()
    sigs = [c for c in AC.SIGNAL_COLS if c in inst.columns]
    fams = sorted(inst.family.unique())
    table = {}  # signal -> {family: auroc}
    for s in sigs:
        table[s] = {}
        for fam in fams:
            g = inst[inst.family == fam].dropna(subset=[s, "is_overthink"])
            table[s][fam] = AC.auroc_simple(g.is_overthink.values, g[s].values)
    # flip detection: signals whose univariate AUROC crosses 0.5 across families
    flips = {}
    for s in sigs:
        vals = [v for v in table[s].values() if not np.isnan(v)]
        if vals:
            flips[s] = dict(min=float(np.nanmin(vals)), max=float(np.nanmax(vals)),
                            spread=float(np.nanmax(vals) - np.nanmin(vals)),
                            crosses_half=bool(min(vals) < 0.5 < max(vals)))
    result = dict(models=list(models), families=fams,
                  univariate_auroc_by_family=table, flip_summary=flips)
    json.dump(result, open(os.path.join(OUT, "a_signal_signs.json"), "w"), indent=2)

    # pretty print
    print(f"{'signal':<22}" + "".join(f"{f[:8]:>9}" for f in fams) + "   spread cross0.5")
    for s in sigs:
        row = "".join(f"{table[s][f]:>9.2f}" if not np.isnan(table[s][f]) else f"{'-':>9}" for f in fams)
        print(f"{s:<22}{row}   {flips[s]['spread']:>5.2f}   {flips[s]['crosses_half']}")
    n_cross = sum(v["crosses_half"] for v in flips.values())
    print(f"\n{n_cross}/{len(flips)} signals have univariate AUROC that crosses 0.5 across families "
          f"(sign flip => explains non-transfer)")
    print("wrote a_signal_signs.json")
    return result


if __name__ == "__main__":
    run()
