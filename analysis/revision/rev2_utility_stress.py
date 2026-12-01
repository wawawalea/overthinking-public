"""Phase 5 -- utility-simulation stress slice.

Runs the decoupled held-out utility sim (a1_utility_heldout.compute) on workload slices:
  full    : the whole Track-A workload (used only to assert the headline cells reproduce)
  stress  : the high-overthink corner -- models {Phi4-14B, 7B, Llama-8B, OLMo-7B} x
            families {science_mc, scienceqa} (where routing has the most to gain/lose)
  low     : the complement (everything else), the low-overthink workload

Reports the same monitor set and 40/50/60/70 budget grid as the paper's Table 6, plus each
slice's oracle iso-accuracy compute fraction and accuracy ceiling. Output:
out/tts/rev2_utility_stress.json (never touches rev_a1_utility_heldout.json).
"""
import json, os
import numpy as np
import a1_utility_heldout as A1

OUT = "out/tts/rev2_utility_stress.json"
STRESS_MODELS = {"Phi4-14B", "7B", "Llama-8B", "OLMo-7B"}
STRESS_FAMS = {"science_mc", "scienceqa"}
TOL = 0.005


def stress_mask(df):
    return df.model.isin(STRESS_MODELS) & df.family.isin(STRESS_FAMS)


def trim(out):
    """Keep the Table-6 payload (drop the 51-point curves) + oracle ceiling/iso."""
    mons = out["monitors"]
    acc = {m: {k: out["acc_points"][m][k]["mean"] for k in ("acc@40", "acc@50", "acc@60", "acc@70")}
           for m in mons}
    summ = {m: {"peak_acc": (out["summary"][m]["peak_acc"] or {}).get("mean"),
                "iso_acc_compute_frac": (out["summary"][m]["iso_acc_compute_frac"] or {}).get("mean")}
            for m in mons}
    anc = {k: out["anchors"][k]["mean"] for k in out["anchors"]}
    return {
        "n_rows_per_seed": None,
        "overthink_rate_pooled": out["overthink_rate_pooled"],
        "anchors": anc,
        "acc_points": acc,
        "summary": summ,
        "oracle_iso_acc_compute_frac": summ["oracle"]["iso_acc_compute_frac"],
        "oracle_peak_acc": summ["oracle"]["peak_acc"],
        "accuracy_ceiling_always_long": anc["acc_long"],
        "accuracy_floor_always_short": anc["acc_short"],
    }


def main():
    d_full = A1.load_workload()
    print("=== full workload (reproduction check) ===", flush=True)
    out_full = A1.compute(d_full)
    bg = out_full["acc_points"]["behavioral_global"]["acc@50"]["mean"]
    cpm = out_full["acc_points"]["confidence_per_model"]["acc@50"]["mean"]
    passed = abs(bg - 0.759) <= TOL and abs(cpm - 0.664) <= TOL
    print(f"behavioral_global acc@50={bg:.4f} (target 0.759)  "
          f"confidence_per_model acc@50={cpm:.4f} (target 0.664)  -> GATE5 {'PASS' if passed else 'FAIL'}")
    if not passed:
        raise SystemExit("GATE 5 default-filter reproduction FAILED; not running slices")

    d_stress = d_full[stress_mask(d_full)].copy()
    d_low = d_full[~stress_mask(d_full)].copy()
    for name, dd in [("stress", d_stress), ("low", d_low)]:
        print(f"\n=== {name} slice: {dd[['model','family']].drop_duplicates().shape[0]} (model,family) cells, "
              f"{len(dd)} rows, {dd.model.nunique()} models, {sorted(dd.family.unique())[:3]}... ===", flush=True)

    slices = {}
    for name, dd in [("full", d_full), ("stress", d_stress), ("low", d_low)]:
        out = out_full if name == "full" else A1.compute(dd)
        t = trim(out)
        t["n_rows_per_seed"] = int(len(dd) // 3)
        t["models"] = sorted(dd.model.unique())
        t["families"] = sorted(dd.family.unique())
        slices[name] = t
        A1.print_summary(out)

    payload = {
        "gate5_reproduction": {"behavioral_global_acc50": bg, "confidence_per_model_acc50": cpm,
                               "tol": TOL, "passed": bool(passed)},
        "slice_defs": {"stress_models": sorted(STRESS_MODELS), "stress_families": sorted(STRESS_FAMS),
                       "low": "complement of stress within Track-A"},
        "slices": slices,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(payload, open(OUT, "w"), indent=2, default=float)
    print("\nwrote", OUT)

    print("\n=== headline: behavioral_global vs confidence_per_model vs oracle (acc@50) ===")
    for name in ["full", "stress", "low"]:
        s = slices[name]
        print(f"  {name:<7} overthink={s['overthink_rate_pooled']:.3f}  "
              f"beh_global@50={s['acc_points']['behavioral_global']['acc@50']:.4f}  "
              f"conf_permodel@50={s['acc_points']['confidence_per_model']['acc@50']:.4f}  "
              f"oracle@50={s['acc_points']['oracle']['acc@50']:.4f}  "
              f"oracle_iso={s['oracle_iso_acc_compute_frac']}  ceiling(long)={s['accuracy_ceiling_always_long']:.4f}")


if __name__ == "__main__":
    main()
