"""Phase 1c -- the four headline analyses under the k=24 primary label, with k24-strict,
k24-loose and the original k8 label reported side by side.

Output: out/tts/rev2_k24_primary.json  (new file; never overwrites the rev_* JSONs).
Run: PYTHONPATH=analysis/revision:analysis_rev:. python analysis/revision/rev2_labels.py
"""
import json, os
import numpy as np
import rev2_common as RV

OUT = "out/tts/rev2_k24_primary.json"


def main():
    frames = RV.build_label_frames()
    results = {}
    for name in ["k24_strict", "k24_loose", "k8"]:
        print(f"=== running analyses under label {name} ===", flush=True)
        results[name] = RV.run_all(frames[name])
        r = results[name]
        ta = r["transfer_asymmetry"]
        vd = r["variance_decomp"]
        sf = r["sign_flip"]
        wt = r["within_task"]
        print(f"  n_pos={r['n_positive']}  transfer task={ta['task_mean']} base={ta['base_mean']} "
              f"asym={ta['asymmetry_base_minus_task']}")
        print(f"  variance(minpos={vd.get('minpos')}): type2 task={vd.get('type2',{}).get('task')} "
              f"model={vd.get('type2',{}).get('model')} (n_cells={vd.get('n_cells')})")
        print(f"  sign_flip: {sf['n_flip']}/{sf['n_signals']} over {sf['n_families_used']} families "
              f"(>= {sf['min_fam_pos']} pos)")
        print(f"  within: task_identity={wt['task_identity_pooled']} ({wt['task_identity_method']}) "
              f"signals+onehot={wt['signals_plus_taskonehot_pooled']}")

    out = {"labels": ["k24_strict", "k24_loose", "k8"], "results": results,
           "_note": "Primary label = k24_strict (true k=24, all 3 seeds). k24_loose reproduces the "
                    "legacy average-of-available pooling; on this na-filtered Track-A frame every "
                    "instance has all 3 seeds so k24_loose == k24_strict. k8 = per-seed parquet label."}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else int(o))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
