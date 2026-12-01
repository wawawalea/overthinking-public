"""Build the work-unit manifest for the Phase 0 sweep.

Each unit (one line, JSON) = one (model, family, shard) processed by phase0_worker.
Priority ordering matches the plan:
  P1: 7B + 14B, all families, full budgets        (feeds Track A + C)
  P2: 1.5B + 32B, 400-problem subset, subset budgets (feeds Track B)

We split units by GPU requirement so they go to the right SLURM array:
  tp1 manifest: 1.5B/7B/14B  (1 GPU)
  tp2 manifest: 32B          (2 GPUs)
"""
import json
import os

# shard counts per family (~50 problems/shard)
NSHARDS = {
    "math": 10, "science_mc": 4, "logic": 5,
    "gsm8k": 5, "counting": 3, "regression": 3,
}
# per-family subset sizes for Track B (1.5B/32B), totalling ~400
SUBSET = {
    "math": 120, "science_mc": 60, "logic": 60,
    "gsm8k": 60, "counting": 50, "regression": 50,
}
SUBSET_NSHARDS = {
    "math": 3, "science_mc": 2, "logic": 2,
    "gsm8k": 2, "counting": 2, "regression": 2,
}
FAMILIES = ["math", "science_mc", "logic", "gsm8k", "counting", "regression"]


def build():
    tp1, tp2 = [], []
    # P1: 7B + 14B full
    for model in ["7B", "14B"]:
        for fam in FAMILIES:
            for s in range(NSHARDS[fam]):
                tp1.append(dict(priority=1, model=model, family=fam, shard=s,
                                nshards=NSHARDS[fam], budgets="full", subset_size=0))
    # P2: 1.5B + 32B subset
    for model in ["1.5B", "32B"]:
        dest = tp2 if model == "32B" else tp1
        for fam in FAMILIES:
            for s in range(SUBSET_NSHARDS[fam]):
                dest.append(dict(priority=2, model=model, family=fam, shard=s,
                                 nshards=SUBSET_NSHARDS[fam], budgets="subset",
                                 subset_size=SUBSET[fam]))
    # sort by priority so lower array indices run first
    tp1.sort(key=lambda u: (u["priority"], u["model"], u["family"], u["shard"]))
    tp2.sort(key=lambda u: (u["priority"], u["model"], u["family"], u["shard"]))
    return tp1, tp2


if __name__ == "__main__":
    os.makedirs("manifests", exist_ok=True)
    tp1, tp2 = build()
    with open("manifests/units_tp1.jsonl", "w") as f:
        for u in tp1:
            f.write(json.dumps(u) + "\n")
    with open("manifests/units_tp2.jsonl", "w") as f:
        for u in tp2:
            f.write(json.dumps(u) + "\n")
    print(f"tp1 units (1 GPU): {len(tp1)}")
    print(f"tp2 units (2 GPU, 32B): {len(tp2)}")
    from collections import Counter
    print("tp1 by model:", Counter(u["model"] for u in tp1))
    print("tp2 by model:", Counter(u["model"] for u in tp2))
