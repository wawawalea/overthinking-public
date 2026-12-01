"""Phase 2 work-unit manifest.

Expensive additions on top of Phase 0:
  - QwQ-32B: FULL budgets, all families, FULL problem set (cross-architecture transfer
    for Track A; leave-one-model-out 7B/14B -> QwQ).  TP=2 -> tp2.
  - 32B + 1.5B on the FULL set at subset budgets (Track B full-set expansion).
    32B -> tp2, 1.5B -> tp1.

Shard sizes ~50 problems/shard (same convention as Phase 0).
"""
import json
import os

NSHARDS_FULL = {  # ~50 problems/shard on the full family
    "math": 10, "science_mc": 4, "logic": 5,
    "gsm8k": 5, "counting": 3, "regression": 3,
}
FAMILIES = ["math", "science_mc", "logic", "gsm8k", "counting", "regression"]


def build():
    tp1, tp2 = [], []
    # QwQ-32B: full budgets, full set, TP=2
    for fam in FAMILIES:
        for s in range(NSHARDS_FULL[fam]):
            tp2.append(dict(priority=1, model="QwQ-32B", family=fam, shard=s,
                            nshards=NSHARDS_FULL[fam], budgets="full", subset_size=0))
    # Track B full-set expansion: 32B (tp2) + 1.5B (tp1), subset budgets, FULL set
    for fam in FAMILIES:
        for s in range(NSHARDS_FULL[fam]):
            tp2.append(dict(priority=2, model="32B", family=fam, shard=s,
                            nshards=NSHARDS_FULL[fam], budgets="subset", subset_size=0))
            tp1.append(dict(priority=2, model="1.5B", family=fam, shard=s,
                            nshards=NSHARDS_FULL[fam], budgets="subset", subset_size=0))
    tp1.sort(key=lambda u: (u["priority"], u["model"], u["family"], u["shard"]))
    tp2.sort(key=lambda u: (u["priority"], u["model"], u["family"], u["shard"]))
    return tp1, tp2


if __name__ == "__main__":
    os.makedirs("manifests", exist_ok=True)
    tp1, tp2 = build()
    with open("manifests/phase2_tp1.jsonl", "w") as f:
        for u in tp1:
            f.write(json.dumps(u) + "\n")
    with open("manifests/phase2_tp2.jsonl", "w") as f:
        for u in tp2:
            f.write(json.dumps(u) + "\n")
    from collections import Counter
    print(f"phase2 tp1 units (1 GPU): {len(tp1)}  ", Counter(u['model'] for u in tp1))
    print(f"phase2 tp2 units (2 GPU): {len(tp2)}  ", Counter(u['model'] for u in tp2))
