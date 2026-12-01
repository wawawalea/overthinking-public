"""Phase 3 work-unit manifest (Tasks 0-4 generation).

One line = one (model, family, shard, budgets, seed) unit -> phase0_worker.
Output goes to data/tts/gen_p3 with seed-tagged, per-budget parquet shards
(grade-on-full + per-family answer caps already baked into the worker).

Priority tiers (lower array index runs first; babysitter retries failures):
  P1  seed 1234, CORE budgets, Track-A models (Qwen 7B/14B, Llama-8B, Phi4, QwQ) x 8 families
      -> the comprehensive single-seed result: predictor + difficulty control +
         cross-FAMILY transfer + cross-BASE-family transfer + new modalities.
  P2  seed 1234, Track B: 1.5B (tp1) + 32B subset (tp2), subset budgets.
  P3  seed 1234, FULL budgets for 7B/14B (adds 256/1024/8192 -> TTS curves + Track C).
  P4  seeds 2026/31, CORE budgets, headline 4 models (7B/14B/Llama-8B/QwQ) -> seed variance.
  P5  seeds 2026/31, Phi4 + Track B (1.5B/32B) -> deeper variance, if wall-clock allows.

GPU tiers: tp1 = {1.5B,7B,14B,Llama-8B,Phi4-14B} (1 GPU); tp2 = {32B,QwQ-32B} (2 GPU).
"""
import json
import os
from collections import Counter

SEEDS = [1234, 2026, 31]
GENDIR = "data/tts/gen_p3"
FAMILIES = ["math", "science_mc", "logic", "gsm8k", "counting", "regression",
            "scienceqa", "livecodebench"]

# ~100 problems/shard (code smaller: slow long answers). Same across budget-sets so
# a CORE unit and a FULL unit of the same family share per-budget parquet files.
NSHARDS = {"math": 6, "science_mc": 2, "logic": 4, "gsm8k": 4, "counting": 4,
           "regression": 4, "scienceqa": 4, "livecodebench": 3}
# Track-B 32B subset: ~50 problems/family (1 shard) keeps the expensive 2-GPU model cheap.
SUBSET_32B = {f: 50 for f in FAMILIES}

TP2 = {"32B", "QwQ-32B"}


def tier(model):
    return "tp2" if model in TP2 else "tp1"


def add(units, pri, model, fam, nsh, budgets, seed, subset=0, k=8, gendir=GENDIR):
    for s in range(nsh):
        units.append(dict(priority=pri, model=model, family=fam, shard=s, nshards=nsh,
                          budgets=budgets, subset_size=subset, seed=seed, gendir=gendir, k=k))


def build():
    units = []
    s0 = SEEDS[0]
    track_a_full = ["7B", "14B", "Llama-8B", "Phi4-14B", "QwQ-32B"]
    headline = ["7B", "14B", "Llama-8B", "QwQ-32B"]

    # P1: seed0, CORE budgets, Track-A models
    for m in track_a_full:
        for f in FAMILIES:
            add(units, 1, m, f, NSHARDS[f], "core", s0)
    # P2: seed0, Track B (1.5B full-set tp1 + 32B subset tp2), subset budgets
    for f in FAMILIES:
        add(units, 2, "1.5B", f, NSHARDS[f], "subset", s0)
        add(units, 2, "32B", f, 1, "subset", s0, subset=SUBSET_32B[f])
    # P3: seed0, FULL budgets for 7B/14B (fills 256/1024/8192 on top of core)
    for m in ["7B", "14B"]:
        for f in FAMILIES:
            add(units, 3, m, f, NSHARDS[f], "full", s0)
    # P4: seeds 1,2, CORE, headline models
    for seed in SEEDS[1:]:
        for m in headline:
            for f in FAMILIES:
                add(units, 4, m, f, NSHARDS[f], "core", seed)
    # P5: seeds 1,2, Phi4 (core) + Track B
    for seed in SEEDS[1:]:
        for f in FAMILIES:
            add(units, 5, "Phi4-14B", f, NSHARDS[f], "core", seed)
            add(units, 5, "1.5B", f, NSHARDS[f], "subset", seed)
            add(units, 5, "32B", f, 1, "subset", seed, subset=SUBSET_32B[f])

    units.sort(key=lambda u: (u["priority"], tier(u["model"]), u["seed"], u["model"], u["family"], u["shard"]))
    tp1 = [u for u in units if tier(u["model"]) == "tp1"]
    tp2 = [u for u in units if tier(u["model"]) == "tp2"]
    return tp1, tp2


K64_GENDIR = "data/tts/gen_k64"
K64_MODELS = ["7B", "14B", "OLMo-7B"]
K64_FAMILIES = ["science_mc", "scienceqa"]


def build_k64():
    """Revision k=64 GPQA top-up: models {7B,14B,OLMo-7B} x families {science_mc,scienceqa}
    x all 3 seeds, budgets {512,4096} only ('pair'), k=64, written to a NEW gen_k64 dir.
    All three models are tp1 (1 GPU)."""
    units = []
    for seed in SEEDS:
        for m in K64_MODELS:
            for f in K64_FAMILIES:
                add(units, 1, m, f, NSHARDS[f], "pair", seed, k=64, gendir=K64_GENDIR)
    units.sort(key=lambda u: (u["seed"], u["model"], u["family"], u["shard"]))
    return units


if __name__ == "__main__":
    import sys
    os.makedirs("manifests", exist_ok=True)
    if "--k64" in sys.argv:
        u = build_k64()
        with open("manifests/k64_tp1.jsonl", "w") as f:
            for x in u:
                f.write(json.dumps(x) + "\n")
        print(f"k64 tp1 units (1 GPU): {len(u)}")
        print("by model:", Counter(x["model"] for x in u))
        print("by family:", Counter(x["family"] for x in u))
        print("by seed:", Counter(x["seed"] for x in u))
        sys.exit(0)
    tp1, tp2 = build()
    with open("manifests/phase3_tp1.jsonl", "w") as f:
        for u in tp1:
            f.write(json.dumps(u) + "\n")
    with open("manifests/phase3_tp2.jsonl", "w") as f:
        for u in tp2:
            f.write(json.dumps(u) + "\n")
    print(f"phase3 tp1 units (1 GPU): {len(tp1)}")
    print(f"phase3 tp2 units (2 GPU): {len(tp2)}")
    for pri in sorted(set(u["priority"] for u in tp1 + tp2)):
        c1 = sum(1 for u in tp1 if u["priority"] == pri)
        c2 = sum(1 for u in tp2 if u["priority"] == pri)
        print(f"  P{pri}: tp1={c1} tp2={c2}")
    print("tp1 by model:", Counter(u["model"] for u in tp1))
    print("tp2 by model:", Counter(u["model"] for u in tp2))
