"""Phase 0 generation worker.

A worker processes ONE unit = (model_key, family, shard_idx). It loads the vLLM
model once and loops over all budgets, writing one parquet per
(model, family, budget, shard). Per-budget parquet existence => skip (fine-grained
resume). A `.done` marker for the whole unit is written at the end.

Two-stage budget forcing per (problem, budget):
  stage 1: generate thinking with stop=["</think>"], max_tokens=budget
  stage 2: if it closed naturally, append "</think>" and continue to the answer;
           if the cap was hit (or budget==0), append "</think>\\n\\nFinal answer:"
           and force the answer (max_tokens=512).

Sampling: k @ temperature=0.6 top_p=0.95 (default k=8, set with --k)  +  1 greedy.
sample_idx 0 = greedy (a single decode regardless of k).
"""
import argparse
import json
import os
import re
import sys
import time

import pandas as pd

import phase0_tasks as T

BUDGETS_FULL = [0, 256, 512, 1024, 2048, 4096, 8192]
BUDGETS_SUBSET = [0, 512, 2048, 8192]
# CORE: the minimal grid that supports the full Track-A predictor (short signals @512,
# difficulty @2048, MU = P(4096)-P(512)). Used for the cross-base models + seed reps to
# keep the sweep within wall-clock. Full grid only adds TTS-curve resolution.
BUDGETS_CORE = [0, 512, 2048, 4096]
# PAIR: the minimal short/long pair needed for the MU=P(4096)-P(512) overthink label,
# used by the k=64 GPQA top-up (no budget-0 or difficulty budget required).
BUDGETS_PAIR = [512, 4096]
BUDGET_SETS = {"full": BUDGETS_FULL, "subset": BUDGETS_SUBSET, "core": BUDGETS_CORE,
               "pair": BUDGETS_PAIR}

MODELS = {
    "1.5B": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", 1),
    "7B":   ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", 1),
    "14B":  ("deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", 1),
    "32B":  ("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", 2),
    "QwQ-32B": ("Qwen/QwQ-32B", 2),
    # Phase 3 cross-base-family models (Task 3)
    "Llama-8B": ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", 1),  # Llama-3.1 base, distill recipe
    "Phi4-14B": ("microsoft/Phi-4-reasoning", 1),                  # Phi-4 base, MSFT recipe
    "OLMo-7B": ("allenai/Olmo-3-7B-Think", 1),                    # OLMo base (Dolma), Ai2 recipe — breadth (4th family)
    # Optional large Llama point (TP=4) — only if budget allows
    "Llama-70B": ("deepseek-ai/DeepSeek-R1-Distill-Llama-70B", 4),
}

K_SAMPLES = 8

# Per-family answer-token cap (Task 0): small enough that the FORCED answer stage
# can't brute-force the answer for short-answer families, large enough for code.
# Calibrated via scripts/probe_answer_cap.py (saturation sweep). Default 256.
# Calibrated from probe_answer_cap.py saturation sweep (out/tts/probe_answer_cap__*.json):
# smallest cap where greedy accuracy plateaus. MC needs ~1 token of answer; math is
# reasoning- not cap-limited (boxed expr, 256 fine); gsm8k/counting/regression/logic
# need ~512 to express the answer after </think> without truncation; code needs ~1024.
ANSWER_MAX_TOKENS_BY_FAMILY = {
    "math": 256, "gsm8k": 512, "counting": 512, "regression": 512,
    "science_mc": 64, "scienceqa": 128, "logic": 512,
    "livecodebench": 1024,
}
ANSWER_MAX_TOKENS_DEFAULT = 256
MAX_MODEL_LEN = 16384

# Per-answer-type stage-2 forcing prefix (after the forced "</think>").
FORCE_PREFIX = {
    "math": "Final answer:", "mc": "Final answer:", "kk": "Final answer:",
    "exact": "Final answer:", "code": "```python\n",
}

GEN_DIR = "data/tts/generations"

# Opt-in reasoning-prefix seam (default no-op): if set, this string is appended AFTER the
# opening "<think>\n" so it becomes a first-person prefix the model continues from. The paper's
# runs leave it empty (behavior unchanged); faithfulness_f3 sets it per arm to steer register.
THINK_SEED = ""

_MARKERS = {
    "wait": re.compile(r"\bwait\b", re.IGNORECASE),
    "but": re.compile(r"\bbut\b", re.IGNORECASE),
    "actually": re.compile(r"\bactually\b", re.IGNORECASE),
    "hmm": re.compile(r"\bhmm+\b", re.IGNORECASE),
    "alternatively": re.compile(r"\balternativ", re.IGNORECASE),
    "recheck": re.compile(r"\b(re-?check|double[- ]?check|let me verify)\b", re.IGNORECASE),
}


def trace_feats(text):
    return {f"mk_{k}": len(rx.findall(text)) for k, rx in _MARKERS.items()}


def shard_problems(items, shard_idx, n_shards):
    return [it for i, it in enumerate(items) if i % n_shards == shard_idx]


def mean_logprob(out):
    lps = out.logprobs
    toks = out.token_ids
    if not lps or not toks:
        return None
    vals = []
    for t, tid in zip(lps, toks):
        if t is None:
            continue
        lp = t.get(tid)
        if lp is not None:
            vals.append(lp.logprob)
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--family", required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--nshards", type=int, required=True)
    ap.add_argument("--k", type=int, default=K_SAMPLES,
                    help="number of temperature samples per (problem, budget); greedy is always 1 extra")
    ap.add_argument("--budgets", default="full", choices=["full", "subset", "core", "pair"])
    ap.add_argument("--subset_size", type=int, default=0,
                    help="if >0, restrict the family to the first N problems (Track B subset)")
    ap.add_argument("--seed", type=int, default=1234,
                    help="run seed: vLLM seed + sampling seed + per-seed problem set")
    ap.add_argument("--gendir", default=GEN_DIR, help="output dir for parquet shards")
    args = ap.parse_args()

    gen_dir = args.gendir
    os.makedirs(gen_dir, exist_ok=True)
    seed_tag = f"seed{args.seed}"
    unit_tag = f"{args.model}__{args.family}__s{args.shard}of{args.nshards}__{args.budgets}__{seed_tag}"
    done_marker = os.path.join(gen_dir, f".done__{unit_tag}")
    if os.path.exists(done_marker):
        print(f"[skip] unit done: {unit_tag}", flush=True)
        return

    budgets = BUDGET_SETS[args.budgets]
    model_path, tp = MODELS[args.model]

    # ---- load problems for this shard (per-seed problem set) ----
    items_all = T.load_family(args.family, seed=args.seed)
    items_all.sort(key=lambda d: d["problem_id"])
    if args.subset_size and args.subset_size > 0:
        items_all = items_all[:args.subset_size]
    items = shard_problems(items_all, args.shard, args.nshards)
    print(f"[unit] {unit_tag}: {len(items)} problems, budgets={budgets}", flush=True)
    if not items:
        open(done_marker, "w").write("empty\n")
        return

    # ---- figure out which budgets still need doing ----
    def _out_path(b):
        return os.path.join(
            gen_dir,
            f"{args.model}__{args.family}__b{b}__s{args.shard}of{args.nshards}__{seed_tag}.parquet")

    todo_budgets = []
    for b in budgets:
        if not os.path.exists(_out_path(b)):
            todo_budgets.append(b)
    if not todo_budgets:
        open(done_marker, "w").write("all-parquet-present\n")
        print(f"[skip] all budgets present for {unit_tag}", flush=True)
        return

    # ---- load model once ----
    from vllm import LLM, SamplingParams
    t0 = time.time()
    enforce_eager = os.environ.get("ENFORCE_EAGER", "1") == "1"
    llm = LLM(model=model_path, tensor_parallel_size=tp, dtype="bfloat16",
              gpu_memory_utilization=0.90, max_model_len=MAX_MODEL_LEN,
              enforce_eager=enforce_eager, trust_remote_code=True, seed=args.seed)
    tok = llm.get_tokenizer()
    print(f"[load] {args.model} loaded in {time.time()-t0:.0f}s (tp={tp})", flush=True)

    # base prompts (end with the opening <think>)
    base_prompts = []
    for it in items:
        msgs = T.build_messages(it)
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if "<think>" not in p[-32:]:
            p = p + "<think>\n"
        if THINK_SEED:
            p = p + THINK_SEED
        base_prompts.append(p)

    for b in todo_budgets:
        _run_budget(llm, SamplingParams, tok, items, base_prompts, args, b, _out_path(b))

    open(done_marker, "w").write("done\n")
    print(f"[done] {unit_tag}", flush=True)


def _run_budget(llm, SamplingParams, tok, items, base_prompts, args, budget, out_path):
    tmp_path = out_path + ".tmp"
    ans_max = ANSWER_MAX_TOKENS_BY_FAMILY.get(args.family, ANSWER_MAX_TOKENS_DEFAULT)
    t0 = time.time()

    # ---- STAGE 1: thinking ----
    # For each problem we want 8 sampled + 1 greedy stage-1 thinking traces.
    # budget==0 => no thinking; skip stage 1 entirely.
    n_problems = len(items)
    # records[(prob_idx, sample_idx)] = dict
    think_text = {}
    closed = {}
    think_tokens = {}

    if budget > 0:
        sp_sample = SamplingParams(n=args.k, temperature=0.6, top_p=0.95,
                                   max_tokens=budget, stop=["</think>"], seed=args.seed)
        sp_greedy = SamplingParams(n=1, temperature=0.0, max_tokens=budget,
                                   stop=["</think>"])
        r_sample = llm.generate(base_prompts, sp_sample)
        r_greedy = llm.generate(base_prompts, sp_greedy)
        for pi, ro in enumerate(r_sample):
            for si, o in enumerate(ro.outputs):
                sidx = si + 1  # 1..8 sampled
                think_text[(pi, sidx)] = o.text
                closed[(pi, sidx)] = (o.stop_reason == "</think>") or (o.finish_reason == "stop")
                think_tokens[(pi, sidx)] = len(o.token_ids)
        for pi, ro in enumerate(r_greedy):
            o = ro.outputs[0]
            think_text[(pi, 0)] = o.text
            closed[(pi, 0)] = (o.stop_reason == "</think>") or (o.finish_reason == "stop")
            think_tokens[(pi, 0)] = len(o.token_ids)
    else:
        for pi in range(n_problems):
            for sidx in range(0, args.k + 1):
                think_text[(pi, sidx)] = ""
                closed[(pi, sidx)] = False
                think_tokens[(pi, sidx)] = 0

    # ---- STAGE 2: answer ----
    keys = [(pi, sidx) for pi in range(n_problems) for sidx in range(0, args.k + 1)]
    stage2_prompts = []
    forced_flag = []
    for (pi, sidx) in keys:
        th = think_text[(pi, sidx)]
        at = items[pi]["answer_type"]
        prefix = FORCE_PREFIX.get(at, "Final answer:")
        if closed[(pi, sidx)] and budget > 0:
            combined = base_prompts[pi] + th + "</think>\n\n"
            forced_flag.append(False)
        else:
            combined = base_prompts[pi] + th + "</think>\n\n" + prefix
            forced_flag.append(True)
        stage2_prompts.append(combined)

    # greedy keys use temperature 0; sampled use 0.6. Split into two batches.
    greedy_idx = [i for i, (pi, sidx) in enumerate(keys) if sidx == 0]
    sample_idx = [i for i, (pi, sidx) in enumerate(keys) if sidx != 0]

    answer_text = [None] * len(keys)
    answer_lp = [None] * len(keys)

    def _do(idx_list, temperature):
        if not idx_list:
            return
        sp = SamplingParams(n=1, temperature=temperature,
                            top_p=(0.95 if temperature > 0 else 1.0),
                            max_tokens=ans_max, logprobs=1,
                            seed=(args.seed if temperature > 0 else None))
        prompts = [stage2_prompts[i] for i in idx_list]
        res = llm.generate(prompts, sp)
        for j, ro in zip(idx_list, res):
            o = ro.outputs[0]
            answer_text[j] = o.text
            answer_lp[j] = mean_logprob(o)

    _do(greedy_idx, 0.0)
    _do(sample_idx, 0.6)

    # ---- assemble + grade (Task 0: grade on the FULL output = thinking+answer) ----
    rows = []
    for i, (pi, sidx) in enumerate(keys):
        it = items[pi]
        at = it["answer_type"]
        a_txt = answer_text[i] or ""
        th = think_text[(pi, sidx)]
        prefix = FORCE_PREFIX.get(at, "Final answer:")
        answer_portion = (prefix + a_txt) if forced_flag[i] else a_txt
        # Canonical grade: scan the FULL generated text so a \boxed{}/answer written
        # INSIDE <think> is never missed (eliminates the boxed-in-thinking bias at
        # the source; storage truncation can no longer affect grading).
        full_text = th + "\n" + answer_portion
        correct, pred = T.verify(it, full_text)
        # Audit: grade the answer portion alone too (cheap, except code) so we can
        # confirm None-rate symmetry and measure thinking-recovery.
        if at == "code":
            correct_ao = correct
        else:
            correct_ao, _ = T.verify(it, answer_portion)
        tf = trace_feats(th)
        row = dict(
            model=args.model, task=it["task"], family=it["family"],
            problem_id=it["problem_id"], budget=budget, sample_idx=sidx,
            is_greedy=(sidx == 0),
            answer=pred, correct=bool(correct),
            correct_answer_only=bool(correct_ao), gold=it["gold"],
            answer_type=at,
            thinking_tokens_used=int(think_tokens[(pi, sidx)]),
            closed_think=bool(closed[(pi, sidx)]),
            forced_answer=bool(forced_flag[i]),
            answer_logprob=answer_lp[i],
            thinking_char_len=len(th),
            answer_text=a_txt[:2000],
            thinking_text=th[:6000],
            seed=args.seed,
        )
        row.update(tf)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, out_path)
    acc = df[df.sample_idx > 0].correct.mean() if (df.sample_idx > 0).any() else float("nan")
    print(f"[budget {budget}] {len(rows)} rows, sampled_acc={acc:.3f}, "
          f"{time.time()-t0:.0f}s -> {os.path.basename(out_path)}", flush=True)


if __name__ == "__main__":
    main()
