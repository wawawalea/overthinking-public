"""Task 0 calibration: per-family answer-token saturation sweep + new-model/format
validation. Generates stage-1 thinking ONCE per problem (greedy) at a fixed short
budget, then re-runs the forced/closed stage-2 answer at several answer caps,
grading on the FULL output. The smallest cap where greedy accuracy plateaus is the
non-spoiling per-family cap.

Run as one array task per model. Cheap (greedy only, small probe set).
"""
import argparse, json, os, time
import pandas as pd
import phase0_tasks as T
from phase0_worker import FORCE_PREFIX

OUT = "out/tts"
THINK_BUDGET = 512
CAPS = {
    "default": [64, 128, 256, 512, 1024],
    "livecodebench": [512, 1024, 2048, 4096],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="7B")
    ap.add_argument("--families", default="math,gsm8k,counting,regression,science_mc,scienceqa,logic,livecodebench")
    ap.add_argument("--nprobe", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    from phase0_worker import MODELS
    model_path, tp = MODELS[args.model]
    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(model=model_path, tensor_parallel_size=tp, dtype="bfloat16",
              gpu_memory_utilization=0.90, max_model_len=16384,
              enforce_eager=True, trust_remote_code=True, seed=args.seed)
    tok = llm.get_tokenizer()
    print(f"[load] {args.model} in {time.time()-t0:.0f}s", flush=True)

    results = {}
    for fam in args.families.split(","):
        items = T.load_family(fam, seed=args.seed)
        items = sorted(items, key=lambda d: d["problem_id"])[:args.nprobe]
        base = []
        for it in items:
            p = tok.apply_chat_template(T.build_messages(it), tokenize=False, add_generation_prompt=True)
            if "<think>" not in p[-32:]:
                p = p + "<think>\n"
            base.append(p)
        # stage 1: greedy thinking at THINK_BUDGET
        sp1 = SamplingParams(n=1, temperature=0.0, max_tokens=THINK_BUDGET, stop=["</think>"])
        r1 = llm.generate(base, sp1)
        th, closed = [], []
        for ro in r1:
            o = ro.outputs[0]
            th.append(o.text)
            closed.append((o.stop_reason == "</think>") or (o.finish_reason == "stop"))
        caps = CAPS.get(fam, CAPS["default"])
        fam_res = {}
        for cap in caps:
            prompts, forced = [], []
            for pi, it in enumerate(items):
                at = it["answer_type"]
                prefix = FORCE_PREFIX.get(at, "Final answer:")
                if closed[pi]:
                    prompts.append(base[pi] + th[pi] + "</think>\n\n"); forced.append(False)
                else:
                    prompts.append(base[pi] + th[pi] + "</think>\n\n" + prefix); forced.append(True)
            sp2 = SamplingParams(n=1, temperature=0.0, max_tokens=cap)
            r2 = llm.generate(prompts, sp2)
            ncorr = 0
            for pi, ro in enumerate(r2):
                it = items[pi]; at = it["answer_type"]
                prefix = FORCE_PREFIX.get(at, "Final answer:")
                a_txt = ro.outputs[0].text
                ap_txt = (prefix + a_txt) if forced[pi] else a_txt
                ok, _ = T.verify(it, th[pi] + "\n" + ap_txt)
                ncorr += int(bool(ok))
            acc = ncorr / len(items)
            fam_res[cap] = round(acc, 4)
            print(f"[{args.model}] {fam} cap={cap}: acc={acc:.3f} (n={len(items)}, forced={sum(forced)})", flush=True)
        results[fam] = fam_res
    out = dict(model=args.model, think_budget=THINK_BUDGET, nprobe=args.nprobe, caps=results)
    path = os.path.join(OUT, f"probe_answer_cap__{args.model}.json")
    json.dump(out, open(path, "w"), indent=2)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
