"""Re-grade fix for the answer-extraction bias.

At long budgets, R1 models often write \\boxed{} INSIDE the thinking block and only
paraphrase after </think>, so grading the post-think text alone misses the answer ->
spurious 'wrong' -> inflated overthinking (worst for math/regression at budget 4096+).

Fix (matches standard R1 eval): for every row currently graded WRONG, re-extract the
answer from the FULL text (thinking_text + answer_text) and re-verify. This can only
flip wrong->correct (recover a missed answer); it never flips a correct row. Targeted,
monotonic, safe. (Stored thinking_text is the first 6000 chars, so ~38% of very long
traces whose box sits past the truncation remain unrecovered -> residual reported.)
"""
import glob
import os
import sys

import pandas as pd

import phase0_tasks as T

GEN = "data/tts/generations"


def regrade_file(path):
    df = pd.read_parquet(path)
    if "correct" not in df or "thinking_text" not in df:
        return 0, 0
    wrong = df.index[~df["correct"].astype(bool)]
    flips = 0
    for i in wrong:
        atype = df.at[i, "answer_type"]
        think = df.at[i, "thinking_text"] or ""
        ans = df.at[i, "answer_text"] or ""
        # cheap pre-filter for the slow math verifier: only bother if the thinking
        # block plausibly contains a final answer the post-think text lacked
        if atype == "math" and "\\boxed" not in think:
            continue
        combined = str(think) + "\n" + str(ans)
        item = {"answer_type": atype, "gold": df.at[i, "gold"], "meta": {}}
        ok, pred = T.verify(item, combined)
        if ok:
            df.at[i, "correct"] = True
            if pred is not None:
                df.at[i, "answer"] = pred
            flips += 1
    if flips:
        tmp = path + ".tmp"
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    return flips, len(wrong)


def main():
    files = sorted(glob.glob(os.path.join(GEN, "*.parquet")))
    total_flip = total_wrong = 0
    for k, f in enumerate(files):
        fl, wr = regrade_file(f)
        total_flip += fl; total_wrong += wr
        if fl:
            print(f"[{k+1}/{len(files)}] {os.path.basename(f)}: +{fl} recovered", flush=True)
    print(f"\nDONE: recovered {total_flip} answers out of {total_wrong} previously-wrong rows "
          f"({100*total_flip/max(total_wrong,1):.1f}%)", flush=True)


if __name__ == "__main__":
    main()
