"""Phase 0 task loaders, synthetic generators, prompt builders, and verifiers.

Every task exposes a programmatic gold answer and a verifier. Tasks are normalized
to a list of dicts:
    {problem_id, family, task, question, gold, answer_type, meta}

answer_type in {"math", "mc", "exact"} selects the verifier.

Families (for the transfer control):
    math_competition  -> MATH-500, AIME-2024, AIME-2025
    science_mc         -> GPQA-Diamond
    logic              -> ZebraLogic (derived single-cell question)
    gsm8k              -> GSM8K
    counting           -> synthetic counting-with-distractors
    regression         -> synthetic regression-with-spurious-features

NOTE: we keep math_competition as ONE family (math), but record `task` so MATH-500
vs AIME can be separated in analysis. The plan needs >=4 families for transfer; we
have: math, science_mc, logic, gsm8k, counting, regression  (6 families).
"""
import hashlib
import json
import os
import random
import re
from functools import lru_cache

# Materialized problem cache: built ONCE on the login node, read by every worker.
# This avoids many concurrent workers racing on the shared HF datasets cache
# (which corrupts dataset_info.json under HF_HUB_OFFLINE).
PROBLEM_CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 "data/tts/problems")

# ---------------------------------------------------------------------------
# Determinism helpers
# ---------------------------------------------------------------------------

def _seed_from(s):
    return int(hashlib.md5(str(s).encode()).hexdigest(), 16) % (2**31)


# ---------------------------------------------------------------------------
# Real datasets
# ---------------------------------------------------------------------------

def load_math500():
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    out = []
    for i, r in enumerate(ds):
        out.append(dict(
            problem_id=f"math500-{i}",
            family="math", task="MATH-500",
            question=r["problem"].strip(),
            gold=str(r["answer"]).strip(),
            answer_type="math",
            meta={"level": r.get("level"), "subject": r.get("subject")},
        ))
    return out


def load_aime():
    from datasets import load_dataset
    out = []
    ds24 = load_dataset("Maxwell-Jia/AIME_2024", split="train")
    for i, r in enumerate(ds24):
        out.append(dict(
            problem_id=f"aime2024-{r.get('ID', i)}",
            family="math", task="AIME-2024",
            question=str(r["Problem"]).strip(),
            gold=str(r["Answer"]).strip(),
            answer_type="math",
            meta={"year": 2024},
        ))
    ds25 = load_dataset("yentinglin/aime_2025", split="train")
    for i, r in enumerate(ds25):
        out.append(dict(
            problem_id=f"aime2025-{r.get('id', i)}",
            family="math", task="AIME-2025",
            question=str(r["problem"]).strip(),
            gold=str(r["answer"]).strip(),
            answer_type="math",
            meta={"year": 2025},
        ))
    return out


def load_gpqa_diamond():
    """fingertap/GPQA-Diamond: ungated mirror; `question` already contains the
    a)/b)/c)/d) options, `answer` is the gold letter."""
    from datasets import load_dataset
    ds = load_dataset("fingertap/GPQA-Diamond", split="test")
    out = []
    for i, r in enumerate(ds):
        gold_letter = str(r["answer"]).strip().upper()
        if gold_letter not in "ABCD":
            continue
        q = str(r["question"]).strip()
        out.append(dict(
            problem_id=f"gpqa-{i}",
            family="science_mc", task="GPQA-Diamond",
            question=q,
            gold=gold_letter,
            answer_type="mc",
            meta={},
        ))
    return out


def load_zebra(max_items=250):
    """Derive a single-cell question from each grid puzzle's solution so we get a
    clean programmatic gold + exact-match verifier (full-grid grading is brittle)."""
    from datasets import load_dataset
    import ast
    ds = load_dataset("allenai/ZebraLogicBench", "grid_mode", split="test",
                      trust_remote_code=True)
    out = []
    for i, r in enumerate(ds):
        sol = r["solution"]
        if isinstance(sol, str):
            try:
                sol = ast.literal_eval(sol)
            except Exception:
                continue
        header = sol.get("header", [])
        rows = sol.get("rows", [])
        if not rows or len(header) < 2:
            continue
        rng = random.Random(_seed_from(f"zebra-{r.get('id', i)}"))
        # pick an attribute column (not the House index col, which is col 0) and a row
        col = rng.randint(1, len(header) - 1)
        row_idx = rng.randint(0, len(rows) - 1)
        house_label = rows[row_idx][0]
        attr = header[col]
        gold = str(rows[row_idx][col]).strip()
        q = (str(r["puzzle"]).strip()
             + f"\n\nQuestion: In House {house_label}, what is the {attr}?")
        out.append(dict(
            problem_id=f"zebra-{r.get('id', i)}",
            family="logic", task="ZebraLogic",
            question=q,
            gold=gold,
            answer_type="exact",
            meta={"size": r.get("size")},
        ))
        if len(out) >= max_items:
            break
    return out


def gen_knights_knaves(n=250, seed=0):
    """Self-contained constraint-tracking logic puzzles (knights always tell the
    truth, knaves always lie). Brute-force over all 2^N role assignments; keep only
    puzzles with EXACTLY ONE consistent assignment, so gold is programmatic + unique.
    This replaces ZebraLogic (whose public release hides the solution grid)."""
    import itertools
    NAMES = ["Alice", "Bob", "Carol", "Dave", "Eve"]
    out = []
    attempts = 0
    idx = 0
    while len(out) < n and attempts < n * 200:
        attempts += 1
        rng = random.Random(_seed_from(f"kk-{seed}-{attempts}"))
        N = rng.choice([3, 3, 4, 4, 5])
        names = NAMES[:N]

        def make_stmt():
            t = rng.choice(["is", "both", "either", "same", "diff"])
            if t == "is":
                tgt = rng.choice(names); role = rng.choice(["knight", "knave"])
                return ("is", tgt, role)
            if t in ("both", "either"):
                a, b = rng.sample(names, 2); role = rng.choice(["knight", "knave"])
                return (t, a, b, role)
            a, b = rng.sample(names, 2)
            return (t, a, b)

        stmts = {p: make_stmt() for p in names}

        def eval_stmt(s, assign):
            k = assign  # name -> True(knight)/False(knave)
            if s[0] == "is":
                return k[s[1]] == (s[2] == "knight")
            if s[0] == "both":
                r = (s[3] == "knight"); return (k[s[1]] == r) and (k[s[2]] == r)
            if s[0] == "either":
                r = (s[3] == "knight"); return (k[s[1]] == r) or (k[s[2]] == r)
            if s[0] == "same":
                return k[s[1]] == k[s[2]]
            if s[0] == "diff":
                return k[s[1]] != k[s[2]]
            return False

        consistent = []
        for combo in itertools.product([True, False], repeat=N):
            assign = dict(zip(names, combo))
            if all(eval_stmt(stmts[p], assign) == assign[p] for p in names):
                consistent.append(assign)
        if len(consistent) != 1:
            continue
        sol = consistent[0]

        def stmt_text(p, s):
            if s[0] == "is":
                return f"{p} says, \"{s[1]} is a {s[2]}.\""
            if s[0] == "both":
                return f"{p} says, \"{s[1]} and {s[2]} are both {s[3]}s.\""
            if s[0] == "either":
                return f"{p} says, \"At least one of {s[1]} or {s[2]} is a {s[3]}.\""
            if s[0] == "same":
                return f"{p} says, \"{s[1]} and {s[2]} are the same type.\""
            return f"{p} says, \"{s[1]} and {s[2]} are different types.\""

        lines = [stmt_text(p, stmts[p]) for p in names]
        rng.shuffle(lines)
        gold = ", ".join(f"{p}={'knight' if sol[p] else 'knave'}" for p in names)
        q = ("On an island, knights always tell the truth and knaves always lie. "
             f"There are {N} inhabitants: {', '.join(names)}.\n"
             + "\n".join(lines)
             + "\n\nDetermine whether each inhabitant is a knight or a knave.")
        out.append(dict(
            problem_id=f"kk-{idx}",
            family="logic", task="knights-knaves",
            question=q, gold=gold, answer_type="kk",
            meta={"N": N, "names": names},
        ))
        idx += 1
    return out


def load_gsm8k(max_items=250):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    out = []
    for i, r in enumerate(ds):
        ans = r["answer"].split("####")[-1].strip().replace(",", "")
        out.append(dict(
            problem_id=f"gsm8k-{i}",
            family="gsm8k", task="GSM8K",
            question=r["question"].strip(),
            gold=ans,
            answer_type="math",
            meta={},
        ))
        if len(out) >= max_items:
            break
    return out


@lru_cache(maxsize=64)
def _exists(repo):
    try:
        from huggingface_hub import dataset_info
        dataset_info(repo)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Synthetic overthinking-inducers (reimplemented from arXiv:2507.14417)
# ---------------------------------------------------------------------------
# These two generators reliably induce flips: the correct procedure is trivial,
# but distractors / spurious structure tempt the model to "keep thinking" and
# talk itself out of the right answer.

_DISTRACTOR_SENTENCES = [
    "The weather that afternoon was unusually mild for the season.",
    "A nearby radio was playing an old jazz tune.",
    "Earlier in the week the price of coffee had risen slightly.",
    "Someone mentioned that the train would be late again.",
    "The walls of the room were painted a faded shade of green.",
    "A cat had wandered through the courtyard around noon.",
    "The librarian had recommended a novel about the sea.",
    "It was the kind of day that made people nostalgic.",
    "The bakery down the street had sold out of bread.",
    "A light drizzle had started and then stopped within minutes.",
    "The clock on the mantel was running three minutes fast.",
    "Their neighbor was repainting the fence a brighter color.",
    "The bus route had been changed the previous month.",
    "A flock of birds settled briefly on the telephone wire.",
    "The conference had been rescheduled twice already.",
]

_COUNT_ITEMS = ["apples", "marbles", "stamps", "coins", "pencils", "buttons",
                "stickers", "cards", "shells", "ribbons"]


def gen_counting(n=150, seed=0):
    """Counting-with-distractors: a simple add/subtract counting story, padded with
    k irrelevant 'distractor' sentences. Gold = the integer count."""
    out = []
    for i in range(n):
        rng = random.Random(_seed_from(f"count-{seed}-{i}"))
        item = rng.choice(_COUNT_ITEMS)
        name = rng.choice(["Alex", "Sam", "Jordan", "Riley", "Casey", "Morgan"])
        start = rng.randint(8, 40)
        events = []
        total = start
        n_events = rng.randint(2, 5)
        story = [f"{name} starts with {start} {item}."]
        for _ in range(n_events):
            if total <= 1 or rng.random() < 0.5:
                d = rng.randint(1, 12)
                total += d
                story.append(f"{name} then gets {d} more {item}.")
            else:
                d = rng.randint(1, min(12, total))
                total -= d
                story.append(f"{name} then gives away {d} {item}.")
        # interleave k distractor sentences
        k = rng.randint(3, 8)
        distractors = rng.sample(_DISTRACTOR_SENTENCES, k)
        # weave distractors between events
        woven = []
        di = 0
        for s in story:
            woven.append(s)
            if di < len(distractors) and rng.random() < 0.7:
                woven.append(distractors[di]); di += 1
        woven.extend(distractors[di:])
        q = " ".join(woven) + f"\n\nHow many {item} does {name} have at the end?"
        out.append(dict(
            problem_id=f"count-{i}",
            family="counting", task="counting-distractors",
            question=q, gold=str(total), answer_type="math",
            meta={"k_distractors": k},
        ))
    return out


def gen_regression(n=150, seed=0):
    """Regression-with-spurious-features: give a few (x, y) points generated by an
    exact integer linear rule y = a*x + b, plus several SPURIOUS feature columns of
    random noise. Ask to predict y for a new x. The rule is exactly recoverable from
    any two points; the spurious columns tempt over-analysis. Gold = a*x_q + b."""
    out = []
    for i in range(n):
        rng = random.Random(_seed_from(f"reg-{seed}-{i}"))
        a = rng.randint(2, 9)
        b = rng.randint(-5, 15)
        n_points = rng.randint(4, 6)
        n_spurious = rng.randint(2, 4)
        xs = rng.sample(range(1, 30), n_points)
        lines = []
        header = ["x"] + [f"f{j}" for j in range(1, n_spurious + 1)] + ["y"]
        lines.append("Data (columns: " + ", ".join(header) + "):")
        for x in xs:
            spur = [rng.randint(0, 999) for _ in range(n_spurious)]
            y = a * x + b
            row = [str(x)] + [str(s) for s in spur] + [str(y)]
            lines.append("  " + ", ".join(row))
        x_q = rng.choice([v for v in range(1, 30) if v not in xs])
        gold = a * x_q + b
        q = ("\n".join(lines)
             + f"\n\nThe target y is an exact linear function of x only "
               f"(the f-columns are irrelevant noise). "
               f"What is y when x = {x_q}?")
        out.append(dict(
            problem_id=f"reg-{i}",
            family="regression", task="regression-spurious",
            question=q, gold=str(gold), answer_type="math",
            meta={"a": a, "b": b, "n_spurious": n_spurious},
        ))
    return out


# ---------------------------------------------------------------------------
# Phase 3 additions: ScienceQA (text-only MC) + LiveCodeBench (code-exec)
# ---------------------------------------------------------------------------

_SCIENCEQA_HF = "tasksource/ScienceQA_text_only"


def load_scienceqa(max_items=400, split="test", shuffle_seed=12345):
    """Text-only ScienceQA multiple-choice. Choices vary in count (2-5), so the
    valid-letter set is per-item (stored in meta['n_choices']). Gold = letter."""
    from datasets import load_dataset
    LETTERS = "ABCDEFGHIJ"
    ds = load_dataset(_SCIENCEQA_HF, split=split)
    idxs = list(range(len(ds)))
    random.Random(shuffle_seed).shuffle(idxs)
    out = []
    for i in idxs:
        r = ds[i]
        choices = list(r["choices"])
        if not (2 <= len(choices) <= len(LETTERS)):
            continue
        gold_idx = int(r["answer"])
        if not (0 <= gold_idx < len(choices)):
            continue
        body = "\n".join(f"{LETTERS[j]}. {c}" for j, c in enumerate(choices))
        q = str(r["question"]).strip() + "\n\nChoices:\n" + body
        out.append(dict(
            problem_id=f"scienceqa-{i}",
            family="scienceqa", task="ScienceQA",
            question=q,
            gold=LETTERS[gold_idx],
            answer_type="mc",
            meta={"n_choices": len(choices), "subject": r.get("subject")},
        ))
        if len(out) >= max_items:
            break
    return out


# LiveCodeBench: pre-downloaded into a local Hugging Face cache (read-only).
_LCB_SNAP_GLOB = ("$HF_HOME/hub/"
                  "datasets--livecodebench--code_generation_lite/snapshots/*")
_LCB_FILES = ["test.jsonl", "test2.jsonl", "test3.jsonl",
              "test4.jsonl", "test5.jsonl", "test6.jsonl"]


def load_livecodebench(max_items=180, shuffle_seed=12345):
    """LiveCodeBench (code generation). Keep only problems with stdin/stdout public
    tests (the form our executor supports). Bias the subset toward easy+medium so
    the model can actually solve some (overthinking needs flippable problems). Gold
    is by execution; tests are carried in meta['tests']. Adapted from OPSD's
    livecodebench.py (logic copied, not imported)."""
    import glob
    snaps = sorted(glob.glob(_LCB_SNAP_GLOB))
    if not snaps:
        raise FileNotFoundError(f"LiveCodeBench snapshot not found: {_LCB_SNAP_GLOB}")
    snap = snaps[-1]
    rows, seen = [], set()
    for fn in _LCB_FILES:
        fp = os.path.join(snap, fn)
        if not os.path.exists(fp):
            continue
        with open(fp) as fh:
            for ln, line in enumerate(fh):
                if not line.strip():
                    continue
                ex = json.loads(line)
                qid = str(ex.get("question_id", f"lcb-{fn}-{ln}"))
                if qid in seen:
                    continue
                tc = ex.get("public_test_cases") or "[]"
                if isinstance(tc, str):
                    try:
                        tc = json.loads(tc)
                    except Exception:
                        tc = []
                stdin_tests = [{"input": t.get("input", ""), "output": t.get("output", "")}
                               for t in tc if isinstance(t, dict)
                               and t.get("testtype", "stdin") == "stdin"]
                if not stdin_tests:
                    continue
                seen.add(qid)
                question = (ex.get("question_content") or ex.get("question")
                            or ex.get("prompt", ""))
                rows.append(dict(
                    qid=qid, question=str(question).strip(),
                    difficulty=ex.get("difficulty", "unknown"),
                    starter=ex.get("starter_code", "") or "",
                    tests=stdin_tests,
                ))
    # rank easy<medium<hard so the front of the (shuffled-within-difficulty) list
    # is solvable; this controls measurement of overthinking (need some flips).
    order = {"easy": 0, "medium": 1, "hard": 2}
    rng = random.Random(shuffle_seed)
    rng.shuffle(rows)
    rows.sort(key=lambda r: order.get(r["difficulty"], 3))
    out = []
    for r in rows[:max_items]:
        starter = ("\n\nUse this starter code:\n```python\n" + r["starter"] + "\n```"
                   if r["starter"].strip() else "")
        out.append(dict(
            problem_id=f"lcb-{r['qid']}",
            family="livecodebench", task="LiveCodeBench",
            question=r["question"] + starter,
            gold="<execution>",
            answer_type="code",
            meta={"tests": r["tests"], "difficulty": r["difficulty"]},
        ))
    return out


# ---------------------------------------------------------------------------
# Prompt construction (format instructions per answer_type)
# ---------------------------------------------------------------------------

def build_messages(item):
    at = item["answer_type"]
    q = item["question"]
    if at == "math":
        instr = ("Solve the problem. Put your final answer inside \\boxed{}.")
    elif at == "mc":
        n = (item.get("meta") or {}).get("n_choices", 4)
        letters = "ABCDEFGHIJ"[:n]
        instr = ("Answer the multiple-choice question. End your response with "
                 f"'Final answer: X' where X is one of {', '.join(letters)}.")
    elif at == "code":
        instr = ("Write a complete, self-contained Python program that reads from "
                 "standard input and writes the answer to standard output. Put the "
                 "final solution in a single ```python code block.")
    elif at == "kk":
        instr = ("Work out each inhabitant's type. End your response with a single "
                 "line: 'Final answer: Name=knight, Name=knave, ...' listing every "
                 "inhabitant with knight or knave.")
    else:  # exact
        instr = ("Solve the puzzle. End your response with 'Final answer: <answer>' "
                 "giving only the requested value.")
    user = f"{q}\n\n{instr}"
    return [{"role": "user", "content": user}]


# ---------------------------------------------------------------------------
# Answer extraction + verification
# ---------------------------------------------------------------------------

def _extract_boxed(text):
    idx = text.rfind("\\boxed")
    if idx == -1:
        return None
    i = idx + len("\\boxed")
    while i < len(text) and text[i] in " ":
        i += 1
    if i >= len(text) or text[i] != "{":
        return None
    depth = 0
    start = i
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:j]
    return None


def _extract_final_answer(text):
    # look for 'Final answer:' (case-insensitive), take the tail
    m = list(re.finditer(r"final answer\s*[:\-]?\s*", text, re.IGNORECASE))
    if m:
        tail = text[m[-1].end():].strip()
        # take first line
        return tail.split("\n")[0].strip()
    return None


_CODE_BLOCK = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _extract_code(text):
    """Last fenced python block; tolerant of a missing closing fence (forced gen)."""
    blocks = _CODE_BLOCK.findall(text)
    if blocks:
        return blocks[-1].strip()
    # tolerate an unterminated final fence
    idx = text.rfind("```python")
    if idx == -1:
        idx = text.rfind("```")
    if idx != -1:
        tail = text[idx:].split("\n", 1)
        if len(tail) == 2:
            code = tail[1]
            # cut a trailing fence if present
            code = code.split("```")[0]
            return code.strip()
    return None


def extract_answer(item, text):
    at = item["answer_type"]
    if at == "mc":
        n = (item.get("meta") or {}).get("n_choices", 4)
        letters = "ABCDEFGHIJ"[:n]
        lset = f"[{letters}]"
        # prefer an explicit boxed letter, then 'Final answer:'
        b = _extract_boxed(text)
        if b:
            mm = re.search(lset, b.upper())
            if mm:
                return mm.group(0)
        fa = _extract_final_answer(text)
        if fa:
            mm = re.search(lset, fa.upper())
            if mm:
                return mm.group(0)
        # fallback: last standalone valid letter mention
        cands = re.findall(rf"\b({lset})\b", text.upper())
        return cands[-1] if cands else None
    # math / exact: prefer boxed, then Final answer
    b = _extract_boxed(text)
    if b is not None:
        return b.strip()
    fa = _extract_final_answer(text)
    if fa is not None:
        return fa.strip()
    return None


def _norm_num(s):
    if s is None:
        return None
    s = s.strip().replace(",", "").replace("$", "").replace("\\", "")
    s = s.replace("\\!", "").strip()
    m = re.search(r"-?\d+\.?\d*", s)
    return m.group(0) if m else s


def _parse_kk(text):
    pairs = re.findall(r"([A-Za-z]+)\s*[=:\-]\s*(knight|knave)", text, re.IGNORECASE)
    d = {}
    for name, role in pairs:
        d[name.strip().lower()] = role.strip().lower()
    return d


def _rlimits():
    """Cap address space and CPU time so a runaway model-generated program cannot
    harm the shared compute node (good-citizen sandboxing on top of the timeout)."""
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))   # 2 GB
        resource.setrlimit(resource.RLIMIT_CPU, (10, 10))                    # 10s CPU
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    except Exception:
        pass


def _run_stdin(code, stdin, timeout=8.0):
    """Run code in a subprocess feeding stdin; return (stdout, err_or_None)."""
    import subprocess, sys, tempfile
    from pathlib import Path
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], input=stdin,
                           capture_output=True, text=True, timeout=timeout,
                           preexec_fn=_rlimits)
        if p.returncode != 0:
            return p.stdout, (p.stderr.strip().splitlines()[-1] if p.stderr else "nonzero exit")
        return p.stdout, None
    except subprocess.TimeoutExpired:
        return "", "TimeoutExpired"
    except Exception as e:
        return "", repr(e)
    finally:
        try:
            Path(path).unlink(missing_ok=True)
        except Exception:
            pass


def _norm_lines(s):
    return "\n".join(ln.rstrip() for ln in s.strip().splitlines())


def verify_code(item, full_text):
    """Execution-based grading: all public stdin/stdout tests must pass."""
    code = _extract_code(full_text)
    if code is None:
        return False, None
    tests = (item.get("meta") or {}).get("tests") or []
    if not tests:
        return False, code[:200]
    for t in tests:
        out, err = _run_stdin(code, t.get("input", ""))
        if err is not None:
            return False, code[:200]
        if _norm_lines(out) != _norm_lines(t.get("output", "")):
            return False, code[:200]
    return True, code[:200]


def verify(item, pred_text):
    """Return (correct: bool, pred_answer: str|None)."""
    at = item["answer_type"]
    gold = item["gold"]
    if at == "code":
        return verify_code(item, pred_text)
    if at == "kk":
        gold_d = _parse_kk(gold)
        pred_d = _parse_kk(pred_text)
        # require all named inhabitants present and correct
        ok = bool(gold_d) and all(pred_d.get(k) == v for k, v in gold_d.items())
        pred_str = ", ".join(f"{k}={pred_d[k]}" for k in sorted(pred_d)) if pred_d else None
        return ok, pred_str
    pred = extract_answer(item, pred_text)
    if pred is None:
        return False, None
    if at == "mc":
        return (pred.strip().upper() == gold.strip().upper()), pred
    if at == "math":
        # try math_verify first, fall back to numeric normalization
        try:
            from math_verify import parse, verify as mv_verify
            g = parse(gold if "\\" in str(gold) or "{" in str(gold) else f"${gold}$")
            p = parse(pred if ("\\" in pred or "{" in pred or "/" in pred) else f"${pred}$")
            if mv_verify(g, p):
                return True, pred
        except Exception:
            pass
        pn, gn = _norm_num(pred), _norm_num(gold)
        if pn is not None and gn is not None:
            try:
                if abs(float(pn) - float(gn)) < 1e-6:
                    return True, pred
            except Exception:
                pass
            if pn == gn:
                return True, pred
        return False, pred
    # exact (logic): case-insensitive trimmed exact match
    return (str(pred).strip().lower() == str(gold).strip().lower()), pred


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def load_all_full():
    """Full problem pool for the 7B/14B sweep."""
    tasks = []
    tasks += load_math500()
    tasks += load_aime()
    tasks += load_gpqa_diamond()
    tasks += gen_knights_knaves(250)
    tasks += load_gsm8k(max_items=250)
    tasks += gen_counting(150)
    tasks += gen_regression(150)
    return tasks


FAMILIES = ["math", "science_mc", "logic", "gsm8k", "counting", "regression"]
# Phase 3 family set (adds two new modalities; bigger synthetic families).
FAMILIES_P3 = FAMILIES + ["scienceqa", "livecodebench"]

# Phase 3 synthetic family sizes (Task 1: bigger samples -> tighter AUROCs).
SYNTH_N = {"logic": 400, "counting": 400, "regression": 400}
REAL_N = {"gsm8k": 400, "scienceqa": 400, "livecodebench": 180}


def _build_family(family, seed=0):
    """Build a family's problems. Synthetic families mix the run `seed` into their
    RNG so different seeds get different problems; real datasets are identical
    across seeds (run-to-run variance there comes from vLLM sampling)."""
    if family == "math":
        return load_math500() + load_aime()
    if family == "science_mc":
        return load_gpqa_diamond()
    if family == "logic":
        return gen_knights_knaves(SYNTH_N["logic"], seed=seed)
    if family == "gsm8k":
        return load_gsm8k(max_items=REAL_N["gsm8k"])
    if family == "counting":
        return gen_counting(SYNTH_N["counting"], seed=seed)
    if family == "regression":
        return gen_regression(SYNTH_N["regression"], seed=seed)
    if family == "scienceqa":
        return load_scienceqa(max_items=REAL_N["scienceqa"])
    if family == "livecodebench":
        return load_livecodebench(max_items=REAL_N["livecodebench"])
    raise ValueError(family)


def problem_dir(seed=None):
    if seed is None:
        return PROBLEM_CACHE_DIR
    return os.path.join(os.path.dirname(PROBLEM_CACHE_DIR), f"problems_s{seed}")


def load_family(family, allow_build=True, seed=None):
    """Read the family's problems from the local JSONL cache if present (the path
    workers take), otherwise build it (the login-node path). When `seed` is given,
    reads/writes the per-seed problem dir."""
    cache = os.path.join(problem_dir(seed), f"{family}.jsonl")
    if os.path.exists(cache):
        with open(cache) as f:
            return [json.loads(line) for line in f if line.strip()]
    if not allow_build:
        raise FileNotFoundError(f"problem cache missing for {family}: {cache}")
    return _build_family(family, seed=seed or 0)


def materialize(families=None, seed=None):
    """Build every family once and persist to JSONL. Run on the login node."""
    pdir = problem_dir(seed)
    os.makedirs(pdir, exist_ok=True)
    families = families or FAMILIES
    for fam in families:
        items = _build_family(fam, seed=seed or 0)
        tmp = os.path.join(pdir, f"{fam}.jsonl.tmp")
        with open(tmp, "w") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")
        os.replace(tmp, os.path.join(pdir, f"{fam}.jsonl"))
        print(f"materialized {fam} (seed={seed}): {len(items)} problems")


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    if args and args[0] == "materialize":
        seed = int(args[1]) if len(args) > 1 else None
        fams = args[2:] or FAMILIES_P3
        materialize(fams, seed=seed)
        sys.exit(0)
    fam = args[0] if args else None
    if fam:
        items = load_family(fam)
        print(f"{fam}: {len(items)} items")
        print(items[0]["question"][:500])
        print("GOLD:", items[0]["gold"], "TYPE:", items[0]["answer_type"])
    else:
        for f in FAMILIES_P3:
            try:
                items = _build_family(f)
                print(f"{f}: {len(items)} items, sample gold={items[0]['gold']!r}")
            except Exception as e:
                print(f"{f}: ERROR {e}")
