"""A stronger anchor for TTC, inspired by Chain of Guidance (CoG): paraphrase the TEXT question, let the model answer every
paraphrase, and pick a consensus answer. No image, no TTC update here: this script only answers "is the consensus answer more
accurate than the single text answer y0?"  If it is, the consensus becomes the new anchor (pseudo-label) of TTC.

Per question (the CoG pipeline of Figure 2, on the text variant only):
  1. paraphrase   CoG's paraphrasePrompt (Listing 1): in-context examples of paraphrasing techniques, then "paraphrase this problem
                  with technique number k"; one request per technique, so n techniques give n different paraphrases (default
                  techniques 1,2,3 = synonyms, word forms, sentence structure; 4 = conjunctions is optional because many problems
                  have nothing to change there). <changed> (a) CoG's examples are not strictly meaning-preserving (e.g. "but ... too busy"
                  -> "Although ... busy"), and its prompt never says to keep the meaning; here every example is a short math problem
                  that is rewritten with exactly the same meaning and numbers, and the prompt states very explicitly that the meaning,
                  every number, unit, name and condition, and what is asked must not change. (b) a paraphrase is kept only if it has
                  exactly the same numbers as the original and is a real rewrite (not a copy); otherwise one more request lists the
                  numbers in the prompt, then it is dropped. The fixed instruction sentence ("Give only the answer, no steps.") and
                  the answer options of a multiple-choice question are NOT paraphrased.
  2. answer       the model answers y0 (the original question, as TTC does) and y'_1..y'_n (the paraphrases).
  3. short answer CoG asks the LLM to shorten each answer to 1-2 words. We use the answer extractor of eval_strict.py instead
                  (a number, a letter, or the first words): deterministic, no extra generation.
  4. consensus    two ways, reported side by side:
                    vote  the largest group of answers that are the SAME answer (eval_strict.same); ties -> y0's group
                    rank  CoG's rankPrompt (Listing 2): for the original question and every paraphrase the model picks the most
                          correct option among the distinct short answers (+ "Don't know the correct answer"); the option picked
                          most often wins; ties / no pick -> y0's group. The option order is rotated per question to reduce
                          position bias (<changed> not in CoG).
  The ground truth is used ONLY in the summary table, never to choose an answer.

Usage (from mmr3_eval/, on a GPU node, after `source ../env.sh`):
    python cog_anchor.py --model qwen --task Math_2-51MR_52-101MES-hard --limit 3 --show 3      # smoke test
    python cog_anchor.py --model qwen --task Math_2-51MR_52-101MES-hard                          # all 100
    python cog_anchor.py --model qwen --task Math_2-51MR_52-101MES-hard --summary_only           # only the table (no GPU, no torch)

Output (out_root defaults to ./outputs):
    outputs/cog_anchor_<model>/<task>/<id>.json    paraphrases, every answer, vote / rank choice  (written last = "done", so a
                                                   re-run skips finished items)
    outputs/cog_anchor_<model>/<task>/anchors.json {id: {"y0", "vote", "rank"}}  the anchor texts, for the next step (TTC pseudo-label)

The summary prints, per task: accuracy of y0 / vote / rank, the "any candidate is correct" upper bound, how many questions had
disagreeing candidates at all, and how many answers the consensus fixed (wrong->right) or broke (right->wrong) compared with y0.
"""
import argparse
import glob
import json
import os
import re

import eval_strict as E

HERE = os.path.dirname(os.path.abspath(__file__))
PREFIX = "Give only the answer, no steps."

TECHNIQUES = {1: "Use synonyms", 2: "Change word forms (parts of speech)", 3: "Change the structure of a sentence", 4: "Change conjunctions"}
# CoG's Listing 1 with stricter examples (same meaning, same numbers) and an explicit "do not change the meaning" rule
PARAPHRASE_PROMPT = """Today I want you to learn the ways of paraphrasing a problem WITHOUT changing its meaning. Below are four methods with examples. Go through them carefully. In every example the paraphrase means exactly the same as the original: no information is added, removed or changed, and every number stays the same.

1. Use synonyms
Problem: A baker uses 3 cups of flour for each loaf of bread. How many cups of flour does she need to make 12 loaves?
Paraphrase: A baker utilizes 3 cups of flour per loaf of bread. How many cups of flour are required to produce 12 loaves?

2. Change word forms (parts of speech)
Problem: Sara walks 3 kilometers to school each day. How many kilometers does she walk in 5 days?
Paraphrase: Sara's daily walk to school is 3 kilometers long. What distance, in kilometers, does she cover in 5 days?

3. Change the structure of a sentence
Problem: A rectangle has a length of 8 cm and a width of 5 cm. What is its area?
Paraphrase: What is the area of a rectangle whose length is 8 cm and whose width is 5 cm?

4. Change conjunctions
Problem: Sam has 6 marbles and Lee has 4 marbles. How many marbles do they have in total?
Paraphrase: Sam has 6 marbles, while Lee has 4 marbles. How many marbles do they have in total?

Now paraphrase the given problem using the technique whose number I give you. Very important: the paraphrase must mean EXACTLY the same as the original problem. Do not add, remove or change any information. Every number, unit, name, quantity and condition must stay exactly the same, and the paraphrase must ask for exactly the same thing, in the same unit. Keep the logic exactly as it is: negations, quantifiers (all, some, only, no), conditions (if, unless), and cause and effect must not change, and nothing may be added that is not in the original. Only the wording may change, as the technique says. Do not solve the problem. Do not explain anything. Output only the paraphrased problem.{note}

Technique Number: {method}
Problem: {problem}
Paraphrase:"""
NUM = re.compile(r"\d+(?:[.,]\d+)*")
OPT = re.compile(r"\n\s*\(?A[.)]\s")  # start of the answer options of a multiple-choice question


# ----------------------------------------------------------------------------------------------- text helpers (no torch)
def numbers(t):
    """The numbers of a text as written, without thousands separators ("1,000" -> "1000")."""
    return [n.replace(",", "") for n in NUM.findall(t)]


def detect_prefix(questions, fallback=PREFIX):
    """The fixed instruction at the start of every question: the longest common start (by words), cut after its last full sentence."""
    if len(questions) < 5:
        return fallback
    toks = [q.split() for q in questions]
    n = 0
    while all(len(t) > n for t in toks) and len({t[n] for t in toks}) == 1:
        n += 1
    common = " ".join(toks[0][:n])
    m = re.match(r"^(.*[.!?])(?:\s|$)", common, re.S)
    return m.group(1) if m else ""


def split_question(q, prefix):
    """question -> (fixed instruction, body that may be paraphrased, answer options block that is kept verbatim)."""
    body, pre = q.strip(), ""
    if prefix and body.startswith(prefix):
        pre, body = prefix, body[len(prefix):].strip()
    m = OPT.search(body)
    opts = ""
    if m:
        body, opts = body[:m.start()].rstrip(), body[m.start():]
    return pre, body, opts


def join(pre, body, opts):
    return " ".join(x for x in (pre, body) if x) + opts


def tidy(p):
    p = p.strip().strip('"').strip()
    p = re.sub(r"^(?:rewritten |paraphrased )?(?:problem|paraphrase)\s*:\s*", "", p, flags=re.I)
    return p.strip().strip('"').strip()


def valid(orig, p):
    """A usable paraphrase: same numbers, a rewrite (not a copy), about the same length, no solution in it."""
    if not p or sorted(numbers(orig)) != sorted(numbers(p)):
        return False
    if " ".join(p.split()) == " ".join(orig.split()):
        return False
    if not 0.4 <= len(p) / max(1, len(orig)) <= 2.5:
        return False
    return not re.search(r"answer is|\\boxed", p, re.I)


def short(out):
    """1-2 word form of an answer (what CoG's second step asks the LLM for)."""
    k = E.key(out)
    if k[0] == "N":
        v = k[1]
        return str(int(v)) if float(v).is_integer() else f"{v:g}"
    if k[0] == "L":
        return k[1].upper()
    return k[1]


def groups(outs):
    """Indices of the non-empty answers grouped by 'same answer', in order of first appearance (y0 first)."""
    gs = []
    for i, o in enumerate(outs):
        if not o.strip():
            continue
        for g in gs:
            if E.same(outs[g[0]], o):
                g.append(i)
                break
        else:
            gs.append([i])
    return gs


def vote(outs):
    """Largest group of the same answer; ties -> the group that appeared first (y0's). Returns (chosen index, group)."""
    gs = groups(outs)
    if not gs:
        return 0, [0]
    best = max(range(len(gs)), key=lambda k: (len(gs[k]), -k))
    return gs[best][0], gs[best]


def rank_prompt(question, options):
    lines = [f"Option {r + 1}: {o}" for r, o in enumerate(options)]
    lines.append(f"Option {len(options) + 1}: Don't know the correct answer")
    return ("Question: " + question + "\nFor the question above there are several options given, choose one among them "
            "which seems to be the most correct.\n" + "\n".join(lines) + "\nAnswer:")


def parse_pick(text, n_options):
    """'2', 'Option 2: 65', '2.' -> 2 (1-based); the 'Don't know' option and anything unreadable -> None."""
    m = re.match(r"\W*(?:option\s*)?(\d+)", text, re.I)
    return int(m.group(1)) if m and 1 <= int(m.group(1)) <= n_options else None


# ----------------------------------------------------------------------------------------------- the model parts
def paraphrase(vlm, body, techniques=(1, 2, 3), tries=2, max_new_tokens=300):
    """One paraphrase per technique (None if no valid one after `tries` requests; the 2nd request lists the numbers)."""
    out = []
    for m in techniques:
        got = None
        for t in range(tries):
            note = "" if t == 0 else "\nIMPORTANT: the paraphrase must contain exactly these numbers: " + ", ".join(numbers(body)) + "."
            p = tidy(vlm.generate(image=None, text=PARAPHRASE_PROMPT.format(method=m, problem=body, note=note), max_new_tokens=max(max_new_tokens, len(body) // 2 + 50)))  # long passages need more tokens
            if valid(body, p) and all(" ".join(p.split()) != " ".join(k["text"].split()) for k in out):
                got = {"technique": m, "text": p}
                break
        if got:
            out.append(got)
    return out


def rank(vlm, questions, outs):
    """CoG's rankPrompt. Returns (index of the chosen answer, per question: the picked group or None)."""
    gs = groups(outs)
    if len(gs) <= 1:  # everybody agrees: nothing to rank
        return (gs[0][0] if gs else 0), []
    shorts = [short(outs[g[0]]) for g in gs]
    tally, picks = [0] * len(gs), []
    for j, q in enumerate(questions):
        order = [(k + j) % len(gs) for k in range(len(gs))]  # <changed> rotate the options per question (position bias)
        reply = vlm.generate(image=None, text=rank_prompt(q, [shorts[k] for k in order]), max_new_tokens=8)
        p = parse_pick(reply, len(order))
        picks.append(order[p - 1] if p else None)
        if p:
            tally[order[p - 1]] += 1
    best = max(range(len(gs)), key=lambda k: (tally[k], -k))  # ties / no pick -> the earliest group (y0's)
    return gs[best][0], picks


def process(vlm, item, techniques=(1, 2, 3), prefix=PREFIX, max_new_tokens=100, para_tokens=300):
    q = item["question"]
    pre, body, opts = split_question(q, prefix)
    paras = paraphrase(vlm, body, techniques, max_new_tokens=para_tokens)
    outs = [vlm.generate(image=None, text=q, max_new_tokens=max_new_tokens)]  # y0: the original question, as in the TTC text variant
    outs += [vlm.generate(image=None, text=join(pre, p["text"], opts), max_new_tokens=max_new_tokens) for p in paras]
    vi, members = vote(outs)
    ri, picks = rank(vlm, [join("", body, opts)] + [join("", p["text"], opts) for p in paras], outs)
    return {"id": item["id"], "question": q, "paraphrases": paras, "outputs": outs, "short": [short(o) for o in outs],
            "n_groups": len(groups(outs)), "vote": {"idx": vi, "members": members, "answer": outs[vi]},
            "rank": {"idx": ri, "picks": picks, "answer": outs[ri]}}


# ----------------------------------------------------------------------------------------------- summary (no torch, no GPU)
def summarize(out_dir, data_root, task):
    gt = {it["id"]: it["gt"] for it in E.load_items(data_root, task)}
    recs = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(out_dir, "*.json"))) if not f.endswith("anchors.json")]
    recs = [r for r in recs if r["id"] in gt]
    anchors = {r["id"]: {"y0": r["outputs"][0], "vote": r["vote"]["answer"], "rank": r["rank"]["answer"]} for r in recs}
    with open(os.path.join(out_dir, "anchors.json"), "w", encoding="utf-8") as fh:
        json.dump(anchors, fh, indent=1, ensure_ascii=False)
    if not recs:
        print(f"[{task}] no finished items in {out_dir}")
        return
    n = len(recs)
    ok = lambda r, o: E.is_correct(gt[r["id"]], o)
    y0 = [ok(r, r["outputs"][0]) for r in recs]
    cols = {"vote": [ok(r, r["vote"]["answer"]) for r in recs], "rank": [ok(r, r["rank"]["answer"]) for r in recs]}
    oracle = sum(any(ok(r, o) for o in r["outputs"]) for r in recs)
    disagree = sum(r["n_groups"] > 1 for r in recs)
    paras = sum(len(r["paraphrases"]) for r in recs) / n
    pct = lambda x: f"{x}/{n} = {100 * x / n:.0f}%"
    print(f"\n[{task}] n={n}  paraphrases kept per question: {paras:.1f}")
    print(f"  accuracy   y0 (single text answer) {pct(sum(y0))}")
    for name, c in cols.items():
        fixed = sum((not a) and b for a, b in zip(y0, c))
        broke = sum(a and (not b) for a, b in zip(y0, c))
        print(f"             {name:<4} consensus            {pct(sum(c))}   vs y0: wrong->right {fixed}, right->wrong {broke}")
    print(f"  upper bound (any candidate correct)  {pct(oracle)}")
    print(f"  questions where the candidates disagree: {disagree}/{n}   (the consensus can only change these)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--task", nargs="+", required=True)
    ap.add_argument("--techniques", default="1,2,3", help="paraphrasing techniques, one paraphrase each: 1 synonyms, 2 word forms, 3 sentence structure, 4 conjunctions")
    ap.add_argument("--prefix", default="auto", help="fixed instruction sentence, kept as it is: 'auto' = found from the questions of the task, '' = none")
    ap.add_argument("--max_new_tokens", type=int, default=100, help="answers (same as the TTC runs)")
    ap.add_argument("--para_tokens", type=int, default=300, help="max tokens of one paraphrase")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--show", type=int, default=0, help="print N full examples (paraphrases + answers) per task")
    ap.add_argument("--summary_only", action="store_true")
    ap.add_argument("--model_id", default=None)
    ap.add_argument("--max_pixels", type=int, default=1024 * 28 * 28)
    ap.add_argument("--data_root", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--out_root", default=os.path.join(HERE, "outputs"))
    a = ap.parse_args()
    a.techniques = [int(x) for x in a.techniques.split(",") if x.strip()]
    assert a.techniques and all(x in TECHNIQUES for x in a.techniques), f"--techniques: choose from {list(TECHNIQUES)}"

    vlm = None
    if not a.summary_only:
        from vlm_models import get_model  # imports torch: only needed when generating
        vlm = get_model(a.model, a.model_id, max_pixels=a.max_pixels)

    from dataset_utils import load_task
    for task in a.task:
        out_dir = os.path.join(a.out_root, f"cog_anchor_{a.model}", task)
        if vlm is not None:
            os.makedirs(out_dir, exist_ok=True)
            items = load_task(a.data_root, task)
            prefix = detect_prefix([it["question"] for it in items]) if a.prefix == "auto" else a.prefix
            print(f"[{task}] fixed instruction (not paraphrased): {prefix!r}")
            items = items[a.start:]
            if a.limit:
                items = items[:a.limit]
            print(f"[{task}] {len(items)} items -> {out_dir}")
            for k, item in enumerate(items):
                path = os.path.join(out_dir, f"{item['id']}.json")
                if os.path.exists(path):
                    continue
                rec = process(vlm, item, a.techniques, prefix, a.max_new_tokens, a.para_tokens)
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(rec, fh, indent=1, ensure_ascii=False)  # written last = "done"
                print(f"  {item['id']}: {len(rec['paraphrases'])} paraphrases  short answers {rec['short']}  "
                      f"vote={rec['short'][rec['vote']['idx']]}  rank={rec['short'][rec['rank']['idx']]}  groups={rec['n_groups']}", flush=True)
                if k < a.show:
                    print("    original :", rec["question"][:300])
                    for k, (p, o) in enumerate(zip(rec["paraphrases"], rec["outputs"][1:]), 1):
                        print(f"    technique {p['technique']}:", p["text"][:300], "->", repr(o[:60]))
                    print("    y0       :", repr(rec["outputs"][0][:60]))
        summarize(out_dir, a.data_root, task)


if __name__ == "__main__":
    main()
