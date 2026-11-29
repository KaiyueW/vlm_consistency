"""Make a misspelled / letter-jumbled version of the TEXT variant, leaving the numbers (and the math) untouched.

Inspired by "Aoccdrnig to rscheearch at Cmabrigde Uinervtisy ...": people (and strong LLMs) can still read
    "Give only the answer, no steps. The ratio of boys to girls in a math class is 5:8. How many girls ..."
    ->  "Give olny the aswner, no setps. The raito of byos to grils in a mtah calss is 5:8. How mnay gilrs ..."

What is changed: only runs of letters that have 4+ letters. What is NEVER changed (checked after every file, see check_invariants):
    - every character that is not a letter A-Z/a-z (digits, ":", "$", "%", ".", ",", newlines, spaces ...), so every number is identical
    - letter runs touching a digit ("5th", "260kg", "H2O"), words with <= 3 letters (incl. option letters "A." "B)")
    - math: $...$, $$...$$, \\( ... \\), \\[ ... \\], and LaTeX commands written after a backslash
    - any literal text given with --keep (e.g. the fixed instruction sentence)
    - the number of words, and the first letter of every word

Modes (per eligible word, chosen with probability --rate):
    jumble  Cambridge style: shuffle the letters between the first and the last one       (aoccdrnig, rscheearch)
    typo    one keyboard-style error after the first letter: swap two letters, drop, double, or hit a neighbouring key (teh, grils, mattter)
    mix     each chosen word gets jumble or typo at random (default)

Usage (from mmr3_eval/):
    python make_typo_text.py --task mmlu --show 3 --dry_run                 # look at 3 examples, write nothing
    python make_typo_text.py --task mmlu logiqa tables Math_2-51MR_52-101MES-hard
    python make_typo_text.py --task mmlu --mode jumble --rate 1.0 --suffix jumble
    python make_typo_text.py --task tables --keep "Give only the answer, no steps."   # keep the fixed instruction as it is

For every task <T> it creates a NEW task folder  data/<T>_<suffix>/  (default suffix "typo"):
    text/    the transformed question files (same file names as data/<T>/text/)
    image/   symlink -> ../<T>/image
    answer/  symlink -> ../<T>/answer
so the existing scripts run on it unchanged:   python run_ttc.py --model qwen --task mmlu_typo ...
The result is reproducible: the random choices depend only on --seed, the task and the item id.
"""
import argparse
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
LETTERS = re.compile(r"[A-Za-z]+")
MATH = r"\$\$.*?\$\$|\$[^$\n]*\$|\\\(.*?\\\)|\\\[.*?\\\]"
ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
NEIGHBOURS = {}
for r, row in enumerate(ROWS):
    for c, ch in enumerate(row):
        nb = []
        if c > 0: nb.append(row[c - 1])
        if c < len(row) - 1: nb.append(row[c + 1])
        for rr in (r - 1, r + 1):
            if 0 <= rr < len(ROWS) and c < len(ROWS[rr]): nb.append(ROWS[rr][c])
        NEIGHBOURS[ch] = nb


def jumble(w, rng):
    """Shuffle the letters between the first and the last one (word keeps its first and last letter)."""
    inner = list(w[1:-1])
    for _ in range(10):
        rng.shuffle(inner)
        if "".join(inner) != w[1:-1]:
            break
    return w[0] + "".join(inner) + w[-1]


def typo(w, rng):
    """One keyboard-style error somewhere after the first letter."""
    op = rng.choice(["swap", "drop", "double", "neighbour"])
    if op == "swap":
        i = rng.randrange(1, len(w) - 1)  # swap letters i and i+1
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    i = rng.randrange(1, len(w))
    if op == "drop":
        return w[:i] + w[i + 1:]
    if op == "double":
        return w[:i + 1] + w[i:]
    nb = NEIGHBOURS.get(w[i].lower())
    if not nb:
        return w
    r = rng.choice(nb)
    return w[:i] + (r.upper() if w[i].isupper() else r) + w[i + 1:]


def transform(text, rng, mode="mix", rate=0.6, keep=()):
    """Returns (new_text, number of words changed, number of eligible words)."""
    protect = "|".join([re.escape(k) for k in keep if k] + [MATH])
    parts = re.split(f"({protect})", text, flags=re.S)  # odd entries = protected spans, left as they are
    stats = [0, 0]

    def repl(m, seg):
        w, s, e = m.group(0), m.start(), m.end()
        if len(w) < 4:
            return w
        if (s > 0 and (seg[s - 1].isdigit() or seg[s - 1] == "\\")) or (e < len(seg) and seg[e].isdigit()):
            return w  # touches a digit or follows a backslash (LaTeX command)
        stats[1] += 1
        if rng.random() >= rate:
            return w
        how = mode if mode != "mix" else rng.choice(["jumble", "typo"])
        new = jumble(w, rng) if how == "jumble" else typo(w, rng)
        stats[0] += new != w
        return new

    out = [p if i % 2 else LETTERS.sub(lambda m, p=p: repl(m, p), p) for i, p in enumerate(parts)]
    return "".join(out), stats[0], stats[1]


def check_invariants(orig, new, keep=()):
    """Numbers and everything that is not a letter must be identical; the word count must not change."""
    assert re.findall(r"\d+", orig) == re.findall(r"\d+", new), "numbers changed"
    assert re.sub(r"[A-Za-z]", "", orig) == re.sub(r"[A-Za-z]", "", new), "a non-letter changed"
    assert len(orig.split()) == len(new.split()), "word count changed"
    assert re.findall(MATH, orig, flags=re.S) == re.findall(MATH, new, flags=re.S), "math span changed"
    for k in keep:
        assert orig.count(k) == new.count(k), "a --keep text changed"
    for a, b in zip(orig.split(), new.split()):
        assert a[:1] == b[:1], f"first letter changed: {a} -> {b}"


def text_files(folder):
    return sorted(f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, nargs="+", help="task folder names under data/")
    ap.add_argument("--data_root", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--mode", default="mix", choices=["mix", "jumble", "typo"])
    ap.add_argument("--rate", type=float, default=0.6, help="probability that an eligible word (4+ letters) is perturbed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suffix", default="typo", help="new task folder = <task>_<suffix>")
    ap.add_argument("--keep", action="append", default=[], help="literal text that must never be changed (repeatable)")
    ap.add_argument("--show", type=int, default=0, help="print N before/after examples per task")
    ap.add_argument("--dry_run", action="store_true", help="do not write anything")
    args = ap.parse_args()

    for task in args.task:
        src = os.path.join(args.data_root, task)
        dst = os.path.join(args.data_root, f"{task}_{args.suffix}")
        files = text_files(os.path.join(src, "text"))
        if not args.dry_run:
            os.makedirs(os.path.join(dst, "text"), exist_ok=True)
            for sub in ("image", "answer"):
                link = os.path.join(dst, sub)
                if not os.path.lexists(link):
                    os.symlink(os.path.join("..", task, sub), link)
        n_changed = n_eligible = 0
        for k, f in enumerate(files):
            with open(os.path.join(src, "text", f), encoding="utf-8") as fh:
                orig = fh.read()
            rng = random.Random(f"{args.seed}|{task}|{os.path.splitext(f)[0]}")
            new, c, e = transform(orig, rng, args.mode, args.rate, args.keep)
            check_invariants(orig, new, args.keep)
            n_changed += c; n_eligible += e
            if k < args.show:
                print(f"--- {task}/{f}\n  before: {orig[:300]!r}\n  after : {new[:300]!r}")
            if not args.dry_run:
                with open(os.path.join(dst, "text", f), "w", encoding="utf-8") as fh:
                    fh.write(new)
        where = "(dry run, nothing written)" if args.dry_run else f"-> {dst}"
        print(f"[{task}] {len(files)} files, {n_changed}/{n_eligible} eligible words changed (mode={args.mode}, rate={args.rate}) {where}")


if __name__ == "__main__":
    main()
