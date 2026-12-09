"""Which step does each selection rule pick?  Re-applies the rules offline to the stored steps of a TTC run (no GPU, no GT).
  tokenset : TTC's rule     mean pairwise fuzz.token_set_ratio, first best wins
  tie      : tokenset, ties -> higher mean fuzz.ratio, then earliest step
  ans_early: share of same-answer pairs (eval_strict.same), ties -> earliest step
Candidates = the stored steps (+ the un-adapted answers as step 0 with --with_ori).  Pseudo-label = meta["pseudo_label"].
usage: python step_select_check.py --tag qwen_ttc_a1.0_b1.0_u4_L40 --task all
"""
import argparse, glob, itertools, json, os
from collections import Counter
from fuzzywuzzy import fuzz
from eval_strict import same

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="qwen_ttc_a1.0_b1.0_u4_L40")
ap.add_argument("--task", nargs="+", required=True, help="task folder names, or 'all'")
ap.add_argument("--out_root", default="outputs")
ap.add_argument("--with_ori", action="store_true", help="also allow step 0 = answers before any update")
a = ap.parse_args()

def score(cands, fn):
    pairs = list(itertools.combinations(range(len(cands)), 2))
    return sum(fn(cands[i], cands[j]) for i, j in pairs) / len(pairs)

def pick(steps, pseudo, rule):
    best, bi = None, 0
    for i, s in enumerate(steps):
        c = [s[v] for v in s] + [pseudo]
        if rule == "tokenset":
            key = (score(c, lambda x, y: fuzz.token_set_ratio(x, y) / 100),)
        elif rule == "tie":
            key = (score(c, lambda x, y: fuzz.token_set_ratio(x, y) / 100), score(c, lambda x, y: fuzz.ratio(x, y) / 100))
        else:
            key = (score(c, lambda x, y: float(same(x, y))),)
        if best is None or key > best:  # strict > : earlier step wins ties
            best, bi = key, i
    return bi

root = os.path.join(a.out_root, a.tag)
tasks = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))) if a.task == ["all"] else a.task
for t in tasks:
    sel = {r: Counter() for r in ("tokenset", "tie", "ans_early")}; cmp = Counter(); n = 0
    for f in sorted(glob.glob(os.path.join(root, t, "*_meta.json"))):
        m = json.load(open(f))
        steps = ([m["ori"]] if a.with_ori else []) + m["steps"]
        if not steps or not m.get("pseudo_label"):
            continue
        n += 1
        p = {r: pick(steps, m["pseudo_label"], r) for r in sel}
        for r in sel:
            sel[r][p[r]] += 1
        cmp["ans_early earlier than tie" if p["ans_early"] < p["tie"] else "same" if p["ans_early"] == p["tie"] else "ans_early later than tie"] += 1
    if n:
        print(f"\n[{t}] n={n}   selected step -> number of samples" + ("  (0 = before any update)" if a.with_ori else "  (0 = first update)"))
        for r in sel:
            print(f"  {r:10}", dict(sorted(sel[r].items())))
        print("  ans_early vs tie:", dict(cmp))
