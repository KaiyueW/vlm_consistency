"""Did the vote help? For every task: how often was text outvoted, and what happened to text accuracy there.

python vote_check.py --task mmlu tables Math_2-51MR_52-101MES-hard logiqa [--ttc TAG] [--ori qwen_ttcmulti_ori]
Reads  outputs/<TAG>/<task>/<id>_meta.json  (variants, ori, pseudo_from, final)  and  data/<task>/answer.
No GPU, no torch. Ground truth is used only here, never by the TTC run.
"""
import argparse
import collections
import glob
import json
import os

import eval_strict as E

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--task", nargs="+", required=True)
ap.add_argument("--ttc", default="qwen_ttcmulti_a1.0_b1.0_u4_L40_Vtirn_Pvote")
ap.add_argument("--data_root", default=os.path.join(HERE, "..", "data"))
ap.add_argument("--out_root", default=os.path.join(HERE, "outputs"))
a = ap.parse_args()

for task in a.task:
    gt = {it["id"]: it["gt"] for it in E.load_items(a.data_root, task)}
    metas = []
    for f in glob.glob(os.path.join(a.out_root, a.ttc, task, "*_meta.json")):
        m = json.load(open(f, encoding="utf-8"))
        if m["id"] in gt:
            metas.append(m)
    if not metas:
        print(f"[{task}] no meta files"); continue
    n = len(metas)
    out = [m for m in metas if "text" not in m["pseudo_from"]]
    steps = collections.Counter(m["best_step"] for m in metas)
    c = lambda m, v, key: E.is_correct(gt[m["id"]], m[key][v])
    pl_ok = sum(E.is_correct(gt[m["id"]], m["pseudo_label"]) for m in metas)
    print(f"\n[{task}] n={n}  best_step={dict(sorted(steps.items()))}")
    print(f"  pseudo-label correct: {pl_ok}/{n}   text answer correct before: {sum(c(m, 'text', 'ori') for m in metas)}/{n}")
    print(f"  text outvoted: {len(out)}")
    if out:
        fixed = sum(not c(m, "text", "ori") and c(m, "text", "final") for m in out)
        broke = sum(c(m, "text", "ori") and not c(m, "text", "final") for m in out)
        pl = sum(E.is_correct(gt[m["id"]], m["pseudo_label"]) for m in out)
        print(f"    among them: pseudo-label correct {pl}/{len(out)}; text wrong->right {fixed}, text right->wrong {broke}")
    allw = [m for m in metas if "text" in m["pseudo_from"]]
    broke = sum(c(m, "text", "ori") and not c(m, "text", "final") for m in allw)
    fixed = sum(not c(m, "text", "ori") and c(m, "text", "final") for m in allw)
    print(f"  text in the vote ({len(allw)}): text wrong->right {fixed}, right->wrong {broke}")
    print("  who agreed:", dict(collections.Counter(tuple(m["pseudo_from"]) for m in metas).most_common(5)))
