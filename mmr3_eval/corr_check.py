"""Error correlation between variants (before TTC, step 0) from multi-TTC _meta.json files.
usage: python corr_check.py --tag qwen_ttcmulti_a1.0_b1.0_u4_L40_Vtirn_Pvote --task mmlu logiqa Math_2-51MR_52-101MES-hard
"""
import argparse, glob, json, math, os
from itertools import combinations
from eval_strict import is_correct, same, load_items

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--task", nargs="+", required=True)
ap.add_argument("--data_root", default="../data")
ap.add_argument("--out_root", default="outputs")
a = ap.parse_args()

def phi(n11, n10, n01, n00):
    d = math.sqrt((n11+n10)*(n01+n00)*(n11+n01)*(n10+n00))
    return (n11*n00 - n10*n01) / d if d else float("nan")

pairs = [("image", "rot"), ("rot", "noise"), ("image", "noise"), ("text", "image"), ("text", "rot")]
print(f"{'task':28}{'pair':14}{'n':>4}{'both wrong':>11}{'P(b wrong|a wrong)':>20}{'phi':>7}{'same ans':>10}")
for task in a.task:
    gt = {it["id"]: it["gt"] for it in load_items(os.path.join(a.data_root), task)}
    rows = []
    for f in glob.glob(os.path.join(a.out_root, a.tag, task, "*_meta.json")):
        m = json.load(open(f)); i = os.path.basename(f).split("_meta")[0]
        if i in gt and "ori" in m:
            rows.append((gt[i], m["ori"]))
    for x, y in pairs:
        rs = [(is_correct(g, o[x]), is_correct(g, o[y]), same(o[x], o[y])) for g, o in rows if x in o and y in o]
        if not rs: continue
        n11 = sum(p and q for p, q, _ in rs); n10 = sum(p and not q for p, q, _ in rs)
        n01 = sum(q and not p for p, q, _ in rs); n00 = sum(not p and not q for p, q, _ in rs)
        wa = n00 + n01  # x wrong
        cond = n00 / (n00 + n10) if (n00 + n10) else float("nan")  # P(y wrong | x wrong)... see below
        pw = n00 / (n00 + n01) if (n00 + n01) else float("nan")    # P(y wrong | x wrong)
        print(f"{task[:27]:28}{x+'-'+y:14}{len(rs):>4}{n00:>11}{pw:>20.2f}{phi(n11,n10,n01,n00):>7.2f}{sum(s for *_,s in rs)/len(rs):>10.2f}")
