"""What was the anchor (pseudo-label), how accurate is it, and what did TTC do to each variant?
Reads outputs/<TAG>/<task>/*_meta.json (written by run_ttc_multi.py) + the ground truth.  No GPU needed.
usage: python anchor_check.py --tag qwen_ttcmulti_a1.0_b1.0_u4_L40_Vtirm_Pvote --task mmlu logiqa tables Math_2-51MR_52-101MES-hard
"""
import argparse, glob, json, os
from eval_strict import is_correct, same, load_items

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--task", nargs="+", required=True)
ap.add_argument("--data_root", default="../data")
ap.add_argument("--out_root", default="outputs")
a = ap.parse_args()

for task in a.task:
    gt = {it["id"]: it["gt"] for it in load_items(a.data_root, task)}
    rows = []
    for f in sorted(glob.glob(os.path.join(a.out_root, a.tag, task, "*_meta.json"))):
        m = json.load(open(f)); i = os.path.basename(f).split("_meta")[0]
        if i in gt:
            rows.append((gt[i], m))
    if not rows:
        print(f"[{task}] no samples"); continue
    n = len(rows); vs = rows[0][1]["variants"]
    pct = lambda k: f"{100*k/n:5.1f}%"
    print(f"\n=== {task}  n={n}  variants={vs}")
    print(f"{'':12}" + "".join(f"{v:>11}" for v in vs))
    print(f"{'before TTC':12}" + "".join(f"{pct(sum(is_correct(g, m['ori'][v]) for g, m in rows)):>11}" for v in vs))
    print(f"{'after TTC':12}" + "".join(f"{pct(sum(is_correct(g, m['final'][v]) for g, m in rows)):>11}" for v in vs))
    print(f"{'agree w/ text':12}" + "".join(f"{pct(sum(same(m['final'][v], m['final']['text']) for g, m in rows)):>11}" for v in vs) + "   (after TTC)")
    anc = [is_correct(g, m["pseudo_label"]) for g, m in rows]
    tx = [is_correct(g, m["ori"]["text"]) for g, m in rows]
    print(f"anchor (pseudo-label) accuracy: {pct(sum(anc))}   text before TTC: {pct(sum(tx))}")
    # text right/wrong x anchor right/wrong, and what the image variant did after TTC
    print(f"{'':28}{'n':>4}{'image right after':>20}")
    for tl, tt in (("text right", True), ("text wrong", False)):
        for al, aa in (("anchor right", True), ("anchor wrong", False)):
            idx = [k for k in range(n) if tx[k] == tt and anc[k] == aa]
            if idx:
                im = sum(is_correct(rows[k][0], rows[k][1]["final"]["image"]) for k in idx)
                print(f"{tl+' / '+al:28}{len(idx):>4}{im:>20}")
    outv = sum(1 for (g, m), t in zip(rows, tx) if t and "text" not in m["pseudo_from"])
    print(f"text right but outvoted (anchor not from text): {outv}")
