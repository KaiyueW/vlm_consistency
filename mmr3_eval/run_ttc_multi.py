"""Multi-variant TTC: more than two variants per question, and the pseudo-label is a MAJORITY VOTE.

Idea (from the discussion with Laks): instead of using only the text answer as the pseudo-label, run several variants of the
same question and vote, so that a text answer that is wrong can be corrected when the image variants are right:

    text   the question as a text prompt                (no image)
    image  the question rendered as an image             data/<task>/image/<id>.jpg
    rot    the rotated image                             data/<task>/image_rotate/<id>.jpg
    noise  the rotated + noise image                     data/<task>/image_rotate+noise_2/<id>.jpg
    noiseonly  upright image + the same noise (no rotation)  data/<task>/image_noise_2/<id>.jpg   (your noise script on data/<task>/image)

One TTC run per sample, K variants:
  1. greedy answers of every variant with the original model                         -> result["ori"]
  2. pseudo-label = majority vote of the K answers ("same answer" = eval_strict.same; ties -> text first)
  3. `steps` x [loss = alpha * agreement (mean over all K(K-1)/2 pairs) + beta * pseudo-label CE (mean over the K variants);
                AdamW step on lm_head; regenerate every variant]
  4. best step = the step where text, images and the pseudo-label agree most (ties -> the EARLIEST step; same rule as
     reselect.py --rule ans_early), generalised from 2 to K variants
The weights are restored after every sample, so samples never influence each other.

Usage (from mmr3_eval/):
    python run_ttc_multi.py --model qwen --task mmlu --limit 3                 # smoke test
    python run_ttc_multi.py --model qwen --task mmlu logiqa tables Math_2-51MR_52-101MES-hard --limit 100
    python run_ttc_multi.py --model qwen --task mmlu --pseudo text              # same K variants in the loss, but pseudo-label = text answer
    python run_ttc_multi.py --model qwen --task mmlu --variants text,image,rot  # drop a variant (text is always needed)
    python run_ttc_multi.py --model qwen --task mmlu_typo --variants text,image,orig --pseudo orig   # clean text (mmlu/text) = the label
    python run_ttc_multi.py --model qwen --task mmlu_typo --variants text,orig --pseudo orig         # text-only: typo text + clean text, no image

Outputs (out_root defaults to ./outputs). The layout matches the 2-variant runs, so eval_strict.py works unchanged:
    <model>_ttcmulti_a{a}_b{b}_u{u}_L{L}_V{tirn}_P{pseudo}/<task>/<id>_text.txt, <id>_image.txt     text + ORIGINAL image
    .../<task>_rotate/<id>_text.txt, <id>_image.txt                                                  text + ROTATED image
    .../<task>_rotate_noise2/<id>_text.txt, <id>_image.txt                                           text + ROTATED+NOISE image
    .../<task>/<id>_meta.json     pseudo-label, who voted for it, losses, every step's answers (written last = "done")
    <model>_ttcmulti_ori/...      the SAME model before any update, same layout (same generations as step 0)
  (tag letters: t=text i=image r=rot n=noise)

Score with:
    python eval_strict.py --task mmlu mmlu_rotate mmlu_rotate_noise2 --ori qwen_ttcmulti_ori --ttc <folder above>

Lines marked <changed> differ from the 2-variant run_ttc.py / ttc_utils.py (which this file imports from).
Re-running skips samples whose _meta.json already exists.
"""
import argparse
import itertools
import json
import os
import traceback

import eval_strict as E  # no torch needed: same() = "do two outputs give the same answer"

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["text", "image", "rot", "noise", "noiseonly", "orig"]  # priority order (ties in the vote go to the earliest)
IMG_DIR = {"image": "image", "rot": "image_rotate", "noise": "image_rotate+noise_2", "noiseonly": "image_noise_2"}  # under data/<task>/
OUT_SUFFIX = {"image": "", "rot": "_rotate", "noise": "_rotate_noise2", "noiseonly": "_noise_only"}  # output task folder = <task><suffix>
LETTER = {"text": "t", "image": "i", "rot": "r", "noise": "n", "noiseonly": "m", "orig": "o"}
# "orig" = the CLEAN text of a transformed task (mmlu_typo -> data/mmlu/text): a text-only variant used as the anchor, see --orig_suffix


# ----------------------------------------------------------------------------------------------- pure logic (no torch)
def _lev_sim(a, b):
    """Normalized Levenshtein similarity in [0,1], as in the TTC paper (eq. 5)."""
    try:
        from Levenshtein import distance
        m = max(len(a), len(b))
        return 1.0 if m == 0 else 1 - distance(a, b) / m
    except ImportError:
        import difflib
        return difflib.SequenceMatcher(None, a, b).ratio()


def vote(answers, how="answer", tau=0.85, weights=None):
    """Pick the pseudo-label from K outputs. Returns (index of the chosen output, indices of the outputs that agree with it).

    Both modes = TTC's recipe: cluster the outputs -> largest cluster -> one representative of it. Empty outputs do not vote.
    how="answer"  <changed> two outputs are in the same cluster if they give the SAME answer (E.same, answer-aware); this is
                  what the evaluation uses. Cluster size = support; ties go to the earliest output (text first).
    how="string"  the paper: greedy clustering on the raw output strings, sim = normalized Levenshtein >= tau (eq. 5),
                  largest cluster (ties: the cluster that was started first), representative = the most frequent string in it
                  (ties: first one) (eq. 6).
    """
    cand = [i for i, a in enumerate(answers) if a.strip()]
    if not cand:
        return 0, [0]
    w = weights or [1] * len(answers)  # <changed> a voter can count for more than 1 (--text_weight protects the text answer)
    if how == "string":
        txt = {i: answers[i].replace("</s>", "").lower() for i in cand}
        clusters, used = [], set()
        for i in cand:  # same greedy loop as find_similar_strings in the TTC eval code
            if i in used:
                continue
            g = [i]; used.add(i)
            for j in cand:
                if j not in used and _lev_sim(txt[i], txt[j]) >= tau:
                    g.append(j); used.add(j)
            clusters.append(g)
        big = max(clusters, key=lambda g: sum(w[j] for j in g))  # max() keeps the first of equal sizes
        rep = max(big, key=lambda i: sum(w[j] for j in big if txt[i] == txt[j]))  # mode; first of equal counts
        return rep, big
    best_i, best_n = cand[0], -1
    for i in cand:
        n = sum(w[j] for j in cand if E.same(answers[i], answers[j]))
        if n > best_n:
            best_i, best_n = i, n
    return best_i, [j for j in cand if E.same(answers[best_i], answers[j])]


def select_step(step_answers, pseudo_label, variants, rule="ans_early"):
    """Index of the step whose answers (all variants + the pseudo-label) agree most. Uses no ground truth.

    ans_early  share of the pairs that are the SAME answer (E.same); ties -> the earliest step (= the least adapted)
    tokenset   TTC's rule: mean pairwise fuzz.token_set_ratio, first best wins (kept for comparison)
    """
    if rule == "tokenset":
        from fuzzywuzzy import fuzz
        sim = lambda a, b: fuzz.token_set_ratio(a, b) / 100.0
    else:
        sim = lambda a, b: float(E.same(a, b))
    best_s, best_i = -1.0, 0
    for i, answers in enumerate(step_answers):
        cand = [answers[v] for v in variants] + [pseudo_label]
        pairs = list(itertools.combinations(range(len(cand)), 2))
        s = sum(sim(cand[a], cand[b]) for a, b in pairs) / len(pairs)
        if s > best_s:  # strict >: ties keep the earlier step
            best_s, best_i = s, i
    return best_i


def find_image(task_dir, folder, item_id):
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        p = os.path.join(task_dir, folder, item_id + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no image for id {item_id} in {os.path.join(task_dir, folder)}")


def write_text(path, text):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def write_answers(root, task, item_id, answers, variants):
    """Layout of the 2-variant runs: one folder per image variant, each with <id>_text.txt and <id>_image.txt."""
    if not any(v in IMG_DIR for v in variants):
        # text-only run (--variants text,orig): same file names so eval_strict.py works, but the "image" slot holds the
        # answer to the CLEAN text. So in eval_strict: "text acc" = transformed text, "image acc" = clean text.
        d = os.path.join(root, task)
        os.makedirs(d, exist_ok=True)
        write_text(os.path.join(d, f"{item_id}_text.txt"), answers["text"])
        write_text(os.path.join(d, f"{item_id}_image.txt"), answers["orig"])
        return
    for v in variants:
        if v in ("text", "orig"):
            continue
        d = os.path.join(root, task + OUT_SUFFIX[v])
        os.makedirs(d, exist_ok=True)
        write_text(os.path.join(d, f"{item_id}_text.txt"), answers["text"])
        write_text(os.path.join(d, f"{item_id}_image.txt"), answers[v])


# ----------------------------------------------------------------------------------------------- the TTC step (torch)
def adapt_multi(model, tokenizer, inputs, params, snapshot, variants, *, pseudo="vote", alpha=1.0, beta=1.0, steps=4,
                lr=5e-4, weight_decay=0.01, max_new_tokens=100, label_len=40, add_eos=False, select="ans_early", cluster="answer", text_weight=1):
    """TTC for ONE sample with K variants. `inputs` = {variant: processor inputs}, `variants` = the variant names to use."""
    import torch
    from ttc_utils import HLoss, forward_on_label, generate_answer, label_token_ids

    vs = list(variants)
    ori = {v: generate_answer(model, tokenizer, inputs[v], max_new_tokens) for v in vs}

    # <changed> TTC (K=3) takes the most frequent answer; here the vote is over K variants and "same" is answer-aware
    if pseudo == "vote":
        idx, members = vote([ori[v] for v in vs], cluster, weights=[text_weight if v == "text" else 1 for v in vs])
        pseudo_label, pseudo_from = ori[vs[idx]], [vs[j] for j in members]
    else:
        pseudo_label, pseudo_from = ori[pseudo], [pseudo]

    result = {"variants": vs, "ori": ori, "pseudo_label": pseudo_label, "pseudo_from": pseudo_from, "pseudo": pseudo,
              "alpha": alpha, "beta": beta, "steps": [ori], "losses": [], "best_step": 0, "final": ori, "note": ""}

    label_ids = label_token_ids(tokenizer, pseudo_label, inputs[vs[0]]["input_ids"].device, label_len, add_eos)
    if label_ids.shape[1] == 0:
        result["note"] = "empty pseudo-label: adaptation skipped, final = original answers"
        return result

    entropy_loss = HLoss()
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    pairs = list(itertools.combinations(range(len(vs)), 2))
    try:
        for step in range(steps):
            ces, logits = [], []
            for v in vs:
                ce, lg = forward_on_label(model, inputs[v], label_ids)
                ces.append(ce)
                logits.append(lg)
            # <changed> agreement = mean over ALL variant pairs (TTC: mean over its 3 pairs; the 2-variant run: 1 pair)
            loss_agree = sum(entropy_loss(logits[a], logits[b]) for a, b in pairs) / len(pairs)
            # the pseudo-label is the supervision target of ALL variants, as in TTC
            loss_pl = sum(ces) / len(ces)
            loss = alpha * loss_agree + beta * loss_pl

            if not torch.isfinite(loss):
                result["note"] = f"non-finite loss at step {step}: stopped early"
                break

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            result["losses"].append({"agree": loss_agree.item(), "pseudo": loss_pl.item(), "total": loss.item()})
            result["steps"].append({v: generate_answer(model, tokenizer, inputs[v], max_new_tokens) for v in vs})
    finally:
        with torch.no_grad():
            for p, saved in zip(params, snapshot):
                p.copy_(saved)
                p.grad = None

    # <changed> answer-aware selection over K variants, ties -> earliest step (see select_step)
    result["best_step"] = select_step(result["steps"], pseudo_label, vs, select)
    result["final"] = result["steps"][result["best_step"]]
    return result


# ----------------------------------------------------------------------------------------------- script
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True, nargs="+", help="BASE task folder names under data/ (e.g. mmlu), not the _rotate ones")
    ap.add_argument("--variants", default="text,image,rot,noise", help="comma list from text,image,rot,noise,noiseonly,orig (text is required)")
    ap.add_argument("--pseudo", default="vote", choices=["vote"] + ORDER,
                    help="vote = majority over the variants; or a variant name = use that variant's answer (text = old behaviour)")
    ap.add_argument("--cluster", default="answer", choices=["answer", "string"],
                    help="how --pseudo vote clusters the outputs: answer = same extracted answer (default); string = the paper (Levenshtein>=0.85 on raw text)")
    ap.add_argument("--text_weight", type=int, default=1,
                    help="votes the text answer counts for (2 = text + any one other variant beats two degraded variants)")
    ap.add_argument("--orig_suffix", default="typo",
                    help="variant orig: the clean task is <task> without this suffix (mmlu_typo -> mmlu; use jumble for mmlu_jumble)")
    ap.add_argument("--select", default="ans_early", choices=["ans_early", "tokenset"])
    ap.add_argument("--data_root", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--out_root", default=os.path.join(HERE, "outputs"))
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--label_len", type=int, default=40, help="max pseudo-label tokens (40 = the setting of the 2-variant results)")
    ap.add_argument("--add_eos", action="store_true")
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=100)
    ap.add_argument("--model_id", default=None)
    ap.add_argument("--max_pixels", type=int, default=1024 * 28 * 28)
    ap.add_argument("--text_prefix", default="")
    ap.add_argument("--image_prompt", default="")
    args = ap.parse_args()

    vs = [v for v in ORDER if v in args.variants.split(",")]
    assert "text" in vs and len(vs) >= 2, "need text and at least one image variant"
    assert args.pseudo == "vote" or args.pseudo in vs, "--pseudo must be 'vote' or one of --variants"

    tag = (f"{args.model}_ttcmulti_a{args.alpha}_b{args.beta}_u{args.steps}_L{args.label_len}"
           f"_V{''.join(LETTER[v] for v in vs)}_P{args.pseudo}")
    if args.add_eos:
        tag += "_eos"
    if args.lr != 5e-4:
        tag += f"_lr{args.lr}"
    if args.text_weight != 1:
        tag += f"_tw{args.text_weight}"
    if args.cluster != "answer":
        tag += f"_cl-{args.cluster}"
    if args.select != "ans_early":
        tag += f"_sel-{args.select}"
    ori_tag = f"{args.model}_ttcmulti_ori"

    import torch
    from PIL import Image
    from dataset_utils import load_task
    from ttc_utils import build_inputs
    from vlm_models import get_model

    vlm = get_model(args.model, args.model_id, max_pixels=args.max_pixels)
    dtype = getattr(torch, args.dtype)
    model = vlm.model.to(dtype).eval()
    processor = vlm.processor

    params = []
    for name, p in model.named_parameters():
        p.requires_grad = "lm_head" in name
        if p.requires_grad:
            params.append(p)
    assert params, "no lm_head parameter found (tied embeddings?)"
    print(f"variants: {vs}  pseudo: {args.pseudo}  select: {args.select}  trainable parameters: {sum(p.numel() for p in params):,}")
    snapshot = [p.detach().clone() for p in params]

    for task in args.task:
        task_dir = os.path.join(args.data_root, task)
        missing = [IMG_DIR[v] for v in vs if v not in ("text", "orig") and not os.path.isdir(os.path.join(task_dir, IMG_DIR[v]))]
        if missing:
            print(f"[{task}] skipped: missing image folder(s) {missing} in {task_dir}")
            continue
        items = load_task(args.data_root, task)[args.start:]
        if "orig" in vs:  # <changed> clean question text of the same ids, used as an extra text-only variant
            assert task.endswith("_" + args.orig_suffix), f"--variants orig needs a task named <clean>_{args.orig_suffix}"
            clean_q = {it["id"]: it["question"] for it in load_task(args.data_root, task[:-len(args.orig_suffix) - 1])}
        if args.limit:
            items = items[:args.limit]
        out_root_tag = os.path.join(args.out_root, tag)
        ori_root = os.path.join(args.out_root, ori_tag)
        out_dir = os.path.join(out_root_tag, task)  # also holds the _meta.json files
        os.makedirs(out_dir, exist_ok=True)
        print(f"[{task}] {len(items)} items -> {out_root_tag}")

        for n, item in enumerate(items):
            meta_path = os.path.join(out_dir, f"{item['id']}_meta.json")
            if os.path.exists(meta_path):
                continue
            try:
                torch.cuda.reset_peak_memory_stats()
                raw = {"text": (None, args.text_prefix + item["question"])}
                if "orig" in vs:
                    raw["orig"] = (None, args.text_prefix + clean_q[item["id"]])
                for v in vs:
                    if v not in ("text", "orig"):
                        img = Image.open(find_image(task_dir, IMG_DIR[v], item["id"])).convert("RGB")
                        raw[v] = (img, args.image_prompt or None)
                inputs = {}
                for v in vs:
                    prompt, inputs[v] = build_inputs(args.model, processor, raw[v][0], raw[v][1], model.device, dtype)
                    vlm._show(prompt, raw[v][0])

                res = adapt_multi(model, processor.tokenizer, inputs, params, snapshot, vs, pseudo=args.pseudo,
                                  alpha=args.alpha, beta=args.beta, steps=args.steps, lr=args.lr,
                                  weight_decay=args.weight_decay, max_new_tokens=args.max_new_tokens,
                                  label_len=args.label_len, add_eos=args.add_eos, select=args.select, cluster=args.cluster, text_weight=args.text_weight)

                write_answers(ori_root, task, item["id"], res["ori"], vs)  # step 0 = the model before any update
                write_answers(out_root_tag, task, item["id"], res["final"], vs)  # the selected step
                res["id"] = item["id"]
                write_text(meta_path, json.dumps(res, indent=2, ensure_ascii=False))  # written last = "done"

                first, last = (res["losses"][0], res["losses"][-1]) if res["losses"] else ({}, {})
                print(f"  {item['id']}: pseudo={res['pseudo_label'][:40]!r} from={res['pseudo_from']} best_step={res['best_step']} "
                      f"loss {first.get('total', float('nan')):.3f} -> {last.get('total', float('nan')):.3f} "
                      f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB {res['note']}")
            except Exception:
                with open(os.path.join(out_dir, "errors.txt"), "a") as fh:
                    fh.write(f"{item['id']}\n{traceback.format_exc()}\n")
                print(f"  error on {item['id']}; see errors.txt")
            if (n + 1) % 25 == 0:
                print(f"  {n + 1}/{len(items)}")


if __name__ == "__main__":
    main()
