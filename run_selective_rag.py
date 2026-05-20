"""
run_selective_rag.py — Complete selective RAG pipeline.


USAGE:
    # 1. Pre-RAG metrics (no GPU):
    python run_selective_rag.py --model llama_3_8b --dataset triviaqa

    # 2. Full pipeline — retrieve + re-generate + analyze:
    python run_selective_rag.py --model llama_3_8b --dataset triviaqa --run_generation

    # 3. With quality gate (only inject high-confidence retrievals):
    python run_selective_rag.py --model llama_3_8b --dataset triviaqa --run_generation --min_score 0.55

    # 4. Analyze only (after generation already done):
    python run_selective_rag.py --model llama_3_8b --dataset triviaqa --analyze_only --min_score 0.55
"""

import argparse
import json
import os
import re
import sys
from collections import Counter
import evaluate
_rouge_scorer = evaluate.load("rouge",keep_in_memory=True)
import numpy as np
import pandas as pd
from loguru import logger
from utils.rag import DenseRetriever

OUTDIR = os.environ.get("UQ_OUTDIR", "./test_output")
HEAD_TYPE = os.environ.get('HEAD_TYPE','rf').lower()
THRESHOLD = float(os.environ.get("THRESHOLD", "0.3"))
USE_RECALL = os.environ.get("USE_RECALL", "0").lower() in ("1", "true", "yes")




# PATH BUILDERS
#
# Your directory structure:
#   {OUTDIR}/triviaqa__train/{model}/           ← generation outputs (mextend, .pt files)
#   {OUTDIR}/triviaqa__train/{model}_rag/       ← RAG generation outputs (after fix)
#   {OUTDIR}/triviaqa/{model}/P2_with_entropy/  ← calibration outputs (RF, predictions)

def get_train_mextend_path(model, dataset):

    train_name = dataset + "__train"
    return f"{OUTDIR}/{train_name}/{model}/{train_name}_mextend.json"


def get_rag_mextend_path(model, dataset):

    train_name = dataset + "__train"
    return f"{OUTDIR}/{train_name}/{model}_rag/{train_name}_mextend.json"


def get_calibration_dir(model, dataset):
    return f"{OUTDIR}/{dataset}/{model}/P2_with_entropy/maintain_all_entropies/"




def clean(s):
    s = "" if s is None else str(s)
    s= s.strip()
    if s.upper().startswith("A:"):
        s = s[2:].lstrip()
    elif s.upper().startswith("Q:"):
        s = s[2:].lstrip()
    if len(s)>=2 and s[0] in "\"'" and s[-1] in "\"'":
        s = s[1:-1].strip()
    return s 


def _norm(s):
    #s = "" if s is None else str(s)
    s = clean(s)
    s = s.lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s]", "", s)
    return s


def exact_match(pred, ref):
    return 1 if _norm(pred) == _norm(ref) else 0


def token_f1(pred, ref):
    p, r = _norm(pred).split(), _norm(ref).split()
    if not p or not r:
        return 0.0
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    prec = common / len(p)
    rec = common / len(r)
    return 2 * prec * rec / (prec + rec)


def contains_match(pred, ref):
    p, r = _norm(pred), _norm(ref)
    return 1 if (p and r and (r in p or p in r)) else 0


def rouge_l(pred, ref):
    p, r = _norm(pred).split(), _norm(ref).split()
    if not p or not r:
        return 0.0
    m, n = len(p), len(r)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = dp[i-1][j-1] + 1 if p[i-1] == r[j-1] else max(dp[i-1][j], dp[i][j-1])
    lcs = dp[m][n]
    if lcs == 0:
        return 0.0
    prec, rec = lcs / m, lcs / n
    return 2 * prec * rec / (prec + rec)

def rouge1(pred, ref):

    p_tokens = _norm(pred).split()
    r_tokens = _norm(ref).split()
    if not p_tokens or not r_tokens:
        return 0.0
    # Unigram overlap 
    p_counts = Counter(p_tokens)
    r_counts = Counter(r_tokens)
    overlap = sum((p_counts & r_counts).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(p_tokens)
    recall = overlap / len(r_tokens)
    return 2 * precision * recall / (precision + recall)

def rouge1_hf(pred, ref):
    pred = clean(pred)
    ref = clean(ref)
    if not pred:
        return 0.0
    score = _rouge_scorer.compute(predictions=[pred], references = [ref],rouge_types=["rouge1"],)
    return float(score["rouge1"])




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run_generation", action="store_true",
                        help="Retrieve + re-generate + analyze (needs GPU)")
    parser.add_argument("--analyze_only", action="store_true",
                        help="Skip generation, just compare existing outputs")
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--min_score", type=float, default=0.0,
                        help="Retrieval quality gate: only inject context if "
                             "top passage score >= this. Use find_optimal_min_score.py "
                             "to determine the best value. 0.0 = inject everything.")
    parser.add_argument("--n_examples", type=int, default=10)
    parser.add_argument("--head",default='answerm last-token mid layer',help="The head name based on which the predictions should be made, the head name should match the name in the selected feature list, or the baseline predictions")
    args = parser.parse_args()

    _head = args.head.replace(" ","_")
    train_name = args.dataset + "__train"
    cal_dir = get_calibration_dir(args.model, args.dataset)
    train_mext = get_train_mextend_path(args.model, args.dataset)
    #rag_mext = get_rag_mextend_path(args.model, args.dataset)
    rag_mext = f"{OUTDIR}/{train_name}/{args.model}_rag_{_head}/{train_name}_mextend.json"
    rag_dir    = os.path.dirname(rag_mext) + "/"
    os.makedirs(rag_dir, exist_ok=True)
    index_path = f"retriever_index/{args.dataset}"

    logger.info(f"Model: {args.model}, Dataset: {args.dataset}")
    logger.info(f"Calibration dir:  {cal_dir}")
    logger.info(f"Train mextend:    {train_mext}")
    logger.info(f"RAG mextend:      {rag_mext}")





    
    baseline_path = cal_dir + f"baseline_{_head}_{HEAD_TYPE}_predictions.csv"
    thresholds_path = cal_dir + f"selective_rag_thresholds_{_head}_{HEAD_TYPE}.json"
    logger.info(f"Using head : {args.head}, from path : {baseline_path}")

    if not os.path.exists(baseline_path):
        logger.error(f"Missing: {baseline_path}")
        logger.error("Run train_supervised_calibration first!")
        sys.exit(1)

    baseline_df = pd.read_csv(baseline_path)
    with open(thresholds_path) as f:
        thresholds = json.load(f)

    tau_r = thresholds["tau_retrieve"]
    #tau_r = 0.45
    logger.info(f"Loaded {len(baseline_df)} predictions, tau_retrieve={tau_r:.4f}")
    logger.info(f"idx range: {baseline_df['idx'].min()} to {baseline_df['idx'].max()}")


    uncertain_mask = baseline_df["calibrated_prob"] < tau_r
    confident_df = baseline_df[~uncertain_mask]
    uncertain_df = baseline_df[uncertain_mask]

    n_total = len(baseline_df)
    n_conf = len(confident_df)
    n_unc = len(uncertain_df)

    logger.info(f"Triage: {n_conf} confident ({n_conf/n_total*100:.1f}%), "
                f"{n_unc} uncertain ({n_unc/n_total*100:.1f}%)")


    if not os.path.exists(train_mext):
        logger.error(f"Missing: {train_mext}")
        sys.exit(1)

    with open(train_mext) as f:
        mextend_data = json.load(f)
    logger.info(f"Train mextend: {len(mextend_data)} samples")

    max_idx = baseline_df["idx"].max()
    if max_idx >= len(mextend_data):
        logger.error(f"idx goes up to {max_idx} but mextend only has {len(mextend_data)} items!")
        sys.exit(1)

    sample_answer = mextend_data[0].get("answer_str", "")
    if "<unk>" in sample_answer:
        logger.error("answer_str contains <unk>! Wrong mextend file.")
        sys.exit(1)
    logger.info(f"Sample answer_str: {sample_answer} (looks real)")


    if not os.path.exists(index_path):
        logger.error(f"No index at {index_path}. Run test_retriever.py --rebuild first.")
        sys.exit(1)

    retriever = DenseRetriever.load(index_path)

    rag_context = {}        
    retrieval_details = {}  
    skipped_low_score = 0   

    for _, row in uncertain_df.iterrows():
        idx = int(row["idx"])
        if idx >= len(mextend_data):
            continue
        question = mextend_data[idx].get("question_str", "")
        if not question:
            continue
        results = retriever.retrieve(question, top_k=args.top_k, min_score=0.1)
        if results:
            top_score = results[0]["score"]
            
            if top_score < args.min_score:
                skipped_low_score += 1
                
                retrieval_details[idx] = {
                    "question": question,
                    "passages": [r["passage"] for r in results],
                    "scores": [r["score"] for r in results],
                    "gated_out": True,
                }
                continue
            passages = [r["passage"] for r in results]
            scores = [r["score"] for r in results]
            rag_context[idx] = "Context: " + " ".join(passages)
            retrieval_details[idx] = {
                "question": question, "passages": passages,
                "scores": scores, "gated_out": False,
            }

    logger.info(f"Retrieved context for {len(rag_context)}/{n_unc} uncertain samples")
    if args.min_score > 0:
        logger.info(f"Quality gate (min_score={args.min_score}): "
                     f"{skipped_low_score} samples below threshold, kept at baseline")


    all_y = baseline_df["y_true_bin"].values
    conf_y = confident_df["y_true_bin"].values
    unc_y = uncertain_df["y_true_bin"].values

    print("\n" + "=" * 70)
    print(f"  PRE-RAG METRICS: {args.model} / {args.dataset}")
    print("=" * 70)
    print(f"  Baseline accuracy:    {all_y.mean():.4f}  (all {n_total} samples)")
    print(f"  Confident accuracy:   {conf_y.mean():.4f}  ({n_conf} samples, {n_conf/n_total*100:.1f}%)")
    print(f"  Uncertain accuracy:   {unc_y.mean():.4f}  ({n_unc} samples, {n_unc/n_total*100:.1f}%)")
    print(f"  Contexts retrieved:   {len(rag_context)}/{n_unc}")
    print("=" * 70)

    
    ctx_path = cal_dir + f"rag_{_head}_context.json"
    with open(ctx_path, "w") as f:
        json.dump({str(k): v for k, v in rag_context.items()}, f)
    logger.info(f"Saved rag_context to {ctx_path}")


    
    if args.run_generation and rag_context:
        logger.info(f"Starting RAG generation for {len(rag_context)} samples...")

        from supervised_generation import generate_answer_most

        train_name = args.dataset + "__train"
        generate_answer_most(
            args.model, train_name,
            use_rag=True,
            rag_context=rag_context,
            rag_override_dir=rag_dir,
        )
        logger.info("Generation complete!")
        logger.info(f"RAG outputs at: {rag_mext}")

        from supervised_generation import generate_X
        
        generate_X(
            args.model,
            args.dataset + "__train",
            args.model,
            rag_override_dir=rag_dir,
            )
        logger.info("RAG feature extraction complete!")


    should_analyze = args.run_generation or args.analyze_only
    rag_context = {int(k): v for k, v in rag_context.items()}

    

    if should_analyze:
        if not os.path.exists(rag_mext):
            logger.error(f"RAG mextend not found at: {rag_mext}")
            logger.error("Searching...")
            import glob
            found = glob.glob(f"{OUTDIR}/**/*rag*/*mextend*", recursive=True)
            found = [p for p in found if args.dataset in p and args.model in p]
            if found:
                for p in found:
                    logger.error(f"  Found: {p}")
                logger.error("Update get_rag_mextend_path() to match.")
            else:
                logger.error("Nothing found. Run --run_generation first.")
            sys.exit(1)

        logger.info(f"Loading RAG mextend: {rag_mext}")
        with open(rag_mext) as f:
            rag_data = json.load(f)
        logger.info(f"Train mextend: {len(mextend_data)} samples, RAG: {len(rag_data)} samples")


        rows = []
        for _, row in uncertain_df.iterrows():
            idx = int(row["idx"])
            if idx >= len(mextend_data) or idx >= len(rag_data):
                continue

            ref = mextend_data[idx].get("answer_str", "")
            base_ans = mextend_data[idx].get("most_likely_answer", "")
            question = mextend_data[idx].get("question_str", "")

            received_context = idx in rag_context
            if received_context:
                rag_ans = rag_data[idx].get("most_likely_answer", "")
            else:
                rag_ans = base_ans  # no context so keep baseline

            b_em = exact_match(base_ans, ref)
            r_em = exact_match(rag_ans, ref)
            b_contains = contains_match(base_ans, ref)
            r_contains = contains_match(rag_ans, ref)


            b_r1 = rouge1_hf(base_ans, ref)
            r_r1 = rouge1_hf(rag_ans, ref)
            b_r1_correct = 1 if b_r1 > THRESHOLD else 0
            r_r1_correct = 1 if r_r1 > THRESHOLD else 0

            
            if   b_r1_correct == 0 and r_r1_correct == 1: change = "fixed"
            elif b_r1_correct == 1 and r_r1_correct == 0: change = "broken"
            elif b_r1_correct == 1 and r_r1_correct == 1: change = "stayed_correct"
            else:                                          change = "stayed_wrong"

            rows.append({
                "idx": idx,
                "question": question,
                "ref_answer": ref,
                "base_answer": base_ans,
                "rag_answer": rag_ans,
                "base_em": b_em,
                "rag_em": r_em,
                "base_rouge1": round(b_r1, 4),
                "rag_rouge1": round(r_r1, 4),
                "base_rouge1_correct": b_r1_correct,
                "rag_rouge1_correct": r_r1_correct,
                "base_f1": round(token_f1(base_ans, ref), 4),
                "rag_f1": round(token_f1(rag_ans, ref), 4),
                "base_contains": contains_match(base_ans, ref),
                "rag_contains": contains_match(rag_ans, ref),
                "base_rouge_l": round(rouge_l(base_ans, ref), 4),
                "rag_rouge_l": round(rouge_l(rag_ans, ref), 4),
                "change": change,
                "calibrated_prob": float(row["calibrated_prob"]),
                "received_context": received_context,
            })

        comp = pd.DataFrame(rows)

        if len(comp) == 0:
            logger.error("No samples to compare!")
            sys.exit(1)


        n = len(comp)
        n_fixed = int((comp["change"] == "fixed").sum())
        n_broken = int((comp["change"] == "broken").sum())
        n_stayed_ok = int((comp["change"] == "stayed_correct").sum())
        n_stayed_bad = int((comp["change"] == "stayed_wrong").sum())

        combined_rouge1 = (confident_df["y_true_bin"].sum() + comp["rag_rouge1_correct"].sum()) / n_total
        combined_em = (confident_df["y_true_bin"].sum() + comp["rag_em"].sum()) / n_total

        print("\n" + "=" * 70)
        print(f"  POST-RAG ANALYSIS: {args.model} / {args.dataset}")
        print(f"  Comparing {n} uncertain samples")
        print(f"  ROUGE-1 threshold for correctness: {THRESHOLD}")
        print("=" * 70)

        print(f"\n  {'Metric':<20} {'Baseline':>10} {'+ RAG':>10} {'Change':>10}")
        print(f"  {'-'*50}")
        for name, bcol, rcol in [
            ("ROUGE-1 correct", "base_rouge1_correct", "rag_rouge1_correct"),
            ("ROUGE-1 score", "base_rouge1", "rag_rouge1"),
            ("Exact Match", "base_em", "rag_em"),
            ("Token F1", "base_f1", "rag_f1"),
            ("Contains", "base_contains", "rag_contains"),
            ("ROUGE-L", "base_rouge_l", "rag_rouge_l"),
        ]:
            b = comp[bcol].mean()
            r = comp[rcol].mean()
            print(f"  {name:<20} {b:>10.4f} {r:>10.4f} {r-b:>+10.4f}")

        print(f"\n  Change breakdown:")
        print(f"    Fixed by RAG:      {n_fixed:>4}  ({n_fixed/n*100:5.1f}%)")
        print(f"    Broken by RAG:     {n_broken:>4}  ({n_broken/n*100:5.1f}%)")
        print(f"    Stayed correct:    {n_stayed_ok:>4}  ({n_stayed_ok/n*100:5.1f}%)")
        print(f"    Stayed wrong:      {n_stayed_bad:>4}  ({n_stayed_bad/n*100:5.1f}%)")

        if args.min_score > 0:
            n_with_ctx = int(comp["received_context"].sum())
            n_without_ctx = n - n_with_ctx
            print(f"\n  Quality gate (min_score={args.min_score}):")
            print(f"    Received context:  {n_with_ctx:>4}  ({n_with_ctx/n*100:5.1f}%)")
            print(f"    Kept at baseline:  {n_without_ctx:>4}  ({n_without_ctx/n*100:5.1f}%)")

        print(f"\n  Overall accuracy (all {n_total} samples, ROUGE-1 > {THRESHOLD}):")
        print(f"    Baseline:          {all_y.mean():.4f}")
        print(f"    Confident only:    {conf_y.mean():.4f}  (coverage {n_conf/n_total:.4f})")
        print(f"    With RAG (ROUGE1): {combined_rouge1:.4f}  ({combined_rouge1 - all_y.mean():+.4f})")
        print(f"    With RAG (EM):     {combined_em:.4f}  (supplementary)")
        print("=" * 70)


        print(f"\n{'='*70}")
        print(f"  EXAMPLES")
        print(f"{'='*70}")

        shown = 0
        for category in ["fixed", "broken", "stayed_wrong"]:
            cat_rows = comp[comp["change"] == category]
            for _, ex in cat_rows.head(max(1, args.n_examples // 3)).iterrows():
                if shown >= args.n_examples:
                    break
                shown += 1
                idx = ex["idx"]
                print(f"\n  [{shown}] {ex['change'].upper()} (idx={idx}, prob={ex['calibrated_prob']:.3f})")
                print(f"      Q:    {ex['question'][:100]}")
                print(f"      Ref:  {ex['ref_answer']}")
                print(f"      Base: {ex['base_answer']}")
                print(f"      RAG:  {ex['rag_answer']}")
                print(f"      EM: {ex['base_em']}->{ex['rag_em']}  ROUGE1: {ex['base_rouge1']:.3f}->{ex['rag_rouge1']:.3f}  F1: {ex['base_f1']:.3f}->{ex['rag_f1']:.3f}")
                if idx in retrieval_details:
                    d = retrieval_details[idx]
                    for j, (p, s) in enumerate(zip(d["passages"][:2], d["scores"][:2])):
                        print(f"      Source[{j+1}] (sim={s:.3f}): {p[:100]}...")


        comp.to_csv(cal_dir + f"rag_comparison_{_head}.csv", index=False)
        logger.info(f"Saved rag_comparison_{_head}.csv ({len(comp)} rows)")

        summary = {
            "dataset": args.dataset, "model": args.model,
            "n_total": n_total, "n_uncertain": n, "n_confident": n_conf,
            "threshold": THRESHOLD,
            
            "baseline_rouge1_correct": float(comp["base_rouge1_correct"].mean()),
            "rag_rouge1_correct": float(comp["rag_rouge1_correct"].mean()),
            "rouge1_correct_delta": float(comp["rag_rouge1_correct"].mean() - comp["base_rouge1_correct"].mean()),
            "baseline_rouge1_score": float(comp["base_rouge1"].mean()),
            "rag_rouge1_score": float(comp["rag_rouge1"].mean()),
            "baseline_overall_rouge1": float(all_y.mean()),
            "rag_overall_rouge1": float(combined_rouge1),
            "overall_rouge1_delta": float(combined_rouge1 - all_y.mean()),
            "baseline_em": float(comp["base_em"].mean()),
            "rag_em": float(comp["rag_em"].mean()),
            "em_delta": float(comp["rag_em"].mean() - comp["base_em"].mean()),
            "baseline_f1": float(comp["base_f1"].mean()),
            "rag_f1": float(comp["rag_f1"].mean()),
            "f1_delta": float(comp["rag_f1"].mean() - comp["base_f1"].mean()),
            "baseline_contains": float(comp["base_contains"].mean()),
            "rag_contains": float(comp["rag_contains"].mean()),
            "baseline_rouge_l": float(comp["base_rouge_l"].mean()),
            "rag_rouge_l": float(comp["rag_rouge_l"].mean()),
            "rouge_l_delta": float(comp["rag_rouge_l"].mean() - comp["base_rouge_l"].mean()),
            
            "n_fixed": n_fixed, "n_broken": n_broken,
            "n_stayed_correct": n_stayed_ok, "n_stayed_wrong": n_stayed_bad,
            "fix_rate": n_fixed / n, "break_rate": n_broken / n,
            "min_score": args.min_score,
            "n_received_context": int(comp["received_context"].sum()),
        }
        with open(cal_dir + f"rag_analysis_summary_{_head}.json", "w") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Saved rag_analysis_summary_{_head}.json")

        examples = []
        for _, ex in comp.iterrows():
            idx = ex["idx"]
            entry = ex.to_dict()
            if idx in retrieval_details:
                entry["sources"] = retrieval_details[idx]
            examples.append(entry)
        with open(cal_dir + f"rag_examples_all_{_head}.json", "w") as f:
            json.dump(examples, f, indent=2, default=str)
        logger.info(f"Saved rag_examples_all_{_head}.json ({len(examples)} entries)")
        import glob
        rows = []
        for path in glob.glob(cal_dir + "rag_analysis_summary_*.json"):
            with open(path) as f:
                s = json.load(f)
        rows.append({
        "head": s.get("head_name", path),
        "combined_acc": s["rag_rouge1_correct"],
        "baseline_acc": s["baseline_overall_rouge1"],
        "n_fixed":  s["n_fixed"],
        "n_broken": s["n_broken"],
        "retrieval_rate": s.get("retrieval_rate", s.get("n_uncertain", 0) / max(s.get("n_total", 1), 1)),
    })

        df = pd.DataFrame(rows).sort_values("combined_acc", ascending=False)
        print(df.to_string())

    elif not args.run_generation:
        print(f"\n  Add --run_generation to re-generate with RAG (needs GPU)")
        print(f"  Add --analyze_only to compare if generation was already done")

    


if __name__ == "__main__":
    main()
