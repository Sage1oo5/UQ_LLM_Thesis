"""
retrieval_quality_analysis.py 

USAGE:
    python retrieval_quality_analysis.py --model llama_3_8b --dataset triviaqa


"""

import argparse
import json
import os
import re

import numpy as np
import pandas as pd
from loguru import logger

from utils.rag import DenseRetriever

OUTDIR = os.environ.get("UQ_OUTDIR", "./test_output")


def _norm(s):
    """Normalize text for matching: lowercase, strip, remove punctuation."""
    s = "" if s is None else str(s)
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s]", "", s)
    return s


def answer_in_passages(gold_answer, passages):
    """
    Check if the normalized gold answer appears as a substring in any passage.
    Returns True/False and the best matching passage index.
    """
    norm_gold = _norm(gold_answer)
    if not norm_gold:
        return False, -1

    if norm_gold.startswith("a "):
        norm_gold_stripped = norm_gold[2:].strip()
    else:
        norm_gold_stripped = norm_gold

    for i, passage in enumerate(passages):
        norm_passage = _norm(passage)
       
        if norm_gold_stripped in norm_passage:
            return True, i
        if norm_gold in norm_passage:
            return True, i

    return False, -1


def token_overlap(gold_answer, passages):
    
    gold_tokens = set(_norm(gold_answer).split())
    if not gold_tokens:
        return 0.0

    passage_tokens = set()
    for p in passages:
        passage_tokens.update(_norm(p).split())

    if not passage_tokens:
        return 0.0

    overlap = gold_tokens & passage_tokens
    return len(overlap) / len(gold_tokens)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--head",default="answerm last-token mid layer",help="The head name based on which the predictions should be made, the head name should match the name in the selected feature list, or the baseline predictions")

    args = parser.parse_args()
    _head = args.head.replace(" ","_")
    cal_dir = f"{OUTDIR}/{args.dataset}/{args.model}/P2_with_entropy/maintain_all_entropies/"
    train_name = args.dataset + "__train"
    train_mext_path = f"{OUTDIR}/{train_name}/{args.model}/{train_name}_mextend.json"
    index_path = f"retriever_index/{args.dataset}"

    comp_path = cal_dir + f"rag_comparison_{_head}.csv"
    if not os.path.exists(comp_path):
        logger.error(f"Missing {comp_path}. Run run_selective_rag.py first.")
        return
    comp = pd.read_csv(comp_path)
    logger.info(f"Loaded {len(comp)} comparison rows")

    with open(train_mext_path) as f:
        mextend = json.load(f)

    retriever = DenseRetriever.load(index_path)

    rows = []
    for _, row in comp.iterrows():
        idx = int(row["idx"])
        question = mextend[idx].get("question_str", "")
        gold = mextend[idx].get("answer_str", "")

        results = retriever.retrieve(question, top_k=args.top_k, min_score=0.0)
        passages = [r["passage"] for r in results]
        scores = [r["score"] for r in results]

        ans_found, ans_passage_idx = answer_in_passages(gold, passages)

        tok_overlap = token_overlap(gold, passages)

        top_sim = scores[0] if scores else 0.0
        mean_sim = np.mean(scores) if scores else 0.0

        rows.append({
            "idx": idx,
            "question": question[:100],
            "gold_answer": gold,
            "change": row["change"],
            "base_em": int(row["base_em"]),
            "rag_em": int(row["rag_em"]),
            "answer_found_in_passages": ans_found,
            "answer_passage_idx": ans_passage_idx,
            "token_overlap": round(tok_overlap, 4),
            "top_similarity": round(top_sim, 4),
            "mean_similarity": round(mean_sim, 4),
            "top_passage_preview": passages[0][:150] if passages else "",
        })

    df = pd.DataFrame(rows)


    print("\n" + "=" * 80)
    print(f"  RETRIEVAL QUALITY ANALYSIS: {args.model} / {args.dataset}")
    print(f"  {len(df)} uncertain samples analyzed")
    print("=" * 80)

    overall_recall = df["answer_found_in_passages"].mean()
    print(f"\n  Overall answer recall: {overall_recall:.1%}")
    print(f"  (= fraction of samples where gold answer appears in retrieved passages)")

    print(f"\n  {'Category':<18} {'N':>5} {'Ans Recall':>12} {'Token Overlap':>15} {'Top Sim':>10}")
    print(f"  {'-'*62}")
    for cat in ["fixed", "broken", "stayed_correct", "stayed_wrong"]:
        subset = df[df["change"] == cat]
        if len(subset) > 0:
            recall = subset["answer_found_in_passages"].mean()
            overlap = subset["token_overlap"].mean()
            sim = subset["top_similarity"].mean()
            print(f"  {cat:<18} {len(subset):>5} {recall:>12.1%} {overlap:>15.3f} {sim:>10.3f}")

    fixed = df[df["change"] == "fixed"]
    broken = df[df["change"] == "broken"]
    stayed_wrong = df[df["change"] == "stayed_wrong"]

    print(f"\n  KEY INSIGHT:")
    if len(fixed) > 0 and len(broken) > 0:
        print(f"    Fixed samples:       {fixed['answer_found_in_passages'].mean():.1%} answer recall")
        print(f"    Broken samples:      {broken['answer_found_in_passages'].mean():.1%} answer recall")
        print(f"    Stayed wrong:        {stayed_wrong['answer_found_in_passages'].mean():.1%} answer recall")
        print(f"    → RAG helps when the answer IS in the passages,")
        print(f"      and hurts when tangential context confuses the model.")

    print(f"\n  EXAMPLES — Answer FOUND in passages (should be fixed):")
    found_examples = df[(df["answer_found_in_passages"]) & (df["change"] == "fixed")]
    for _, ex in found_examples.head(3).iterrows():
        print(f"    [{ex['change']:>7}] Q: {ex['question'][:60]}...")
        print(f"             Gold: {ex['gold_answer']}  |  Passage: ...{ex['top_passage_preview'][:80]}...")

    print(f"\n  EXAMPLES — Answer NOT found (context is noise):")
    not_found = df[(~df["answer_found_in_passages"]) & (df["change"] == "broken")]
    for _, ex in not_found.head(3).iterrows():
        print(f"    [{ex['change']:>7}] Q: {ex['question'][:60]}...")
        print(f"             Gold: {ex['gold_answer']}  |  Passage: {ex['top_passage_preview'][:80]}...")

    print("=" * 80)


    has_answer = df[df["answer_found_in_passages"]]
    no_answer = df[~df["answer_found_in_passages"]]

    if len(has_answer) > 0:
        print(f"\n  HYPOTHETICAL: If we only inject when answer IS in passages:")
        print(f"    Samples with answer in passages: {len(has_answer)}/{len(df)}")
        h_fixed = (has_answer["change"] == "fixed").sum()
        h_broken = (has_answer["change"] == "broken").sum()
        print(f"    Fixed: {h_fixed}, Broken: {h_broken}, Fix:Break = {h_fixed}:{h_broken}")
        print(f"    (This is the CEILING if we had perfect retrieval quality prediction)")


    df.to_csv(cal_dir + f"retrieval_quality_{_head}.csv", index=False)
    logger.info(f"Saved retrieval_quality_{_head}.csv")

    summary = {
        "dataset": args.dataset,
        "model": args.model,
        "n_samples": len(df),
        "overall_answer_recall": float(overall_recall),
        "answer_recall_by_category": {},
        "token_overlap_by_category": {},
        "top_similarity_by_category": {},
    }
    for cat in ["fixed", "broken", "stayed_correct", "stayed_wrong"]:
        subset = df[df["change"] == cat]
        if len(subset) > 0:
            summary["answer_recall_by_category"][cat] = float(subset["answer_found_in_passages"].mean())
            summary["token_overlap_by_category"][cat] = float(subset["token_overlap"].mean())
            summary["top_similarity_by_category"][cat] = float(subset["top_similarity"].mean())

    with open(cal_dir + f"retrieval_quality_summary_{_head}.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved retrieval_quality_summary_{_head}.json")


if __name__ == "__main__":
    main()