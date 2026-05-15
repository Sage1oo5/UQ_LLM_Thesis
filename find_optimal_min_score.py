"""
find_optimal_min_score.py — Find best retrieval quality gate.


USAGE:
    python find_optimal_min_score.py --model llama_3_8b --dataset triviaqa
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from loguru import logger

from utils.rag import DenseRetriever

OUTDIR = os.environ.get("UQ_OUTDIR", "./test_output")
HEAD_TYPE = os.environ.get('HEAD_TYPE','rf').lower()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--head",default="answerm last-token mid layer",help="The head name based on which the predictions should be made, the head name should match the name in the selected feature list, or the baseline predictions")
    args = parser.parse_args()

    cal_dir = f"{OUTDIR}/{args.dataset}/{args.model}/P2_with_entropy/maintain_all_entropies/"
    train_name = args.dataset + "__train"
    train_mext_path = f"{OUTDIR}/{train_name}/{args.model}/{train_name}_mextend.json"
    index_path = f"retriever_index/{args.dataset}"


    _head = args.head.replace(" ","_")
    comp = pd.read_csv(cal_dir + f"rag_comparison_{_head}.csv")
    logger.info(f"Loaded {len(comp)} comparison rows")

    baseline_df = pd.read_csv(cal_dir + f"baseline_{_head}_{HEAD_TYPE}_predictions.csv")
    logger.info(f"Loaded {len(baseline_df)} baseline predictions")

    thresholds_path = cal_dir + f"selective_rag_thresholds_{_head}_{HEAD_TYPE}.json"
    if os.path.exists(thresholds_path):
        with open(thresholds_path) as f:
            thresholds = json.load(f)
        tau_retrieve = thresholds["tau_retrieve"]
    else:
        logger.warning("No thresholds JSON found, using 25th percentile as tau_retrieve")
        tau_retrieve = np.percentile(baseline_df["calibrated_prob"], 25)

    #tau_retrieve = 0.45

    n_total = len(baseline_df)
    confident_mask = baseline_df["calibrated_prob"] >= tau_retrieve
    n_confident = int(confident_mask.sum())
    n_uncertain = n_total - n_confident
    baseline_acc = baseline_df["y_true_bin"].mean()
    confident_correct = baseline_df.loc[confident_mask, "y_true_bin"].sum()

    logger.info(f"n_total={n_total}, n_confident={n_confident}, n_uncertain={n_uncertain}")
    logger.info(f"baseline_acc={baseline_acc:.4f}, tau_retrieve={tau_retrieve:.4f}")

    with open(train_mext_path) as f:
        mextend = json.load(f)

    retriever = DenseRetriever.load(index_path)


    logger.info(f"Retrieving for {len(comp)} samples...")
    top_scores = []

    for _, row in comp.iterrows():
        idx = int(row["idx"])
        question = mextend[idx].get("question_str", "")
        results = retriever.retrieve(question, top_k=args.top_k, min_score=0.0)
        top_score = results[0]["score"] if results else 0.0
        top_scores.append(top_score)

    comp["top_retrieval_score"] = top_scores
    logger.info(f"Retrieval done. Score range: {min(top_scores):.3f} to {max(top_scores):.3f}")


    print("\n" + "=" * 80)
    print(f"  RETRIEVAL SCORE ANALYSIS: {args.model} / {args.dataset}")
    print(f"  tau_retrieve={tau_retrieve:.4f}, n_total={n_total}, baseline_acc={baseline_acc:.4f}")
    print("=" * 80)

    print(f"\n  Score distribution by outcome:")
    print(f"  {'Category':<18} {'N':>5} {'Mean':>8} {'Median':>8} {'Min':>8} {'Max':>8}")
    print(f"  {'-'*55}")
    for cat in ["fixed", "broken", "stayed_correct", "stayed_wrong"]:
        subset = comp[comp["change"] == cat]["top_retrieval_score"]
        if len(subset) > 0:
            print(f"  {cat:<18} {len(subset):>5} {subset.mean():>8.3f} "
                  f"{subset.median():>8.3f} {subset.min():>8.3f} {subset.max():>8.3f}")


    if "rag_rouge1_correct" in comp.columns and "base_rouge1_correct" in comp.columns:
        rag_col = "rag_rouge1_correct"
        base_col = "base_rouge1_correct"
        metric_name = "ROUGE-1"
    else:
        rag_col = "rag_em"
        base_col = "base_em"
        metric_name = "EM"
        logger.warning("ROUGE-1 columns not found, falling back to EM")

    print(f"\n  Quality gate sweep (metric: {metric_name}, only inject if top_score >= min_score):")
    print(f"  {'min_score':>10} {'injected':>10} {'fixed':>7} {'broken':>8} "
          f"{'net':>6} {'ratio':>8} {'combined_acc':>13}")
    print(f"  {'-'*70}")

    best_acc = 0.0
    best_threshold = 0.0
    best_net = 0

    for threshold in np.arange(0.0, 0.80, 0.02):
        above = comp[comp["top_retrieval_score"] >= threshold]
        below = comp[comp["top_retrieval_score"] < threshold]

        n_inj = len(above)
        fixed = int((above["change"] == "fixed").sum())
        broken = int((above["change"] == "broken").sum())
        net = fixed - broken

        rag_correct = above[rag_col].sum()
        baseline_kept = below[base_col].sum()
        combined_acc = (confident_correct + rag_correct + baseline_kept) / n_total

        ratio = f"{fixed}:{broken}"
        marker = ""
        if combined_acc > best_acc:
            best_acc = combined_acc
            best_threshold = threshold
            best_net = net
            marker = " <<<"

        print(f"  {threshold:>10.2f} {n_inj:>10} {fixed:>7} {broken:>8} "
              f"{net:>+6} {ratio:>8} {combined_acc:>13.4f}{marker}")

    print(f"\n  OPTIMAL min_score = {best_threshold:.2f}")
    print(f"  Combined accuracy = {best_acc:.4f} (baseline = {baseline_acc:.4f}, delta = {best_acc - baseline_acc:+.4f})")

    above = comp[comp["top_retrieval_score"] >= best_threshold]
    below = comp[comp["top_retrieval_score"] < best_threshold]
    print(f"  Samples receiving context: {len(above)}/{len(comp)}")
    print(f"  Fixed: {int((above['change']=='fixed').sum())}, Broken: {int((above['change']=='broken').sum())}")
    print(f"  Samples kept at baseline: {len(below)}")
    print("=" * 80)


    comp.to_csv(cal_dir + f"rag_comparison_with_scores_{_head}.csv", index=False)
    logger.info(f"Saved rag_comparison_with_scores_{_head}.csv")

    rec = {
        "optimal_min_score": float(best_threshold),
        "combined_accuracy": float(best_acc),
        "baseline_accuracy": float(baseline_acc),
        "metric": metric_name,
        "tau_retrieve": float(tau_retrieve),
        "n_total": n_total,
        "n_confident": n_confident,
        "n_uncertain": n_uncertain,
        "n_injected": int(len(above)),
        "n_kept_baseline": int(len(below)),
        "n_fixed": int((above["change"] == "fixed").sum()),
        "n_broken": int((above["change"] == "broken").sum()),
    }
    with open(cal_dir + f"retrieval_quality_gate_{_head}.json", "w") as f:
        json.dump(rec, f, indent=2)
    logger.info(f"Saved retrieval_quality_gate_{_head}.json")


if __name__ == "__main__":
    main()