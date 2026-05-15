"""
rag_threshold_sweep.py — Sweep tau_retrieve to find optimal retrieval threshold.

  - At each threshold: how many get RAG? What's the combined accuracy?
  - Optimal threshold that maximizes accuracy per retrieval

USAGE:
    python rag_selective_sweep.py --model llama_3_8b --dataset triviaqa


"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

OUTDIR = os.environ.get("UQ_OUTDIR", "./test_output")
HEAD_TYPE = os.environ.get('HEAD_TYPE','rf').lower()



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--head",default="answerm last-token mid layer",help="The head name based on which the predictions should be made, the head name should match the name in the selected feature list, or the baseline predictions")

    args = parser.parse_args()
    _head = args.head.replace(" ","_")

    cal_dir = f"{OUTDIR}/{args.dataset}/{args.model}/P2_with_entropy/maintain_all_entropies/"

    baseline_df = pd.read_csv(cal_dir + f"baseline_{_head}_{HEAD_TYPE}_predictions.csv")

    comp_df = pd.read_csv(cal_dir + f"rag_comparison_{_head}.csv")


    if "rag_rouge1_correct" in comp_df.columns:
        rag_results = dict(zip(comp_df["idx"].astype(int), comp_df["rag_rouge1_correct"].astype(int)))
        logger.info("Using rag_rouge1_correct (matches baseline metric)")
    else:
        rag_results = dict(zip(comp_df["idx"].astype(int), comp_df["rag_em"].astype(int)))
        logger.warning("rag_rouge1_correct not found — falling back to rag_em (metric mismatch!)")

    n_total = len(baseline_df)
    baseline_acc = baseline_df["y_true_bin"].mean()

    thresholds = np.linspace(0.0, 1.0, 200)
    rows = []

    for tau in thresholds:

        confident_mask = baseline_df["calibrated_prob"] >= tau
        uncertain_mask = ~confident_mask

        n_confident = confident_mask.sum()
        n_uncertain = uncertain_mask.sum()
        retrieval_rate = n_uncertain / n_total

        confident_correct = baseline_df.loc[confident_mask, "y_true_bin"].sum()

        uncertain_correct = 0
        for _, row in baseline_df[uncertain_mask].iterrows():
            idx = int(row["idx"])
            if idx in rag_results:
                uncertain_correct += rag_results[idx]
            else:

                uncertain_correct += row["y_true_bin"]

        combined_acc = (confident_correct + uncertain_correct) / n_total
        acc_gain = combined_acc - baseline_acc

        efficiency = acc_gain / retrieval_rate if retrieval_rate > 0 else 0.0

        rows.append({
            "tau": round(tau, 4),
            "n_confident": int(n_confident),
            "n_uncertain": int(n_uncertain),
            "retrieval_rate": round(retrieval_rate, 4),
            "confident_acc": round(confident_correct / n_confident, 4) if n_confident > 0 else None,
            "combined_acc": round(combined_acc, 4),
            "acc_gain": round(acc_gain, 4),
            "efficiency": round(efficiency, 4),
        })

    sweep_df = pd.DataFrame(rows)

    best_row = sweep_df.loc[sweep_df["combined_acc"].idxmax()]
    efficient_df = sweep_df[sweep_df["retrieval_rate"] > 0.05]
    most_efficient = efficient_df.loc[efficient_df["efficiency"].idxmax()] if len(efficient_df) > 0 else best_row

    print("\n" + "=" * 70)
    print(f"  RAG THRESHOLD SWEEP: {args.model} / {args.dataset}")
    print("=" * 70)
    print(f"\n  Baseline accuracy: {baseline_acc:.4f}")
    print(f"\n  Best accuracy:")
    print(f"    tau = {best_row['tau']:.4f}")
    print(f"    Combined accuracy = {best_row['combined_acc']:.4f} ({best_row['acc_gain']:+.4f})")
    print(f"    Retrieval rate = {best_row['retrieval_rate']:.4f}")
    print(f"\n  Most efficient (best gain per retrieval):")
    print(f"    tau = {most_efficient['tau']:.4f}")
    print(f"    Combined accuracy = {most_efficient['combined_acc']:.4f} ({most_efficient['acc_gain']:+.4f})")
    print(f"    Retrieval rate = {most_efficient['retrieval_rate']:.4f}")
    print(f"    Efficiency = {most_efficient['efficiency']:.4f} (acc_gain / retrieval_rate)")
    print("=" * 70)

    sweep_path = cal_dir + f"rag_threshold_sweep_{_head}.csv"
    sweep_df.to_csv(sweep_path, index=False)
    logger.info(f"Saved {sweep_path}")

    
    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.plot(sweep_df["retrieval_rate"], sweep_df["combined_acc"],
             "b-", linewidth=2, label="Combined accuracy (with RAG)")
    ax1.axhline(y=baseline_acc, color="gray", linestyle="--", linewidth=1,
                label=f"Baseline ({baseline_acc:.3f})")
    ax1.set_xlabel("Retrieval Rate (fraction of samples sent to RAG)", fontsize=12)
    ax1.set_ylabel("Overall Accuracy", fontsize=12, color="b")
    ax1.tick_params(axis="y", labelcolor="b")
    ax1.set_xlim(0, 1)

    ax1.scatter([best_row["retrieval_rate"]], [best_row["combined_acc"]],
                color="red", s=100, zorder=5,
                label=f"Best: {best_row['combined_acc']:.3f} @ {best_row['retrieval_rate']:.1%} retrieval")

    thresholds_path = cal_dir + f"selective_rag_thresholds_{_head}_{HEAD_TYPE}.json"
    if os.path.exists(thresholds_path):
        with open(thresholds_path) as f:
            thresh_data = json.load(f)
        current_tau = thresh_data["tau_retrieve"]
    else:
        current_tau = 0.6  # fallback

    current_uncertain = (baseline_df["calibrated_prob"] < current_tau).sum()
    current_rate = current_uncertain / n_total
    closest_idx = (sweep_df["retrieval_rate"] - current_rate).abs().argsort().iloc[0]
    current_acc = sweep_df.iloc[closest_idx]["combined_acc"]

    ax1.scatter([current_rate], [current_acc], color="green", s=100, zorder=5, marker="^",
                label=f"Current τ={current_tau:.2f}: {current_acc:.3f} @ {current_rate:.1%} retrieval")

    ax1.legend(loc="lower right", fontsize=10)
    ax1.set_title(f"RAG Efficiency Curve — {args.model} / {args.dataset}", fontsize=14)
    ax1.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = cal_dir + f"rag_threshold_sweep_{_head}.png"
    fig.savefig(plot_path, dpi=150)
    logger.info(f"Saved {plot_path}")
    plt.close()

    print(f"\n  Key points from sweep:")
    print(f"  {'Retrieval%':>12} {'Accuracy':>10} {'Gain':>8} {'Tau':>8}")
    print(f"  {'-'*40}")
    for pct in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 1.0]:
        closest = sweep_df.iloc[(sweep_df["retrieval_rate"] - pct).abs().argsort()[:1]]
        r = closest.iloc[0]
        print(f"  {r['retrieval_rate']:>11.1%} {r['combined_acc']:>10.4f} {r['acc_gain']:>+8.4f} {r['tau']:>8.4f}")


if __name__ == "__main__":
    main()