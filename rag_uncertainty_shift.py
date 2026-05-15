"""
rag_uncertainty_shift.py — Compare RF confidence before vs after RAG.

Does the model become more "confident" on samples where RAG fixed the answer?
This validates that the uncertainty signal reflects genuine knowledge gaps.

PREREQUISITES:
    - RAG generation must have saved .pt files in the _rag directory
    - Run: ls $UQ_OUTDIR/triviaqa__train/llama_3_8b_rag/*.pt
    - If no .pt files exist, you need to run generate_X on the _rag outputs first

USAGE:
    python rag_uncertainty_shift.py --model llama_3_8b --dataset triviaqa

OUTPUT:
    - rag_uncertainty_shift.csv — per-sample: idx, base_prob, rag_prob, change_category
    - rag_uncertainty_shift.png — scatter plot: base_prob vs rag_prob colored by category
    - Prints summary statistics
"""

import argparse
import json
import os
import pickle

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
    mod = args.model
    _head = args.head.replace(" ","_")
    head = args.head
    cal_dir = f"{OUTDIR}/{args.dataset}/{args.model}/P2_with_entropy/maintain_all_entropies/"
    train_name = args.dataset + "__train"
    base_pt_dir = f"{OUTDIR}/{train_name}/{args.model}/"
    rag_pt_dir  = f"{OUTDIR}/{train_name}/{args.model}_rag_{_head}/"   

    # ------------------------------------------------------------------
    # Check .pt files exist in RAG directory
    # ------------------------------------------------------------------

    if mod == 'gemma_7b':
            required_pts = [
         "answer_last_1_token_layer_14.pt",
         "answer_entropies.pt",
            "answer_probs.pt",
     ]
    else:
        required_pts = [
         "answer_last_1_token_layer_16.pt",
         "answer_entropies.pt",
            "answer_probs.pt",
     ]

    for pt in required_pts:
        if not os.path.exists(rag_pt_dir + pt):
            logger.error(f"Missing: {rag_pt_dir}{pt}")
            logger.error("RAG generation may not have saved hidden states.")
            logger.error(f"  Check: ls {rag_pt_dir}")
            logger.error("If no .pt files, run generate_X on the _rag outputs first.")
            logger.error("")
            logger.error("Example:")
            logger.error(f"  # In run_selective_rag.py, after generate_answer_most:")
            logger.error(f"  from supervised_generation import generate_X")
            logger.error(f"  import supervised_generation as sg")
            logger.error(f"  original = sg.OUTDIR; sg.OUTDIR = original + '_rag'")
            logger.error(f"  generate_X('{args.model}', '{train_name}', '{args.model}')")
            logger.error(f"  sg.OUTDIR = original")
            return

    # ------------------------------------------------------------------
    # Load the trained RF for the best head
    # ------------------------------------------------------------------
    best_head = "answerm last-token mid layer"
    rf_path = cal_dir + f"{head}_{HEAD_TYPE}.pkl"
    features_path = cal_dir + f"{head}_selected_features.json"

    if not os.path.exists(rf_path):
        logger.error(f"Missing RF model: {rf_path}")
        return

    with open(rf_path, "rb") as f:
        rf_model = pickle.load(f)
    logger.info(f"Loaded RF from {rf_path}")

    with open(features_path) as f:
        selected_features = json.load(f)
    logger.info(f"Selected features: {len(selected_features)} dims")

    # ------------------------------------------------------------------
    # Load and build FULL feature vectors (hidden states + entropy + probs)
    # This replicates what load_X_Y_with_phase does for this head.
    #
    # Feature composition for "answerm last-token mid layer":
    #   answer_last_1_token_layer_16.pt  →  4096 dims (for llama_3_8b)
    #   answer_entropies.pt              →  4 dims (Max/Min/Avg/Std entropy)
    #   answer_probs.pt                  →  6 dims (Max/Min/Mean/Std/LogMean/LogStd prob)
    #   TOTAL                            →  4106 dims
    # ------------------------------------------------------------------
    import torch
    from utils.funs_load_X_and_Y import get_index_of_valid_X

    # Get the same valid indices the training pipeline used
    available_idxs, _, _, _ = get_index_of_valid_X(train_name, args.model, phase="test")
    logger.info(f"Available indices: {len(available_idxs)} samples")

    def load_full_features(pt_dir, idxs):
        """Load and concatenate features exactly as load_X_Y_with_phase does."""
        # Hidden states: answer_last_1_token_layer_16.pt
        if mod =='gemma_7b':
            hs = torch.load(pt_dir + "answer_last_1_token_layer_14.pt", map_location="cpu")
        else:
            hs = torch.load(pt_dir + "answer_last_1_token_layer_16.pt", map_location="cpu")
        hs = hs[idxs].squeeze()  # (N, 1, 4096) → (N, 4096) after squeeze

        # Entropy stats: answer_entropies.pt (4 dims)
        ent = torch.load(pt_dir + "answer_entropies.pt", map_location="cpu")
        ent = ent[idxs]

        # Prob stats: answer_probs.pt (6 dims)
        prb = torch.load(pt_dir + "answer_probs.pt", map_location="cpu")
        prb = prb[idxs]

        # Concatenate in same order as load_X_Y_with_phase:
        # answerm_entropies = cat(entropies, probs)  → 10 dims
        # data_list[head] = cat(hidden_states, answerm_entropies)  → 4106 dims
        entropy_probs = torch.cat([ent, prb], dim=1)
        full_features = torch.cat([hs, entropy_probs], dim=1)

        logger.info(f"  Loaded from {pt_dir}: shape {full_features.shape}")
        return full_features.numpy()

    base_features = load_full_features(base_pt_dir, available_idxs)
    rag_features  = load_full_features(rag_pt_dir, available_idxs)

    logger.info(f"Feature dim: {base_features.shape[1]} (expected: 4106 for llama_3_8b)")
    logger.info(f"Max selected_feature index: {max(selected_features)}, "
                f"feature dim: {base_features.shape[1]}")

    # Sanity check
    if max(selected_features) >= base_features.shape[1]:
        logger.error(f"selected_features has index {max(selected_features)} "
                     f"but features only have {base_features.shape[1]} dims!")
        logger.error("The feature composition doesn't match. Check layer list / model.")
        return

    # ------------------------------------------------------------------
    # Build index mapping: available_idxs position → original mextend idx
    # The comp_df uses original mextend indices (after Bug 1 fix).
    # We need to find where each mextend idx sits in available_idxs.
    # ------------------------------------------------------------------
    idx_to_pos = {orig_idx: pos for pos, orig_idx in enumerate(available_idxs)}

    # ------------------------------------------------------------------
    # Load comparison results
    # ------------------------------------------------------------------
    baseline_df = pd.read_csv(cal_dir + f"baseline_{_head}_{HEAD_TYPE}_predictions.csv")
    comp_df = pd.read_csv(cal_dir + f"rag_comparison_{_head}.csv")

    # ------------------------------------------------------------------
    # For each uncertain sample: predict RF score using both feature sets
    # ------------------------------------------------------------------
    rows = []
    skipped = 0
    for _, row in comp_df.iterrows():
        idx = int(row["idx"])

        # Map original mextend index to position in available_idxs
        if idx not in idx_to_pos:
            skipped += 1
            continue
        pos = idx_to_pos[idx]

        if pos >= base_features.shape[0] or pos >= rag_features.shape[0]:
            skipped += 1
            continue

        # Extract full features for this sample
        base_feat = base_features[pos].reshape(1, -1)
        rag_feat  = rag_features[pos].reshape(1, -1)

        # Apply feature selection (same features the RF was trained on)
        base_feat_sel = base_feat[:, selected_features]
        rag_feat_sel  = rag_feat[:, selected_features]

        # Predict
        base_score = rf_model.predict(base_feat_sel)[0]
        rag_score  = rf_model.predict(rag_feat_sel)[0]

        rows.append({
            "idx": idx,
            "base_rf_score": round(float(base_score), 4),
            "rag_rf_score": round(float(rag_score), 4),
            "rf_score_delta": round(float(rag_score - base_score), 4),
            "base_prob": float(row.get("calibrated_prob", base_score)),
            "change": row["change"],
            "base_em": int(row["base_em"]),
            "rag_em": int(row["rag_em"]),
        })

    if skipped > 0:
        logger.warning(f"Skipped {skipped} samples (idx not in available_idxs)")

    shift_df = pd.DataFrame(rows)

    if len(shift_df) == 0:
        logger.error("No samples processed!")
        return

    # ------------------------------------------------------------------
    # Aggregate by change category
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f" UNCERTAINTY SHIFT ANALYSIS: {args.model} / {args.dataset}")
    print("=" * 70)

    print(f"\n {'Category':<20} {'N':>5} {'Base RF':>10} {'RAG RF':>10} {'Delta':>10}")
    print(f" {'-'*55}")
    for cat in ["fixed", "broken", "stayed_correct", "stayed_wrong"]:
        subset = shift_df[shift_df["change"] == cat]
        if len(subset) == 0:
            continue
        n = len(subset)
        b = subset["base_rf_score"].mean()
        r = subset["rag_rf_score"].mean()
        d = subset["rf_score_delta"].mean()
        print(f" {cat:<20} {n:>5} {b:>10.4f} {r:>10.4f} {d:>+10.4f}")

    overall_delta = shift_df["rf_score_delta"].mean()
    print(f"\n Overall mean RF score shift: {overall_delta:+.4f}")

    # Key insight: do fixed samples show the biggest confidence increase?
    fixed = shift_df[shift_df["change"] == "fixed"]
    stayed_wrong = shift_df[shift_df["change"] == "stayed_wrong"]
    if len(fixed) > 0 and len(stayed_wrong) > 0:
        print(f"\n Fixed samples: RF score {fixed['base_rf_score'].mean():.4f} -> {fixed['rag_rf_score'].mean():.4f}")
        print(f" Stayed wrong:  RF score {stayed_wrong['base_rf_score'].mean():.4f} -> {stayed_wrong['rag_rf_score'].mean():.4f}")
        bigger = "LARGER" if fixed["rf_score_delta"].mean() > stayed_wrong["rf_score_delta"].mean() else "smaller"
        print(f" → RAG-fixed samples show {bigger} confidence increase")

    print("=" * 70)

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    shift_path = cal_dir + f"rag_uncertainty_shift_{_head}.csv"
    shift_df.to_csv(shift_path, index=False)
    logger.info(f"Saved {shift_path}")

    # ------------------------------------------------------------------
    # Plot: scatter base_rf_score vs rag_rf_score
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 8))

    colors = {"fixed": "green", "broken": "red", "stayed_correct": "blue", "stayed_wrong": "orange"}
    labels = {"fixed": "Fixed by RAG", "broken": "Broken by RAG",
              "stayed_correct": "Stayed correct", "stayed_wrong": "Stayed wrong"}

    for cat, color in colors.items():
        subset = shift_df[shift_df["change"] == cat]
        if len(subset) > 0:
            ax.scatter(subset["base_rf_score"], subset["rag_rf_score"],
                       c=color, alpha=0.6, s=30, label=f"{labels[cat]} ({len(subset)})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="No change")

    ax.set_xlabel("Baseline RF Score (before RAG)", fontsize=12)
    ax.set_ylabel("RAG RF Score (after RAG)", fontsize=12)
    ax.set_title(f"Uncertainty Shift — {args.model} / {args.dataset}", fontsize=14)
    ax.legend(fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")

    plt.tight_layout()
    plot_path = cal_dir + f"rag_uncertainty_shift_{_head}.png"
    fig.savefig(plot_path, dpi=150)
    logger.info(f"Saved {plot_path}")
    plt.close()

if __name__ == "__main__":
    main()