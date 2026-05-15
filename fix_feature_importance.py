#!/usr/bin/env python3
"""
fix_feature_importance.py

Regenerates CORRECTED feature importance CSVs and PNGs from existing
.pkl model files + _selected_features.json files.

Uses GAIN-based importance (total split gain) instead of split count.

Usage:
  python fix_feature_importance.py --run_dir /data/ramit/uq/runs/2026-03-12_triviaqa_lgbm_cv_rouge/triviaqa
  
  # Or for MMLU:
  python fix_feature_importance.py --run_dir /data/ramit/uq/runs/2026-03-06_mmlu_lgbm_rouge/MMLU \
      --mmlu

  # Process specific model only:
  python fix_feature_importance.py --run_dir <path> --models llama_3_8b
"""

import os
import sys
import json
import pickle
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Feature name mapping for the 10 appended statistics
# These are appended AFTER the hidden-state dimensions in each block
STAT_NAMES_10 = [
    "Max Entropy",    # offset +0
    "Min Entropy",    # offset +1
    "Entropy Avg",    # offset +2
    "Entropy Std",    # offset +3
    "Max Prob",       # offset +4
    "Min Prob",       # offset +5
    "Prob Mean",      # offset +6
    "Prob Std",       # offset +7
    "Log Prob Mean",  # offset +8
    "Log Prob Std",   # offset +9
]

MODEL_DIMS = {
    "llama_3_8b": 4096,
    "llama_2_7b": 4096,
    "gemma_7b": 3072,
    "gemma_2b": 2048,
    "llama_2_13b": 5120,
}


def get_feature_label(orig_idx, num_dim):
    """Map an original block index to a human-readable label."""
    if orig_idx >= num_dim:
        stat_offset = orig_idx - num_dim
        if stat_offset < len(STAT_NAMES_10):
            return STAT_NAMES_10[stat_offset]
        else:
            return f"stat_{stat_offset}"
    else:
        return f"hidden_dim_{orig_idx}"


def is_entropy_prob_stat(orig_idx, num_dim):
    """Check if an original block index is an entropy/prob statistic."""
    return orig_idx >= num_dim


def process_head(model_path, sf_path, head_name, model_name, output_dir, topk=30):
    """Process a single head: load model, compute gain importance, save corrected outputs."""
    
    num_dim = MODEL_DIMS.get(model_name, 4096)
    
    # Load selected features mapping
    with open(sf_path) as f:
        selected_features = json.load(f)
    
    # Load the trained model
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    
    # Get feature importances
    if hasattr(model, "booster_"):
        # LightGBM model — get gain-based importance
        imp_gain = np.array(
            model.booster_.feature_importance(importance_type="gain"),
            dtype=float,
        )
        imp_split = np.array(
            model.booster_.feature_importance(importance_type="split"),
            dtype=float,
        )
        importance_type = "gain"
    elif hasattr(model, "feature_importances_"):
        # Fallback (sklearn RF or similar)
        imp_gain = np.array(model.feature_importances_, dtype=float)
        imp_split = imp_gain  # RF default is already gain-like (impurity decrease)
        importance_type = "impurity"
    else:
        print(f"  ⚠ No feature_importances_ found for {head_name}, skipping")
        return None
    
    # Sort by gain importance
    order = np.argsort(imp_gain)[::-1]
    topk_actual = min(topk, len(order))
    
    # Build corrected DataFrame
    rows = []
    for rank_idx in range(topk_actual):
        col_in_x_used = int(order[rank_idx])
        
        # CORRECT mapping: look up the REAL original index
        if col_in_x_used < len(selected_features):
            true_orig_idx = int(selected_features[col_in_x_used])
        else:
            true_orig_idx = -1  # should not happen
        
        label = get_feature_label(true_orig_idx, num_dim)
        is_stat = is_entropy_prob_stat(true_orig_idx, num_dim)
        
        rows.append({
            "rank": rank_idx + 1,
            "feature_col_in_X_used": col_in_x_used,
            "feature_idx_in_original_block": true_orig_idx,
            "feature_label": label,
            "is_entropy_prob_stat": is_stat,
            "importance_gain": float(imp_gain[order[rank_idx]]),
            "importance_split": float(imp_split[order[rank_idx]]),
        })
    
    df = pd.DataFrame(rows)
    
    # Save corrected CSV
    safe_name = head_name.replace(" ", "_")
    csv_path = os.path.join(output_dir, f"{safe_name}_lgbm_feature_importance_top{topk_actual}_CORRECTED.csv")
    df.to_csv(csv_path, index=False)
    
    # Generate corrected PNG
    fig, ax = plt.subplots(figsize=(12, 9))
    
    # Color bars: orange for entropy/prob stats, blue for hidden-state dims
    colors = ["#e67e22" if r["is_entropy_prob_stat"] else "#3498db" for r in rows[:topk_actual]]
    colors = colors[::-1]  # reverse for horizontal bar chart
    
    ytick_labels = [r["feature_label"] for r in rows[:topk_actual]][::-1]
    values = [r["importance_gain"] for r in rows[:topk_actual]][::-1]
    
    bars = ax.barh(range(topk_actual), values, color=colors)
    ax.set_yticks(range(topk_actual))
    ax.set_yticklabels(ytick_labels, fontsize=8)
    ax.set_xlabel(f"Feature Importance ({importance_type})", fontsize=11)
    ax.set_title(
        f"Feature Importance (gain) — {head_name}\n"
        f"Model: {model_name} | TriviaQA | LGBM-CV\n"
        f"Orange = entropy/prob stat | Blue = hidden-state dimension",
        fontsize=11,
    )
    
    # Add importance values on bars
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_width() + max(values) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.0f}",
            va="center",
            fontsize=7,
        )
    
    plt.tight_layout()
    png_path = os.path.join(output_dir, f"{safe_name}_lgbm_feature_importance_top{topk_actual}_CORRECTED.png")
    plt.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    # Print summary
    n_stat_top10 = sum(1 for r in rows[:10] if r["is_entropy_prob_stat"])
    print(f"  ✓ {head_name}")
    print(f"    Top-10: {n_stat_top10}/10 are entropy/prob stats")
    print(f"    #1: {rows[0]['feature_label']} (gain={rows[0]['importance_gain']:.0f})")
    print(f"    CSV: {csv_path}")
    print(f"    PNG: {png_path}")
    
    return df


def main():
    parser = argparse.ArgumentParser(description="Fix feature importance CSVs and PNGs")
    parser.add_argument("--run_dir", required=True, help="Path to run directory containing model subdirs")
    parser.add_argument("--models", nargs="+", default=["llama_3_8b", "llama_2_7b", "gemma_7b"])
    parser.add_argument("--head_type", default="lgbm", help="Head type (lgbm or rf)")
    parser.add_argument("--mmlu", action="store_true", help="Use MMLU directory structure")
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument("--output_dir", default=None, help="Output directory (default: same as source)")
    args = parser.parse_args()
    
    for model_name in args.models:
        print(f"\n{'='*60}")
        print(f"  Model: {model_name}")
        print(f"{'='*60}")
        
        if args.mmlu:
            base = os.path.join(args.run_dir, model_name, "all", f"P2_with_entropy_{args.head_type}")
        else:
            base = os.path.join(args.run_dir, model_name, "P2_with_entropy", "maintain_all_entropies")
        
        if not os.path.exists(base):
            print(f"  ⚠ Directory not found: {base}")
            continue
        
        out_dir = args.output_dir or os.path.join(base, "corrected_importance")
        os.makedirs(out_dir, exist_ok=True)
        
        # Find all heads that have both .pkl and _selected_features.json
        pkl_files = [f for f in os.listdir(base) if f.endswith(f"_{args.head_type}.pkl")]
        
        for pkl_file in sorted(pkl_files):
            head_name = pkl_file.replace(f"_{args.head_type}.pkl", "")
            sf_file = head_name + "_selected_features.json"
            
            pkl_path = os.path.join(base, pkl_file)
            sf_path = os.path.join(base, sf_file)
            
            if not os.path.exists(sf_path):
                print(f"  ⚠ No selected_features.json for {head_name}, skipping")
                continue
            
            try:
                process_head(pkl_path, sf_path, head_name, model_name, out_dir, args.topk)
            except Exception as e:
                print(f"  ✗ Failed for {head_name}: {e}")
    
    print(f"\n{'='*60}")
    print("Done. Corrected files saved.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()