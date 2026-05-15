#!/usr/bin/env python3
"""
fix_feature_importance.py  

Regenerates CORRECTED feature importance CSVs and PNGs from existing .pkl model
files + _selected_features.json files, with proper handling of concatenated
heads (query-ans-*) where the feature vector contains query hidden, answer
hidden, AND output statistics.

Three-color classification:
  - Blue:   query hidden state dimension
  - Green:  answer hidden state dimension (distinct for concat heads)
  - Orange: output statistic (entropy / prob)

Uses GAIN-based importance (total split gain) from LightGBM's booster_.

Usage:
  python fix_feature_importance.py --run_dir /data/ramit/uq/runs/2026-03-12_triviaqa_lgbm_cv_rouge/triviaqa --dataset triviaqa

python fix_feature_importance.py \
    --run_dir /data/ramit/uq/runs/2026-03-01_coqa_lgbm_cv_rouge/coqa \
    --dataset coqa

python fix_feature_importance.py \
    --run_dir /data/ramit/uq/runs/2026-03-01_wmt_rf_rouge/wmt \
    --dataset wmt

  # For MMLU:
  python fix_feature_importance.py --run_dir /data/ramit/uq/runs/2026-03-06_mmlu_lgbm_rouge/MMLU \
      --mmlu --dataset MMLU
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

def is_supervised_output_stat_head(head_name):
    name_norm = head_name.lower().replace("_", "-").strip()
    return (
        name_norm.startswith("supervised-query-answer-entropy")
        or name_norm.startswith("supervised-query-entropy")
        or name_norm.startswith("supervised-answer-entropy")
    )


def is_pure_output_stat_head(head_name):
    name_norm = head_name.lower().replace("_", "-").strip()

    pure_names = [
        "max entropy", "min entropy", "entropy avg", "entropy std",
        "max prob", "min prob", "prob mean", "prob std",
        "log prob mean", "log prob std",
        "semantic entropy", "ask4conf",
    ]

    return is_supervised_output_stat_head(head_name) or any(x in name_norm for x in pure_names)

STAT_NAMES_10 = [
    "Max Entropy", "Min Entropy", "Entropy Avg", "Entropy Std",
    "Max Prob",    "Min Prob",    "Prob Mean",   "Prob Std",
    "Log Prob Mean", "Log Prob Std",
]

MODEL_DIMS = {
    "llama_3_8b":  4096,
    "llama_2_7b":  4096,
    "gemma_7b":    3072,
    "gemma_2b":    2048,
    "llama_2_13b": 5120,
}

def is_concat_head(head_name):
    """True if head concatenates query AND answer hidden states."""
    name_norm = head_name.lower().replace("_", "-")
    return "query-ans" in name_norm or "queryans" in name_norm

def is_query_only_head(head_name):
    """True if head uses only query hidden states (not answer)."""
    name_norm = head_name.lower().replace("_", "-")
    # 'query-ave', 'query-last-token', 'supervised-query-entropy' etc.
    return (("query" in name_norm and "ans" not in name_norm)
            or name_norm.startswith("supervised-query")
            or name_norm == "supervised-query-entropy")

def is_answer_only_head(head_name):
    """True if head uses only answer hidden states."""
    name_norm = head_name.lower().replace("_", "-")
    # 'answerm-*', 'supervised-answer-entropy'
    return (name_norm.startswith("answerm") or name_norm.startswith("supervised-answer"))

# Feature classification
#def classify_feature(orig_idx, head_name, model_name):
#    """
#    Returns (kind, display_name) where kind is:
#      'query_hidden' | 'answer_hidden' | 'output_stat' | 'unknown'
#    """
#    D = MODEL_DIMS.get(model_name, 4096)

#    if is_concat_head(head_name):
#        # Structure: [query_hidden(D) | answer_hidden(D) | output_stats(10)]
#        if orig_idx < D:
#            return ("query_hidden", f"q_dim_{orig_idx}")
#        elif orig_idx < 2 * D:
#            return ("answer_hidden", f"a_dim_{orig_idx - D}")
#        else:
#            so = orig_idx - 2 * D
#            name = STAT_NAMES_10[so] if so < len(STAT_NAMES_10) else f"stat_{so}"
#            return ("output_stat", name)

    # Single-source head: structure = [hidden(D) | output_stats(10)]
 #   if orig_idx < D:
 #       if is_query_only_head(head_name):
 #           return ("query_hidden", f"q_dim_{orig_idx}")
 #       elif is_answer_only_head(head_name):
 #           return ("answer_hidden", f"a_dim_{orig_idx - 0}")
 #       else:
 #           # Fallback for Max Entropy / Prob Mean etc. (pure GB-S heads)
            # These have a much smaller feature space (just 1 dim typically).
  #          return ("output_stat", f"dim_{orig_idx}")
  #  else:
  #      so = orig_idx - D
  #      name = STAT_NAMES_10[so] if so < len(STAT_NAMES_10) else f"stat_{so}"
  #      return ("output_stat", name)

def classify_feature(orig_idx, head_name, model_name):
    """
    Returns (kind, display_name) where kind is:
      'query_hidden' | 'answer_hidden' | 'output_stat' | 'unknown'
    """
    D = MODEL_DIMS.get(model_name, 4096)
    name_norm = head_name.lower().replace("_", "-").strip()

    
    if is_supervised_output_stat_head(head_name):
        if name_norm.startswith("supervised-query-answer-entropy"):
            # Layout: [query_stats(10), answer_stats(10)]
            if 0 <= orig_idx < 10:
                return ("output_stat", f"query/{STAT_NAMES_10[orig_idx]}")
            elif 10 <= orig_idx < 20:
                return ("output_stat", f"answer/{STAT_NAMES_10[orig_idx - 10]}")
            else:
                return ("output_stat", f"stat_{orig_idx}")

        elif name_norm.startswith("supervised-query-entropy"):
            if 0 <= orig_idx < 10:
                return ("output_stat", f"query/{STAT_NAMES_10[orig_idx]}")
            else:
                return ("output_stat", f"stat_{orig_idx}")

        elif name_norm.startswith("supervised-answer-entropy"):
            if 0 <= orig_idx < 10:
                return ("output_stat", f"answer/{STAT_NAMES_10[orig_idx]}")
            else:
                return ("output_stat", f"stat_{orig_idx}")

    
    if is_pure_output_stat_head(head_name):
        if 0 <= orig_idx < len(STAT_NAMES_10):
            return ("output_stat", STAT_NAMES_10[orig_idx])
        else:
            return ("output_stat", f"stat_{orig_idx}")

    
    if is_concat_head(head_name):
       
        # [query_hidden(D) | answer_hidden(D) | query_stats(10) | answer_stats(10)]
        if orig_idx < D:
            return ("query_hidden", f"q_dim_{orig_idx}")
        elif orig_idx < 2 * D:
            return ("answer_hidden", f"a_dim_{orig_idx - D}")
        else:
            so = orig_idx - 2 * D
            if 0 <= so < 10:
                return ("output_stat", f"query/{STAT_NAMES_10[so]}")
            elif 10 <= so < 20:
                return ("output_stat", f"answer/{STAT_NAMES_10[so - 10]}")
            else:
                return ("output_stat", f"stat_{so}")

    
    if orig_idx < D:
        if is_query_only_head(head_name):
            return ("query_hidden", f"q_dim_{orig_idx}")
        elif is_answer_only_head(head_name):
            return ("answer_hidden", f"a_dim_{orig_idx}")
        else:
            return ("unknown", f"dim_{orig_idx}")
    else:
        so = orig_idx - D
        name = STAT_NAMES_10[so] if 0 <= so < len(STAT_NAMES_10) else f"stat_{so}"
        return ("output_stat", name)


COLOR = {
    "query_hidden":  "#2166AC",  
    "answer_hidden": "#1A9641",  
    "output_stat":   "#E67E22",  
    "unknown":       "#999999",  
}
LABEL = {
    "query_hidden":  "Query hidden state",
    "answer_hidden": "Answer hidden state",
    "output_stat":   "Output statistic",
}


def process_head(model_path, sf_path, head_name, model_name, dataset_name,
                 output_dir, topk=30):
    

    
    with open(sf_path) as f:
        selected_features = json.load(f)

    
    if len(selected_features) < 5:
        print(f"  ⚠ {head_name}: degenerate selected_features (n={len(selected_features)}), skipping")
        return None

    
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    
    if hasattr(model, "booster_"):
        imp_gain  = np.array(model.booster_.feature_importance(importance_type="gain"),  dtype=float)
        imp_split = np.array(model.booster_.feature_importance(importance_type="split"), dtype=float)
        importance_type = "gain"
    elif hasattr(model, "feature_importances_"):
        imp_gain  = np.array(model.feature_importances_, dtype=float)
        imp_split = imp_gain
        importance_type = "impurity"
    else:
        print(f"  ⚠ No feature_importances_ found for {head_name}, skipping")
        return None

    
    order = np.argsort(imp_gain)[::-1]
    topk_actual = min(topk, len(order))

   
    rows = []
    for rank_idx in range(topk_actual):
        col_in_x_used = int(order[rank_idx])
        if col_in_x_used < len(selected_features):
            true_orig_idx = int(selected_features[col_in_x_used])
        else:
            true_orig_idx = -1

        kind, label = classify_feature(true_orig_idx, head_name, model_name)

        rows.append({
            "rank":                          rank_idx + 1,
            "feature_col_in_X_used":         col_in_x_used,
            "feature_idx_in_original_block": true_orig_idx,
            "feature_label":                 label,
            "feature_kind":                  kind,
            "importance_gain":               float(imp_gain[order[rank_idx]]),
            "importance_split":              float(imp_split[order[rank_idx]]),
        })

    df = pd.DataFrame(rows)

    
    safe_name = head_name.replace(" ", "_").replace("/", "_")
    csv_path = os.path.join(output_dir,
                            f"{safe_name}_lgbm_feature_importance_top{topk_actual}_CORRECTED.csv")
    df.to_csv(csv_path, index=False)

    # ── Plot ────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, max(6, 0.28 * topk_actual)))

    
    plot_rows = rows[::-1]
    colors = [COLOR[r["feature_kind"]] for r in plot_rows]
    ytick_labels = [r["feature_label"] for r in plot_rows]
    values = [r["importance_gain"] for r in plot_rows]

    bars = ax.barh(range(topk_actual), values, color=colors,
                   edgecolor="white", linewidth=0.4)
    ax.set_yticks(range(topk_actual))
    ax.set_yticklabels(ytick_labels, fontsize=8)
    ax.set_xlabel(f"Feature importance ({importance_type})", fontsize=11)

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + max(values) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.0f}", va="center", fontsize=7, color="#333")

    
    present_kinds = {r["feature_kind"] for r in rows if r["feature_kind"] in LABEL}
    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLOR[k], label=LABEL[k])
        for k in ["query_hidden", "answer_hidden", "output_stat"]
        if k in present_kinds
    ]
    if legend_handles:
        ax.legend(handles=legend_handles, loc="lower right", fontsize=9,
                  framealpha=0.92, edgecolor="#ccc")

    concat_note = " (CONCAT head)" if is_concat_head(head_name) else ""
    ax.set_title(
        f"Feature Importance (gain) — {head_name}{concat_note}\n"
        f"Model: {model_name}  |  Dataset: {dataset_name}  |  LGBM-CV",
        fontsize=11, pad=10,
    )
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25, linestyle="--", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    png_path = os.path.join(output_dir,
                            f"{safe_name}_lgbm_feature_importance_top{topk_actual}_CORRECTED.png")
    plt.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    
    kinds_top10 = [r["feature_kind"] for r in rows[:10]]
    n_qh = kinds_top10.count("query_hidden")
    n_ah = kinds_top10.count("answer_hidden")
    n_os = kinds_top10.count("output_stat")
    print(f"  ✓ {head_name}{concat_note}")
    print(f"    Top-10: {n_qh} query-hidden | {n_ah} answer-hidden | {n_os} output-stat")
    print(f"    #1: {rows[0]['feature_label']} (gain={rows[0]['importance_gain']:.0f})")

    return df


def main():
    parser = argparse.ArgumentParser(description="Fix feature importance (v2, concat-aware)")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--dataset", default="Unknown",
                        help="Dataset name for plot titles (e.g. triviaqa, coqa, wmt, MMLU)")
    parser.add_argument("--models", nargs="+",
                        default=["llama_3_8b", "llama_2_7b", "gemma_7b"])
    parser.add_argument("--head_type", default="lgbm")
    parser.add_argument("--mmlu", action="store_true",
                        help="Use MMLU directory structure")
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    for model_name in args.models:
        print(f"\n{'='*60}")
        print(f"  Model: {model_name}  |  Dataset: {args.dataset}")
        print(f"{'='*60}")

        if args.mmlu:
            base = os.path.join(args.run_dir, model_name, "all",
                                f"P2_with_entropy_{args.head_type}")
        else:
            base = os.path.join(args.run_dir, model_name,
                                "P2_with_entropy", "maintain_all_entropies")

        if not os.path.exists(base):
            print(f"  ⚠ Directory not found: {base}")
            continue

        out_dir = args.output_dir or os.path.join(base, "corrected_importance_v2")
        os.makedirs(out_dir, exist_ok=True)

        pkl_files = [f for f in os.listdir(base)
                     if f.endswith(f"_{args.head_type}.pkl")]

        for pkl_file in sorted(pkl_files):
            head_name = pkl_file.replace(f"_{args.head_type}.pkl", "")
            sf_file = head_name + "_selected_features.json"

            pkl_path = os.path.join(base, pkl_file)
            sf_path = os.path.join(base, sf_file)

            if not os.path.exists(sf_path):
                print(f"  ⚠ No selected_features.json for {head_name}, skipping")
                continue

            try:
                process_head(pkl_path, sf_path, head_name, model_name,
                             args.dataset, out_dir, args.topk)
            except Exception as e:
                import traceback
                print(f"  ✗ Failed for {head_name}: {e}")
                traceback.print_exc()

    print(f"\n{'='*60}")
    print("Done. Corrected files saved.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
