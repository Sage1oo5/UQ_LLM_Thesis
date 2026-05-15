"""
generate_feature_importance_plots_v3.py



Usage:
  
  python3 generate_feature_importance_plots_v3.py --base_dir /data/ramit/uq/runs --out_dir  /data/ramit/uq/thesis_plots_v3
"""
import argparse, glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

RUNS = {
    "triviaqa": "2026-03-12_triviaqa_lgbm_cv_rouge",
    "coqa":     "2026-03-01_coqa_lgbm_cv_rouge",
    "wmt":      "2026-03-01_wmt_rf_rouge",
}
MODELS    = ["llama_3_8b", "llama_2_7b", "gemma_7b"]
DATASETS  = ["triviaqa", "coqa", "wmt"]
NUM_DIM = {  
    "llama_3_8b": 4096,
    "llama_2_7b": 4096,
    "gemma_7b":   3072,
}
HEAD_FAMILIES = {
    "answerm": [
        "answerm last-token mid layer",
        "answerm last-token last layer",
        "answerm-ave mid layer",
        "answerm-ave last layer",
    ],
    "query-ans": [
        "query-ans-last-token-mid",
        "query-ans-last-token-last",
        "query-ans-ave-mid",
        "query-ans-ave-last",
    ],
    "query": [
        "query last-token mid layer",
        "query last-token last layer",
        "query-ave mid layer",
        "query-ave last layer",
    ],
}

FOCAL_HEAD = "answerm last-token mid layer"
N_OUTPUT_STATS = 10  

def _cal_dir(base_dir, dataset, model):
    return os.path.join(base_dir, RUNS[dataset], dataset, model,
                         "P2_with_entropy", "maintain_all_entropies")

def classify_idx(idx_in_original, family, d):
    
    if family == "answerm":
        
        return "output_stat" if idx_in_original >= d else "hidden_state"
    if family == "query":
        
        return "output_stat" if idx_in_original >= d else "hidden_state"
    if family == "query-ans":
        
        return "output_stat" if idx_in_original >= 2 * d else "hidden_state"
    return "unknown"


def load_corrected_importance(cal_dir, head_name, family, d):
   
    csv_path = os.path.join(cal_dir, f"{head_name}_lgbm_feature_importance_top30.csv")
    json_path = os.path.join(cal_dir, f"{head_name}_selected_features.json")

    if not os.path.exists(csv_path) or not os.path.exists(json_path):
        return None

    df = pd.read_csv(csv_path)
    with open(json_path) as f:
        sel = json.load(f)

    if "feature_col_in_X_used" not in df.columns or "importance" not in df.columns:
        return None

    df = df.copy()
    df["true_original_idx"] = df["feature_col_in_X_used"].apply(
        lambda i: int(sel[int(i)]) if int(i) < len(sel) else -1
    )
    df["kind"] = df["true_original_idx"].apply(
        lambda i: classify_idx(i, family, d)
    )
    return df


def _top10_output_stat_count(df):
    return int((df.head(10)["kind"] == "output_stat").sum())


def _top3_gain_fraction(df):
    total = float(df["importance"].sum())
    if total <= 0:
        return float("nan")
    return float(df.head(3)["importance"].sum() / total)



def fig_fi1_heatmap(args):
    print("\n[F_FI1] Output-stat dominance heatmap")
    print("(top-10 output-stat count, mean over heads in family)")
    results = {}
    for ds in DATASETS:
        for m in MODELS:
            cal = _cal_dir(args.base_dir, ds, m)
            d = NUM_DIM[m]
            for family, heads in HEAD_FAMILIES.items():
                counts = []
                for h in heads:
                    df = load_corrected_importance(cal, h, family, d)
                    if df is not None:
                        counts.append(_top10_output_stat_count(df))
                if counts:
                    results[(ds, m, family)] = float(np.mean(counts))
                    print(f"  {ds:<10} {m:<12} {family:<10} "
                          f"heads={len(counts)}/{len(heads)}  "
                          f"mean_top10_stats={np.mean(counts):.2f}  "
                          f"per_head={counts}")
                else:
                    print(f"  {ds:<10} {m:<12} {family:<10} NO DATA")

    if not results:
        print("  [abort] no importance data")
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2),
                              gridspec_kw={"wspace": 0.32})
    #cmap = LinearSegmentedColormap.from_list("outputstat",
     #                                         ["#f7fbff", "#6baed6", "#08306b"])
    cmap = plt.cm.YlGnBu
    families_order = ["answerm", "query-ans", "query"]
    family_title = {
        "answerm":   "answerm-*\n(answer hidden + stats)",
        "query-ans": "query-ans-*\n(query + answer + stats)",
        "query":     "query-*\n(query hidden + stats)",
    }
    model_short = {"llama_3_8b": "L3-8B", "llama_2_7b": "L2-7B", "gemma_7b": "G-7B"}

    for ax, family in zip(axes, families_order):
        matrix = np.full((len(DATASETS), len(MODELS)), np.nan)
        for i, ds in enumerate(DATASETS):
            for j, m in enumerate(MODELS):
                if (ds, m, family) in results:
                    matrix[i, j] = results[(ds, m, family)]
        im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=10, aspect="auto")
        for i in range(len(DATASETS)):
            for j in range(len(MODELS)):
                v = matrix[i, j]
                if np.isnan(v):
                    ax.text(j, i, "—", ha="center", va="center",
                             fontsize=10, color="#888")
                else:
                    color = "white" if v > 5 else "black"
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                             fontsize=10, color=color, fontweight="bold")
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([model_short[m] for m in MODELS], fontsize=9)
        ax.set_yticks(range(len(DATASETS)))
        if ax is axes[0]:
            ax.set_yticklabels([d.upper() for d in DATASETS], fontsize=9)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.set_title(family_title[family], fontsize=10)
        ax.set_xticks(np.arange(len(MODELS)) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(DATASETS)) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", length=0)
    cbar = fig.colorbar(im, ax=axes, orientation="vertical",
                         fraction=0.035, pad=0.02, aspect=20)
    cbar.set_label("Output-stat features in top-10 (mean of 4 heads)",
                    fontsize=9)
    fig.suptitle("Output-statistic dominance by (dataset, model, head family)",
                 fontsize=11, fontweight="bold", y=1.03)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"F_FI1_output_stat_heatmap.{ext}"),
                     dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: F_FI1_output_stat_heatmap.{{pdf,png}}")




def fig_fi2_concentration(args):
    print(f"\n[F_FI2] Top-3 gain concentration for {FOCAL_HEAD}")
    frac_data = {}
    for ds in DATASETS:
        for m in MODELS:
            cal = _cal_dir(args.base_dir, ds, m)
            d = NUM_DIM[m]
            df = load_corrected_importance(cal, FOCAL_HEAD, "answerm", d)
            if df is not None:
                frac = _top3_gain_fraction(df)
                frac_data[(ds, m)] = frac
                print(f"  {ds:<10} {m:<12}  top-3 fraction = {frac:.3f}")
            else:
                print(f"  {ds:<10} {m:<12}  NO DATA")

    if not frac_data:
        print("  [abort] no concentration data")
        return

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(DATASETS))
    width = 0.26
    colors = {"llama_3_8b": "#1F78B4",
              "llama_2_7b": "#33A02C",
              "gemma_7b":   "#E31A1C"}

    for i, m in enumerate(MODELS):
        ys = [frac_data.get((ds, m), np.nan) for ds in DATASETS]
        ax.bar(x + (i - 1) * width, ys, width,
                label=m.replace("_", "-"),
                color=colors[m], alpha=0.85,
                edgecolor="white", linewidth=0.6)
        for xi, y in zip(x + (i - 1) * width, ys):
            if not np.isnan(y):
                ax.text(xi, y + 0.015, f"{y:.2f}",
                         ha="center", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([d.upper() for d in DATASETS], fontsize=10)
    ax.set_ylabel("Top-3 fraction of total gain (top-30)", fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.set_title(
        f"Concentration of top-3 features' gain  —  {FOCAL_HEAD}",
        fontsize=10,
    )
    ax.legend(loc="upper left", framealpha=0.92, fontsize=9)
    ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"F_FI2_concentration.{ext}"),
                     dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: F_FI2_concentration.{{pdf,png}}")




STAT_NAMES = ["Max Entropy", "Min Entropy", "Entropy Avg", "Entropy Std",
              "Max Prob", "Min Prob", "Prob Mean", "Prob Std",
              "Log Prob Mean", "Log Prob Std"]

def stat_index_to_name(orig_idx, d, family):
    """For an output-stat feature at original index orig_idx, return its name."""
    if family in ("answerm", "query"):
        offset = orig_idx - d
        if 0 <= offset < N_OUTPUT_STATS:
            return STAT_NAMES[offset]
    elif family == "query-ans":
        offset = orig_idx - 2 * d
        if 0 <= offset < N_OUTPUT_STATS:
            return f"query/{STAT_NAMES[offset]}"
        elif N_OUTPUT_STATS <= offset < 2 * N_OUTPUT_STATS:
            return f"answer/{STAT_NAMES[offset - N_OUTPUT_STATS]}"
    return None

def report_top1_features(args):
    print("\n[Top-1] Highest-gain feature per (dataset, model) for the focal head")
    print(f"head = {FOCAL_HEAD}")
    print(f"{'dataset':<10} {'model':<12} {'top1_orig_idx':>13} {'top1_kind':<12} {'top1_name':<25}")
    rows = []
    for ds in DATASETS:
        for m in MODELS:
            cal = _cal_dir(args.base_dir, ds, m)
            d = NUM_DIM[m]
            df = load_corrected_importance(cal, FOCAL_HEAD, "answerm", d)
            if df is None or len(df) == 0:
                print(f"  {ds:<10} {m:<12}  NO DATA")
                continue
            top1 = df.iloc[0]
            orig = int(top1["true_original_idx"])
            kind = top1["kind"]
            name = stat_index_to_name(orig, d, "answerm") if kind == "output_stat" else f"hidden_dim_{orig}"
            print(f"  {ds:<10} {m:<12} {orig:>13} {kind:<12} {name:<25}")
            rows.append({"dataset": ds, "model": m, "top1_idx": orig,
                          "top1_kind": kind, "top1_name": name})
    df_out = pd.DataFrame(rows)
    out_csv = os.path.join(args.out_dir, "top1_features_per_combo.csv")
    df_out.to_csv(out_csv, index=False)
    print(f"  saved: {out_csv}")




def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_dir", default="/data/ramit/uq/runs")
    p.add_argument("--out_dir",  default="/data/ramit/uq/thesis_plots")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"base_dir: {args.base_dir}")
    print(f"out_dir:  {args.out_dir}")

    fig_fi1_heatmap(args)
    fig_fi2_concentration(args)
    report_top1_features(args)

if __name__ == "__main__":
    main()