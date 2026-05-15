"""
generate_thesis_plots_v2.py


Inputs (relative to --base_dir):
  For each (dataset, model) combination:
    {run}/{dataset}/{model}/P2_with_entropy/maintain_all_entropies/
      p2_results_lgbm.csv                        — per-head AUROC
      CIs_MAPIE_<lasthead>_lgbm.csv              — per-sample CQR intervals
      HistBinning_calibration_results_lgbm.csv   — per-head ECE before/after
      rag_uncertainty_shift_<head>.csv           — per-sample Δ_score (RAG only)
      baseline_<head>_lgbm_predictions.csv       — per-sample calibrated probs

  For MMLU:
    {run}/MMLU/{model}/all/P2_with_entropy_lgbm/
      p2_lgbm_result.csv
      HistBinning_calibration_lgbm_results.csv
      baseline_<head>_lgbm_predictions.csv

Figures produced (all from real data):
  F1_per_head_ranking.{pdf,png}     — one model/dataset, all heads ranked by AUROC
  F_CI_widths.{pdf,png}             — 9 panels, correct vs incorrect interval widths
  F_MMLU_bimodal.{pdf,png}          — Gemma-7B MMLU regressor score histogram +
                                      reliability diagram
  F_RAG_shift.{pdf,png}             — Δ_score by outcome category, 3 models

Usage:

BASE_DIR=/path/to/runs
OUT_DIR=/path/to/thesis_plots

python3 generate_thesis_plots.py \
  --base_dir "$BASE_DIR" \
  --out_dir "$OUT_DIR"
  
  cd /data/ramit/uq/my_uq_repo
  python3 generate_thesis_plots.py --base_dir /data/ramit/uq/runs --out_dir  /data/ramit/uq/thesis_plots

  # Generate one figure only:
  python3 generate_thesis_plots_v2.py --fig F1 --base_dir ... --out_dir ...

"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd




RUNS = {
    "triviaqa": "2026-03-12_triviaqa_lgbm_cv_rouge",
    "coqa":     "2026-03-01_coqa_lgbm_cv_rouge",
    "wmt":      "2026-03-01_wmt_rf_rouge",
    "mmlu":     "2026-03-06_mmlu_lgbm_rouge",
}

MODELS = ["llama_3_8b", "llama_2_7b", "gemma_7b"]
MODEL_LABEL = {
    "llama_3_8b": "LLaMA-3-8B",
    "llama_2_7b": "LLaMA-2-7B",
    "gemma_7b":   "Gemma-7B",
}
MODEL_COLOR = {
    "llama_3_8b": "#1F78B4",
    "llama_2_7b": "#33A02C",
    "gemma_7b":   "#E31A1C",
}

# Colours
C_CORRECT   = "#1F78B4"
C_INCORRECT = "#E31A1C"
C_CI_FILL   = "#3498db"
C_THRESH    = "#e67e22"

RAG_HEAD = "answerm_last-token_mid_layer"


def _cal_dir(base_dir, dataset, model):
    """Path to the per-(dataset, model) calibration output directory."""
    if dataset == "mmlu":
        return os.path.join(base_dir, RUNS["mmlu"],
                            "MMLU", model, "all", "P2_with_entropy_lgbm")
    return os.path.join(base_dir, RUNS[dataset],
                        dataset, model,
                        "P2_with_entropy", "maintain_all_entropies")


def _read_csv_or_none(path):
    if not os.path.exists(path):
        print(f"  [missing] {path}")
        return None
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"  [read fail] {path}: {e}")
        return None


def _save(fig, out_dir, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {name}.{{pdf,png}}")




def fig_per_head_ranking(args):
   
    print("\n[F1] Per-head AUROC ranking")
    path = os.path.join(_cal_dir(args.base_dir, args.f1_dataset, args.f1_model),
                        "p2_results_lgbm.csv")
    df = _read_csv_or_none(path)
    if df is None:
        return

    # Resolve head-name column
    name_col = "name" if "name" in df.columns else ("model" if "model" in df.columns else None)
    if name_col is None:
        print(f"  [abort] no name/model column in {path}")
        return
    if "auc" not in df.columns:
        print(f"  [abort] no 'auc' column in {path}")
        return

    df = df.sort_values("auc", ascending=True).reset_index(drop=True)

    def classify(head_name):
        s = str(head_name).lower()
        if any(k in s for k in ["answerm", "query-ans", "query-ave", "query-last-token"]):
            # These are WB-S if they're not prefixed with "supervised-" or just a single scalar
            return "WB-S"
        return "GB-S"

    df["family"] = df[name_col].apply(classify)
    colors = df["family"].map({"WB-S": "#1F78B4", "GB-S": "#FDBF6F"}).values

    fig, ax = plt.subplots(figsize=(10, max(6, 0.28 * len(df))))
    y = np.arange(len(df))
    ax.barh(y, df["auc"], color=colors, edgecolor="white", linewidth=0.4)
    for yi, v in zip(y, df["auc"]):
        ax.text(v + 0.003, yi, f"{v:.3f}", va="center", fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels(df[name_col], fontsize=8)
    ax.set_xlim(max(0.40, df["auc"].min() - 0.03), min(1.0, df["auc"].max() + 0.04))
    ax.axvline(0.5, color="#999", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.set_xlabel("AUROC at $t = 0.3$", fontsize=10)
    ax.set_title(
        f"Per-head AUROC ranking — {MODEL_LABEL[args.f1_model]} on {args.f1_dataset.upper()}\n"
        f"{len(df)} heads ranked ascending",
        fontsize=10.5,
    )
    ax.grid(axis="x", alpha=0.25, linestyle="--", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Medians
    wb_med = df.loc[df["family"] == "WB-S", "auc"].median()
    gb_med = df.loc[df["family"] == "GB-S", "auc"].median()
    ax.axvline(wb_med, color="#1F78B4", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axvline(gb_med, color="#FDBF6F", linestyle="--", linewidth=1.0, alpha=0.7)

    legend_handles = [
        Patch(facecolor="#1F78B4", label=f"WB-S heads (median {wb_med:.3f})"),
        Patch(facecolor="#FDBF6F", label=f"GB-S heads (median {gb_med:.3f})"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", framealpha=0.95)

    plt.tight_layout()
    _save(fig, args.out_dir, "F1_per_head_ranking")




def _load_mapie_for(base_dir, dataset, model, head_filter=None):
    
    cal = _cal_dir(base_dir, dataset, model)
   
    candidates = glob.glob(os.path.join(cal, "CIs_MAPIE_*_lgbm.csv"))
    if not candidates:
        candidates = glob.glob(os.path.join(cal, "CIs_*_lgbm_MAPIE_mmlu.csv"))
    if not candidates:
        print(f"  [CI] no MAPIE file in {cal}")
        return None
    path = max(candidates, key=lambda p: os.path.getsize(p))
    df = _read_csv_or_none(path)
    if df is None:
        return None

    name_col = "name" if "name" in df.columns else ("rf_name" if "rf_name" in df.columns else None)
    if head_filter and name_col:
        sub = df[df[name_col].astype(str).str.contains(head_filter, case=False, na=False)]
        if len(sub) > 0:
            df = sub

    if "y_bin" not in df.columns or "ci_width_mapie" not in df.columns:
        print(f"  [CI] missing columns in {path} (need y_bin, ci_width_mapie)")
        return None

    pos_w = df.loc[df["y_bin"] == 1, "ci_width_mapie"]
    neg_w = df.loc[df["y_bin"] == 0, "ci_width_mapie"]
    n = len(df)
    if len(pos_w) < 5 or len(neg_w) < 5:
        print(f"  [CI] too few samples in one class for {dataset}/{model}")
        return None

    if all(c in df.columns for c in ["y_true_cont", "ci_lower_mapie", "ci_upper_mapie"]):
        covered = ((df["y_true_cont"] >= df["ci_lower_mapie"]) &
                   (df["y_true_cont"] <= df["ci_upper_mapie"]))
        coverage = float(covered.mean())
    else:
        coverage = float("nan")

    return {
        "w_plus":   float(pos_w.mean()),
        "w_minus":  float(neg_w.mean()),
        "n_pos":    int(len(pos_w)),
        "n_neg":    int(len(neg_w)),
        "coverage": coverage,
        "source":   path,
    }


def fig_ci_widths(args):
    """9 panels (3 datasets × 3 models), each showing w+, w- bars + ratio."""
    print("\n[F_CI] CQR interval widths per class")
    datasets = ["triviaqa", "coqa", "wmt"]
    data = {}
    for ds in datasets:
        for m in MODELS:
            stats = _load_mapie_for(args.base_dir, ds, m,
                                     head_filter="answerm last-token mid layer")
            if stats:
                data[(ds, m)] = stats
                print(f"  {ds:<10} {m:<12}  "
                      f"w+={stats['w_plus']:.3f}  w-={stats['w_minus']:.3f}  "
                      f"ratio={stats['w_minus']/stats['w_plus']:.2f}×  "
                      f"cov={stats['coverage']:.3f}  (n={stats['n_pos']+stats['n_neg']})")

    if not data:
        print("  [abort] no CQR data loaded")
        return

    fig, axes = plt.subplots(3, 3, figsize=(11, 8), sharey=True)
    fig.suptitle(
        "Mean 95% CQR interval widths: correct vs incorrect samples\n"
        "(head: answerm-last-token-mid-layer)",
        fontsize=11, fontweight="bold", y=1.00,
    )

    for i, ds in enumerate(datasets):
        for j, m in enumerate(MODELS):
            ax = axes[i, j]
            if (ds, m) not in data:
                ax.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax.transAxes, color="#999")
                ax.set_xticks([])
                ax.set_yticks([])
                continue

            s = data[(ds, m)]
            bars = ax.bar([0, 1], [s["w_plus"], s["w_minus"]],
                          color=[C_CORRECT, C_INCORRECT], alpha=0.82,
                          edgecolor="white", linewidth=0.5, width=0.55)
            for x, v in zip([0, 1], [s["w_plus"], s["w_minus"]]):
                ax.text(x, v + 0.02, f"{v:.3f}", ha="center",
                        fontsize=9, fontweight="bold")

            ax.set_xticks([0, 1])
            ax.set_xticklabels(["correct", "incorrect"], fontsize=9)
            ax.set_ylim(0, 1.15)

            ratio = s["w_minus"] / s["w_plus"]
            rcol = "#2E8B57" if ratio > 1.05 else ("#888" if abs(ratio - 1) < 0.05 else "#C8242E")
            ax.set_title(
                f"{ds.upper()} / {MODEL_LABEL[m]}\n"
                f"cov={s['coverage']*100:.1f}%  ratio={ratio:.2f}×",
                fontsize=9.5, color=rcol,
            )
            ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if j == 0:
                ax.set_ylabel("CI width")

    plt.tight_layout()
    _save(fig, args.out_dir, "F_CI_widths")




def fig_mmlu_bimodal(args):
    
    print("\n[F_MMLU] Gemma-7B / MMLU regressor score distribution")
    cal = _cal_dir(args.base_dir, "mmlu", "gemma_7b")


    candidates = [
        os.path.join(cal, "baseline_answerm-last-layer_lgbm_predictions.csv"),
        os.path.join(cal, "baseline_answerm_last-layer_lgbm_predictions.csv"),
        os.path.join(cal, "baseline_answerm-last_layer_lgbm_predictions.csv"),
    ]
    candidates += glob.glob(os.path.join(cal, "baseline_*.csv"))

    path = None
    for c in candidates:
        if os.path.exists(c):
            path = c
            break
    if path is None:
        print(f"  [abort] no baseline_*_lgbm_predictions.csv in {cal}")
        return

    print(f"  reading: {path}")
    df = _read_csv_or_none(path)
    if df is None:
        return

    if "rf_pred" not in df.columns:
        print(f"  [abort] no rf_pred column in {path}")
        return
    if "y_true_bin" not in df.columns:
        print(f"  [abort] no y_true_bin column in {path}")
        return

    raw   = df["rf_pred"].values
    ybin  = df["y_true_bin"].values
    n     = len(df)
    print(f"  n={n}  raw mean={raw.mean():.3f}  raw std={raw.std():.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    n_bins = 20
    bin_edges = np.linspace(raw.min(), raw.max(), n_bins + 1)
    counts, _, patches = ax1.hist(raw, bins=bin_edges, color=C_INCORRECT,
                                   alpha=0.7, edgecolor="white")
    sparse_threshold = 0.02 * n
    for i, count in enumerate(counts):
        if count < sparse_threshold and count > 0:
            patches[i].set_facecolor("#F79898")
            patches[i].set_hatch("////")

    ax1.set_xlabel("Raw regressor score")
    ax1.set_ylabel("Sample count")
    ax1.set_title(
        f"Gemma-7B / MMLU raw regressor scores  (n = {n})\n"
        f"Hatched bins hold <2% of samples",
        fontsize=10,
    )
    ax1.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)


    def reliability(pred, y, n_bins=20, edges=None):
        if edges is None:
            edges = np.linspace(pred.min(), pred.max(), n_bins + 1)
            edges[-1] += 1e-9  # include upper bound
        idx = np.digitize(pred, edges) - 1
        idx = np.clip(idx, 0, n_bins - 1)
        mids, accs, sizes = [], [], []
        for b in range(n_bins):
            sel = idx == b
            if sel.sum() == 0:
                continue
            mids.append(pred[sel].mean())
            accs.append(y[sel].mean())
            sizes.append(sel.sum())
        return np.array(mids), np.array(accs), np.array(sizes)

    raw_mids, raw_accs, raw_sizes = reliability(raw, ybin)

    ax2.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=0.8, label="perfect calibration")
    ax2.scatter(raw_mids, raw_accs, s=raw_sizes / 3, color=C_CORRECT, alpha=0.6,
                label="raw regressor score", edgecolor="white")

    if "calibrated_prob" in df.columns:
        cal_scores = df["calibrated_prob"].values
        cal_mids, cal_accs, cal_sizes = reliability(cal_scores, ybin)
        ax2.scatter(cal_mids, cal_accs, s=cal_sizes / 3, color=C_INCORRECT, alpha=0.6,
                    marker="s", label="after histogram binning", edgecolor="white")

    ax2.set_xlabel("Predicted probability")
    ax2.set_ylabel("Empirical accuracy")
    ax2.set_title("Reliability diagram\n(marker area ∝ bin population)", fontsize=10)
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.02)
    ax2.legend(loc="upper left", framealpha=0.92, fontsize=9)
    ax2.grid(alpha=0.25, linestyle="--", linewidth=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    _save(fig, args.out_dir, "F_MMLU_bimodal")




def fig_rag_shift(args):
    """3 panels (one per model), Δ_score per outcome category."""
    print("\n[F_RAG] Δ_score by outcome category")
    run_dir = RUNS["triviaqa"]
    outcomes = ["fixed", "stayed_correct", "stayed_wrong", "broken"]
    outcome_colors = {
        "fixed":          "#2E8B57",
        "stayed_correct": "#1F78B4",
        "stayed_wrong":   "#888888",
        "broken":         "#C8242E",
    }

    per_model = {}
    for m in MODELS:
        cal = _cal_dir(args.base_dir, "triviaqa", m)
        path = os.path.join(cal, f"rag_uncertainty_shift_{RAG_HEAD}.csv")
        df = _read_csv_or_none(path)
        if df is None:
            continue
        if "change" not in df.columns or "rf_score_delta" not in df.columns:
            print(f"  [skip] {m}: missing change / rf_score_delta columns")
            continue
        stats = {}
        for cat in outcomes:
            sub = df[df["change"] == cat]
            if len(sub) == 0:
                continue
            stats[cat] = {
                "mean":  float(sub["rf_score_delta"].mean()),
                "std":   float(sub["rf_score_delta"].std()),
                "n":     int(len(sub)),
                "deltas": sub["rf_score_delta"].values,
            }
            print(f"  {m:<12}  {cat:<16}  mean={stats[cat]['mean']:+.3f}  n={stats[cat]['n']}")
        per_model[m] = stats

    if not per_model:
        print("  [abort] no RAG shift data found")
        return

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    fig.suptitle(
        "LGBM regressor score change after RAG, by outcome category\n"
        r"$\Delta_{\mathrm{score}} = \hat{y}_{\mathrm{RAG}} - \hat{y}_{\mathrm{base}}$",
        fontsize=11, fontweight="bold", y=1.01,
    )

    for ax, m in zip(axes, MODELS):
        if m not in per_model:
            ax.text(0.5, 0.5, "no data", ha="center", va="center",
                    transform=ax.transAxes, color="#999")
            continue
        stats = per_model[m]
        x = np.arange(len(outcomes))
        means = [stats.get(c, {}).get("mean", np.nan) for c in outcomes]
        ns    = [stats.get(c, {}).get("n", 0) for c in outcomes]

        # Jittered scatter first (under the bars)
        for xi, cat in zip(x, outcomes):
            if cat not in stats:
                continue
            d = stats[cat]["deltas"]
            if len(d) == 0:
                continue
            jitter = np.random.RandomState(42).uniform(-0.18, 0.18, size=len(d))
            ax.scatter(xi + jitter, np.clip(d, -0.5, 0.5), s=4, alpha=0.15,
                       color=outcome_colors[cat], zorder=2)

        # Bars
        bars = ax.bar(x, means, color=[outcome_colors[c] for c in outcomes],
                      edgecolor="white", linewidth=0.7, alpha=0.82, zorder=3)
        for bi, v, n in zip(bars, means, ns):
            if np.isnan(v) or n == 0:
                continue
            ax.text(bi.get_x() + bi.get_width() / 2,
                    v + (0.012 if v >= 0 else -0.025),
                    f"{v:+.3f}\n(n={n})", ha="center", fontsize=8.5,
                    fontweight="bold")

        ax.axhline(0, color="#333", linewidth=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("_", "\n") for c in outcomes], fontsize=9)
        ax.set_title(MODEL_LABEL[m], fontsize=10)
        ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ax is axes[0]:
            ax.set_ylabel(r"$\Delta_{\mathrm{score}}$")

    plt.tight_layout()
    _save(fig, args.out_dir, "F_RAG_shift")




def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_dir", default="/data/ramit/uq/runs")
    p.add_argument("--out_dir",  default="/data/ramit/uq/thesis_plots")
    p.add_argument("--fig", default="all",
                   choices=["all", "F1", "F_CI", "F_MMLU", "F_RAG"])
    p.add_argument("--f1_model", default="llama_3_8b",
                   help="Model for the per-head ranking figure")
    p.add_argument("--f1_dataset", default="triviaqa",
                   help="Dataset for the per-head ranking figure")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"\nbase_dir : {args.base_dir}")
    print(f"out_dir  : {args.out_dir}")
    print(f"figures  : {args.fig}")

    if args.fig in ("all", "F1"):
        fig_per_head_ranking(args)
    if args.fig in ("all", "F_CI"):
        fig_ci_widths(args)
    if args.fig in ("all", "F_MMLU"):
        fig_mmlu_bimodal(args)
    if args.fig in ("all", "F_RAG"):
        fig_rag_shift(args)

    print(f"\nDone. Outputs in {args.out_dir}")


if __name__ == "__main__":
    main()