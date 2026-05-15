#!/usr/bin/env python3
"""
generate_missing_thesis_plots.py

Produces three figures 

  
      Threshold-sensitivity plot for TriviaQA and CoQA.

  
      TriviaQA AUROC versus positive-class rate across correctness thresholds.

  
      Gemma-7B/MMLU sparse-bin diagnostic using SAVED calibration outputs only.



Expected paths:

  Free-form:
      {base_dir}/{run}/{dataset}/{model}/P2_with_entropy/maintain_all_entropies/

  MMLU:
      {base_dir}/2026-03-06_mmlu_lgbm_rouge/MMLU/{model}/all/P2_with_entropy_lgbm/

Usage:
  python generate_missing_thesis_plots.py --base_dir /data/ramit/uq/runs --out_dir  /data/ramit/uq/thesis_plots_test

Optional:
  python generate_missing_thesis_plots.py \
      --base_dir /data/ramit/uq/runs \
      --out_dir  /data/ramit/uq/thesis_plots \
      --mmlu_model gemma_7b \
      --mmlu_head "answerm last-token mid layer"

Skip selected plots:
  python generate_missing_thesis_plots.py \
      --base_dir /data/ramit/uq/runs \
      --out_dir  /data/ramit/uq/thesis_plots \
      --skip TS1,TS2
"""

import argparse
import glob
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")



plt.rcParams.update({
    "font.family":         "serif",
    "font.serif":          ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "font.size":           10,
    "axes.titlesize":      11,
    "axes.titleweight":    "bold",
    "axes.labelsize":      10,
    "xtick.labelsize":     9,
    "ytick.labelsize":     9,
    "legend.fontsize":     9,
    "figure.dpi":          150,
    "axes.linewidth":      0.8,
    "axes.spines.top":     False,
    "axes.spines.right":   False,
    "axes.grid":           True,
    "grid.alpha":          0.25,
    "grid.linestyle":      "--",
    "grid.linewidth":      0.5,
    "savefig.bbox":        "tight",
    "savefig.dpi":         300,
    "savefig.pad_inches":  0.05,
})



C = {
    "llama3":    "#1F78B4",
    "llama2":    "#33A02C",
    "gemma":     "#E31A1C",
    "before":    "#D7191C",
    "after":     "#1A9641",
    "sparse":    "#888888",
}

MODEL_KEYS = ["llama_3_8b", "llama_2_7b", "gemma_7b"]

MODEL_NAMES = {
    "llama_3_8b": "LLaMA-3-8B",
    "llama_2_7b": "LLaMA-2-7B",
    "gemma_7b":   "Gemma-7B",
}

MODEL_COLS = {
    "llama_3_8b": C["llama3"],
    "llama_2_7b": C["llama2"],
    "gemma_7b":   C["gemma"],
}

RUNS = {
    "triviaqa": "2026-03-12_triviaqa_lgbm_cv_rouge",
    "coqa":     "2026-03-01_coqa_lgbm_cv_rouge",
    "mmlu":     "2026-03-06_mmlu_lgbm_rouge",
}



def save(fig, out_dir, name):
    
    os.makedirs(out_dir, exist_ok=True)
    for ext in ["pdf", "png"]:
        path = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(path)
    print(f"  ✓ Saved {name}.pdf / {name}.png")
    plt.close(fig)


def sweep_path(base_dir, ds, model):
    return os.path.join(
        base_dir,
        RUNS[ds],
        ds,
        model,
        "P2_with_entropy",
        "maintain_all_entropies",
        "scores_label_sweep_lgbm.csv",
    )


def mmlu_dir(base_dir, model):
    
    return os.path.join(
        base_dir,
        RUNS["mmlu"],
        "MMLU",
        model,
        "all",
        "P2_with_entropy_lgbm",
    )


def find_col(df, candidates, contains=None, required=True):
   
    cols = list(df.columns)
    lower_map = {c.lower(): c for c in cols}

    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]

    if contains is not None:
        for c in cols:
            lc = c.lower()
            if all(s.lower() in lc for s in contains):
                return c

    if required:
        raise ValueError(
            f"Could not find required column. "
            f"Candidates={candidates}, contains={contains}, available={cols}"
        )

    return None


def slug_head_name(name):
    
    return str(name).replace(" ", "_")



def fig_ts1(base_dir, out_dir):
    """
    Two-panel threshold-sensitivity plot.

    For each dataset and model, this reads scores_label_sweep_lgbm.csv and
    plots the best-head AUROC at each correctness threshold.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

    for ax, ds, ds_label in zip(
        axes,
        ["triviaqa", "coqa"],
        ["TriviaQA", "CoQA"],
    ):
        ax.axvspan(0.2, 0.4, alpha=0.08, color="#888")

        for model in MODEL_KEYS:
            p = sweep_path(base_dir, ds, model)

            if not os.path.exists(p):
                print(f"  ✗ Missing sweep file: {p}")
                continue

            df = pd.read_csv(p)

            if "label_threshold" not in df.columns:
                raise ValueError(f"{p} has no label_threshold column: {list(df.columns)}")

            if "auc_roc" not in df.columns:
                raise ValueError(f"{p} has no auc_roc column: {list(df.columns)}")

            best = df.groupby("label_threshold")["auc_roc"].max()
            ts = sorted([float(t) for t in best.index if 0.05 <= float(t) <= 0.55])
            vals = [float(best.loc[t]) for t in ts]

            ax.plot(
                ts,
                vals,
                color=MODEL_COLS[model],
                lw=2,
                marker="o",
                markersize=5,
                label=MODEL_NAMES[model],
            )

            # Mark t = 0.3 robustly.
            idx_03 = [t for t in best.index if np.isclose(float(t), 0.3, atol=1e-3)]
            if idx_03:
                t03 = idx_03[0]
                ax.scatter(
                    [0.3],
                    [float(best.loc[t03])],
                    color=MODEL_COLS[model],
                    s=80,
                    zorder=5,
                    edgecolors="white",
                    linewidths=1.2,
                )

        ax.axvline(0.3, color="#666", ls=":", lw=0.9, alpha=0.7)
        ax.set_xlim(0.05, 0.55)
        ax.set_ylim(0.70, 0.93)
        ax.set_xlabel(r"Correctness threshold $t$")
        ax.set_title(ds_label)

        if ax is axes[0]:
            ax.set_ylabel("AUROC (best head)")
            ax.legend(loc="lower right", fontsize=9, framealpha=0.92)

    axes[0].text(
        0.3,
        0.715,
        "reference region\n[0.2, 0.4]",
        ha="center",
        fontsize=8,
        color="#555",
        style="italic",
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor="white",
            alpha=0.85,
            edgecolor="#bbb",
            linewidth=0.6,
        ),
    )

    fig.suptitle(
        "Best-head AUROC as a function of the correctness threshold $t$\n"
        "Threshold sensitivity for TriviaQA and CoQA.",
        fontsize=11,
        fontweight="bold",
        y=1.02,
    )

    plt.tight_layout()
    save(fig, out_dir, "F_TS1_threshold_auroc")



def fig_ts2(base_dir, out_dir):
    """
    Scatter plot of best-head AUROC versus positive-class rate for TriviaQA.

    Each point corresponds to one threshold t for one model.
    """
    fig, ax = plt.subplots(figsize=(7.5, 5))

    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5]
    all_aurocs = []

    for model in MODEL_KEYS:
        p = sweep_path(base_dir, "triviaqa", model)

        if not os.path.exists(p):
            print(f"  ✗ Missing sweep file: {p}")
            continue

        df = pd.read_csv(p)

        if "label_threshold" not in df.columns or "auc_roc" not in df.columns:
            raise ValueError(f"{p} missing required columns: {list(df.columns)}")

        pos_col = None
        for c in ["pos_rate", "positive_rate", "positive_class_rate"]:
            if c in df.columns:
                pos_col = c
                break

        if pos_col is None:
            raise ValueError(f"No positive-rate column found in {p}. Columns: {list(df.columns)}")

        xs, ys = [], []

        for t in thresholds:
            sub = df[np.isclose(df["label_threshold"].astype(float), t, atol=1e-3)]
            if len(sub) == 0:
                continue

            best_idx = sub["auc_roc"].idxmax()
            auroc = float(sub.loc[best_idx, "auc_roc"])
            posrate = float(sub.loc[best_idx, pos_col])

            xs.append(posrate)
            ys.append(auroc)
            all_aurocs.append(auroc)

            if np.isclose(t, 0.3, atol=1e-3):
                ax.scatter(
                    [posrate],
                    [auroc],
                    s=200,
                    color=MODEL_COLS[model],
                    edgecolors="white",
                    linewidths=1.5,
                    zorder=6,
                    marker="o",
                )
                ax.annotate(
                    r"$t=0.3$",
                    xy=(posrate, auroc),
                    xytext=(0, -16),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                    color=MODEL_COLS[model],
                    fontweight="bold",
                )
            else:
                ax.scatter(
                    [posrate],
                    [auroc],
                    s=60,
                    color=MODEL_COLS[model],
                    edgecolors="white",
                    linewidths=0.8,
                    zorder=5,
                    alpha=0.6,
                    marker="o",
                )

        if xs:
            order = np.argsort(xs)
            xs_o = [xs[i] for i in order]
            ys_o = [ys[i] for i in order]
            ax.plot(xs_o, ys_o, color=MODEL_COLS[model], lw=1.0, alpha=0.4, zorder=4)

    if all_aurocs:
        lo, hi = min(all_aurocs), max(all_aurocs)
        ax.axhspan(lo, hi, alpha=0.05, color="#888", zorder=1)
        ax.text(
            0.97,
            (lo + hi) / 2,
            f"AUROC band:\n[{lo:.3f}, {hi:.3f}]\nwidth = {hi - lo:.3f}",
            ha="right",
            va="center",
            fontsize=8,
            color="#555",
            style="italic",
            transform=ax.get_yaxis_transform(),
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="white",
                alpha=0.85,
                edgecolor="#bbb",
                linewidth=0.6,
            ),
        )

    ax.set_xlim(0.35, 0.92)
    ax.set_ylim(0.86, 0.93)
    ax.set_xlabel(r"Positive rate: fraction of samples with $y \geq t$")
    ax.set_ylabel("AUROC (best head)")
    ax.set_title(
        "TriviaQA AUROC versus positive-class rate\n"
        "Each point corresponds to one correctness threshold.",
        fontsize=11,
        fontweight="bold",
    )

    legend_elems = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=C["llama3"], markersize=9, label="LLaMA-3-8B"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=C["llama2"], markersize=9, label="LLaMA-2-7B"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=C["gemma"], markersize=9, label="Gemma-7B"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor="#666", markersize=12, label=r"$t=0.3$"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor="#aaa", markersize=6, label=r"other $t$"),
    ]

    ax.legend(handles=legend_elems, loc="lower left", fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    save(fig, out_dir, "F_TS2_triviaqa_auroc_posrate")



def select_mmlu_head_from_saved_results(base_dir, model, head_name=None):
    """
    Select MMLU head from saved calibration results.

    If head_name is provided, that exact head is used.
    Otherwise, select the non-cross-model WB-S head with the largest ECE
    increase after histogram binning. This is useful when the plot is intended
    to explain the sparse-bin failure/worsening case.
    """
    cal_dir = mmlu_dir(base_dir, model)
    cal_path = os.path.join(cal_dir, "HistBinning_calibration_lgbm_results.csv")

    if not os.path.exists(cal_path):
        raise FileNotFoundError(f"Missing calibration results: {cal_path}")

    cal = pd.read_csv(cal_path)

    print(f"\n[MMLU calibration file] {cal_path}")
    print("shape:", cal.shape)
    print("columns:", list(cal.columns))

    name_col = find_col(cal, ["name", "model", "head"])
    ece_before_col = find_col(cal, ["ece_before"])
    ece_after_col = find_col(cal, ["ece_after"])

    if head_name is not None:
        sub = cal[cal[name_col].astype(str) == head_name]
        if len(sub) == 0:
            available = cal[name_col].astype(str).head(20).tolist()
            raise ValueError(
                f"Requested head '{head_name}' not found in {cal_path}.\n"
                f"First available heads: {available}"
            )
        row = sub.iloc[0]
        return str(row[name_col]), row.to_dict()

    names = cal[name_col].astype(str)
    wb_mask = ~names.str.lower().str.contains("other|ask4conf", na=False)
    sub = cal[wb_mask].copy()

    if len(sub) == 0:
        sub = cal.copy()

    sub["ece_delta"] = sub[ece_after_col].astype(float) - sub[ece_before_col].astype(float)

    # Select strongest worsening case to explain sparse-bin issue.
    row = sub.sort_values("ece_delta", ascending=False).iloc[0]

    return str(row[name_col]), row.to_dict()


def load_mmlu_saved_predictions(base_dir, model, head_name):
    
    cal_dir = mmlu_dir(base_dir, model)
    slug = slug_head_name(head_name)

    direct = os.path.join(cal_dir, f"baseline_{slug}_lgbm_predictions.csv")

    if os.path.exists(direct):
        pred_path = direct
    else:
        matches = glob.glob(os.path.join(cal_dir, f"baseline_*{slug}*_lgbm_predictions.csv"))
        if not matches:
            print("\nCould not find direct prediction file:")
            print("  ", direct)
            print("\nAvailable baseline prediction files:")
            for p in sorted(glob.glob(os.path.join(cal_dir, "baseline_*_lgbm_predictions.csv")))[:50]:
                print("  ", os.path.basename(p))
            raise FileNotFoundError(f"No saved prediction file found for head: {head_name}")
        pred_path = matches[0]

    pred = pd.read_csv(pred_path)

    print(f"\n[MMLU prediction file] {pred_path}")
    print("shape:", pred.shape)
    print("columns:", list(pred.columns))
    print(pred.head(2).to_string())

    return pred, pred_path


def ece_from_probs(probs, labels, n_bins=20):
    
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=float)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_edges[-1] += 1e-6
    bin_idx = np.digitize(probs, bin_edges)

    ece = 0.0
    n = len(probs)

    for i in range(1, n_bins + 1):
        mask = bin_idx == i
        if mask.sum() == 0:
            continue
        conf = probs[mask].mean()
        acc = labels[mask].mean()
        ece += (mask.sum() / n) * abs(acc - conf)

    return float(ece)


def bin_table(probs, labels, n_bins=20):
   
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=float)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_edges[-1] += 1e-6
    bin_idx = np.digitize(probs, bin_edges)

    rows = []

    for i in range(1, n_bins + 1):
        mask = bin_idx == i
        left = bin_edges[i - 1]
        right = bin_edges[i]

        if mask.sum() == 0:
            rows.append({
                "bin": i,
                "bin_left": left,
                "bin_right": right,
                "count": 0,
                "pred_mean": np.nan,
                "empirical_accuracy": np.nan,
            })
        else:
            rows.append({
                "bin": i,
                "bin_left": left,
                "bin_right": right,
                "count": int(mask.sum()),
                "pred_mean": float(probs[mask].mean()),
                "empirical_accuracy": float(labels[mask].mean()),
            })

    return pd.DataFrame(rows)



def fig_mmlu_sparse(base_dir, out_dir, model="gemma_7b", head_name=None):
    """
    MMLU sparse-bin diagnostic using

      - HistBinning_calibration_lgbm_results.csv
      - baseline_<head>_lgbm_predictions.csv
    """
    selected_head, cal_row = select_mmlu_head_from_saved_results(
        base_dir=base_dir,
        model=model,
        head_name=head_name,
    )

    pred, pred_path = load_mmlu_saved_predictions(
        base_dir=base_dir,
        model=model,
        head_name=selected_head,
    )

    label_col = find_col(pred, ["y_true_bin", "y_bin", "label", "correct"])
    calprob_col = find_col(pred, ["calibrated_prob", "prob_calibrated", "cal_prob"])

    raw_col = find_col(
        pred,
        ["y_pred_lgbm", "y_pred", "score", "raw_score", "pred"],
        contains=["pred"],
        required=False,
    )

    labels = pred[label_col].astype(float).to_numpy()
    cal_probs = pred[calprob_col].astype(float).clip(0, 1).to_numpy()

    if raw_col is not None:
        raw_scores = pred[raw_col].astype(float).to_numpy()
        raw_probs = MinMaxScaler().fit_transform(raw_scores.reshape(-1, 1)).ravel()
    else:
        raw_probs = None

    ece_before_reported = float(cal_row.get("ece_before", np.nan))
    ece_after_reported = float(cal_row.get("ece_after", np.nan))
    ece_delta_reported = ece_after_reported - ece_before_reported

    ece_after_recomputed = ece_from_probs(cal_probs, labels, n_bins=20)
    ece_before_recomputed = (
        ece_from_probs(raw_probs, labels, n_bins=20)
        if raw_probs is not None
        else np.nan
    )

    after_bins = bin_table(cal_probs, labels, n_bins=20)
    before_bins = bin_table(raw_probs, labels, n_bins=20) if raw_probs is not None else None

    table_dir = os.path.join(out_dir, "tables")
    os.makedirs(table_dir, exist_ok=True)

    safe_model = model.replace("/", "_")

    sparse_threshold = max(1, int(0.02 * len(labels)))
    after_bins["is_sparse"] = after_bins["count"] < sparse_threshold

    after_bins_path = os.path.join(table_dir, f"mmlu_sparse_bins_{safe_model}_after.csv")
    after_bins.to_csv(after_bins_path, index=False)

    if before_bins is not None:
        before_bins_path = os.path.join(table_dir, f"mmlu_sparse_bins_{safe_model}_before.csv")
        before_bins.to_csv(before_bins_path, index=False)

    summary = {
        "model": model,
        "model_display": MODEL_NAMES.get(model, model),
        "selected_head": selected_head,
        "prediction_file": pred_path,
        "n_heldout": int(len(labels)),
        "sparse_threshold": int(sparse_threshold),
        "nonempty_bins_after": int((after_bins["count"] > 0).sum()),
        "sparse_bins_after": int(after_bins["is_sparse"].sum()),
        "ece_before_reported": ece_before_reported,
        "ece_after_reported": ece_after_reported,
        "ece_delta_reported": ece_delta_reported,
        "ece_before_recomputed_from_saved_predictions": ece_before_recomputed,
        "ece_after_recomputed_from_saved_predictions": ece_after_recomputed,
    }

    summary_path = os.path.join(table_dir, f"mmlu_sparse_summary_{safe_model}.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n[MMLU sparse-bin summary]")
    print(json.dumps(summary, indent=2))
    print(f"[SAVED] {after_bins_path}")
    print(f"[SAVED] {summary_path}")

 
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]

    centres = 0.5 * (
        after_bins["bin_left"].to_numpy()
        + after_bins["bin_right"].to_numpy()
    )
    widths = after_bins["bin_right"].to_numpy() - after_bins["bin_left"].to_numpy()
    counts = after_bins["count"].to_numpy()
    is_sparse = after_bins["is_sparse"].to_numpy()

    colors = [C["sparse"] if sparse else C["gemma"] for sparse in is_sparse]

    bars = ax.bar(
        centres,
        counts,
        width=widths * 0.9,
        color=colors,
        alpha=0.78,
        edgecolor="white",
        linewidth=0.5,
    )

    for bar, sparse in zip(bars, is_sparse):
        if sparse:
            bar.set_hatch("//")

    ax.set_xlim(0, 1)
    ax.set_xlabel("Calibrated probability")
    ax.set_ylabel("Number of held-out samples")
    ax.set_title(
        f"{MODEL_NAMES.get(model, model)} / MMLU\n"
        f"Held-out calibrated-probability distribution",
        fontsize=10.5,
    )

    legend_elems = [
        mpatches.Patch(
            facecolor=C["gemma"],
            alpha=0.78,
            label=fr"non-sparse bin ($\geq {sparse_threshold}$ samples)",
        ),
        mpatches.Patch(
            facecolor=C["sparse"],
            alpha=0.78,
            hatch="//",
            label=fr"sparse bin ($< {sparse_threshold}$ samples)",
        ),
    ]

    ax.legend(handles=legend_elems, fontsize=8.5, loc="upper center")

    ax = axes[1]

    ax.plot(
        [0, 1],
        [0, 1],
        color="#888",
        ls="--",
        lw=0.9,
        label="perfect calibration",
    )

    def marker_size(counts_series):
        counts_arr = np.asarray(counts_series, dtype=float)
        if len(counts_arr) == 0 or counts_arr.max() <= 0:
            return np.ones_like(counts_arr) * 20
        return 25 + (counts_arr / counts_arr.max()) * 260

    if raw_probs is not None and before_bins is not None:
        nonempty_before = before_bins[before_bins["count"] > 0]
        ax.scatter(
            nonempty_before["pred_mean"],
            nonempty_before["empirical_accuracy"],
            s=marker_size(nonempty_before["count"]),
            color=C["before"],
            alpha=0.55,
            edgecolors="white",
            linewidths=0.7,
            label=fr"raw score, ECE={ece_before_reported:.3f}",
            zorder=4,
        )

    nonempty_after = after_bins[after_bins["count"] > 0]
    ax.scatter(
        nonempty_after["pred_mean"],
        nonempty_after["empirical_accuracy"],
        s=marker_size(nonempty_after["count"]),
        color=C["after"],
        alpha=0.75,
        edgecolors="white",
        linewidths=0.7,
        marker="s",
        label=fr"histogram binning, ECE={ece_after_reported:.3f}",
        zorder=5,
    )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Reliability diagram\n(marker area proportional to bin count)")
    ax.legend(fontsize=8.5, loc="upper left")

    note = (
        "Saved-output diagnostic\n"
        fr"$\Delta$ECE = {ece_delta_reported:+.3f}" + "\n"
        "Sparse bins give noisy empirical rates."
    )

    ax.text(
        0.97,
        0.05,
        note,
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        color="#555",
        style="italic",
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="white",
            alpha=0.9,
            edgecolor="#bbb",
            linewidth=0.6,
        ),
    )

    fig.suptitle(
        f"Sparse-bin diagnostic for {MODEL_NAMES.get(model, model)} / MMLU\n"
        f"Head: {selected_head}",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )

    plt.tight_layout()
    save(fig, out_dir, "F_MMLU_sparse_bins")



def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base_dir",
        default="/data/ramit/uq/runs",
        help="Base directory containing final run folders.",
    )

    parser.add_argument(
        "--out_dir",
        default="/data/ramit/uq/thesis_plots",
        help="Output directory for generated plots and diagnostic tables.",
    )

    parser.add_argument(
        "--mmlu_model",
        default="gemma_7b",
        choices=MODEL_KEYS,
        help="Which model to use for F_MMLU_sparse_bins.",
    )

    parser.add_argument(
        "--mmlu_head",
        default=None,
        help=(
            "Exact MMLU head name for sparse-bin diagnostic. "
            "If omitted, the script selects the non-cross-model head with "
            "the largest ECE increase after histogram binning."
        ),
    )

    parser.add_argument(
        "--skip",
        default="",
        help="Comma-separated keys to skip: TS1,TS2,MMLU",
    )

    args = parser.parse_args()

    skip = {s.strip().upper() for s in args.skip.split(",") if s.strip()}

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"\nGenerating missing thesis figures → {args.out_dir}\n")
    print(f"base_dir = {args.base_dir}")
    print(f"out_dir  = {args.out_dir}")
    print(f"skip     = {sorted(skip) if skip else 'none'}\n")

    if "TS1" not in skip:
        print("  → F_TS1_threshold_auroc")
        try:
            fig_ts1(args.base_dir, args.out_dir)
        except Exception as e:
            import traceback
            print(f"  ✗ F_TS1 failed: {e}")
            traceback.print_exc()

    if "TS2" not in skip:
        print("  → F_TS2_triviaqa_auroc_posrate")
        try:
            fig_ts2(args.base_dir, args.out_dir)
        except Exception as e:
            import traceback
            print(f"  ✗ F_TS2 failed: {e}")
            traceback.print_exc()

    if "MMLU" not in skip:
        print("  → F_MMLU_sparse_bins")
        try:
            fig_mmlu_sparse(
                base_dir=args.base_dir,
                out_dir=args.out_dir,
                model=args.mmlu_model,
                head_name=args.mmlu_head,
            )
        except Exception as e:
            import traceback
            print(f"  ✗ F_MMLU_sparse_bins failed: {e}")
            traceback.print_exc()

    print("\n✓ Done.")


if __name__ == "__main__":
    main()