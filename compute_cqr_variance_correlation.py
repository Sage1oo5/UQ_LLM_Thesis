"""
compute_cqr_variance_correlation.py

Computes the CQR width-ratio vs. within-class variance-ratio check.

Usage:
  python compute_cqr_variance_correlation.py \
      --base_dir /data/ramit/uq/runs \
      --output /tmp/cqr_variance_correlation.txt
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


DEFAULT_RUNS = {
    "triviaqa": "2026-03-12_triviaqa_lgbm_cv_rouge",
    "coqa": "2026-03-01_coqa_lgbm_cv_rouge",
    "wmt": "2026-03-01_wmt_lgbm_cv_rouge",
}

DATASET_DIRS = {
    "triviaqa": "triviaqa",
    "coqa": "coqa",
    "wmt": "wmt",
}

MODELS = ["llama_3_8b", "llama_2_7b", "gemma_7b"]

DEFAULT_HEAD = "answerm last-token mid layer"
DEFAULT_SEED = 0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", default="/data/ramit/uq/runs")
    parser.add_argument("--output", default="/tmp/cqr_variance_correlation.txt")
    parser.add_argument("--head", default=DEFAULT_HEAD)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    parser.add_argument("--triviaqa_run", default=DEFAULT_RUNS["triviaqa"])
    parser.add_argument("--coqa_run", default=DEFAULT_RUNS["coqa"])
    parser.add_argument("--wmt_run", default=DEFAULT_RUNS["wmt"])

    return parser.parse_args()


def get_run_map(args):
    return {
        "triviaqa": args.triviaqa_run,
        "coqa": args.coqa_run,
        "wmt": args.wmt_run,
    }


def candidate_cqr_files(base_dir, run_name, dataset, model):
    dataset_dir = DATASET_DIRS[dataset]

    exact_pattern = os.path.join(
        base_dir,
        run_name,
        dataset_dir,
        model,
        "P2_with_entropy",
        "maintain_all_entropies",
        "CIs_MAPIE_*_lgbm.csv",
    )

    exact_files = sorted(glob.glob(exact_pattern))
    if exact_files:
        return exact_files, exact_pattern

    recursive_pattern = os.path.join(
        base_dir,
        run_name,
        "**",
        model,
        "P2_with_entropy",
        "maintain_all_entropies",
        "CIs_MAPIE_*_lgbm.csv",
    )

    recursive_files = sorted(glob.glob(recursive_pattern, recursive=True))
    return recursive_files, recursive_pattern


def load_head_cqr_rows(base_dir, run_map, dataset, model, head_name):
    run_name = run_map[dataset]

    files, searched_pattern = candidate_cqr_files(
        base_dir=base_dir,
        run_name=run_name,
        dataset=dataset,
        model=model,
    )

    if not files:
        print(f"missing files: {dataset} / {model}")
        print(f"  searched pattern: {searched_pattern}")
        return None, None

    matching_frames = []
    matching_paths = []

    for csv_path in files:
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            print(f"could not read: {csv_path}")
            print(f"  error: {exc}")
            continue

        required_columns = {"name", "y_bin", "ci_width_mapie", "y_true_cont"}
        missing_columns = required_columns.difference(df.columns)
        if missing_columns:
            continue

        head_df = df[df["name"] == head_name].copy()
        if head_df.empty:
            continue

        matching_frames.append(head_df)
        matching_paths.append(csv_path)

    if not matching_frames:
        print(f"head not found: {dataset} / {model}")
        print(f"  head: {head_name}")
        print(f"  files checked: {len(files)}")
        return None, None

    combined = pd.concat(matching_frames, ignore_index=True)

    if "idx" in combined.columns:
        combined = combined.drop_duplicates(subset=["idx", "name"])

    return combined, matching_paths


def per_class_stats(df):
    pos = df[df["y_bin"] == 1]
    neg = df[df["y_bin"] == 0]

    if len(pos) == 0 or len(neg) == 0:
        return None

    w_plus = pos["ci_width_mapie"].mean()
    w_minus = neg["ci_width_mapie"].mean()

    sig_plus = pos["y_true_cont"].std(ddof=1)
    sig_minus = neg["y_true_cont"].std(ddof=1)

    if not np.isfinite(w_plus) or not np.isfinite(w_minus):
        return None

    if not np.isfinite(sig_plus) or not np.isfinite(sig_minus):
        return None

    return {
        "w_plus": float(w_plus),
        "w_minus": float(w_minus),
        "w_ratio": float(w_minus / w_plus) if w_plus > 0 else np.nan,
        "sig_plus": float(sig_plus),
        "sig_minus": float(sig_minus),
        "sig_ratio": float(sig_minus / sig_plus) if sig_plus > 0 else np.nan,
        "n_pos": int(len(pos)),
        "n_neg": int(len(neg)),
    }


def balanced_subsample(df, seed):
    rng = np.random.default_rng(seed)

    pos = df[df["y_bin"] == 1]
    neg = df[df["y_bin"] == 0]

    n = min(len(pos), len(neg))
    if n == 0:
        return None

    pos_idx = rng.choice(pos.index.to_numpy(), size=n, replace=False)
    neg_idx = rng.choice(neg.index.to_numpy(), size=n, replace=False)

    balanced_idx = np.concatenate([pos_idx, neg_idx])
    return df.loc[balanced_idx].copy()


def main():
    args = parse_args()
    run_map = get_run_map(args)

    rows = []

    for dataset in ["triviaqa", "coqa", "wmt"]:
        for model in MODELS:
            df, csv_paths = load_head_cqr_rows(
                base_dir=args.base_dir,
                run_map=run_map,
                dataset=dataset,
                model=model,
                head_name=args.head,
            )

            if df is None:
                continue

            original_stats = per_class_stats(df)

            balanced_df = balanced_subsample(df, seed=args.seed)
            balanced_stats = (
                per_class_stats(balanced_df)
                if balanced_df is not None
                else None
            )

            if original_stats is None or balanced_stats is None:
                print(f"skipping invalid stats: {dataset} / {model}")
                continue

            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "n_total": len(df),
                    "n_pos": original_stats["n_pos"],
                    "n_neg": original_stats["n_neg"],
                    "w_plus_orig": original_stats["w_plus"],
                    "w_minus_orig": original_stats["w_minus"],
                    "w_ratio_orig": original_stats["w_ratio"],
                    "sig_plus_orig": original_stats["sig_plus"],
                    "sig_minus_orig": original_stats["sig_minus"],
                    "sig_ratio_orig": original_stats["sig_ratio"],
                    "w_plus_bal": balanced_stats["w_plus"],
                    "w_minus_bal": balanced_stats["w_minus"],
                    "w_ratio_bal": balanced_stats["w_ratio"],
                    "sig_plus_bal": balanced_stats["sig_plus"],
                    "sig_minus_bal": balanced_stats["sig_minus"],
                    "sig_ratio_bal": balanced_stats["sig_ratio"],
                    "n_files_loaded": len(csv_paths),
                    "csv_paths": " | ".join(csv_paths),
                }
            )

    result_df = pd.DataFrame(rows)

    if result_df.empty:
        raise RuntimeError(
            "No valid CQR rows were loaded. Check run paths, folder structure, "
            "target head name, and CSV columns."
        )

    result_df = result_df.sort_values(["dataset", "model"]).reset_index(drop=True)

    rho_orig, p_orig = spearmanr(
        result_df["w_ratio_orig"],
        result_df["sig_ratio_orig"],
        nan_policy="omit",
    )

    rho_bal, p_bal = spearmanr(
        result_df["w_ratio_bal"],
        result_df["sig_ratio_orig"],
        nan_policy="omit",
    )

    mean_abs_orig = np.mean(np.abs(result_df["w_ratio_orig"] - 1.0))
    mean_abs_bal = np.mean(np.abs(result_df["w_ratio_bal"] - 1.0))

    display_columns = [
        "dataset",
        "model",
        "n_total",
        "n_pos",
        "n_neg",
        "w_ratio_orig",
        "sig_ratio_orig",
        "w_ratio_bal",
        "sig_ratio_bal",
        "n_files_loaded",
    ]

    output_lines = []
    output_lines.append(result_df[display_columns].to_string(index=False))
    output_lines.append("")
    output_lines.append(f"Spearman original: rho = {rho_orig:+.3f}, p = {p_orig:.4f}")
    #output_lines.append(f"Spearman balanced: rho = {rho_bal:+.3f}, p = {p_bal:.4f}")
    output_lines.append(
    f"Spearman balanced widths vs original sigma ratio: "
    f"rho = {rho_bal:+.3f}, p = {p_bal:.4f}"
)
    output_lines.append(f"Mean |w_ratio - 1| original: {mean_abs_orig:.3f}")
    output_lines.append(f"Mean |w_ratio - 1| balanced: {mean_abs_bal:.3f}")
    output_lines.append("")
    output_lines.append("Loaded files:")
    for _, row in result_df.iterrows():
        output_lines.append(f"{row['dataset']} / {row['model']}: {row['csv_paths']}")

    output_text = "\n".join(output_lines)

    output_dir = os.path.dirname(os.path.abspath(args.output))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(args.output, "w") as handle:
        handle.write(output_text)

    print(output_text)
    print(f"\nSaved: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
