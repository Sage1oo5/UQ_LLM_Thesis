"""
lgbm_latency.py

Measure per-sample wall-clock latency of LGBM.predict() on this machine,
across multiple trained regressors covering all four datasets (including MMLU).

Usage:
  cd /data/ramit/uq/my_uq_repo
  python3 lgbm_latency.py --output lgbm_latency_summary.csv
"""
import time, pickle, glob, os, sys, argparse
import numpy as np
import pandas as pd

CANDIDATE_DIRS = [
    # one per (dataset, model) so we measure latency variance
    "/data/ramit/uq/runs/2026-03-12_triviaqa_lgbm_cv_rouge/triviaqa__test/llama_3_8b",
    "/data/ramit/uq/runs/2026-03-12_triviaqa_lgbm_cv_rouge/triviaqa__test/llama_2_7b",
    "/data/ramit/uq/runs/2026-03-12_triviaqa_lgbm_cv_rouge/triviaqa__test/gemma_7b",
    "/data/ramit/uq/runs/2026-03-01_coqa_lgbm_cv_rouge/coqa__test/llama_3_8b",
    "/data/ramit/uq/runs/2026-03-01_coqa_lgbm_cv_rouge/coqa__test/gemma_7b",
    "/data/ramit/uq/runs/2026-03-01_wmt_rf_rouge/wmt__test/llama_3_8b",
    "/data/ramit/uq/runs/2026-03-06_mmlu_lgbm_rouge/MMLU/llama_3_8b",
    "/data/ramit/uq/runs/2026-03-06_mmlu_lgbm_rouge/MMLU/gemma_7b",
]


def try_load_regressor(d):
    """Find and load an LGBM regressor pickle in directory d."""
    if not os.path.isdir(d):
        return None, None
    for pat in ["**/*.pkl", "**/*.joblib", "**/*lgbm*.pkl", "**/*regressor*.pkl"]:
        hits = sorted(glob.glob(os.path.join(d, pat), recursive=True))
        for h in hits:
            try:
                with open(h, "rb") as f:
                    model = pickle.load(f)
                # Verify it's a model-like object
                if hasattr(model, "predict"):
                    return model, h
            except Exception:
                continue
    return None, None


def bench_one(model, pkl_path, n_warmup=50, n_trials_single=1000, n_trials_batch=100):
    """Benchmark single-sample and batch latency."""
    try:
        d = model.n_features_in_
    except AttributeError:
        # Fall back: try to infer from a dummy prediction
        d = 310

    X1 = np.random.randn(1, d).astype(np.float32)
    Xb = np.random.randn(1000, d).astype(np.float32)

    # Warm up
    for _ in range(n_warmup):
        _ = model.predict(X1)

    # Single-sample
    t0 = time.perf_counter()
    for _ in range(n_trials_single):
        _ = model.predict(X1)
    t1 = time.perf_counter()
    per_single_us = (t1 - t0) / n_trials_single * 1e6

    # Warm up batch
    for _ in range(10):
        _ = model.predict(Xb)

    # Batch
    t0 = time.perf_counter()
    for _ in range(n_trials_batch):
        _ = model.predict(Xb)
    t1 = time.perf_counter()
    per_batch_us = (t1 - t0) / n_trials_batch / 1000 * 1e6

    return {
        "feature_dim": d,
        "per_sample_single_us": per_single_us,
        "per_sample_batch_us": per_batch_us,
        "batch_speedup": per_single_us / max(per_batch_us, 1e-6),
    }


def main(args):
    results = []
    for d in CANDIDATE_DIRS:
        model, pkl_path = try_load_regressor(d)
        if model is None:
            print(f"SKIP: {d} — no regressor found")
            continue
        print(f"\nBenchmarking: {pkl_path}")
        try:
            r = bench_one(model, pkl_path)
            r["source_dir"] = d
            r["pkl_path"] = pkl_path
            print(f"  feature_dim = {r['feature_dim']}")
            print(f"  single-sample: {r['per_sample_single_us']:.1f} µs")
            print(f"  batched (1000): {r['per_sample_batch_us']:.2f} µs/sample")
            print(f"  batch speedup: {r['batch_speedup']:.1f}×")
            results.append(r)
        except Exception as e:
            print(f"  ERROR: {e}")

    if results:
        df = pd.DataFrame(results)
        df.to_csv(os.path.abspath(args.output), index=False)
        print(f"\nSaved {args.output}  ({len(df)} rows)")
        print(f"\nSUMMARY:")
        print(f"  Median single-sample latency: {df['per_sample_single_us'].median():.1f} µs")
        print(f"  Median batched latency: {df['per_sample_batch_us'].median():.2f} µs/sample")
        print(f"  Median feature dim: {df['feature_dim'].median():.0f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="lgbm_latency_summary.csv")
    main(p.parse_args())