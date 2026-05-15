"""
verify_cqr_interpretation.py

Tests whether the CQR width ratio w-/w+ actually tracks the within-class
variance of y (the continuous correctness score).

"""
import glob, os
import numpy as np
import pandas as pd

##### Change as per run directories

RUNS = {
    "triviaqa": "2026-03-12_triviaqa_lgbm_cv_rouge", 
    "coqa":     "2026-03-01_coqa_lgbm_cv_rouge",
    "wmt":      "2026-03-01_wmt_rf_rouge",
}
MODELS = ["llama_3_8b", "llama_2_7b", "gemma_7b"]
BASE = "/data/ramit/uq/runs"
HEAD_FILTER = "answerm last-token mid layer"

def analyze(ds, m):
    cal = os.path.join(BASE, RUNS[ds], ds, m,
                       "P2_with_entropy", "maintain_all_entropies")
    candidates = glob.glob(os.path.join(cal, "CIs_MAPIE_*_lgbm.csv"))
    if not candidates:
        return None
    path = max(candidates, key=lambda p: os.path.getsize(p))
    df = pd.read_csv(path)

    name_col = "name" if "name" in df.columns else "rf_name"
    if HEAD_FILTER in df[name_col].unique():
        df = df[df[name_col] == HEAD_FILTER].copy()
    elif any(HEAD_FILTER in n for n in df[name_col].unique() if isinstance(n, str)):
        df = df[df[name_col].str.contains(HEAD_FILTER, case=False, na=False)].copy()

    if len(df) == 0:
        return None

    pos = df[df["y_bin"] == 1]
    neg = df[df["y_bin"] == 0]
    if len(pos) < 5 or len(neg) < 5:
        return None

    w_plus  = float(pos["ci_width_mapie"].mean())
    w_minus = float(neg["ci_width_mapie"].mean())
    ratio_w = w_minus / w_plus

    sigma_plus  = float(pos["y_true_cont"].std(ddof=1))
    sigma_minus = float(neg["y_true_cont"].std(ddof=1))
    ratio_sigma = sigma_minus / sigma_plus if sigma_plus > 0 else float("nan")

    q_spread_pos = float((pos["ci_upper_mapie"] - pos["ci_lower_mapie"]).mean())
    q_spread_neg = float((neg["ci_upper_mapie"] - neg["ci_lower_mapie"]).mean())
    ratio_qspread = q_spread_neg / q_spread_pos if q_spread_pos > 0 else float("nan")

    return {
        "dataset": ds, "model": m,
        "n_pos": len(pos), "n_neg": len(neg),
        "w+": w_plus, "w-": w_minus, "ratio_w": ratio_w,
        "sigma+": sigma_plus, "sigma-": sigma_minus, "ratio_sigma": ratio_sigma,
        "ratio_qspread": ratio_qspread,
        "w_direction":     ">1" if ratio_w     > 1.02 else ("<1" if ratio_w     < 0.98 else "≈1"),
        "sigma_direction": ">1" if ratio_sigma > 1.02 else ("<1" if ratio_sigma < 0.98 else "≈1"),
    }

rows = []
for ds in ["triviaqa", "coqa", "wmt"]:
    for m in MODELS:
        r = analyze(ds, m)
        if r:
            rows.append(r)

df_out = pd.DataFrame(rows)

print("\n" + "=" * 100)
print("CQR WIDTH RATIO vs GROUND-TRUTH Y VARIANCE RATIO, best WB-S head per combo")
print("=" * 100)
print(df_out[["dataset","model","n_pos","n_neg",
              "ratio_w","ratio_sigma","ratio_qspread",
              "w_direction","sigma_direction"]].to_string(index=False, float_format="%.3f"))

df_out["agree"] = df_out["w_direction"] == df_out["sigma_direction"]
print(f"\nDirection agreement: {df_out['agree'].sum()}/{len(df_out)} combinations")

from scipy.stats import spearmanr
rho, p = spearmanr(df_out["ratio_w"], df_out["ratio_sigma"])
print(f"Spearman rank correlation(ratio_w, ratio_sigma): rho={rho:.3f}, p={p:.3g}")
rho2, p2 = spearmanr(df_out["ratio_qspread"], df_out["ratio_sigma"])
print(f"Spearman rank correlation(ratio_qspread, ratio_sigma): rho={rho2:.3f}, p={p2:.3g}")