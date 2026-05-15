#!/bin/bash
echo "================================================================"
echo "  COMPUTATIONAL COMPLEXITY DATA COLLECTION"
echo "================================================================"

# ── 1. Hardware specs ──
echo ""
echo "--- 1. HARDWARE ---"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader 2>/dev/null
echo "CPU:"
lscpu | grep -E "Model name|^CPU\(s\):|Thread" | head -3
echo "RAM:"
free -h | grep Mem | awk '{print $2}'

# ── 2. Sample counts per dataset ──
echo ""
echo "--- 2. SAMPLE COUNTS ---"
python3 -c "
import torch, os, json
OUTDIR = os.environ.get('UQ_OUTDIR', '/data/ramit/uq/test_output')
for ds_name in ['triviaqa__train', 'coqa__train', 'wmt__train', 'wmt__test']:
    for model in ['llama_3_8b', 'llama_2_7b', 'gemma_7b']:
        f = f'{OUTDIR}/{ds_name}/{model}/answer_average_layer_16.pt'
        if os.path.exists(f):
            t = torch.load(f, map_location='cpu')
            print(f'  {ds_name}/{model}: {t.shape[0]} train samples x {t.shape[1]} dims')
"

# ── 3. Feature selection + training time from log timestamps ──
echo ""
echo "--- 3. TRAINING DURATION (from file timestamps) ---"
for ds in triviaqa coqa; do
  for model in llama_3_8b llama_2_7b gemma_7b; do
    dir="/data/ramit/uq/runs/2026-03-12_triviaqa_lgbm_cv_rouge/${ds}/${model}/P2_with_entropy/maintain_all_entropies/"
    if [ ! -d "$dir" ]; then
      dir="/data/ramit/uq/runs/2026-03-01_coqa_lgbm_cv_rouge/${ds}/${model}/P2_with_entropy/maintain_all_entropies/"
    fi
    if [ -d "$dir" ]; then
      first=$(stat -c %Y "$dir"*_selected_features.json 2>/dev/null | sort | head -1)
      last=$(stat -c %Y "$dir"p2_results_lgbm.csv 2>/dev/null)
      if [ -n "$first" ] && [ -n "$last" ]; then
        dur=$((last - first))
        echo "  $ds/$model: ${dur}s (~$((dur/60))min) from first feature selection to results CSV"
      else
        echo "  $ds/$model: timestamps not found"
      fi
    fi
  done
done

# ── 4. Model file sizes ──
echo ""
echo "--- 4. SAVED MODEL SIZES ---"
echo "LGBM pkl files:"
find /data/ramit/uq/runs/2026-03-12_triviaqa_lgbm_cv_rouge -name "*.pkl" -exec du -sh {} \; 2>/dev/null | head -5
echo ""
echo "Selected features JSON:"
find /data/ramit/uq/runs/2026-03-12_triviaqa_lgbm_cv_rouge -name "*_selected_features.json" -exec du -sh {} \; 2>/dev/null | head -5

# ── 5. Hidden state storage ──
echo ""
echo "--- 5. DISK USAGE ---"
du -sh /data/ramit/uq/test_output/ 2>/dev/null
du -sh /data/ramit/uq/runs/ 2>/dev/null

# ── 6. Feature extraction time (from mextend timestamps) ──
echo ""
echo "--- 6. FEATURE EXTRACTION TIMESTAMPS ---"
for model in llama_3_8b llama_2_7b gemma_7b; do
  mext="/data/ramit/uq/test_output/triviaqa__train/${model}/triviaqa__train_mextend.json"
  pt="/data/ramit/uq/test_output/triviaqa__train/${model}/answer_average_layer_16.pt"
  if [ -f "$mext" ] && [ -f "$pt" ]; then
    mext_time=$(stat -c %Y "$mext")
    pt_time=$(stat -c %Y "$pt")
    dur=$((pt_time - mext_time))
    echo "  TriviaQA/$model: mextend→.pt delta = ${dur}s (~$((dur/60))min)"
  fi
done

# ── 7. RAG retrieval time (if logged) ──
echo ""
echo "--- 7. RAG PIPELINE TIMESTAMPS ---"
for model in llama_3_8b llama_2_7b gemma_7b; do
  rag_dir="/data/ramit/uq/runs/2026-03-12_triviaqa_lgbm_cv_rouge/triviaqa/${model}/P2_with_entropy/maintain_all_entropies/"
  rag_csv="${rag_dir}rag_comparison_answerm_last-token_mid_layer.csv"
  rag_json="${rag_dir}rag_analysis_summary_answerm_last-token_mid_layer.json"
  if [ -f "$rag_json" ]; then
    echo "  $model: RAG summary exists"
    python3 -c "
import json
with open('$rag_json') as f: s = json.load(f)
print(f'    N_uncertain: {s.get(\"n_uncertain\",\"?\")}')
print(f'    N_received_context: {s.get(\"n_received_context\",\"?\")}')
"
  fi
done

# ── 8. FAISS index size ──
echo ""
echo "--- 8. FAISS INDEX ---"
find /data/ramit/uq -name "*.faiss" -exec du -sh {} \; 2>/dev/null | head -5
find /data/ramit/uq -name "*index*" -path "*/retrieval/*" -exec du -sh {} \; 2>/dev/null | head -5

echo ""
echo "================================================================"
echo "  DONE — paste all output back"
echo "================================================================"