This repository contains the code for the Master's thesis
**"Uncertainty Quantification for Large Language Models"**.

The work extends the supervised uncertainty estimation framework of
Liu et al. (2024) [arXiv:2404.15993](https://arxiv.org/abs/2404.15993)
in five ways: (i) we replace the fixed-configuration random forest
readout with a per-head cross-validated LightGBM regressor, (ii) we
construct conformal prediction intervals over the regressor output
via Conformalised Quantile Regression with MAPIE, (iii) We analyse 
the threshold with a threshold sweep (iv)Analyse the gain based 
feature importance, to check which features actually dominate which 
data, model combination (v) we use the calibrated probability to route 
uncertain TriviaQA queries to aSentence-Transformer dense-retrieval 
pipeline for selective RAG.

The pipeline is evaluated on three open-weight base language models
(LLaMA-3-8B, LLaMA-2-7B, Gemma-7B) across four tasks (TriviaQA, CoQA,
MMLU, WMT14 Fr→En).

---

## Repository layout

```
.
├── README.md
├── environment.yaml
├── LICENSE
├── .gitignore
├── run.py                          # Top-level CLI entry point (click)
├── supervised_generation.py        # Generation + feature extraction
├── supervised_calibration.py       # Training, calibration, CQR, sweeps
├── uncertainty_transfer.py         # BB-S / cross-model evaluation
├── data_entry.py                   # Dataset formatters and prompts
├── generator_cls.py                # Generation class
├── data_utils/
│   ├── download_dataset.py         # TriviaQA / CoQA / MMLU / WMT14 download
│   └── download_model.py           # LLaMA-2/3, Gemma, DeBERTa download
├── utils/
│   ├── funs_load_X_and_Y.py        # Feature + label loaders
│   ├── funs_get_feature_X.py
│   ├── funs_load_model.py
│   ├── funs_feature_selection.py   # LASSO / MI / Pearson filters
│   ├── calibration_metrics.py      # ECE / NLL / Brier
│   ├── temperature_scaling_self.py
│   └── plat_scaling_self.py
├── rag/
│   ├── rag.py                      # Retrieval index + retriever
│   ├── run_selective_rag.py        # Selective-RAG runner
│   ├── rag_uncertainty_shift.py    # Δ_score analysis
│   └── retrieval_quality_analysis.py
├── plots/
│   ├── generate_thesis_plots.py
│   ├── fix_thesis_plots.py
│   ├── generate_thesis_results.py
│   └── generate_missing_thesis_plots.py
└── tests/
    └── test_retriever.py
```

---

## Hardware requirements

Experiments were run on a node with 4× NVIDIA H100 NVL (94 GB each)
, with one GPU per (model, dataset) job and jobs
parallelised across the four GPUs. A **single H100-class GPU is
sufficient** to reproduce any individual (model, dataset)
combination; the four-GPU setup only reduces wall-clock time.



## Environment variables

Most behaviour is controlled by environment variables that are read
by `run.py` and the modules. Set them before invoking
any `run.py` subcommand.

| Variable                   | Default          | Purpose                                                      |
| -------------------------- | ---------------- | ------------------------------------------------------------ |
| `UQ_DATADIR`               | `./data`         | Root directory where datasets are downloaded.                |
| `UQ_MODELDIR`              | `./models`       | Root directory where model checkpoints are stored.           |
| `UQ_OUTDIR`                | `./test_output`  | Root directory for all experiment outputs.                   |
| `HEAD_TYPE`                | `rf`             | Regressor type: `lgbm`, `rf`, `autogluon`. |
| `LGBM_CV`                  | `none`           | If `cv`, enables 80-iter randomised CV for LightGBM (60 iters on MMLU). |
| `RF_CV`                    | `none`           | If `cv`, enables 60-iter randomised CV for the RF baseline.(although is not necessary)  |
| `THRESHOLD`                | `0.3`            | Binarisation threshold.                                      |
| `USE_RECALL`               | `0`              | If `1`, use token-recall labels instead of ROUGE-1 (TriviaQA/CoQA only). |
| `TOKENIZERS_PARALLELISM`   | (set in code)    | Set to `true` automatically.                                 |
| `export CUDA_VISIBLE_DEVICES`| (All)         | Set to preferred GPU number                                   |



## Running the experiments


### Recommended order
Note:- Before running the experiment, setup the environment using environment.yaml and 
options for models include - llama_3_8b , llama_2_7b and gemma_7b
datasets inlcude - triviaqa, coqa, wmt, and mmlu

#### 1. Prepare data and models (one-time)

```
python run.py prepare-data
python run.py prepare-model

```
These populate `$UQ_DATADIR` and `$UQ_MODELDIR`. The model downloads
require a HuggingFace token with LLaMA / Gemma access:

```

huggingface-cli login
```

#### 2. Generate features and labels
# Single dataset--model example:

```bash
export USE_RECALL = 0     ###alternatives - 1/true
export THRESHOLD = 0.3    ###alternatives - [0,1]
export HEAD_TYPE=lgbm     ### alternatives - rf/autogluon 
LGBM_CV=cv                ### alertnative - None

python run.py generate-ds -m llama_3_8b -d triviaqa 2>&1 | tee "$UQ_OUTDIR/03_generate.log"      
```
#### 3. Train the supervised regressor

```bash

python run.py train-supervised -m llama_3_8b -d triviaqa 2>&1 | tee "$UQ_OUTDIR/04_supervised.log"

```

#### 4. Evaluate (AUROC + calibration + CQR + selective-RAG sweep)

```bash
python run.py eval-supervised -m llama_3_8b -d triviaqa 2>&1 | tee "$UQ_OUTDIR/05_eval.log"

```
#### 5. Selective RAG (TriviaQA only)
```bash
python run_selective_rag.py --model llama_3_8b --dataset triviaqa --run_generation --top_k 3 --min_score 0.0 --n_examples 15 --head "answerm last-token mid layer" 2>&1 | tee "$UQ_OUTDIR/06_rag.log"            ###alternative head - {any_head_name}

python run_selective_rag.py --model llama_3_8b --dataset triviaqa --analyze_only --min_score 0.55 --n_examples 15 2>&1 | tee "$UQ_OUTDIR/07_analyse_rag.log"

python retrieval_quality_analysis.py --model llama_3_8b --dataset triviaqa

python rag_uncertainty_shift.py --model llama_3_8b
```


#### 7. Generate the plots

```bash
python plots/generate_thesis_plots.py --base_dir $UQ_OUTDIR
python plots/fix_thesis_plots.py      --base_dir $UQ_OUTDIR
python plots/generate_missing_thesis_plots.py --base_dir $UQ_OUTDIR
```



## Acknowledgements

This repository extends the open-source code released with
[Liu et al. (2024)](https://github.com/LoveCatc/supervised-llm-uncertainty-estimation);
many module names and the overall pipeline organisation are kept
compatible with that work for easy comparison.
