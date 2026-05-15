""" Functions performing supervised uncertainty estimation.

"""
import json
import os
import pickle
from loguru import logger
from forestci import random_forest_error, calc_inbag
import os
import json
from tqdm import tqdm
os.environ["RAY_DISABLE_DASHBOARD"] = "1"
os.environ["RAY_USAGE_STATS_ENABLED"] = "0"
os.environ["RAY_memory_monitor_refresh_ms"] = "0"
os.environ["RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO"] ="0"

from autogluon.tabular import TabularPredictor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV as rcv
from sklearn.linear_model import Lasso, LassoCV
from sklearn.metrics import auc, roc_auc_score, roc_curve, average_precision_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from mapie.regression import MapieQuantileRegressor
MapieQuantileRegressor.quantile_estimator_params["LGBMRegressor"] = {
    "loss_name": "objective",
    "alpha_name": "alpha",
}

from lightgbm import LGBMRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import check_scoring


from utils.calibration_metrics import (
    calculate_Brier,
    calculate_ece,
    calculate_nll,
    calculate_nll_ece,
)
from utils.funs_feature_selection import (
    correlation_select_k_features,
    lasso_select_k_features,
    mutual_info_select_k_features,
)
from utils.funs_load_X_and_Y import load_MMLU_X_Y, load_X_Y
from utils.plat_scaling_self import PlatScaling
from utils.temperature_scaling_self import ModelWithTemperature

##########
import re

def _norm_text(s: str) -> str:
    s = "" if s is None else str(s)
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    # optional: remove punctuation (helps EM be less brittle)
    s = re.sub(r"[^\w\s]", "", s)
    return s


def normalize(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^a-z0-9 ]", "", s)
    return s

def exact_match_is_correct(preds, refs):
    """
    preds: list[str]
    refs: list[str] or list[list[str]] (aliases)
    """
    out = []
    for p, r in zip(preds, refs):
        p_norm = normalize(p)
        if isinstance(r, list):
            out.append(int(any(p_norm == normalize(rr) for rr in r)))
        else:
            out.append(int(p_norm == normalize(r)))
    return np.array(out, dtype=int)



def log_block_health(X, tag, max_bad_cols=20):
    # X can be torch or numpy
    if hasattr(X, "detach"):
        Xnp = X.detach().cpu().numpy()
    else:
        Xnp = np.asarray(X)

    finite = np.isfinite(Xnp)
    if finite.all():
        mx = float(np.max(np.abs(Xnp))) if Xnp.size else 0.0
        logger.info(f"[NUMERIC][{tag}] OK shape={Xnp.shape} max|x|={mx:.3e}")
        return True

    bad = ~finite
    bad_cols = np.where(bad.any(axis=0))[0]
    bad_rows = np.where(bad.any(axis=1))[0]

    logger.warning(
        f"[NUMERIC][{tag}] NON-FINITE! shape={Xnp.shape} "
        f"bad_cells={int(bad.sum())} bad_cols={len(bad_cols)} bad_rows={len(bad_rows)} "
        f"cols(first{max_bad_cols})={bad_cols[:max_bad_cols].tolist()} "
        f"rows(first5)={bad_rows[:5].tolist()}"
    )
    logger.warning(
        f"[NUMERIC][{tag}] bad_col_min={int(bad_cols.min())} bad_col_max={int(bad_cols.max())}"
    )
    return False


os.environ["TOKENIZERS_PARALLELISM"] = "true"
OUTDIR = os.environ.get("UQ_OUTDIR", "./test_output")
RF_CV = os.environ.get('RF_CV','none').lower()
LGBM_CV = os.environ.get('LGBM_CV','none').lower()
HEAD_TYPE = os.environ.get('HEAD_TYPE','rf').lower()
#METRIC = os.environ.get('METRIC','')
THRESHOLD = float(os.environ.get('THRESHOLD',0.3))

def threshold_sweep(y_cont,is_correct,pred_list,threshold):
    rows = []
    is_correct = np.asarray(is_correct, dtype=int).reshape(-1)
    base_acc = float(is_correct.mean())


    y_cont = np.asarray(y_cont).reshape(-1)
    for t in threshold:
        accept = (y_cont > t).astype(int)     # "good answer" label at threshold t
        coverage = float(accept.mean())       # == pos_rate 

        # Guard: if nobody accepted or everybody accepted
        if accept.min() == accept.max():
            accept_acc = np.nan
            reject_acc = np.nan
            precision = np.nan
            recall = np.nan
        else:
            accept_mask = accept == 1
            reject_mask = accept == 0

            accept_acc = float(is_correct[accept_mask].mean()) if accept_mask.any() else np.nan
            reject_acc = float(is_correct[reject_mask].mean()) if reject_mask.any() else np.nan

            # Precision/Recall where "positive" = correct, "predicted positive" = accept
            # precision = P(correct | accept)
            precision = accept_acc

            # recall = P(accept | correct)
            correct_mask = is_correct == 1
            recall = float(accept[correct_mask].mean()) if correct_mask.any() else np.nan
        y_binary = (y_cont>t).astype(int)
        pos_rate = float(y_binary.mean())
        ### AUC is undefined if only one class is present
        if y_binary.min()== y_binary.max():
            for name in pred_list:
                rows.append({'label_threshold':t , "pos_rate": pos_rate, "head_name":name, "auc_roc":np.nan , "auprc":np.nan})
            continue

        for name , score in pred_list.items():
            y_score = np.asarray(score).reshape(-1)
            auc = roc_auc_score(y_binary,y_score)
            auprc = average_precision_score(y_binary,y_score)
            rows.append({'label_threshold':t ,"base_accuracy": base_acc,
                "accept_accuracy": accept_acc,   # how often correct among accepted
                "reject_accuracy": reject_acc, "pos_rate": pos_rate,"precision":precision, "recall":recall, "head_name":name, "auc_roc":auc , "auprc":auprc})
    return pd.DataFrame(rows)



def train_supervised_calibration(model_type, dataset_name):

    with_entropy = True
    maintain_all_entropies = True

    if model_type == "llama_2_7b" or model_type == "llama_3_8b":
        num_dim = 4096
        other1_num_dim = 3072  # gemma 7b
        other2_num_dim = 2048  # gemma 2b
        other1_name = "other-7B-"
        other2_name = "other-2B-"
    elif model_type == "gemma_7b":
        num_dim = 3072
        other1_num_dim = 4096  # llama2 7b
        other2_num_dim = 5120  # llama2 13b
        other1_name = "other-7B-"
        other2_name = "other-13B-"

    (
        data_train_list,
        data_test_list,
        name_list,
        y_train,
        y_test,
        SU_test,
        ask4conf_test,
    ) = load_X_Y(dataset_name, model_type, with_entropy=with_entropy)
    for i, Xb in enumerate(data_train_list):
        log_block_health(Xb, f"train[{i}]::{name_list[i]}")
    for i, Xb in enumerate(data_test_list):
        log_block_health(Xb, f"test[{i}]::{name_list[i]}")

    # data_list, name_list, y, SU_scores = load_X_Y(dataset_name,model_type,with_entropy=with_entropy)
    output_dir = f"{OUTDIR}/" + dataset_name + "/" + model_type + "/"
    if with_entropy:
        output_dir += "P2_with_entropy/"
        if maintain_all_entropies:
            output_dir += "maintain_all_entropies/"
    else:
        output_dir += "P2_without_entropy/"

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    threshold = float(THRESHOLD)                   #0.3
    Y_train = pd.DataFrame(y_train)
    Y_train = Y_train.reset_index(drop=True)
    Y_test = pd.DataFrame(y_test)
    Y_test = Y_test.reset_index(drop=True)
    

    maintain_all_entropies = True
    features_from_saved_list = []
    feature_already_selected_list = []
    if maintain_all_entropies:
        for data_idx in range(len(data_train_list)):
            name = name_list[data_idx]
            # check if there are already features selected
            feature_file_name = output_dir + name + "_selected_features.json"
            if os.path.exists(feature_file_name):
                with open(feature_file_name, "r") as f:
                    feature_already_selected = json.load(f)
                feature_already_selected_list.append(feature_already_selected)
                features_from_saved_list.append(True)
                continue

            features_from_saved_list.append(False)
            if data_train_list[data_idx].shape[1] > min(
                num_dim, other1_num_dim, other2_num_dim
            ):
                if name_list[data_idx].startswith(other1_name):
                    if name_list[data_idx].startswith(
                        other1_name + "query-ans"
                    ):
                        feature_already_selected = list(
                            range(
                                2 * other1_num_dim,
                                data_train_list[data_idx].shape[1],
                            )
                        )
                    else:
                        feature_already_selected = list(
                            range(
                                other1_num_dim,
                                data_train_list[data_idx].shape[1],
                            )
                        )
                elif name_list[data_idx].startswith(other2_name):
                    if name_list[data_idx].startswith(
                        other2_name + "query-ans"
                    ):
                        feature_already_selected = list(
                            range(
                                2 * other2_num_dim,
                                data_train_list[data_idx].shape[1],
                            )
                        )
                    else:
                        feature_already_selected = list(
                            range(
                                other2_num_dim,
                                data_train_list[data_idx].shape[1],
                            )
                        )
                else:
                    if name_list[data_idx].startswith("query-ans"):
                        feature_already_selected = list(
                            range(
                                2 * num_dim, data_train_list[data_idx].shape[1]
                            )
                        )
                    else:
                        feature_already_selected = list(
                            range(num_dim, data_train_list[data_idx].shape[1])
                        )
            else:
                feature_already_selected = list(
                    range(data_train_list[data_idx].shape[1])
                )

            feature_already_selected_list.append(feature_already_selected)

    # ---- LASSO feature selection: robust against small feature sets ----
    lasso_feature_idx_list = []

    for idx, X_block in enumerate(data_train_list):
        n_feat_block = X_block.shape[1]
        already = feature_already_selected_list[idx]
        raw_k = 100

        # how many features are still available to select
        remaining = max(n_feat_block - len(already), 0)
        k = min(raw_k, remaining)

        logger.debug(
            f"[LASSO][train_supervised_calibration] block {idx}: "
            f"X_block.shape={X_block.shape}, "
            f"Y_train_len={len(Y_train)}, "
            f"raw_k={raw_k}, remaining={remaining}, k_used={k}"
        )

        if k <= 0:
            # nothing left to select for this block
            lasso_feature_idx_list.append([])
            continue
        try:
            log_block_health(X_block, f"pre_lasso[{idx}]::{name_list[idx]}")

            selected = lasso_select_k_features(
            X_block,
            Y_train,
            k=k,
            features_already_selected=already,
            features_from_saved=features_from_saved_list[idx],
            )
        except Exception as e:
            logger.exception(f"[FAIL] lasso_select_k_features failed on block {idx} name={name_list[idx]}: {e}")
            raise
        lasso_feature_idx_list.append(selected)
        feature_already_selected_list[idx] += list(selected)

    # ---- Mutual information feature selection: same safety checks ----
    mutual_features_list = []

    for idx, X_block in enumerate(data_train_list):
        n_feat_block = X_block.shape[1]
        already = feature_already_selected_list[idx]
        raw_k = 100

        remaining = max(n_feat_block - len(already), 0)
        k = min(raw_k, remaining)

        logger.debug(
            f"[MI][train_supervised_calibration] block {idx}: "
            f"X_block.shape={X_block.shape}, "
            f"Y_train_len={len(Y_train)}, "
            f"raw_k={raw_k}, remaining={remaining}, k_used={k}"
        )

        if k <= 0:
            mutual_features_list.append([])
            continue
        try:
            log_block_health(X_block, f"pre_mi[{idx}]::{name_list[idx]}")

            selected = mutual_info_select_k_features(
                X_block,
                Y_train,
                k=k,
                features_already_selected=already,
                features_from_saved=features_from_saved_list[idx],
            )
        except Exception as e:
            logger.exception(f"[FAIL] mutual_info_select_k_features failed on block {idx} name={name_list[idx]}: {e}")
            raise
        mutual_features_list.append(selected)
        feature_already_selected_list[idx] += list(selected)


    correlation_features_list = Parallel(n_jobs=-1, verbose=1)(
        delayed(correlation_select_k_features)(
            data_train_list[idx],
            Y_train,
            k=100,
            features_already_selected=feature_already_selected_list[idx],
            features_from_saved=features_from_saved_list[idx],
        )
        for idx in range(len(data_train_list))
    )

    for idx in range(len(data_train_list)):
        feature_already_selected_list[idx] += list(
            correlation_features_list[idx]
        )

    #import json

    for idx in range(len(feature_already_selected_list)):
        name = name_list[idx]
        save_path = output_dir + name + "_selected_features.json"
        if not features_from_saved_list[idx]:
            with open(save_path, "w") as f:
                json.dump(
                    [
                        int(feature)
                        for feature in feature_already_selected_list[idx]
                    ],
                    f,
                )

    def random_forest(X_train, Y_train, feature_already_selected, data_name):
        logger.info(f"using {HEAD_TYPE}")
        if HEAD_TYPE in {'rf','lgbm'}:
            model_file_name = output_dir + f"{data_name}_{HEAD_TYPE}.pkl"
            if os.path.exists(model_file_name):
                with open(model_file_name, "rb") as f:
                    reg = pickle.load(f)
                if not hasattr(reg, "_X_train_used"):
                    X_used = X_train[:, feature_already_selected]
                    reg._X_train_used = X_used
                if not hasattr(reg, "_Y_train_1d"):
                    y_train_1d = np.asarray(Y_train).reshape(-1)
                    reg._Y_train_1d = y_train_1d
                return reg
            logger.info(f"[HEAD] data_name={data_name} HEAD_TYPE={HEAD_TYPE} RF_CV={RF_CV} LGBM_CV={LGBM_CV}")
        X_used = X_train[:, feature_already_selected]
        y_train_1d = np.asarray(Y_train).reshape(-1)
        


        if HEAD_TYPE == 'lgbm':
            logger.info("using lgbm head")

            base = LGBMRegressor(n_estimators = 800,
                                 objective= 'huber',
                                 device_type="gpu",
                                 gpu_device_id=0,
                                 max_bin=255,
                                    learning_rate = 0.05,
                                    n_jobs=32,
                                    max_depth = -1,
                                    num_leaves= 127,
                                    subsample= 0.7,
                                    colsample_bytree=0.8,
                                    random_state = 0,
                                    min_child_samples=20,
                                    #min_split_gain=0.0,
                                    reg_alpha=0.01,
                                    reg_lambda=0.1,
                                    verbose=-1,
                                    #early_stopping_round = 50,
                                    )
                #reg.fit(X_used,y_train_1d)

                
            if LGBM_CV=='cv':
                logger.info('using LGBM with CV')
                param_dist= {
                    "n_estimators": [100,200, 400, 800,1200],
                    #"n_estimators": [2000,4000],
                    #"learning_rate": [0.005, 0.01, 0.03, 0.05, 0.1],
                    "learning_rate": [0.01, 0.03, 0.05, 0.1],
                    #"num_leaves": [15, 31, 63, 127, 255],
                    "num_leaves": [31, 63, 127,255] ,
                    #"max_depth": [-1, 4, 6, 8, 10, 14],
                    "max_depth": [-1, 4, 8, 10],
                    #"min_child_samples": [2, 5, 10, 20, 40, 80],
                    "min_child_samples": [5, 10, 20, 40],
                    #"min_child_weight" : [1e-3, 1e-2, 1e-1, 1, 10],
                    "min_split_gain" : [0.0, 1e-3, 1e-2, 1e-1 ],
                    "subsample": [0.6,0.7, 0.8, 1.0],
                    "subsample_freq" : [0,1,2,5],

                    #"colsample_bytree": [0.3,0.5,0.6,0.7,0.8,0.9, 1.0],
                    "colsample_bytree": [0.6,0.8,1.0],
                    #"reg_alpha": [0.0,1e-3,1e-2,1e-1, 1.0,5,10],
                    "reg_alpha": [0.0,1e-2,1e-1, 1.0],
                    #"reg_lambda": [0.0,1e-3,1e-2,1e-1, 1.0,5,10],
                    "reg_lambda": [0.0,1e-2,1e-1, 1.0],
                    #"feature_fraction_bynode": [0.5,0.7,0.9,1.0],
                    
                    }
                
                search = RandomizedSearchCV(estimator=base,
                                                param_distributions=param_dist,
                                                n_iter=80,
                                                cv=5,
                                                scoring='neg_root_mean_squared_error',
                                                n_jobs=1,
                                                verbose=0,)
                _n_fits = 80 * 5
                with tqdm(total=_n_fits, desc=f"CV {name[:15]}") as pbar:
                    _scorer = check_scoring(base, scoring='neg_root_mean_squared_error')
                    #_orig = search.scoring
                    def _tracked(est, X, y):
                        r = _scorer(est, X, y)
                        pbar.update(1)
                        return r
                    search.scoring = _tracked
                    search.fit(X_used, y_train_1d)
                #search.fit(X_used,y_train_1d)
                reg = search.best_estimator_
                reg._X_train_used = X_used
                reg._Y_train_1d = y_train_1d
                logger.info(f"[{data_name}] X_used.shape={X_used.shape}, y.shape={y_train_1d.shape}")
                logger.info(f"[{data_name}] y: min={y_train_1d.min():.4f} max={y_train_1d.max():.4f} "
                f"mean={y_train_1d.mean():.4f} std={y_train_1d.std():.6f} uniq={len(np.unique(y_train_1d))}")
                logger.info(f"The best hyperparameters for data {data_name} are {search.best_params_}")

                col_std = np.std(X_used, axis=0)
                logger.info(f"[{data_name}] X: finite={np.isfinite(X_used).mean():.6f} "
                f"zero_std_cols={(col_std==0).sum()}/{X_used.shape[1]} "
                f"std_min={col_std.min():.6e} std_max={col_std.max():.6e}")
                    #raise SystemExit(0)
                param_path = output_dir + f"{data_name}_{HEAD_TYPE}_LGBM_best_params.json"
                with open(param_path,"w") as f:
                    json.dump(search.best_params_, f , indent=2)
                logger.info(f"Best params for LGBM {HEAD_TYPE} saved to {param_path}")
                cv_res= pd.DataFrame(search.cv_results_)
                cv_res.to_csv(output_dir + f"{data_name}_{HEAD_TYPE}_cv_results_lgbm.csv", index=False)



                #reg.fit(X_used,y_train_1d)
                #reg._X_train_used = X_used
                #reg._Y_train_1d = y_train_1d

            else:
                reg = base
                reg.fit(X_used,y_train_1d)
                reg._X_train_used = X_used
                reg._Y_train_1d = y_train_1d

            if hasattr(reg, "feature_importances_"):
                imp = np.asarray(reg.feature_importances_, dtype=float)
                order = np.argsort(imp)[::-1]
                topk = min(30, len(order))

                imp_df = pd.DataFrame({
                        "rank": np.arange(1, topk + 1),
                        "feature_col_in_X_used": order[:topk],
                        "feature_idx_in_original_block": [int(feature_already_selected[i]) for i in order[:topk]],
                        "importance": imp[order[:topk]],
                    })
                imp_csv = output_dir + f"{data_name}_lgbm_feature_importance_top{topk}.csv"
                imp_df.to_csv(imp_csv, index=False)

                plt.figure(figsize=(10, 7))
                ytick = [str(int(feature_already_selected[i])) for i in order[:topk]][::-1]
                plt.barh(range(topk), imp[order[:topk]][::-1])
                plt.yticks(range(topk), ytick)
                plt.xlabel("feature_importances_")
                plt.ylabel("original feature index")
                plt.tight_layout()
                imp_png = output_dir + f"{data_name}_lgbm_feature_importance_top{topk}.png"
                plt.savefig(imp_png, dpi=200)
                plt.close()

        elif HEAD_TYPE == 'autogluon':
            logger.info('Using autogluon')
            num_cpus=2
            X_used = pd.DataFrame(X_train[:,feature_already_selected],columns=[f"f{i}" for i in range(len(feature_already_selected))])
            y_train_d = np.asarray(Y_train).reshape(-1)
            hyperparameters = {
                    "GBM": [
                    {"ag_args_fit": {"num_gpus": 0, "num_cpus": num_cpus}},
                    {"extra_trees": True, "ag_args": {"name_suffix": "XT"},
                    "ag_args_fit": {"num_gpus": 0, "num_cpus": num_cpus}},
                        ],
                    "CAT": [
                    {"ag_args_fit": {"num_gpus": 0, "num_cpus": num_cpus}},
                        ],
                    "XGB": [
                    {"ag_args_fit": {"num_gpus": 0, "num_cpus": num_cpus}},
                        ],

                     "RF": [{"criterion": "squared_error", "ag_args": {"name_suffix": "squared_error"},
                        "ag_args_fit": {"num_gpus": 0, "num_cpus": num_cpus}}],
                    "XT": [{"criterion": "squared_error", "ag_args": {"name_suffix": "squared_error"},
                        "ag_args_fit": {"num_gpus": 0, "num_cpus": num_cpus}}],
                    }

            Y_train_discrete = [1 if y > threshold else 0 for y in y_train_d]
            logger.info(f"The percentage of 1 in Y_train is {(sum(Y_train_discrete)/len(y_train_d))*100}")
                #X_used['y'] = Y_train_discrete
                #X_test_d = pd.DataFrame(X_test)
            X_used['y'] = y_train_d
            predictor_path = os.path.join(output_dir,f"{data_name}_autogluon_predictor")
            if os.path.exists(predictor_path):
                return ("autogluon",predictor_path)
                #### for classification autogluon
                #predictor = TabularPredictor(label='y',
                #                             problem_type='binary',
                #                             eval_metric='roc_auc',
                #                             path= predictor_path,
                #                             )
            predictor = TabularPredictor(label='y',
                                             problem_type='regression',
                                             eval_metric='root_mean_squared_error',
                                             #ag_args_fit={"disable_ray":True},
                                             path = predictor_path,)
            predictor.fit(train_data= X_used,
                              time_limit=1800,
                              holdout_frac=0.1,
                              presets="best_quality",
                              hyperparameters=hyperparameters,
                              fit_weighted_ensemble=True,
                              num_cpus= num_cpus,
                              num_gpus= 0,
                              verbosity=1,

                              )
            return ("autogluon",predictor_path)
                #proba = predictor.predict_proba(X_test_d)


        


            #if len(feature_already_selected) < 100:
            #        reg = RandomForestRegressor(
            #            n_estimators=100, random_state=0, max_depth=4, verbose=2,
            #        )

            
        elif HEAD_TYPE == 'rf' and RF_CV == 'cv':
                logger.info('Using random forest with CV')
                base_for = RandomForestRegressor(random_state = 0,verbose=2)

                param_dist = {'n_estimators' : [100,150,200,300,500,800,1000],
                            'max_depth' : [4,6,8,10,14,20,None],
                            'max_features' : ['sqrt','log2',0.1,0.3,0.5,0.7,None],
                            'min_samples_leaf' : [1,2,3,5,10,20],
                            'min_samples_split' : [2,5,10,20],
                            'max_samples' : [0.6,0.7,0.8,0.9,None],}
                
                search = rcv(param_distributions=param_dist,random_state=0,cv=5,n_iter=60,scoring='neg_mean_squared_error'
                            ,estimator=base_for,verbose=1,n_jobs=16,)
                logger.info(f"RF tuning rf on {data_name} with randomizedcv of 10*5 cv")
                X_used = X_train[:, feature_already_selected]
                y_train_1d = np.asarray(Y_train).reshape(-1)
                search.fit(X_used, y_train_1d)
                #search.fit(X_train[:, feature_already_selected], Y_train)
                reg = search.best_estimator_
                logger.info(f"The best hyperparameters in the grid for {data_name} : {search.best_params_}")
                reg._X_train_used = X_used
                reg._Y_train_1d = y_train_1d
                param_path = output_dir + f"{data_name}_{HEAD_TYPE}_best_params_rf.json"
                with open(param_path,"w") as f:
                    json.dump(search.best_params_, f , indent=2)
                logger.info(f"Best params for RF {HEAD_TYPE} saved to {param_path}")
                cv_res= pd.DataFrame(search.cv_results_)
                cv_res.to_csv(output_dir + f"{data_name}_{HEAD_TYPE}_cv_results_rf.csv", index=False)



                
                

                

        else:
                logger.info('using random forest')
                    
                reg = RandomForestRegressor(
                        n_estimators=150,
                        random_state=0,
                        max_depth=8,
                        verbose=1,
                        max_features='sqrt',
                    )

        #X_used = X_train[:, feature_already_selected]
        #y_train_1d = np.asarray(Y_train).reshape(-1)
                reg.fit(X_used, y_train_1d)
        #reg.fit(X_used, Y_train)
                reg._X_train_used = X_used
                reg._Y_train_1d = y_train_1d

        #reg.fit(X_train[:, feature_already_selected], Y_train)
        #reg._X_train_used = X_used
        #reg._Y_train_1d = y_train_1d


        with open(model_file_name, "wb") as f:
            pickle.dump(reg, f)
        return reg
    
    pre_sliced_data = []
    data_num = []
    for idx in range(len(data_train_list)):
        X_np = data_train_list[idx].detach().cpu().numpy()
        data_num.append(X_np)
        feat_idx = feature_already_selected_list[idx]
        pre_sliced_data.append(X_np[:, feat_idx])

# Convert Y_train once
    y_train_shared = np.asarray(Y_train).reshape(-1)

    for idx in range(len(pre_sliced_data)):
        logger.info(f"pre_sliced_data[{idx}] ({name_list[idx]}): shape={pre_sliced_data[idx].shape}, "
                f"n_selected_features={len(feature_already_selected_list[idx])}, "
                f"max_feat_idx={max(feature_already_selected_list[idx])}")


    reg_list = Parallel(n_jobs=1, verbose=10,max_nbytes="50M")(
        delayed(random_forest)(
            #pre_sliced_data[idx],
            data_num[idx],
            y_train_shared,
            feature_already_selected_list[idx],
            name_list[idx],
        )
        for idx in range(len(data_train_list))
    )

    # get the output of test data
    output_list = []

    TARGET_HEAD = "answerm last-token mid layer"
    #CIs_head = ["query-ans-last-token-mid", "answerm last-token mid layer","supervised-answer-entropy"
                #,"query-ave mid layer"
                #,"query-ave last layer"
                #,"query last-token mid layer"
                #,"query last-token last layer"
                #,"answerm-ave mid layer"
                #,"answerm-ave last layer"
                #,"answerm last-token last layer"
                #,"query-ans-ave-mid"
                #,"query-ans-ave-last"
                #,"query-ans-last-token-last"
                #,"Max Entropy"
                #,"Min Entropy"
                #,"Entropy Avg"
                #,"Entropy Std"
                #,"Max Prob"
                #,"Min Prob"
                #,"Prob Mean"
                #,"Prob Std"
                #,"Log Prob Mean"
                #,"Log Prob Std"
                #,"supervised-query-entropy"
                #,"supervised-query-answer-entropy"]
    CIs_head = list(name_list)  # compute CIs for ALL heads


    CIs_head = [
        name_list[i] for i in range(len(data_test_list))
    if data_test_list[i].shape[1] > 1
]
    ci_list = []
    ci_mean = None
    ci_std = None
    ci_name = None
    MAPIE_ALPHA = 0.05
    mapie_ci_rows = []

    # binarise labels as before
    Y_test_discrete = [1 if y > threshold else 0 for y in y_test]
    pos_rate = sum(Y_test_discrete) / len(Y_test_discrete)
    logger.info(f"[P2] Using classification threshold={threshold}, pos_rate={pos_rate:.3f}")
    try:
        idx_target = name_list.index(TARGET_HEAD)
    except ValueError:
        logger.info(f"The {TARGET_HEAD} for lgbm is not found in the {name_list}")
        idx_target = None
    
    lgbm_auc = None
    if idx_target is not None:
        X_train_block = data_train_list[idx_target]
        X_test_block = data_test_list[idx_target]
        feat_id = feature_already_selected_list[idx_target]
        if hasattr(X_train_block,"detach"):
            X_train_np = X_train_block.detach().cpu().numpy()
            X_test_np = X_test_block.detach().cpu().numpy()
        else:
            X_train_np = X_train_block
            X_test_np = X_test_block
        X_train_used = X_train_np[:,feat_id]
        X_test_used = X_test_np[:,feat_id]

        y_train_arr = np.asarray(y_train).reshape(-1)

    logger.info(f"Training lgbm on {TARGET_HEAD}, with X_train_used.shape {X_train_used.shape}") 
    lgbm = LGBMRegressor(n_estimators = 300,
                         learning_rate=0.05,
                         device = "gpu",
                         gpu_device_id = 1,
                         max_bin=63,
                         max_depth = -1,
                         num_leaves=31,
                         subsample=0.8,
                         colsample_bytree= 0.8,
                         random_state= 0,
                         n_jobs=32,)
    lgbm.fit(X_train_used,y_train_arr)
    y_pred_lgbm = lgbm.predict(X_test_used)
    y_test_bin = np.array(Y_test_discrete)
    lgbm_auc = auc(*roc_curve(y_test_bin,y_pred_lgbm)[:2])
    logger.info(f"The LGBM AUC for {TARGET_HEAD} is {lgbm_auc:.4f}")
    lgbm_path = output_dir + "lgbm_answerm_last_token_mid_pred.csv"
    pd.DataFrame({"y_true_cont":np.array(y_test).reshape(-1),
                  "y_true_bin":y_test_bin,
                  "y_pred_lgbm":y_pred_lgbm}).to_csv(lgbm_path,index=False)
    logger.info(f"Saved LGBM predictions to {lgbm_path}") 
    used_name =[]
    best_model_per_head = []
    predictor_path_per_head=[]
    for idx, X_test in enumerate(data_test_list):
        name = name_list[idx]


        
        X_np = X_test.detach().cpu().numpy() if hasattr(X_test, "detach") else X_test

        if X_np.shape[1] > 1:
            feat_idx = feature_already_selected_list[idx]
            X_sub_test = X_np[:, feat_idx]

            if HEAD_TYPE=='autogluon':
                
                tag, predictor_path = reg_list[idx]
                assert tag == 'autogluon'
                X_test_d = pd.DataFrame(X_sub_test,columns=[f"f{i}" for i in range(len(feat_idx))])
                predictor = TabularPredictor.load(predictor_path)
                best_model = predictor.model_best
                best_model_per_head.append(best_model)
                predictor_path_per_head.append(predictor_path)
                lb_val = predictor.leaderboard(silent=True)
                lb_val.to_csv(os.path.join(predictor_path,"leaderboard_val.csv"),index=False)
                test_df = X_test_d.copy()
                ### classification for autogluon
                test_df['y'] = np.array(y_test).reshape(-1)
                #test_df['y'] = np.array(Y_test_discrete)
                lb_test = predictor.leaderboard(test_df,silent=True)
                lb_test.to_csv(os.path.join(predictor_path,"leaderboard_test.csv"),index= False)
                #####remove if want classification to work (autogluon)
                y_pred = predictor.predict(X_test_d)
                output = y_pred.to_numpy() if hasattr(y_pred,"to_numpy") else np.asarray(y_pred)
                #proba = predictor.predict_proba(X_test_d)
                #if 1 in proba.columns:
                #    output=proba[1].to_numpy()
                #elif '1' in proba.columns:
                #    output = proba['1'].to_numpy()
                #else:
                #    output = proba.iloc[:,1].to_numpy()
                reg = None


            else:
                reg = reg_list[idx]
                X_sub = X_sub_test
                best_model_per_head.append('')
                predictor_path_per_head.append('')

            
                y_pred = reg.predict(X_sub_test)
                output = y_pred
            #if ( reg is not None and
            #name in CIs_head
            #and hasattr(reg, "_X_train_used")
            #and hasattr(reg, "_Y_train_1d")

        #):
            if not hasattr(reg,"_X_train_used"):
                reg._X_train_used = X_train[:, feature_already_selected[idx]]
            X_sub_train = reg._X_train_used
            y_train_1d = reg._Y_train_1d

            base_mapie = LGBMRegressor(n_estimators = 800,
                                 objective= 'quantile',
                                 device="gpu",
                                 gpu_device_id=0,
                                 max_bin=127,
                                 alpha=0.5,
                                    learning_rate = 0.05,
                                    max_depth = -1,
                                    num_leaves= 127,
                                    subsample= 0.7,
                                    colsample_bytree=0.8,
                                    random_state = 0,
                                    min_child_samples=20,
                                    #min_split_gain=0.0,
                                    reg_alpha=0.01,
                                    reg_lambda=0.1,
                                    verbose=-1,
                                    #early_stopping_round = 50,
                                    )

            mapie = MapieQuantileRegressor(
                estimator=base_mapie,
                method="quantile",
                cv="split",                       ###replace with "prefit"
                #n_jobs=-1,
                alpha= MAPIE_ALPHA
            )

            mapie.fit(X_sub_train, y_train_1d,calib_size=0.3,random_state=0)

            y_pred_mapie, y_pis = mapie.predict(
                X_sub_test,
                #alpha=MAPIE_ALPHA,
                )
                # y_pis shape: (n_test, 1, 2)  -> lower = [:,0,0], upper = [:,0,1]
            ci_lower_m_raw = y_pis[:,0,0]
            ci_upper_m_raw = y_pis[:,1,0]
            ci_lower_m = np.clip(y_pis[:, 0, 0],0.0,1.0)
            ci_upper_m = np.clip(y_pis[:, 1, 0],0.0,1.0)

                
            y_true_cont = np.asarray(y_test)  # same target the RF learned
            y_true_bin = np.array(Y_test_discrete)

            for i in range(len(y_pred_mapie)):
                mapie_ci_rows.append(
                    {
                        "idx": int(i),
                        "name": name,
                        "pred": float(y_pred_mapie[i]),
                        "ci_lower_mapie": float(ci_lower_m[i]),
                        "ci_upper_mapie": float(ci_upper_m[i]),

                        "ci_width_mapie": float(ci_upper_m[i] - ci_lower_m[i]),
                        "ci_width_mapie_raw": float(ci_upper_m_raw[i] - ci_lower_m_raw[i]),
                        "y_true_cont": float(y_true_cont[i]),
                        "y_bin": int(y_true_bin[i]),
                    }
                    )



            # Jackknife CI 
            if reg is not None and name in CIs_head and hasattr(reg, "_X_train_used") and hasattr(reg, "estimators_"):
                try:
                    X_sub_train = reg._X_train_used
                    n_train = X_sub_train.shape[0]
                    logger.info(f"[Jackknife] ENTERING for head={name}, "
                    f"X_sub_train.shape={X_sub_train.shape}, "
                    f"X_sub_test.shape={X_sub_test.shape}, "
                    f"n_estimators={reg.n_estimators}, "
                    f"actual_trees={len(reg.estimators_)}")

                    #inbag = calc_inbag(n_train, reg)

                    logger.debug(
                        f"[Jackknife] head={name}, "
                        f"X_sub_train.shape={X_sub_train.shape}, "
                        f"X_sub_test.shape={X_sub_test.shape}"
                    )

                    # tree-wise predictions
                    trees_preds = np.vstack(
                        [est.predict(X_sub_test) for est in reg.estimators_]
                    )
                    mean_pred = trees_preds.mean(axis=0)
                    std_pred = trees_preds.std(axis=0, ddof=1)

                    ci_mean = mean_pred
                    ci_std = std_pred
                    ci_name = name
                    logger.info(f"The jacknife var calculated successfully {std_pred.mean():.4f}")

                    # forestci jackknife variance
                    #var_test = random_forest_error(reg, X_sub_train.shape, X_sub_test,inbag= None, calibrate=False,)
                    try:
                        inbag = calc_inbag(n_train, reg)
                        logger.info(f"The inbag calculated successfully , the shape of inbag is {inbag.shape}")
                        var_test = random_forest_error(reg, X_sub_train.shape, X_sub_test,inbag= inbag, calibrate=True,)
                        logger.info(f"The forest variance (jacknife ) calculated successfully , the range of the variance is {var_test.min():.4f} : {var_test.max():.4f}")

                    except Exception as expe:
                        logger.warning(f"the jacknife variance failed to calculate {expe}")
                        logger.warning("falling back to standard trees variance")
                        var_test = std_pred ** 2

                    sd_test = np.sqrt(np.maximum(var_test, 0))
                    z = 1.96
                    ci_lower_j = np.clip(y_pred - z * sd_test,0.0,1.0)
                    ci_upper_j = np.clip(y_pred + z * sd_test,0.0,1.0)

                    y_true_bin = np.array(Y_test_discrete)
                    y_true_cont = np.asarray(y_test)
                    for i in range(len(y_pred)):
                        ci_list.append(
                            {
                                "idx": int(i),
                                "name": name,
                                "pred": float(y_pred[i]),
                                "ci_lower": float(ci_lower_j[i]),
                                "ci_upper": float(ci_upper_j[i]),
                                "ci_width": float(ci_upper_j[i] - ci_lower_j[i]),
                                "y_true_cont": float(y_true_cont[i]),
                                "y_bin": int(y_true_bin[i]),
                            }
                        )

                except Exception as e:
                    
                    logger.warning(f"[Jackknife] failed for head {name}: {e}")
        else:
            # degenerate 1-dim case
            output = -X_np.reshape(-1)
            if HEAD_TYPE=='autogluon':
                best_model_per_head.append("")
                predictor_path_per_head.append("")

        output_list.append(output)
        used_name.append(name)

    # save jackknife CI 
    if ci_list:
        ci_df = pd.DataFrame(ci_list)
        ci_path_j = output_dir + f"CIs_{name}_{HEAD_TYPE}.csv"
        ci_df.to_csv(ci_path_j, index=False)
        logger.info(
            f"the confidence intervals (jacknife) for the head {CIs_head} "
            f"are saved in {ci_path_j}"
        )

    if mapie_ci_rows:
        mapie_df = pd.DataFrame(mapie_ci_rows)
        mapie_path = output_dir + f"CIs_MAPIE_{name}_{HEAD_TYPE}.csv"
        mapie_df.to_csv(mapie_path, index=False)
        logger.info(
            f"[MAPIE] Saved MAPIE CIs for head '{CIs_head}' to {mapie_path}"
        )


    aucs = []
    fprs = []
    tprs = []
    for idx, output in enumerate(output_list):
        fpr, tpr, _ = roc_curve(Y_test_discrete, output)
        roc_auc = auc(fpr, tpr)
        aucs.append(roc_auc)
        fprs.append(fpr)
        tprs.append(tpr)

    # simple SD-based CI dump for the head (if we computed it)
    if ci_mean is not None and ci_std is not None:
        z = 1.96
        ci_lower = ci_mean - z * ci_std
        ci_upper = ci_mean + z * ci_std

        ci_df2 = pd.DataFrame(
            {
                "name": name,
                "rf_mean": ci_mean,
                "rf_std": ci_std,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "y_true_cont": y_test,
                "y_binary": Y_test_discrete,
            }
        )
        ci_path = output_dir + f"{ci_name}_{HEAD_TYPE}_ci.csv"
        ci_df2.to_csv(ci_path, index=False)
        logger.info(f"saved the (tree-SD) CIs for head '{ci_name}' to {ci_path}")

    #results_names = list(used_name)
    #results_aucs = list(aucs)
    #ag_best = list(best_model_per_head)
    #ag_path = list(predictor_path_per_head)


    if SU_test is not None:
        SU_fpr, SU_tpr, SU_thresholds = roc_curve(Y_test_discrete, SU_test)
        SU_roc_auc = auc(SU_fpr, SU_tpr)
        fprs.append(SU_fpr)
        tprs.append(SU_tpr)
        aucs.append(SU_roc_auc)
        used_name.append("Semantic entropy")

    if ask4conf_test is not None:
        ask4conf_fpr, ask4conf_tpr, ask4conf_thresholds = roc_curve(
            Y_test_discrete, ask4conf_test
        )
        ask4conf_roc_auc = auc(ask4conf_fpr, ask4conf_tpr)
        fprs.append(ask4conf_fpr)
        tprs.append(ask4conf_tpr)
        aucs.append(ask4conf_roc_auc)
        used_name.append("Ask4Conf")

    logger.info(f"The name list is {used_name}, with aucs {aucs}")

    # save the results
    results = pd.DataFrame({"model":used_name,"auc": aucs})
    if HEAD_TYPE == 'autogluon':
        results['ag_best_model'] = best_model_per_head
        results['ag_predictor_path'] = predictor_path_per_head
        file_name = output_dir + "p2_autogluon_results.csv"
        
    elif HEAD_TYPE in ({'rf','lgbm'}):
        file_name = output_dir + f"p2_results_{HEAD_TYPE}.csv"
        if lgbm_auc is not None:
            results = pd.concat([results,pd.DataFrame({"model":[TARGET_HEAD+"LGBM"],"auc":[lgbm_auc]}),],ignore_index=True)
            logger.info(f"LGBM auc score {lgbm_auc}, stored in {file_name}")
    else:
        raise ValueError('headtype is not defined')
        
    results.to_csv(file_name, index=False)
    logger.info(f"p2_results saved to {file_name}")


def train_supervised_calibration_mmlu(
    model_type, dataset_name="mmlu", mmlu_tasks="all"
):
    with_entropy = True
    model_name = model_type

    if model_name == "llama_2_7b" or model_name == "llama_3_8b":
        num_dim = 4096
        other1_num_dim = 3072  # gemma 7b
        other2_num_dim = 2048  # gemma 2b
        other1_name = "other-7B-"
        other2_name = "other-2B-"
    elif model_name == "gemma_7b":
        num_dim = 3072
        other1_num_dim = 4096  # llama2 7b
        other2_num_dim = 5120  # llama2 13b
        other1_name = "other-7B-"
        other2_name = "other-13B-"

    if dataset_name == "mmlu":
        data_train_list, name_list, y_train, _ = load_MMLU_X_Y(
            phase="test",
            model_name=model_name,
            with_entropy=with_entropy,
            MMLU_TASKS=mmlu_tasks,
        )
        #data_test_list, _, y_test, ask4conf_score = load_MMLU_X_Y(
        data_test_list, name_list_test, y_test, ask4conf_score = load_MMLU_X_Y(
            phase="validation",
            model_name=model_name,
            with_entropy=with_entropy,
            MMLU_TASKS=mmlu_tasks,
        )
        block_names_train = name_list[:len(data_train_list)]
        block_names_test = name_list_test[:len(data_test_list)]
        if len(data_test_list) != len(data_train_list):
            logger.warning(f"The block count mismatch train {len(data_train_list)} vs test {len(data_test_list)}")
        if 'name_list_test' in locals() and (name_list != name_list_test):
            logger.warning(f"train/test blocks differ in order or membership train {name_list[:5]}")
            logger.warning(f"\n test {name_list_test[:5]}")


        

        output_dir = f"{OUTDIR}/MMLU/" + model_name + "/" + mmlu_tasks + "/"

    if with_entropy:
        output_dir += f"P2_with_entropy_{HEAD_TYPE}/"
    else:
        output_dir += f"P2_without_entropy_{HEAD_TYPE}/"

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    Y_train = pd.DataFrame(y_train)
    Y_train = Y_train.reset_index(drop=True)
    Y_test = pd.DataFrame(y_test)
    Y_test = Y_test.reset_index(drop=True)

    maintain_all_entropies = True
    features_from_saved_list = []
    feature_already_selected_list = []
    if maintain_all_entropies:
        
        for data_idx in range(len(data_train_list)):
            name = block_names_train[data_idx]
            # check if there are already features selected
            feature_file_name = output_dir + name + "_selected_features.json"
            if os.path.exists(feature_file_name):
                with open(feature_file_name, "r") as f:
                    feature_already_selected = json.load(f)
                feature_already_selected_list.append(feature_already_selected)
                features_from_saved_list.append(True)
                continue

            features_from_saved_list.append(False)
            if data_train_list[data_idx].shape[1] > min(
                num_dim, other1_num_dim, other2_num_dim
            ):
                if name_list[data_idx].startswith(other1_name):
                    if name_list[data_idx].startswith(
                        other1_name + "query-ans"
                    ):
                        feature_already_selected = list(
                            range(
                                2 * other1_num_dim,
                                data_train_list[data_idx].shape[1],
                            )
                        )
                    else:
                        feature_already_selected = list(
                            range(
                                other1_num_dim,
                                data_train_list[data_idx].shape[1],
                            )
                        )
                elif name_list[data_idx].startswith(other2_name):
                    if name_list[data_idx].startswith(
                        other2_name + "query-ans"
                    ):
                        feature_already_selected = list(
                            range(
                                2 * other2_num_dim,
                                data_train_list[data_idx].shape[1],
                            )
                        )
                    else:
                        feature_already_selected = list(
                            range(
                                other2_num_dim,
                                data_train_list[data_idx].shape[1],
                            )
                        )
                else:
                    if name_list[data_idx].startswith("query-ans"):
                        feature_already_selected = list(
                            range(
                                2 * num_dim, data_train_list[data_idx].shape[1]
                            )
                        )
                    else:
                        feature_already_selected = list(
                            range(num_dim, data_train_list[data_idx].shape[1])
                        )
            else:
                feature_already_selected = list(
                    range(data_train_list[data_idx].shape[1])
                )

            feature_already_selected_list.append(feature_already_selected)

    #LASSO feature selection
    lasso_feature_idx_list = []

    for idx, X_block in enumerate(data_train_list):
        n_feat_block = X_block.shape[1]
        already = feature_already_selected_list[idx]
        raw_k = 100

        # how many features are still available to select
        remaining = max(n_feat_block - len(already), 0)
        k = min(raw_k, remaining)

        logger.debug(
            f"[LASSO][train_supervised_calibration_mmlu] block {idx}: "
            f"X_block.shape={X_block.shape}, "
            f"Y_train_len={len(Y_train)}, "
            f"raw_k={raw_k}, remaining={remaining}, k_used={k}"
        )

        if k <= 0:
            # nothing left to select for this block
            lasso_feature_idx_list.append([])
            continue

        selected = lasso_select_k_features(
            X_block,
            Y_train,
            k=k,
            features_already_selected=already,
            features_from_saved=features_from_saved_list[idx],
        )
        lasso_feature_idx_list.append(selected)
        feature_already_selected_list[idx] += list(selected)

    #Mutual information feature selection
    mutual_features_list = []

    for idx, X_block in enumerate(data_train_list):
        n_feat_block = X_block.shape[1]
        already = feature_already_selected_list[idx]
        raw_k = 100

        remaining = max(n_feat_block - len(already), 0)
        k = min(raw_k, remaining)

        logger.debug(
            f"[MI][train_supervised_calibration_mmlu] block {idx}: "
            f"X_block.shape={X_block.shape}, "
            f"Y_train_len={len(Y_train)}, "
            f"raw_k={raw_k}, remaining={remaining}, k_used={k}"
        )

        if k <= 0:
            mutual_features_list.append([])
            continue

        selected = mutual_info_select_k_features(
            X_block,
            Y_train,
            k=k,
            features_already_selected=already,
            features_from_saved=features_from_saved_list[idx],
        )
        mutual_features_list.append(selected)
        feature_already_selected_list[idx] += list(selected)


    correlation_features_list = Parallel(n_jobs=-1, verbose=1)(
        delayed(correlation_select_k_features)(
            data_train_list[idx],
            Y_train,
            k=100,
            features_already_selected=feature_already_selected_list[idx],
            features_from_saved=features_from_saved_list[idx],
        )
        for idx in range(len(data_train_list))
    )

    for idx in range(len(data_train_list)):
        feature_already_selected_list[idx] += list(
            correlation_features_list[idx]
        )

    for idx in range(len(feature_already_selected_list)):
        name = block_names_train[idx]
        save_path = output_dir + name + "_selected_features.json"
        if not features_from_saved_list[idx]:
            with open(save_path, "w") as f:
                json.dump(
                    [
                        int(feature)
                        for feature in feature_already_selected_list[idx]
                    ],
                    f,
                )

    def random_forest(X_train, Y_train, feature_already_selected, data_name):
        logger.info(f"Loading file for mmlu with {HEAD_TYPE} for {data_name} ")
        if HEAD_TYPE in {"lgbm","rf"}:
            model_file_name = output_dir +f"{data_name}_{HEAD_TYPE}.pkl"
        #rf_file_name = output_dir + data_name + "_random_forest.pkl"
            if os.path.exists(model_file_name):
        #if os.path.exists(rf_file_name):
                with open(model_file_name, "rb") as f:
                    reg = pickle.load(f)
                if not hasattr(reg, "_X_train_used"):
                    reg._X_train_used = X_train[:, feature_already_selected]
                if not hasattr(reg, "_Y_train_1d"):
                    reg._Y_train_1d = np.asarray(Y_train).reshape(-1)

                return reg
        #elif len(feature_already_selected) < 100:
        #    reg = RandomForestRegressor(
        #        n_estimators=100, random_state=0, max_depth=4, verbose=2
        #    )
        X_used = X_train[:, feature_already_selected]
        y_train_1d = np.array(Y_train).reshape(-1)
        logger.info(f"MMLU with {data_name} with shape: {X_used.shape} and {HEAD_TYPE}")

        if HEAD_TYPE=='lgbm':
            base = LGBMRegressor(n_estimators = 800,
                                 objective= 'huber',
                                 device_type="gpu",
                                 gpu_device_id=0,
                                 max_bin=255,
                                    learning_rate = 0.05,
                                    n_jobs=32,
                                    max_depth = -1,
                                    num_leaves= 127,
                                    subsample= 0.7,
                                    colsample_bytree=0.8,
                                    random_state = 0,
                                    min_child_samples=20,
                                    #min_split_gain=0.0,
                                    reg_alpha=0.01,
                                    reg_lambda=0.1,
                                    verbose=-1,
                                    #early_stopping_round = 50,
                                    )
            if LGBM_CV=='cv':
                logger.info('using LGBM with CV')
                param_dist= {
                    "n_estimators": [100,200, 400, 800,1200],
                    #"n_estimators": [2000,4000],
                    #"learning_rate": [0.005, 0.01, 0.03, 0.05, 0.1],
                    "learning_rate": [0.01, 0.03, 0.05, 0.1],
                    #"num_leaves": [15, 31, 63, 127, 255],
                    "num_leaves": [31, 63, 127,255] ,
                    #"max_depth": [-1, 4, 6, 8, 10, 14],
                    "max_depth": [-1, 4, 8, 10],
                    #"min_child_samples": [2, 5, 10, 20, 40, 80],
                    "min_child_samples": [5, 10, 20, 40],
                    #"min_child_weight" : [1e-3, 1e-2, 1e-1, 1, 10],
                    "min_split_gain" : [0.0, 1e-3, 1e-2, 1e-1 ],
                    "subsample": [0.6,0.7, 0.8, 1.0],
                    "subsample_freq" : [0,1,2,5],

                    #"colsample_bytree": [0.3,0.5,0.6,0.7,0.8,0.9, 1.0],
                    "colsample_bytree": [0.6,0.8,1.0],
                    #"reg_alpha": [0.0,1e-3,1e-2,1e-1, 1.0,5,10],
                    "reg_alpha": [0.0,1e-2,1e-1, 1.0],
                    #"reg_lambda": [0.0,1e-3,1e-2,1e-1, 1.0,5,10],
                    "reg_lambda": [0.0,1e-2,1e-1, 1.0],
                    #"feature_fraction_bynode": [0.5,0.7,0.9,1.0],
                    
                    
                    }
                search = RandomizedSearchCV(estimator=base,
                                                param_distributions=param_dist,
                                                n_iter=80,
                                                cv=5,
                                                scoring='neg_root_mean_squared_error',
                                                n_jobs=1,
                                                verbose=0,)

                _n_fits = 80 * 5
                with tqdm(total=_n_fits, desc=f"CV {name[:15]}") as pbar:
                    _scorer = check_scoring(base, scoring='neg_root_mean_squared_error')
                    #_orig = search.scoring
                    def _tracked(est, X, y):
                        r = _scorer(est, X, y)
                        pbar.update(1)
                        return r
                    search.scoring = _tracked
                    search.fit(X_used, y_train_1d)
                #search.fit(X_used,y_train_1d)
                reg = search.best_estimator_
                reg._X_train_used = X_used
                reg._Y_train_1d = y_train_1d

                logger.info(f"The best LGBM params are {search.best_params_}")
                param_path = output_dir + f"{data_name}_{HEAD_TYPE}_lgbm_best_params.json"
                with open(param_path,"w") as f:
                    json.dump(search.best_params_,f, indent=2)
                cv_res = pd.DataFrame(search.cv_results_)
                cv_res.to_csv(output_dir + f"{data_name}_{HEAD_TYPE}_LGBM_CV_results.csv")
            else:
                reg= base
                reg.fit(X_used,y_train_1d)
                reg._X_train_used = X_used
                reg._Y_train_1d = y_train_1d

        elif HEAD_TYPE=="autogluon":
            logger.info(f"MMLU using autogluon")
            num_cpus = 2
            X_df =  pd.DataFrame(X_used, columns = [f"f{i}" for i in range(X_used.shape[1])])
            X_df['y'] = y_train_1d
            predictor_path = os.path.join(output_dir + f"{data_name}_autogluon_predictor")
            if os.path.exists(predictor_path):
                return ("autogluon", predictor_path)

            hyperparameters = {
                "GBM": [
                    {"ag_args_fit": {"num_gpus": 0, "num_cpus": num_cpus}},
                    {"extra_trees": True, "ag_args": {"name_suffix": "XT"},
                     "ag_args_fit": {"num_gpus": 0, "num_cpus": num_cpus}},
                ],
                "CAT": [{"ag_args_fit": {"num_gpus": 0, "num_cpus": num_cpus}}],
                "XGB": [{"ag_args_fit": {"num_gpus": 0, "num_cpus": num_cpus}}],
                "RF": [{"criterion": "squared_error",
                        "ag_args": {"name_suffix": "squared_error"},
                        "ag_args_fit": {"num_gpus": 0, "num_cpus": num_cpus}}],
                "XT": [{"criterion": "squared_error",
                        "ag_args": {"name_suffix": "squared_error"},
                        "ag_args_fit": {"num_gpus": 0, "num_cpus": num_cpus}}],
            }
            predictor = TabularPredictor(label = 'y', problem_type='regression',
            eval_metric = 'root_mean_squared_error',
            path = predictor_path,
            )
            predictor.fit(train_data=X_df,time_limit=1800,holdout_frac=0.1,presets="best_quality",hyperparameters=hyperparameters,
            fit_weighted_ensemble=True,num_cpus=num_cpus, num_gpus=0, verbosity=1,)
            return ("autogluon",predictor_path)

        elif HEAD_TYPE=='rf' and RF_CV=='cv':
            logger.info(f"starting for RF with cv")
            base_rf = RandomForestRegressor(random_state=0,verbose=1)
            param_dist = {'n_estimators':[100,150,200,300,500,800],
            'max_depth':[4,6,8,10,14,20,None],
            'max_features' : ['sqrt','log2',0.1,0.3,0.5,0.7,None],
            'min_samples_leaf': [1,2,3,5,10,20],
            'min_samples_split': [2,5,10,20],
            'max_samples': [0.6,0.7,0.9,0.8,None],
            } 
            search = rcv(estimator = base_rf,param_distributions=param_dist,
            verbose=1,random_state=0,
             scoring='neg_root_mean_squared_error',n_jobs=16,
             cv=5,
             n_iter=60,)

            search.fit(X_used,y_train_1d)
            reg = search.best_estimator_
            reg._X_train_used = X_used
            reg._Y_train_1d = y_train_1d
            logger.info(f"The best params for rf (MMLU): {search.best_params_}")
            params_path = output_dir + f'{data_name}_{HEAD_TYPE}_best_params_rf.json'

            with open(params_path,'w') as f:
                json.dump(search.best_params_,f,indent=2)
            cv_res = pd.DataFrame(search.cv_results_)
            cv_res.to_csv(output_dir + f"{data_name}_{HEAD_TYPE}_cv_results_rf.csv", index= False)
        else:
            logger.info(f"Using Rf for MMLU")
            reg= RandomForestRegressor(n_estimators=150,random_state=0,verbose=1,max_depth=8,max_features='sqrt',)
            reg.fit(X_used,y_train_1d)
            reg._X_train_used= X_used
            reg._Y_train_1d = y_train_1d

            ##SAVE the results
        if HEAD_TYPE in ('lgbm','rf'):
            base_model_file = output_dir + f"{data_name}_{HEAD_TYPE}.pkl"
            with open(base_model_file,'wb') as f:
                pickle.dump(reg,f)
        return reg









        #else:
        #    reg = RandomForestRegressor(
        #        n_estimators=150,
        #        random_state=0,
        #        max_depth=8,
        #        verbose=2,
        #        max_features=45,
        #    )

        #reg.fit(X_train[:, feature_already_selected], Y_train)

        ### integrating jacknife estimator (saving the training features)
        #X_used = X_train[:,feature_already_selected]
        #reg.fit(X_used,Y_train)

        #reg._X_train_used = X_used

        #with open(rf_file_name, "wb") as f:
        #    pickle.dump(reg, f)
        #return reg

    pre_sliced_data = []
    data_num=[]
    for idx in range(len(data_train_list)):
        X_np = data_train_list[idx].detach().cpu().numpy()
        data_num.append(X_np)
        feat_idx = feature_already_selected_list[idx]
        pre_sliced_data.append(X_np[:, feat_idx])

# Convert Y_train once
    y_train_shared = np.asarray(Y_train).reshape(-1)

    reg_list = Parallel(n_jobs=1, verbose=10, max_nbytes="50M")(
        delayed(random_forest)(
            #pre_sliced_data[idx],
            data_num[idx],
            y_train_shared,
            feature_already_selected_list[idx],
            block_names_train[idx],
        )
        for idx in range(len(data_train_list))
    )
    logger.info("reg list built , moving to the prediction phase")
    logger.info(f"output_dir = {output_dir}")

    # get the output of test data
    #output_list = []
    #used_names= []
    #### making changes for the jacknife estiamtor integration
    #TARGET_HEAD= 'answerm last-token mid layer'
    #ci_list=[]
    #Y_test_discrete = list(y_test)
    #name = name_list[idx]

    output_list = []
    used_names = []
    TARGET_HEAD = "answerm last-token mid layer"
    #CIs_head = ["query-ans-last-token-mid", "answerm last-token mid layer","supervised-answer-entropy"
    #            ,"query-ave mid layer"
    #            ,"query-ave last layer"
    #            ,"query last-token mid layer"
    #            ,"query last-token last layer"
    #            ,"answerm-ave mid layer"
    #            ,"answerm-ave last layer"
    #            ,"answerm last-token last layer"
    #            ,"query-ans-ave-mid"
    #            ,"query-ans-ave-last"
    #            ,"query-ans-last-token-last"
    #            ,"Max Entropy"
    #            ,"Min Entropy"
    #            ,"Entropy Avg"
    #            ,"Entropy Std"
    #            ,"Max Prob"
    #            ,"Min Prob"
    #            ,"Prob Mean"
    #            ,"Prob Std"
    #            ,"Log Prob Mean"
    #            ,"Log Prob Std"
    #            ,"supervised-query-entropy"
    #            ,"supervised-query-answer-entropy"]
    CIs_head = list(name_list)  # compute CIs for ALL heads

    CIs_head = [
    name_list[i] for i in range(len(data_test_list))
    if data_test_list[i].shape[1] > 1
]
    ci_list = []
    mapie_ci_rows = []
    
    Y_test_discrete = np.asarray(y_test).astype(int).ravel()
    threshold = float(THRESHOLD)
    
    for idx, X_test in enumerate(data_test_list):
        X_np = X_test.detach().cpu().numpy()
        name = block_names_test[idx]
        reg = None
        
        if X_np.shape[1] > 1:
            feat_idx = feature_already_selected_list[idx]
            X_sub_test = X_np[:, feat_idx]
            
            if HEAD_TYPE == 'autogluon':
                tag, predictor_path = reg_list[idx]
                assert tag == 'autogluon'
                X_test_d = pd.DataFrame(X_sub_test, columns=[f"f{i}" for i in range(len(feat_idx))])
                predictor = TabularPredictor.load(predictor_path)
                y_pred = predictor.predict(X_test_d)
                output = y_pred.to_numpy() if hasattr(y_pred, "to_numpy") else np.asarray(y_pred)
            else:
                reg = reg_list[idx]
                y_pred = reg.predict(X_sub_test)
                output = y_pred
            
            # MAPIE CIs (RF/LGBM only)
            if (reg is not None and name in CIs_head
                and hasattr(reg, "_X_train_used") and hasattr(reg, "_Y_train_1d")):
                try:
                    base_mapie = LGBMRegressor(n_estimators = 800,
                                 objective= 'quantile',
                                 device="gpu",
                                 gpu_device_id=0,
                                 max_bin=127,
                                 alpha=0.5,
                                    learning_rate = 0.05,
                                    max_depth = -1,
                                    num_leaves= 127,
                                    subsample= 0.7,
                                    colsample_bytree=0.8,
                                    random_state = 0,
                                    min_child_samples=20,
                                    #min_split_gain=0.0,
                                    reg_alpha=0.01,
                                    reg_lambda=0.1,
                                    verbose=-1,
                                    #early_stopping_round = 50,
                                    )
                    X_sub_train = reg._X_train_used
                    y_train_1d = reg._Y_train_1d
                    mapie = MapieQuantileRegressor(estimator=base_mapie, method="quantile", cv="split",alpha=0.05)
                    mapie.fit(X_sub_train, y_train_1d,calib_size=0.3,random_state=0)
                    y_pred_m, y_pis = mapie.predict(X_sub_test)
                    ci_lower_m_raw = y_pis[:,0,0]
                    ci_upper_m_raw = y_pis[:,1,0]
                    ci_lower_m = np.clip(y_pis[:, 0, 0], 0.0, 1.0)
                    ci_upper_m = np.clip(y_pis[:, 1, 0], 0.0, 1.0)
                    for i in range(len(y_pred_m)):
                        mapie_ci_rows.append({
                            "idx": int(i), "rf_name": name,
                            f"{HEAD_TYPE}_pred": float(y_pred_m[i]),
                            "ci_lower_mapie": float(ci_lower_m[i]),
                            "ci_upper_mapie": float(ci_upper_m[i]),
                            "ci_width_mapie": float(ci_upper_m[i] - ci_lower_m[i]),
                            "ci_width_mapie_raw": float(ci_upper_m_raw[i]-ci_lower_m_raw[i]),
                            #"ci_width"
                            "y_true_cont": float(y_test[i]) if i < len(y_test) else np.nan,
                            "y_bin": int(Y_test_discrete[i]),
                        })
                except Exception as e:
                    logger.warning(f"[MMLU MAPIE] Failed for {name}: {e}")
            
            # Jackknife CIs (RF only)
            if (reg is not None and name in CIs_head
                and hasattr(reg, "_X_train_used") and hasattr(reg, "estimators_")):
                try:
                    X_sub_train = reg._X_train_used
                    trees_preds = np.vstack([est.predict(X_sub_test) for est in reg.estimators_])
                    std_pred = trees_preds.std(axis=0, ddof=1)
                    
                    try:
                        inbag = calc_inbag(X_sub_train.shape[0], reg)
                        var_test = random_forest_error(reg, X_sub_train.shape, X_sub_test,
                                                       inbag=inbag, calibrate=True)
                    except Exception:
                        var_test = std_pred ** 2
                    
                    sd_test = np.sqrt(np.maximum(var_test, 0))
                    z = 1.96
                    ci_lower_j = np.clip(y_pred - z * sd_test, 0.0, 1.0)
                    ci_upper_j = np.clip(y_pred + z * sd_test, 0.0, 1.0)
                    
                    for i in range(len(y_pred)):
                        ci_list.append({
                            "idx": int(i), "rf_name": name,
                            "rf_pred": float(y_pred[i]),
                            "ci_lower": float(ci_lower_j[i]),
                            "ci_upper": float(ci_upper_j[i]),
                            "ci_width": float(ci_upper_j[i] - ci_lower_j[i]),
                            "y_true_cont": float(y_test[i]) if i < len(y_test) else np.nan,
                            "y_bin": int(Y_test_discrete[i]),
                        })
                except Exception as e:
                    logger.warning(f"[MMLU Jackknife] Failed for {name}: {e}")
        else:
            output = -X_np.reshape(-1)

        if len(output) != len(y_test):
            raise ValueError(f"output length mismatch {name} , len(output): {len(output)}, len(y_test): {len(y_test)}, X_np.shape : {X_np.shape}")
        
        output_list.append(output)
        used_names.append(name)
    
    # Save CIs
    if ci_list:
        pd.DataFrame(ci_list).to_csv(output_dir + f"CIs_jackknife_{name}_{HEAD_TYPE}_mmlu.csv", index=False)
    if mapie_ci_rows:
        pd.DataFrame(mapie_ci_rows).to_csv(output_dir + f"CIs_{name}_{HEAD_TYPE}_MAPIE_mmlu.csv", index=False)
    #for idx, X_test in enumerate(data_test_list):
    #    X_np = X_test.detach().cpu().numpy()
    #    name = block_names_test[idx]
    #    logger.info(f"predicting block idx ={idx} for name={name} ,X_test_type={type(X_test)} , X_test_shape= {getattr(X_test,'shape',None)}")

        #if X_test.shape[1] > 1:
        #if X_np.shape[1] > 1:
            #feat_idx = feature_already_selected_list[idx]
            #X_sub_test = X_test[:,feat_idx]
            #reg = reg_list[idx]
            #y_pred = reg.predict(X_sub_test)
            #X_np = X_test.detach().cpu().numpy()
            #output = reg_list[idx].predict(
            #    X_test[:, feature_already_selected_list[idx]]
            #    )
        #   output = reg_list[idx].predict(X_np[:,feature_already_selected_list[idx]])
            
            #if name == TARGET_HEAD:
            #    X_sub_train = reg._X_train_used
            #    var_test = random_forest_error(reg,X_train = X_sub_train,X_test = X_sub_test,inbag=None,)
            #    sd_test = np.sqrt(var_test)
            #    z= 1.96
            #    ci_lower = y_pred - z * sd_test
            #    ci_upper = y_pred + z * sd_test
            #    y_true = np.array(Y_test_discrete)
            #    for i in range(len(y_pred)):
            #        ci_list.append({
            #            "idx":i,
            #            "rf_name": name,
            #            "rf_pred":float(y_pred[i]),
            #            "ci_lower":float(ci_lower[i]),
            #            "ci_upper":float(ci_upper[i]),
            #            "ci_width":float(ci_upper[i]-ci_lower[i]),
            #            "y_bin": int(y_true[i]),



            #        })
            #output = y_pred

        #else:
            #output = -X_test.reshape(-1)
        #    output = -X_np.reshape(-1)

        #if len(output) != len(y_test):
        #    raise ValueError(f"output length mismatch {name} , len(output): {len(output)}, len(y_test): {len(y_test)}, X_np.shape : {X_np.shape}")
        #output_list.append(output)
        #used_names.append(name)
    #if ci_list:
    #    ci_df = pd.DataFrame(ci_list)
    #    ci_path = output_dir + 'CIs_answerm_last_token_mid.csv'
    #    ci_df.to_csv(ci_path,index=False)
    #    logger.info(f"the confidence intervals (jacknife) for the head {TARGET_HEAD} are saved in {ci_path}")
    #Y_test_discrete = list(y_test)
    Y_test_discrete = np.asarray(y_test).astype(int).ravel()
    aucs = []
    fprs = []
    tprs = []
    for idx, output in enumerate(output_list):
        fpr, tpr, _ = roc_curve(Y_test_discrete, output)
        roc_auc = auc(fpr, tpr)
        aucs.append(roc_auc)
        fprs.append(fpr)
        tprs.append(tpr)

    if ask4conf_score is not None:
        ask4conf_fpr, ask4conf_tpr, _ = roc_curve(
            Y_test_discrete, ask4conf_score
        )
        ask4conf_auc = auc(ask4conf_fpr, ask4conf_tpr)
        aucs.append(ask4conf_auc)
        fprs.append(ask4conf_fpr)
        tprs.append(ask4conf_tpr)
        #name_list.append("ask4conf")
        used_names.append("ask4conf")
    logger.info(f"TRAIN : blocks = {len(data_train_list)} ,names = {len(name_list)},  y_train = {len(y_train)}")
    logger.info(f"TEST: block = {len(data_test_list)}, names = {len(used_names)}, y_test ={len(y_test)}, ask4conf{ask4conf_score is not None}")

    # save the aucs result to a csv file
    filename = output_dir + f"p2_{HEAD_TYPE}_result.csv"
    names_for_df = name if 'used_name' in locals() else name_list
    #df = pd.DataFrame({"name": name_list, "auc": aucs})
    logger.info(f"list len {len(names_for_df)}, auc len(aucs) {len(aucs)}, output list {len(output_list)}")
    df = pd.DataFrame({"name": used_names, "auc": aucs})
    logger.info("about to save the results csv")
    logger.info(f"The file will be saved at {filename}")
    df.to_csv(filename, index=False)
    logger.info(f'The file saved at {os.path.exists(filename)}')


def test_calibration(model_type, dataset_name):
    with_entropy = True
    maintain_all_entropies = True

    with_entropy = True

    _, data_test_list, name_list, _, y_test, SU_test, ask4conf_test = load_X_Y(
        dataset_name, model_type, with_entropy=with_entropy
    )
    
    y_cont = np.asarray(y_test, dtype = float).ravel()
    y_test = [1 if y > float(THRESHOLD) else 0 for y in y_test]                  #0.3
    y_test = torch.tensor(y_test)

    if SU_test is not None:
        SU_test = torch.tensor(SU_test)
        data_test_list.append(SU_test)
        name_list.append("Semantic entropy")

    if ask4conf_test is not None:
        ask4conf_test = torch.tensor(ask4conf_test)
        data_test_list.append(ask4conf_test)
        name_list.append("Ask4conf")

    # data_list, name_list, y, SU_scores = load_X_Y(dataset_name,model_type,with_entropy=with_entropy)
    output_dir = f"{OUTDIR}/" + dataset_name + "/" + model_type + "/"
    if with_entropy:
        output_dir += "P2_with_entropy/"
        if maintain_all_entropies:
            output_dir += "maintain_all_entropies/"
    else:
        output_dir += "P2_without_entropy/"

    # load all the selected features
    feature_name_list = []
    model_list = []
    selected_features = []
    head = os.environ.get("HEAD_TYPE","RF").lower()
    # get all the files end with "_selected_features.json" under ood_output_dir
    for file in os.listdir(output_dir):
        if file.endswith("_selected_features.json"):

            model_name = (
                file[: -len("_selected_features.json")] + f"_{head}.pkl"
            )
            # check if the rf exists
            if not os.path.exists(output_dir + model_name):
                continue

            feature_name_list.append(file[: -len("_selected_features.json")])
            with open(output_dir + file) as f:
                selected_features.append(json.load(f))
            with open(output_dir + model_name, "rb") as f:
                model_list.append(pickle.load(f))

    # remain only id_test_list when name_list is in feature_name_list
    selected_id_test_list = []
    selected_name_list = []
    for name in feature_name_list:
        selected_name_list.append(name)
        name_idx = name_list.index(name)
        selected_id_test_list.append(data_test_list[name_idx])
        logger.info(f"The selected name list contains {selected_name_list}")
    y_pred_list = []
    for idx in range(len(model_list)):
        # feature selection
        selected_id_test_list[idx] = selected_id_test_list[idx][
            :, selected_features[idx]
        ]
        if len(selected_id_test_list[idx].shape) == 1:
            selected_id_test_list[idx] = selected_id_test_list[idx].reshape(
                -1, 1
            )

        # forward random forest
        if selected_id_test_list[idx].shape[1] > 1:
            y_pred = model_list[idx].predict(selected_id_test_list[idx])
        else:
            y_pred = -selected_id_test_list[idx].reshape(-1)
        y_pred_list.append(y_pred)

    if SU_test is not None:
        selected_name_list.append("Semantic entropy")
        y_pred_list.append(SU_test)

    if ask4conf_test is not None:
        selected_name_list.append("Ask4conf")
        y_pred_list.append(ask4conf_test)

    for idx in range(len(y_pred_list)):
        if y_pred_list[idx] is not None:
            roc = roc_auc_score(y_test, y_pred_list[idx])
            if roc < 0.5:
                y_pred_list[idx] = -y_pred_list[idx]
    
    #used_name = []
    #dataset_extend_path = os.path.join(OUTDIR, dataset_name + '__train', model_type, f"{dataset_name}_mextend.json")
    if dataset_name == "wmt":
        _split = dataset_name + "__test"
    else:
        _split = dataset_name + "__train"
    dataset_extend_path = os.path.join(OUTDIR, _split, model_type, f"{_split}_mextend.json")
    with open(dataset_extend_path, "r") as f:
        test_examples = json.load(f)
    _, _, _, _, y_test_raw, _, _ = load_X_Y(dataset_name, model_type, with_entropy=True)
# But we already have y_cont which IS the test subset. 
# The mextend has all items; we need to align is_correct to the same test indices.
# get_index_of_valid_X returns the indices; for triviaqa test it's the first 2000.

    from utils.funs_load_X_and_Y import get_index_of_valid_X
    test_idxs_valid, _, _, _ = get_index_of_valid_X(_split, model_type, phase="test")

    #is_correct = np.array([
    #    1 if _norm_text(test_examples[i].get("most_likely_answer", "")) == _norm_text(test_examples[i].get("answer_str", "")) else 0
    #    for i in test_idxs_valid
    #], dtype=int)
    is_correct = (np.array(y_cont) > float(THRESHOLD)).astype(int)
    logger.info(f"is_correct (rouge1>{THRESHOLD}): mean={is_correct.mean():.3f}, n_correct={is_correct.sum()}, n_total={len(is_correct)}")

    #pred_dict = {used_name[i]: y_pred_list[i] for i in range(len(y_pred_list))}
    #is_correct = np.array([
    #1 if _norm_text(ex.get("most_likely_answer", "")) == _norm_text(ex.get("answer_str", "")) else 0
    #for ex in test_examples
#], dtype=int)
    pred_dict= dict(zip(selected_name_list, y_pred_list))
    pred_dict = {k : np.asarray(v, dtype=float).ravel() for k ,v in pred_dict.items()}
    thresholds = np.linspace(0.0, 1.0 ,21)
    thresholds = np.asarray(thresholds,dtype=float).ravel()
    assert len(is_correct) == len(y_cont), (len(is_correct), len(y_cont))
    for k, v in pred_dict.items():
        assert len(v) == len(y_cont), (k, len(v), len(y_cont))

    logger.info(f"y_cont: min={y_cont.min():.3f}, max={y_cont.max():.3f}, mean={y_cont.mean():.3f}")
    logger.info(f"is_correct accuracy baseline={is_correct.mean():.3f}, uniq={np.unique(is_correct)}")


    df_sweep = threshold_sweep(pred_list=pred_dict,is_correct=is_correct,y_cont=y_cont,threshold=thresholds)
    df_sweep.to_csv(output_dir + f"scores_label_sweep_{HEAD_TYPE}.csv",index=False)

    scaler = MinMaxScaler()
    y_pred_list_normalized = []
    for y_pred in y_pred_list:
        y_pred_normalized = scaler.fit_transform(y_pred.reshape(-1, 1)).reshape(
            -1
        )
        y_pred_list_normalized.append(y_pred_normalized)

    y_pred_logits_list = []
    for idx in range(len(y_pred_list_normalized)):
        y_pred_logits = y_pred_list_normalized[idx]
        y_pred_logits = (y_pred_logits + 1e-15) / (1 - y_pred_logits + 1e-15)
        y_pred_logits = np.log(y_pred_logits)
        y_pred_logits = torch.tensor(y_pred_logits)
        y_pred_logits_list.append(y_pred_logits)



    np.random.seed(0)
    idxs = np.arange(len(y_test))
    np.random.shuffle(idxs)
    calibration_ratio = 0.3
    cal_idxs = idxs[: int(len(idxs) * calibration_ratio)]
    test_idxs = idxs[int(len(idxs) * calibration_ratio) :]
    
    y_pred_cal_logits_list = []
    y_pred_test_logits_list = []
    y_cal = y_test[cal_idxs]
    y_test_original = y_test.clone()
    y_test = y_test[test_idxs]
    for y_pred in y_pred_logits_list:
        y_pred_cal_logits_list.append(y_pred[cal_idxs])
        y_pred_test_logits_list.append(y_pred[test_idxs])

    y_pred_cal_list = []
    y_pred_test_list = []
    for y_pred in y_pred_list_normalized:
        y_pred_cal_list.append(torch.tensor(y_pred[cal_idxs]))
        y_pred_test_list.append(torch.tensor(y_pred[test_idxs]))

    def evaluate_calibration(y_logits, labels):
        nll, ece = calculate_nll_ece(y_logits, labels)
        brier = calculate_Brier(y_logits, labels)
        return nll, ece, brier

    def TScalibrate(y_logit_cal, y_logit_test, labels_cal):
        TS_model = ModelWithTemperature()
        y_logit_cal = y_logit_cal.reshape(-1, 1)
        y_logit_test = y_logit_test.reshape(-1, 1)
        temperature = TS_model.get_temperature(y_logit_cal, labels_cal)
        y_logit_test_TS = y_logit_test / temperature
        return y_logit_test_TS

    def PScalibrate(y_logit_cal, y_logit_test, labels_cal):
        PS_model = PlatScaling(1)
        y_logit_cal = y_logit_cal.reshape(-1, 1)
        y_logit_test = y_logit_test.reshape(-1, 1)
        a, b = PS_model.get_a_and_b(y_logit_cal, labels_cal)
        y_logit_test_PS = PS_model.platt_scale(y_logit_test)
        return y_logit_test_PS

    def HistBinningCalibrate(pred_cal, pred_test, labels_cal, n_bins):
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        bin_uppers[-1] = bin_uppers[-1] + 1e-6
        # get the histogram of y_logit_cal
        # hist,bin_edges = np.histogram(pred_cal,bin_boundaries)
        # get the bin index of y_cal
        bin_idx = np.digitize(pred_cal, bin_boundaries)

        # get the mean of labels_cal in each bin
        bin_label_mean = np.zeros(n_bins)
        for i in range(1, n_bins + 1):
            if np.sum(bin_idx == i) == 0:
                bin_label_mean[i - 1] = (
                    bin_lowers[i - 1] + bin_uppers[i - 1]
                ) / 2
            else:

                bin_idx_list = [
                    idx for idx in range(len(bin_idx)) if bin_idx[idx] == i
                ]
                label_cpu = labels_cal[bin_idx_list]
                label_cpu = label_cpu.numpy()
                bin_label_mean[i - 1] = np.mean(label_cpu)

        # get the bin index of y_test
        bin_idx_test = np.digitize(pred_test, bin_boundaries)

        # use the mean of y_cal in each bin to calibrate y_test
        y_test_cal = np.array([bin_label_mean[i - 1] for i in bin_idx_test])
        # get the calibrated y_logit_test
        y_logit_test_cal = np.log(
            (y_test_cal + 1e-10) / (1 - y_test_cal + 1e-10)
        )

        return torch.tensor(y_logit_test_cal).to(y_test.device)

    calibration_method = "HistBinning"

    results = pd.DataFrame(
        columns=[
            "name",
            "nll_before",
            "nll_after",
            "ece_before",
            "ece_after",
            "brier_before",
            "brier_after",
        ]
    )
    for idx in range(len(y_pred_cal_logits_list)):
        name = selected_name_list[idx]
        nll_before, ece_before, brier_before = evaluate_calibration(
            y_pred_test_logits_list[idx], y_test.reshape(-1, 1)
        )
        if calibration_method == "TS":
            y_pred_test_TS_logits = TScalibrate(
                y_pred_cal_logits_list[idx],
                y_pred_test_logits_list[idx],
                y_cal.reshape(-1, 1),
            )
        elif calibration_method == "PS":
            y_pred_test_TS_logits = PScalibrate(
                y_pred_cal_logits_list[idx],
                y_pred_test_logits_list[idx],
                y_cal.reshape(-1, 1),
            )
        elif calibration_method == "HistBinning":
            y_pred_test_TS_logits = HistBinningCalibrate(
                y_pred_cal_list[idx],
                y_pred_test_list[idx],
                y_cal.reshape(-1, 1),
                20,
            )
        nll_after, ece_after, brier_after = evaluate_calibration(
            y_pred_test_TS_logits.reshape(-1, 1), y_test.reshape(-1, 1)
        )

        # concatenate the results
        results = pd.concat(
            [
                results,
                pd.DataFrame(
                    {
                        "name": [name],
                        "nll_before": [nll_before],
                        "nll_after": [nll_after],
                        "ece_before": [ece_before],
                        "ece_after": [ece_after],
                        "brier_before": [brier_before],
                        "brier_after": [brier_after],
                    }
                ),
            ]
        )

    # save the results
    results.to_csv(
        output_dir + calibration_method + f"_calibration_results_{HEAD_TYPE}.csv",
        index=False,
    )
    #target_idx = None
    #for i, name in enumerate(selected_name_list):
    #    if name == TARGET_HEAD:
    #        target_idx = i
    #        break
    #rf_preds_test = np.asarray(y_pred_list[target_idx]).reshape(-1)[test_idxs]
    #rf_preds_cal = np.asarray(y_pred_list[target_idx]).reshape(-1)[cal_idxs]

    #y_cal_labels = y_test_original[cal_idxs]
    TARGET_HEAD = "answerm last-token mid layer"
    
    #target_idx = None
    #for i, name in enumerate(selected_name_list):
    #    if name == TARGET_HEAD:
    #        target_idx = i
    #        break

    Y_discrete_all = np.array([1 if y > float(THRESHOLD) else 0 for y in y_cont])
    y_bin_test = Y_discrete_all[test_idxs]
    y_cal_for_hist = Y_discrete_all[cal_idxs]

    for sweep_idx ,sweep_name in enumerate(selected_name_list):
        try:
            
    #if target_idx is not None:
        # Get RF predictions on the test split (test_idxs from the 70/30 split)
        #name = selected_name_list[sweep_idx]
            rf_raw = np.asarray(y_pred_list[sweep_idx]).reshape(-1)
            if len(rf_raw) != len(y_cont):
                logger.info(f"[sweep] {sweep_name}: slicing {len(rf_raw)} → {len(y_cont)} valid")
                rf_raw = rf_raw[test_idxs_valid]


            pred_norm = np.asarray(y_pred_list_normalized[sweep_idx])
            if len(pred_norm) != len(y_cont):
                pred_norm = pred_norm[test_idxs_valid]
            rf_test = rf_raw[test_idxs]

            # Get binary correctness on test split
            #Y_discrete_all = np.array([1 if y > float(THRESHOLD) else 0 for y in y_cont])
            #y_bin_test = Y_discrete_all[test_idxs]

            # Calibrate using YOUR existing HistBinningCalibrate function
            #rf_cal = rf_raw[cal_idxs]
            #y_cal_for_hist = y_cont[cal_idxs]
            

            calibrated_logits = HistBinningCalibrate(
                pred_cal=torch.tensor(np.asarray(y_pred_list_normalized[sweep_idx])[cal_idxs],dtype=torch.float32),
                pred_test=torch.tensor(np.asarray(y_pred_list_normalized[sweep_idx])[test_idxs],dtype=torch.float32),
                labels_cal=torch.tensor(y_cal_for_hist).reshape(-1, 1).float(),
                n_bins=20,
            )
            # Convert logits → probability
            #calibrated_probs = torch.sigmoid(calibrated_logits).numpy().reshape(-1)
            calibrated_probs = np.asarray(calibrated_logits).reshape(-1)

            # Save baseline predictions CSV
            baseline_df = pd.DataFrame({
                "idx": np.array(test_idxs_valid)[test_idxs], #test_idxs,
                "rf_pred": rf_test,
                "calibrated_prob": calibrated_probs,
                "y_true_bin": y_bin_test,
            })
            _sweep_name = sweep_name.replace(" ","_")
            baseline_path = output_dir + f"baseline_{_sweep_name}_{HEAD_TYPE}_predictions.csv"
            baseline_df.to_csv(baseline_path, index=False)
            logger.info(f"Saved {len(baseline_df)} baseline predictions to {baseline_path}")

            # Find thresholds
            # tau_retrieve: send bottom 25% (most uncertain) to retrieval
            #tau_retrieve = float(np.percentile(calibrated_probs, 25))
            
            # tau_abstain: after RAG, abstain if still below this
            best_tau_abstain = 0.0
            best_cov = 0.0
            for t in np.linspace(0, 1, 200):
                mask = calibrated_probs >= t
                if mask.sum() == 0:
                    continue
                sa = float(y_bin_test[mask].mean())
                cov = float(mask.mean())
                if sa >= 0.90 and cov > best_cov:
                    best_cov = cov
                    best_tau_abstain = t

            tau_retrieve = best_tau_abstain
            #tau_retrieve = 0.45
            thresholds_info = {
                "name": sweep_name,
                "tau_retrieve": tau_retrieve,
                #"tau_abstain": best_tau_abstain,
                "coverage_at_90pct_accuracy": best_cov,
                "baseline_accuracy": float(y_bin_test.mean()),
            }
            
            with open(output_dir + f"selective_rag_thresholds_{_sweep_name}_{HEAD_TYPE}.json", "w") as f:
                json.dump(thresholds_info, f, indent=2)
            logger.info(f"Thresholds: {thresholds_info}")

            # Run selective threshold sweep (reuse your existing pattern)
            selective_rows = []
            for t in np.linspace(0.0, 1.0, 50):
                confident = calibrated_probs >= t
                coverage = float(confident.mean())
                sel_acc = float(y_bin_test[confident].mean()) if confident.any() else np.nan
                unc_acc = float(y_bin_test[~confident].mean()) if (~confident).any() else np.nan
                selective_rows.append({
                    "threshold": t,
                    "coverage": coverage,
                    "selective_accuracy": sel_acc,
                    "retrieval_rate": 1.0 - coverage,
                    "uncertain_accuracy": unc_acc,
                    "baseline_accuracy": float(y_bin_test.mean()),
                })
            pd.DataFrame(selective_rows).to_csv(
                output_dir + f"selective_rag_sweep_{_sweep_name}_{HEAD_TYPE}.csv", index=False
            )
            logger.info(f"Saved selective sweep to {output_dir} selective_rag_sweep_{_sweep_name}_{HEAD_TYPE}.csv")

        except Exception as e:
            logger.warning(f"sweep name : {sweep_name} failed :{e}")
            continue

    

def test_calibration_mmlu(model_type):
    import json as json
    with_entropy = True

    with_entropy = True

    data_test_list, name_list, y_test, ask4conf_test = load_MMLU_X_Y(
        phase="validation",
        model_name=model_type,
        with_entropy=with_entropy,
        MMLU_TASKS="all",
    )
    head = os.environ.get("HEAD_TYPE", "rf").lower()


    output_dir = f"{OUTDIR}/MMLU/" + model_type + "/all/"
    if with_entropy:
        output_dir += f"P2_with_entropy_{head}/"
    else:
        output_dir += f"P2_without_entropy_{head}/"

    y_test = [1 if y > float(THRESHOLD) else 0 for y in y_test]                  #0.3
    y_test = torch.tensor(y_test)

    #ask4conf_test = torch.tensor(ask4conf_test)

    #data_test_list.append(ask4conf_test)
    #name_list.append("Ask4conf")

    # load all the selected features
    feature_name_list = []
    random_forest_list = []
    selected_features = []

    for file in os.listdir(output_dir):
        if file.endswith("_selected_features.json"):

            rf_name = (
                file[: -len("_selected_features.json")] + f"_{head}.pkl"
            )
            # check if the rf exists
            if not os.path.exists(output_dir + rf_name):
                continue

            feature_name_list.append(file[: -len("_selected_features.json")])
            with open(output_dir + file) as f:
                selected_features.append(json.load(f))
            with open(output_dir + rf_name, "rb") as f:
                random_forest_list.append(pickle.load(f))

    # remain only id_test_list when name_list is in feature_name_list
    selected_id_test_list = []
    selected_name_list = []
    for name in feature_name_list:
        selected_name_list.append(name)
        name_idx = name_list.index(name)
        selected_id_test_list.append(data_test_list[name_idx])

    y_pred_list = []
    for idx in range(len(random_forest_list)):
        # feature selection
        selected_id_test_list[idx] = selected_id_test_list[idx][
            :, selected_features[idx]
        ]
        if len(selected_id_test_list[idx].shape) == 1:
            selected_id_test_list[idx] = selected_id_test_list[idx].reshape(
                -1, 1
            )

        # forward random forest
        if selected_id_test_list[idx].shape[1] > 1:
            y_pred = random_forest_list[idx].predict(selected_id_test_list[idx])
        else:
            y_pred = -selected_id_test_list[idx].reshape(-1)
        y_pred_list.append(y_pred)

    #selected_name_list.append("ask4conf")
    #y_pred_list.append(ask4conf_test)

    for idx in range(len(y_pred_list)):
        roc = roc_auc_score(y_test, y_pred_list[idx])
        if roc < 0.5:
            y_pred_list[idx] = -y_pred_list[idx]

    scaler = MinMaxScaler()
    y_pred_list_normalized = []
    for y_pred in y_pred_list:
        y_pred_normalized = scaler.fit_transform(y_pred.reshape(-1, 1)).reshape(
            -1
        )
        y_pred_list_normalized.append(y_pred_normalized)

    y_pred_logits_list = []
    for idx in range(len(y_pred_list_normalized)):
        y_pred_logits = y_pred_list_normalized[idx]
        y_pred_logits = (y_pred_logits + 1e-15) / (1 - y_pred_logits + 1e-15)
        y_pred_logits = np.log(y_pred_logits)
        y_pred_logits = torch.tensor(y_pred_logits)
        y_pred_logits_list.append(y_pred_logits)

    # cal_idxs, test_idxs = train_test_split(range(len(y_test)), test_size=0.7, random_state=random_state)
    np.random.seed(0)
    idxs = np.arange(len(y_test))
    np.random.shuffle(idxs)
    calibration_ratio = 0.3
    cal_idxs = idxs[: int(len(idxs) * calibration_ratio)]
    test_idxs = idxs[int(len(idxs) * calibration_ratio) :]
    y_pred_cal_list = []
    y_pred_test_list = []
    y_cal = y_test[cal_idxs]
    y_test = y_test[test_idxs]
    for y_pred in y_pred_logits_list:
        y_pred_cal_list.append(y_pred[cal_idxs])
        y_pred_test_list.append(y_pred[test_idxs])

    def evaluate_calibration(y_logits, labels):
        nll, ece = calculate_nll_ece(y_logits, labels)
        brier = calculate_Brier(y_logits, labels)
        return nll, ece, brier

    def TScalibrate(y_logit_cal, y_logit_test, labels_cal):
        TS_model = ModelWithTemperature()
        y_logit_cal = y_logit_cal.reshape(-1, 1)
        y_logit_test = y_logit_test.reshape(-1, 1)
        temperature = TS_model.get_temperature(y_logit_cal, labels_cal)
        y_logit_test_TS = y_logit_test / temperature
        return y_logit_test_TS

    def PScalibrate(y_logit_cal, y_logit_test, labels_cal):
        PS_model = PlatScaling(1)
        y_logit_cal = y_logit_cal.reshape(-1, 1)
        y_logit_test = y_logit_test.reshape(-1, 1)
        a, b = PS_model.get_a_and_b(y_logit_cal, labels_cal)
        y_logit_test_PS = PS_model.platt_scale(y_logit_test)
        return y_logit_test_PS

    def HistBinningCalibrate(y_logit_cal, y_logit_test, labels_cal, n_bins):
        y_cal = torch.sigmoid(y_logit_cal)
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        # get the histogram of y_logit_cal
        hist, bin_edges = np.histogram(y_cal, bin_boundaries)
        # get the bin index of y_cal
        bin_idx = np.digitize(y_cal, bin_edges)

        # get the mean of labels_cal in each bin
        bin_label_mean = np.zeros(n_bins)
        for i in range(1, n_bins + 1):
            if np.sum(bin_idx == i) == 0:
                bin_label_mean[i - 1] = (
                    bin_lowers[i - 1] + bin_uppers[i - 1]
                ) / 2
            else:

                bin_idx_list = [
                    idx for idx in range(len(bin_idx)) if bin_idx[idx] == i
                ]
                label_cpu = labels_cal[bin_idx_list]
                label_cpu = label_cpu.numpy()
                bin_label_mean[i - 1] = np.mean(label_cpu)

        # get the bin index of y_test
        y_test = torch.sigmoid(y_logit_test)
        bin_idx_test = np.digitize(y_test, bin_boundaries)

        # use the mean of y_cal in each bin to calibrate y_test
        y_test_cal = np.array([bin_label_mean[i - 1] for i in bin_idx_test])
        # get the calibrated y_logit_test
        y_logit_test_cal = np.log(
            (y_test_cal + 1e-10) / (1 - y_test_cal + 1e-10)
        )

        return torch.tensor(y_logit_test_cal).to(y_logit_test.device)

    # create a dataframe to store the results: name, nll before calibration, nll after calibration, ece before calibration, ece after calibration, brier before calibration, brier after calibration
    calibration_method = "HistBinning"
    results = pd.DataFrame(
        columns=[
            "name",
            "nll_before",
            "nll_after",
            "ece_before",
            "ece_after",
            "brier_before",
            "brier_after",
        ]
    )
    for idx in range(len(y_pred_cal_list)):
        name = selected_name_list[idx]
        nll_before, ece_before, brier_before = evaluate_calibration(
            y_pred_test_list[idx], y_test.reshape(-1, 1)
        )
        if calibration_method == "TS":
            y_pred_test_TS = TScalibrate(
                y_pred_cal_list[idx],
                y_pred_test_list[idx],
                y_cal.reshape(-1, 1),
            )
        elif calibration_method == "PS":
            y_pred_test_TS = PScalibrate(
                y_pred_cal_list[idx],
                y_pred_test_list[idx],
                y_cal.reshape(-1, 1),
            )
        elif calibration_method == "HistBinning":
            y_pred_test_TS = HistBinningCalibrate(
                y_pred_cal_list[idx],
                y_pred_test_list[idx],
                y_cal.reshape(-1, 1),
                20,
            )
        nll_after, ece_after, brier_after = evaluate_calibration(
            y_pred_test_TS.reshape(-1, 1), y_test.reshape(-1, 1)
        )

        # concatenate the results
        results = pd.concat(
            [
                results,
                pd.DataFrame(
                    {
                        "name": [name],
                        "nll_before": [nll_before],
                        "nll_after": [nll_after],
                        "ece_before": [ece_before],
                        "ece_after": [ece_after],
                        "brier_before": [brier_before],
                        "brier_after": [brier_after],
                    }
                ),
            ]
        )
        _slug = name.replace(" ", "_")
        
        # Save baseline predictions CSV (needed by plot_heads.py)
        calibrated_probs = torch.sigmoid(y_pred_test_TS).numpy().reshape(-1)
        baseline_df = pd.DataFrame({
            "idx":              test_idxs,
            "rf_pred":          np.asarray(y_pred_test_list[idx]).reshape(-1),
            "calibrated_prob":  calibrated_probs,
            "y_true_bin":       y_test.numpy().reshape(-1).astype(int),
        })
        baseline_df.to_csv(
            output_dir + f"baseline_{_slug}_{head}_predictions.csv",
            index=False
        )

        # Save threshold sweep CSV (sweeps calibrated_prob operating point)
        sweep_rows = []
        for t in np.linspace(0.0, 1.0, 50):
            confident = calibrated_probs >= t
            coverage  = float(confident.mean())
            sel_acc   = float(y_test.numpy()[confident].mean()) \
                        if confident.any() else np.nan
            sweep_rows.append({
                "threshold":          t,
                "coverage":           coverage,
                "selective_accuracy": sel_acc,
                "retrieval_rate":     1.0 - coverage,
                "baseline_accuracy":  float(y_test.float().mean()),
            })
        pd.DataFrame(sweep_rows).to_csv(
            output_dir + f"selective_rag_sweep_{_slug}_{head}.csv",
            index=False
        )

        # Save thresholds JSON (tau at 90% selective accuracy)
        best_tau, best_cov = 0.0, 0.0
        for t in np.linspace(0, 1, 200):
            mask = calibrated_probs >= t
            if not mask.any():
                continue
            sa = float(y_test.numpy()[mask].mean())
            cov = float(mask.mean())
            if sa >= 0.90 and cov > best_cov:
                best_cov = cov
                best_tau = t

        import json
        with open(output_dir + f"selective_rag_thresholds_{_slug}_{head}.json", "w") as f:
            json.dump({
                "name": name,
                "tau_retrieve": best_tau,
                "coverage_at_90pct_accuracy": best_cov,
                "baseline_accuracy": float(y_test.float().mean()),
            }, f, indent=2)

        # save the results
        results.to_csv(
            output_dir + calibration_method + f"_calibration_{head}_results.csv",
            index=False,
        )
