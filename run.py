from pathlib import Path
from typing import *
import os 
import click
from loguru import logger
from mapie.regression import MapieQuantileRegressor

MapieQuantileRegressor.quantile_estimator_params["LGBMRegressor"] = {
    "loss_name": "objective",
    "alpha_name": "alpha",
}

from data_utils.download_dataset import (
    prepare_coqa,
    prepare_mmlu,
    prepare_triviaqa,
    prepare_wmt,
)
from data_utils.download_model import (
    download_deberta,
    download_gemma,
    download_llama2,
    download_llama3,
)
from supervised_calibration import (
    test_calibration,
    test_calibration_mmlu,
    train_supervised_calibration,
    train_supervised_calibration_mmlu,
)
from supervised_generation import (
    generate_answer_most,
    generate_answer_X_mmlu,
    generate_answers,
    generate_ask4conf,
    generate_query_X_mmlu,
    generate_uncertainty_score,
    generate_X,
    generate_y_most_QA,
    generate_y_most_WMT,
)
from uncertainty_transfer import test_transferability, test_transferability_mmlu

AVAILABLE_DATASETS = ("coqa", "triviaqa", "mmlu", "wmt")
AVAILABLE_MODELS = ("llama_2_7b", "gemma_7b", "llama_3_8b")

@click.group()
@click.option("--data-dir",  type=click.Path(path_type=Path), default=None,
              help="Root directory to store datasets.")
@click.option("--model-dir", type=click.Path(path_type=Path), default=None,
              help="Root directory to store downloaded/prepared models.")
@click.pass_context
def run(ctx, data_dir, model_dir):
    """
    Initializes shared context with data/model roots.
    Precedence: CLI > env (UQ_DATADIR/UQ_MODELDIR) > ./data, ./models
    """
    ctx.ensure_object(dict)
    dd = data_dir or Path(os.environ.get("UQ_DATADIR",  "./data"))
    md = model_dir or Path(os.environ.get("UQ_MODELDIR","./models"))
    dd.mkdir(parents=True, exist_ok=True)
    md.mkdir(parents=True, exist_ok=True)
    ctx.obj["data_dir"]  = dd
    ctx.obj["model_dir"] = md


@run.command()
@click.pass_context
def prepare_data(ctx: click.Context):
    """
    Downloads and prepares the datasets.
    """
    prepare_coqa(ctx.obj["data_dir"])
    prepare_triviaqa(ctx.obj["data_dir"])
    prepare_mmlu(ctx.obj["data_dir"])
    prepare_wmt(ctx.obj["data_dir"])


@run.command()
@click.pass_context
def prepare_model(ctx: click.Context):
    """
    Downloads and prepares the pretrained models on huggingface.
    """
    download_gemma(ctx.obj["model_dir"])
    download_llama2(ctx.obj["model_dir"])
    download_llama3(ctx.obj["model_dir"])
    download_deberta(ctx.obj["model_dir"])


@run.command()
@click.pass_context
@click.option(
    "--models",
    "-m",
    multiple=True,
    type=click.Choice(AVAILABLE_MODELS),
    default=("gemma_7b", "llama_2_7b", "llama_3_8b"),
)
@click.option(
    "--ds",
    "-d",
    multiple=True,
    type=click.Choice(AVAILABLE_DATASETS),
    default=("coqa", "triviaqa", "mmlu", "wmt"),
)
def generate_ds(ctx: click.Context, models: Tuple[str], ds: Tuple[str]):
    """
    Generate the dataset for supervised uncertainty estimation,
    including features of white-box and grey-box,
    as well as the labels of several target scores.
    """
    for model in models:
        for dataset in ds:
            logger.info(f"Generating dataset for {model} on {dataset}.")
            try:
                # 1. generate answers using target LLM, distinguish mmlu with others
                if dataset != "mmlu":
                    generate_answer_most(model, dataset + "__train")  # type: ignore
                    if dataset == "wmt":
                        generate_answer_most(model, dataset + "__test")
            except Exception as e:
                logger.warning(
                    f"Failed to generate query for {model} on {dataset} when calling `generate_answer_most`. Please check."
                )
                logger.warning(e)
                exit(1)
            try:
                # 2. generate input features for uncertainty estimation
                if dataset == "mmlu":
                    generate_query_X_mmlu(model, "validation")
                    generate_query_X_mmlu(model, "test")

                    generate_answer_X_mmlu(model, "validation")
                    generate_answer_X_mmlu(model, "test")
                else:
                    generate_X(
                        model, dataset + "__train", model
                    )  # target LLM, dataset, tool LLM
                    if dataset == "wmt":
                        generate_X(
                            model, dataset + "__test", model
                        )  # target LLM, dataset, tool LLM
            except Exception as e:
                logger.warning(
                    f"Failed to generate query for {model} on {dataset} when calling `generate_X`. Please check."
                )
                logger.warning(e)
                exit(1)

            train_dataset_name = dataset + "__train"
            test_dataset_name  = dataset + "__test"

            try:
                if dataset in ("coqa", "triviaqa"):
                    # QA tasks: we want labels for both train and test
                    generate_y_most_QA(model, train_dataset_name)
                    #generate_y_most_QA(model, test_dataset_name)

                elif dataset == "wmt":
                    # WMT also has train/test splits
                    generate_y_most_WMT(model, train_dataset_name)
                    generate_y_most_WMT(model, test_dataset_name)

                elif dataset == "mmlu":
                    # MMLU code path is special and already expects plain "mmlu"
                    generate_y_most_QA(model, dataset)

                else:
                    logger.warning(f"Unknown dataset '{dataset}' for label generation.")

            except Exception as e:
                logger.warning(
                    f"Failed to generate labels for {model} on {dataset} when calling `generate_y_most`. Please check."
                )
                logger.warning(e)
                exit(1)
            try:
                # 4. generate other features/labels
                generate_ask4conf(model, dataset)
                if dataset != "mmlu":
                    if dataset == "wmt":
                        test_dataset = dataset + "__test"
                    else:
                        test_dataset = dataset + "__train"
                    generate_answers(model, test_dataset)
                    generate_uncertainty_score(model, test_dataset)
            except Exception as e:
                logger.warning(
                    f"Failed to generate query for {model} on {dataset} when generating labels. Please check."
                )
                logger.warning(e)
                exit(1)

            logger.info(
                f"Dataset for {model} on {dataset} generated. You can now run `train-supervised` command to train the supervised model."
            )


@run.command()
@click.pass_context
@click.option(
    "--models",
    "-m",
    multiple=True,
    type=click.Choice(AVAILABLE_MODELS),
    default=("gemma_7b", "llama_2_7b", "llama_3_8b"),
)
@click.option(
    "--ds",
    "-d",
    multiple=True,
    type=click.Choice(AVAILABLE_DATASETS),
    default=("coqa", "triviaqa", "mmlu", "wmt"),
)
def train_supervised(ctx: click.Context, models: Tuple[str], ds: Tuple[str]):
    """
    Train the supervised uncertainty estimation model.
    """
    for model in models:
        for dataset in ds:
            logger.info(f"Training supervised model for {model} on {dataset}.")
            try:
                if dataset == "mmlu":
                    train_supervised_calibration_mmlu(model)
                else:
                    train_supervised_calibration(model, dataset)  # type: ignore
            except Exception as e:
                import traceback
                logger.warning(
                    f"Failed to train supervised model for {model} on {dataset}. Please check."
                )
                logger.warning(f"{traceback.format_exc()}")
            logger.info(
                f"Supervised model for {model} on {dataset} trained. You can now run `eval-supervised` command to evaluate the model."
            )


@run.command()
@click.pass_context
@click.option(
    "--models",
    "-m",
    multiple=True,
    type=click.Choice(AVAILABLE_MODELS),
    default=("gemma_7b", "llama_2_7b", "llama_3_8b"),
)
@click.option(
    "--ds",
    "-d",
    multiple=True,
    type=click.Choice(AVAILABLE_DATASETS),
    default=("coqa", "triviaqa" "mmlu", "wmt"),
)
def eval_supervised(ctx: click.Context, models: Tuple[str], ds: Tuple[str]):
    """
    Evaluate the supervised uncertainty estimation model.
    """
    for model in models:
        for dataset in ds:
            logger.info(
                f"Evaluating supervised model for {model} on {dataset}."
            )
            try:
                if dataset == "mmlu":
                    test_calibration_mmlu(model)
                else:
                    test_calibration(model, dataset)  # type: ignore
            except Exception as e:
                logger.warning(
                    f"Failed to evaluate supervised model for {model} on {dataset}. Please check."
                )
                logger.warning(e)
            logger.info(
                f"Supervised model for {model} on {dataset} evaluation done."
            )


@run.command()
@click.pass_context
@click.option(
    "--models",
    "-m",
    multiple=True,
    type=click.Choice(AVAILABLE_MODELS),
    default=("gemma_7b", "llama_2_7b", "llama_3_8b"),
)
@click.option(
    "--ds",
    "-d",
    multiple=True,
    type=click.Choice(AVAILABLE_DATASETS),
    default=("coqa", "triviaqa", "mmlu", "wmt"),
)
def eval_transferability(
    ctx: click.Context, models: Tuple[str], ds: Tuple[str]
):
    """
    Evaluate the transferability of the supervised uncertainty estimation method.
    """
    for model in models:
        for dataset in ds:
            logger.info(f"Evaluating transferability of {model} on {dataset}.")
            try:
                if dataset == "mmlu":
                    train_supervised_calibration_mmlu(
                        model, "mmlu", mmlu_tasks="Group1"
                    )
                    train_supervised_calibration_mmlu(
                        model, "mmlu", mmlu_tasks="Group2"
                    )
                    test_transferability_mmlu(model, "Group1")
                    test_transferability_mmlu(model, "Group2")
                else:
                    test_transferability(model, dataset)
            except Exception as e:
                logger.warning(
                    f"Failed to evaluate transferability of {model} on {dataset}. Please check."
                )
                logger.warning(e)
            logger.info(f"Transferability of {model} on {dataset} evaluated.")


if __name__ == "__main__":
    run()
