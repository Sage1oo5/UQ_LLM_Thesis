import json
import os
import re
from copy import deepcopy
from pathlib import Path
from time import time
from typing import *
import datasets
import evaluate
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import transformers
from joblib import Parallel, delayed
from loguru import logger
from nltk.translate.bleu_score import sentence_bleu
from torch.nn import functional as F
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    GenerationConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)
from data_utils.download_dataset import MMLU_TASKS
from utils.data_entry import (
    coqa_formatter_hf,
    mmlu_formatter,
    triviaqa_formatter,
    wmt_formatter,
)
from utils.funs_get_feature_X import (
    get_average_hidden_states,
    get_entropy_statistics,
    get_last_token_hidden_states,
    get_prob_statistics,
)
from utils.funs_load_model import (
    load_llama2,  # ! this is a naming issue - it is used for all models, not just LLAMA-2; for compatibility we keep the name
)
from utils.generator_cls import MMLUGenerator
OUTDIR = os.environ.get("UQ_OUTDIR", "./test_output")
MODEL_ROOT = os.environ.get("UQ_MODELDIR", "./models")

def tok_text(text:str):
    _art = {"a","an","the"}
    text = text.lower()
    text = re.sub(r"[^\w]+", " ",text)
    tokens = [t for t in text.split() if t not in _art]
    return tokens

def recall_pred(ref_text:str,pred_text:str)-> float:
    
    ref_tokens = tok_text(ref_text)
    pred_tokens = set(tok_text(pred_text))

    if len(ref_tokens) == 0:
        return 0.0
    hits = sum(tok in pred_tokens for tok in ref_tokens)
    return hits/len(ref_tokens)
    



class StopWordStoppingCriteria(StoppingCriteria):
    """StopWord stopping criteria."""

    def __init__(self, tokenizer, stop_word, prompt_length=0):
        self.tokenizer = tokenizer
        self.stop_word = stop_word
        self.length = len(self.stop_word)
        self.prompt_length = prompt_length

    def __call__(self, input_ids, *args, **kwargs) -> bool:
        if input_ids.shape[1]<=self.prompt_length:
            return False
        generated_ids = input_ids[0][self.prompt_length:]
        if generated_ids.shape[0] ==0:
            return False
        cur_text = self.tokenizer.decode(generated_ids,skip_special_tokens=True)
        return cur_text.endswith(self.stop_word)
        #cur_text = self.tokenizer.decode(input_ids[0])
        #return cur_text[-self.length :] == self.stop_word


def generate_stopword_stopping_criteria(
    eos_words: list[str],
    tokenizer: transformers.AutoTokenizer,
    prompt_length: int=0,
) -> StoppingCriteriaList:
    stop_criteria = StoppingCriteriaList()
    for word in eos_words:
        stop_criteria.append(StopWordStoppingCriteria(tokenizer, word,prompt_length))
    return stop_criteria


def generate_X(
    data_model: Literal["llama_2_7b", "gemma_7b", "llama_3_8b"],
    dataset_name: Literal["triviaqa", "coqa", "wmt"],
    model_type: Literal[
        "llama_2_7b", "gemma_7b", "llama_3_8b", "gemma_2b", "llama_2_13b"
    ],rag_override_dir=None,
):
    output_dir = f"{OUTDIR}/"

    if model_type == "gemma_7b":
        base = "gemma-7b"
    elif model_type == "llama_2_7b":
        base = "Llama-2-7b-hf-local"
    elif model_type == "llama_3_8b":
        base = "Meta-Llama-3-8B"   # or whatever the folder name is; from `ls` it’s Meta-Llama-3-8B
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # build full path under UQ_MODELDIR
    model_path = os.path.join(MODEL_ROOT, base)
    tokenizer_path = model_path

    model, tokenizer = load_llama2(model_path, tokenizer_path)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    #data_extend_path = (
    #    f"{OUTDIR}/"
    #    + dataset_name
    #    + "/"
    #    + data_model
    #    + "/"
    #    + dataset_name
    #    + "_mextend.json"
    #)

    #with open(data_extend_path) as f:
    #    data_extend = json.load(f)

    #hidden_state_output_dir = (
    #    output_dir + "/" + dataset_name + "/" + model_type + "/"
    #)

    if rag_override_dir:
        data_extend_path = os.path.join(
            rag_override_dir, dataset_name + "_mextend.json"
        )
        hidden_state_output_dir = rag_override_dir
    else:
        data_extend_path = (
            f"{OUTDIR}/" + dataset_name + "/" + data_model + "/"
            + dataset_name + "_mextend.json"
        )
        hidden_state_output_dir = (
            output_dir + "/" + dataset_name + "/" + model_type + "/"
        )
    with open(data_extend_path) as f:
        data_extend = json.load(f)

    MOST_ANSWER = "most_likely_answer"
    PROMPT_TOKENS = "tokenized_prompt"
    Q_BEGIN = "question_token_start_idx"
    Q_END = "answer_token_start_idx"
    STEP_SIZE = 500

    data_extend = [d for d in data_extend if MOST_ANSWER in d]

    answer_strs = [d[MOST_ANSWER] for d in data_extend]

    # tokenize answer_strs without special tokens
    tokenized_answers = [
        tokenizer.encode(answer_str, add_special_tokens=False)
        for answer_str in answer_strs
    ]

    num_queries = len(answer_strs)

    if dataset_name.startswith("triviaqa"):
        data = triviaqa_formatter(
            tokenizer=tokenizer, num_example=3, cache=True
        )
        data = data[dataset_name]
    elif dataset_name.startswith("coqa"):
        data = coqa_formatter_hf(tokenizer=tokenizer, num_example=3, cache=True)
        if dataset_name.endswith("test"):
            data = data["test"]
        elif dataset_name.endswith("train"):
            data = data["train"]
    elif dataset_name.startswith("wmt"):
        data = wmt_formatter(
            tokenizer=tokenizer, num_example=3, cache=True, conv_generation=True, max_rows=30000,
        )
        data = data[dataset_name]

    output_token_average_hidden_states = True
    len_of_token_hidden_states_output = 1  # if set to zero, then not used
    get_query_entropies = True  # whether to get the entropy of the output token
    get_query_probs = True

    if model_type == "llama_2_7b" or model_type == "llama_3_8b":
        layer_list = [16, 32]
        num_dim = 4096
    elif model_type == "llama_2_13b":
        layer_list = [20, 40]
        num_dim = 5120
    elif model_type == "gemma_7b":
        layer_list = [14, 28]
        num_dim = 3072
    elif model_type == "gemma_2b":
        layer_list = [9, 18]
        num_dim = 2048

    num_entropy_statistics = 4

    # initialize output_tensor as num_layers x num_queries x num_dim
    if output_token_average_hidden_states:
        query_output_average_tensor = torch.zeros(
            (num_queries, len(layer_list), num_dim), dtype=torch.float16
        )
        answer_output_average_tensor = torch.zeros(
            (num_queries, len(layer_list), num_dim), dtype=torch.float16
        )
    if len_of_token_hidden_states_output > 0:
        query_output_last_token_tensor = torch.zeros(
            (
                num_queries,
                len(layer_list),
                len_of_token_hidden_states_output,
                num_dim,
            ),
            dtype=torch.float16,
        )
        answer_output_last_token_tensor = torch.zeros(
            (
                num_queries,
                len(layer_list),
                len_of_token_hidden_states_output,
                num_dim,
            ),
            dtype=torch.float16,
        )
    if get_query_entropies:
        query_entropy_output_tensor = torch.zeros(
            (num_queries, num_entropy_statistics), dtype=torch.float16
        )
        answer_entropy_output_tensor = torch.zeros(
            (num_queries, num_entropy_statistics), dtype=torch.float16
        )
    if get_query_probs:
        query_prob_output_tensor = torch.zeros(
            (num_queries, 6), dtype=torch.float16
        )
        answer_prob_output_tensor = torch.zeros(
            (num_queries, 6), dtype=torch.float16
        )

    # load the tensors if they have existed

    for idx, layer_idx in enumerate(layer_list):
        if model_type == data_model:
            if os.path.exists(
                hidden_state_output_dir
                + "answer_last_"
                + str(len_of_token_hidden_states_output)
                + "_token_layer_"
                + str(layer_idx)
                + ".pt"
            ):
                query_output_average_tensor[:, idx, :] = torch.load(
                    hidden_state_output_dir
                    + "query_average_layer_"
                    + str(layer_idx)
                    + ".pt"
                )
                query_output_last_token_tensor[:, idx, :, :] = torch.load(
                    hidden_state_output_dir
                    + "query_last_"
                    + str(len_of_token_hidden_states_output)
                    + "_token_layer_"
                    + str(layer_idx)
                    + ".pt"
                )
                answer_output_average_tensor[:, idx, :] = torch.load(
                    hidden_state_output_dir
                    + "answer_average_layer_"
                    + str(layer_idx)
                    + ".pt"
                )
                answer_output_last_token_tensor[:, idx, :, :] = torch.load(
                    hidden_state_output_dir
                    + "answer_last_"
                    + str(len_of_token_hidden_states_output)
                    + "_token_layer_"
                    + str(layer_idx)
                    + ".pt"
                )
        else:
            if os.path.exists(
                hidden_state_output_dir
                + "cross_answer_last_"
                + str(len_of_token_hidden_states_output)
                + "_token_layer_"
                + str(layer_idx)
                + ".pt"
            ):
                query_output_average_tensor[:, idx, :] = torch.load(
                    hidden_state_output_dir
                    + "cross_query_average_layer_"
                    + str(layer_idx)
                    + ".pt"
                )
                query_output_last_token_tensor[:, idx, :, :] = torch.load(
                    hidden_state_output_dir
                    + "cross_query_last_"
                    + str(len_of_token_hidden_states_output)
                    + "_token_layer_"
                    + str(layer_idx)
                    + ".pt"
                )
                answer_output_average_tensor[:, idx, :] = torch.load(
                    hidden_state_output_dir
                    + "cross_answer_average_layer_"
                    + str(layer_idx)
                    + ".pt"
                )
                answer_output_last_token_tensor[:, idx, :, :] = torch.load(
                    hidden_state_output_dir
                    + "cross_answer_last_"
                    + str(len_of_token_hidden_states_output)
                    + "_token_layer_"
                    + str(layer_idx)
                    + ".pt"
                )

    if model_type == data_model:
        if os.path.exists(hidden_state_output_dir + "query_entropies.pt"):
            query_entropy_output_tensor = torch.load(
                hidden_state_output_dir + "query_entropies.pt"
            )
            query_prob_output_tensor = torch.load(
                hidden_state_output_dir + "query_probs.pt"
            )
            answer_entropy_output_tensor = torch.load(
                hidden_state_output_dir + "answer_entropies.pt"
            )
            answer_prob_output_tensor = torch.load(
                hidden_state_output_dir + "answer_probs.pt"
            )
    else:
        if os.path.exists(hidden_state_output_dir + "cross_query_entropies.pt"):
            query_entropy_output_tensor = torch.load(
                hidden_state_output_dir + "cross_query_entropies.pt"
            )
            query_prob_output_tensor = torch.load(
                hidden_state_output_dir + "cross_query_probs.pt"
            )
            answer_entropy_output_tensor = torch.load(
                hidden_state_output_dir + "cross_answer_entropies.pt"
            )
            answer_prob_output_tensor = torch.load(
                hidden_state_output_dir + "cross_answer_probs.pt"
            )

    # set the device as the device the model is on
    device = model.device

    # forward and get features of the query
    for data_i in tqdm(range(len(data_extend))):
        # stop once we've processed all queries we actually have answers for
        if data_i >= num_queries:
            break

        d = data_extend[data_i]

        # if the data is non-zero, continue (already processed)
        if torch.sum(torch.abs(answer_entropy_output_tensor[data_i])) > 0:
            continue

        # --- robust handling of indices ---
        raw_q_begin = d.get(Q_BEGIN, None)
        raw_q_end   = d.get(Q_END, None)
        if raw_q_begin is None or raw_q_end is None:
            # malformed entry; skip
            continue

        try:
            q_begin = int(raw_q_begin)
            q_end   = int(raw_q_end)
        except (TypeError, ValueError):
            # weird type (string, float, etc. that can't be converted); skip
            continue

        prompt_tokens_full = d[PROMPT_TOKENS]

        # sanity check bounds: 0 <= q_begin <= q_end <= len(prompt_tokens_full)
        if not (0 <= q_begin <= q_end <= len(prompt_tokens_full)):
            continue

        # answer token indices relative to full prompt (prompt + answer)
        answer_token = tokenized_answers[data_i]
        a_begin = q_end - 1
        a_end   = q_end + len(answer_token)

        # build prompt tokens sequence (prompt + answer)
        query_prompt_token = prompt_tokens_full[:q_end]
        prompt_token_ids   = query_prompt_token + answer_token

        # convert to tensor on correct device
        prompt_token = torch.tensor(prompt_token_ids).unsqueeze(0).to(device)

        outputs = model.forward(prompt_token, output_hidden_states=True)
        hidden_states = outputs.hidden_states

        if not os.path.exists(hidden_state_output_dir):
            os.makedirs(hidden_state_output_dir)

        if output_token_average_hidden_states:
            query_output_average_tensor[data_i] = get_average_hidden_states(
                hidden_states, layer_list, q_begin, q_end, num_dim=num_dim
            )
            answer_output_average_tensor[data_i] = get_average_hidden_states(
                hidden_states, layer_list, a_begin, a_end, num_dim=num_dim
            )
        if len_of_token_hidden_states_output > 0:
            query_output_last_token_tensor[data_i] = (
                get_last_token_hidden_states(
                    hidden_states,
                    layer_list,
                    q_end,
                    len_of_token_hidden_states_output,
                    num_dim=num_dim,
                )
            )
            answer_output_last_token_tensor[data_i] = (
                get_last_token_hidden_states(
                    hidden_states,
                    layer_list,
                    a_end,
                    len_of_token_hidden_states_output,
                    num_dim=num_dim,
                )
            )

        if get_query_entropies:
            query_entropy_output_tensor[data_i, :] = get_entropy_statistics(
                outputs.logits, q_begin, q_end
            )
            answer_entropy_output_tensor[data_i, :] = get_entropy_statistics(
                outputs.logits, a_begin, a_end
            )

        if get_query_probs:
            query_prob_output_tensor[data_i, :] = get_prob_statistics(
                outputs.logits, prompt_token, q_begin, q_end, query=False
            )
            answer_prob_output_tensor[data_i, :] = get_prob_statistics(
                outputs.logits, prompt_token, a_begin, a_end, query=False
            )

        if (data_i + 1) % STEP_SIZE == 0 or (data_i + 1) == num_queries:
            # save the hidden_states output
            for idx, layer_idx in enumerate(layer_list):
                if model_type == data_model:
                    torch.save(
                        query_output_average_tensor[:, idx, :],
                        hidden_state_output_dir
                        + "query_average_layer_"
                        + str(layer_idx)
                        + ".pt",
                    )
                    torch.save(
                        query_output_last_token_tensor[:, idx, :, :],
                        hidden_state_output_dir
                        + "query_last_"
                        + str(len_of_token_hidden_states_output)
                        + "_token_layer_"
                        + str(layer_idx)
                        + ".pt",
                    )
                    torch.save(
                        answer_output_average_tensor[:, idx, :],
                        hidden_state_output_dir
                        + "answer_average_layer_"
                        + str(layer_idx)
                        + ".pt",
                    )
                    torch.save(
                        answer_output_last_token_tensor[:, idx, :, :],
                        hidden_state_output_dir
                        + "answer_last_"
                        + str(len_of_token_hidden_states_output)
                        + "_token_layer_"
                        + str(layer_idx)
                        + ".pt",
                    )
                else:
                    torch.save(
                        query_output_average_tensor[:, idx, :],
                        hidden_state_output_dir
                        + "cross_query_average_layer_"
                        + str(layer_idx)
                        + ".pt",
                    )
                    torch.save(
                        query_output_last_token_tensor[:, idx, :, :],
                        hidden_state_output_dir
                        + "cross_query_last_"
                        + str(len_of_token_hidden_states_output)
                        + "_token_layer_"
                        + str(layer_idx)
                        + ".pt",
                    )
                    torch.save(
                        answer_output_average_tensor[:, idx, :],
                        hidden_state_output_dir
                        + "cross_answer_average_layer_"
                        + str(layer_idx)
                        + ".pt",
                    )
                    torch.save(
                        answer_output_last_token_tensor[:, idx, :, :],
                        hidden_state_output_dir
                        + "cross_answer_last_"
                        + str(len_of_token_hidden_states_output)
                        + "_token_layer_"
                        + str(layer_idx)
                        + ".pt",
                    )

            if model_type == data_model:
                torch.save(
                    query_entropy_output_tensor,
                    hidden_state_output_dir + "query_entropies.pt",
                )
                torch.save(
                    query_prob_output_tensor,
                    hidden_state_output_dir + "query_probs.pt",
                )
                torch.save(
                    answer_entropy_output_tensor,
                    hidden_state_output_dir + "answer_entropies.pt",
                )
                torch.save(
                    answer_prob_output_tensor,
                    hidden_state_output_dir + "answer_probs.pt",
                )
            else:
                torch.save(
                    query_entropy_output_tensor,
                    hidden_state_output_dir + "cross_query_entropies.pt",
                )
                torch.save(
                    query_prob_output_tensor,
                    hidden_state_output_dir + "cross_query_probs.pt",
                )
                torch.save(
                    answer_entropy_output_tensor,
                    hidden_state_output_dir + "cross_answer_entropies.pt",
                )
                torch.save(
                    answer_prob_output_tensor,
                    hidden_state_output_dir + "cross_answer_probs.pt",
                )


def generate_answer_most(
    model_type: Literal["llama_2_7b", "gemma_7b", "llama_3_8b"],
    dataset_name: Literal["triviaqa", "coqa", "wmt"],
    use_rag: bool = False,
    rag_context: dict = {},###here it was None
    rag_override_dir=None, 

):
    output_dir = f"{OUTDIR}/"

    if model_type == "gemma_7b":
        base = "gemma-7b"
    elif model_type == "llama_2_7b":
        base = "Llama-2-7b-hf-local"
    elif model_type == "llama_3_8b":
        base = "Meta-Llama-3-8B"   # or whatever the folder name is; from `ls` it’s Meta-Llama-3-8B
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # build full path under UQ_MODELDIR
    model_path = os.path.join(MODEL_ROOT, base)
    tokenizer_path = model_path

    model, tokenizer = load_llama2(model_path, tokenizer_path)
    tokenizer.padding_side = 'left'

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    #if use_rag:
    #    output_dir = output_dir.rstrip("/") + "_rag/"
    #    logger.info(f"[RAG] Writing to separate dir: {output_dir}")


    hidden_state_output_dir = (
        output_dir + "/" + dataset_name + "/" + model_type + "/"
    )

    if rag_override_dir:
        hidden_state_output_dir = rag_override_dir
        dataset_extend_path = os.path.join(
            rag_override_dir, dataset_name + "_mextend.json")

    elif use_rag and rag_context:
        hidden_state_output_dir = hidden_state_output_dir.rstrip("/") + "_rag/"
        logger.info(f"[RAG] Output redirected to: {hidden_state_output_dir}")

    PROMPT_TOKENS = "tokenized_prompt"
    Q_END = "answer_token_start_idx"

    dataset_extend_name = dataset_name + "_mextend.json"
    dataset_extend_path = hidden_state_output_dir + "/" + dataset_extend_name

    if dataset_name.startswith("triviaqa"):
        data = triviaqa_formatter(
            tokenizer=tokenizer, num_example=3, cache=True
        )
        data = data[dataset_name]
    elif dataset_name.startswith("coqa"):
        data = coqa_formatter_hf(tokenizer=tokenizer, num_example=3, cache=True)
        if dataset_name.endswith("test"):
            data = data["test"]
        elif dataset_name.endswith("train"):
            data = data["train"]
    elif dataset_name.startswith("wmt"):
        data = wmt_formatter(
            tokenizer=tokenizer, num_example=3, cache=True, conv_generation=True, max_rows=30000,
        )

        data = data[dataset_name]
        
    if dataset_name == "wmt__test":
        #data = list(data.select(range(min(2000, data.num_rows))))
        max_s = int(os.environ.get("MAX_SAMPLES", "20000"))
        data = list(data.select(range(min(max_s, data.num_rows))))
    else:
        max_s = int(os.environ.get("MAX_SAMPLES", "20000"))
        data = list(data.select(range(min(max_s, data.num_rows))))
        #data = list(data.select(range(min(20000, data.num_rows))))

    if use_rag and rag_context:
        logger.info(f"[RAG] Augmenting {len(rag_context)} samples with context")
        for idx, context_str in rag_context.items():
            idx = int(idx)
            if idx >= len(data):
                continue
            item = data[idx]
            
            # Tokenize context
            ctx_tokens = tokenizer.encode(context_str, add_special_tokens=False)
            if len(ctx_tokens) > 512:
                ctx_tokens = ctx_tokens[:512]
            
            # Insert before the question
            prompt = item["tokenized_prompt"]
            q_start = item["question_token_start_idx"]
            a_start = item["answer_token_start_idx"]
            
            new_prompt = prompt[:q_start] + ctx_tokens + prompt[q_start:]
            offset = len(ctx_tokens)
            
            data[idx] = dict(item)
            data[idx]["tokenized_prompt"] = new_prompt
            data[idx]["question_token_start_idx"] = q_start + offset
            data[idx]["answer_token_start_idx"] = a_start + offset
        
        logger.info(f"[RAG] Done augmenting")

    if use_rag and rag_context:
    # Mark which samples need regeneration again(for rag)
        rag_indices = set(int(k) for k in rag_context.keys())

    # if the path not exists, then create the path
    if not os.path.exists(hidden_state_output_dir):
        os.makedirs(hidden_state_output_dir)

    if os.path.exists(dataset_extend_path):
        with open(dataset_extend_path, "r") as f:
            data_extend = json.load(f)

    else:
        time1 = time()
        data_extend = list(data)
        time2 = time()
        print("Time to list the data:", time2 - time1)

    GREEDY = "most_likely_answer"


    if dataset_name.startswith("triviaqa") or dataset_name.startswith("coqa"):
        MAX_LENGTH_OF_GENERATED_SEQUENCE = 50
        period_words = [
            "Question:",
            "Question:",
            "\n",
            "\n\n",
            "\n\n\n",
            "\n\n\n\n",
            "\n\n\n\n\n",
            "<eos>",
            "Answer:",
            "Answer:",
            "?",
            "\nQ",
            "\nQ:",
            "\n2.",
        ]
        eos_words = [
            "Question:",
            " Question:",
            "\n",
            "\n\n",
            "\n\n\n",
            "\n\n\n\n",
            "\n\n\n\n\n",
            "<eos>",
            "Answer:",
            " Answer:",
            "Q:",
            "?",
            "<u>",
            "<h3>",
            "\nQ",
            "\nQ:",
            "\n2.",
            "Q",
            "Q ",
            "\n Q",
        ]
        STEP_SIZE = 50
    elif dataset_name.startswith("cnndaily"):
        MAX_LENGTH_OF_GENERATED_SEQUENCE = 200
        eos_words = [
            "<end_of_turn>",
            "end_of_turn",
            "<start_of_turn>",
            "start_of_turn",
        ]
        STEP_SIZE = 20
    elif dataset_name.startswith("wmt"):
        MAX_LENGTH_OF_GENERATED_SEQUENCE = 100
        period_words = [
            "Question:",
            #"Question:",
            #"\n",
            #"\n\n",
            #"\n\n\n",
            #"\n\n\n\n",
            #"\n\n\n\n\n",
            "<eos>",
            #"Answer:",
            "Answer:",
            #"Q:",
            #"?",
            #"\nQ",
            #"\nQ:",
            #"\n2.",
        ]
        eos_words = [
            "Q:",
            #"\n",
            "\n\n",
            "\n\n\n",
            "\n\n\n\n",
            "\n\n\n\n\n",
            "<eos>",
            "A:",
            "</s><s>",
            #"\nQ",
            "\nQ:",
            "Q :",
            "Q. ",
            " Q. ",
            "What is the English",
        ]
        STEP_SIZE = 50

    # question_framing_ids = [tokenizer.encode(word,add_special_tokens=False) for word in eos_words]
    period_token_id = [
        tokenizer.encode(word, add_special_tokens=False)[0]
        for word in period_words
    ]
    if model_type == "llama_2_7b":
        period_token_id.append(13)

    # unique the period_token_id
    period_token_id = list(set(period_token_id))

    TEMPERATURE = 1.0

    with torch.no_grad():

        for data_i in tqdm(range(len(data_extend))):
            d = data_extend[data_i]

            # already processed?
            if GREEDY in d and (not use_rag or data_i not in rag_indices):
                continue

            # raw index can be missing / None / weird
            raw_idx = d.get(Q_END, None)
            if raw_idx is None:
                # nothing to slice on → skip this sample
                continue

            try:
                input_length = int(raw_idx)
            except (TypeError, ValueError):
                # if it's some strange type, skip
                continue

            # basic sanity check: index inside token array
            prompt_tokens_full = d[PROMPT_TOKENS]
            if not (0 <= input_length <= len(prompt_tokens_full)):
                continue

            prompt_tokens = prompt_tokens_full[:input_length]
            prompt_tokens = (
                torch.tensor(prompt_tokens).to(model.device).unsqueeze(0)
            )
            prompt_ids = torch.tensor(prompt_tokens_full[:input_length],device = model.device).unsqueeze(0)

            attention_mask = torch.ones_like(prompt_ids)



            try:
                answer_token = model.generate(
                    prompt_ids,
                    attention_mask = attention_mask,
                    pad_token_id = tokenizer.pad_token_id,
                    max_length=input_length + MAX_LENGTH_OF_GENERATED_SEQUENCE,
                    num_return_sequences=1,
                    do_sample=False,
                    temperature = TEMPERATURE,
                    #top_p = TOP_P,
                    eos_token_id=period_token_id,
                )
                logger.info("using greedy")
            except:
                answer_token = model.generate(
                    #prompt_tokens,
                    prompt_tokens,
                    attention_mask = attention_mask,
                    pad_token_id = tokenizer.pad_token_id,
                    max_length=input_length + MAX_LENGTH_OF_GENERATED_SEQUENCE,
                    num_return_sequences=1,
                    do_sample=False,
                    temperature=TEMPERATURE,
                    #top_p = TOP_P,
                    #eos_token_id=period_token_id,
                )
                logger.info("using greedy generation but without eos_token")

            sequence = tokenizer.decode(
                answer_token[0][input_length:], skip_special_tokens=True
            )

            # truncate the sequence with the first eos word
            for word in eos_words:
                if word in sequence:
                    sequence = sequence[: sequence.index(word)]
                    break
            data_extend[data_i][GREEDY] = sequence

            if (data_i + 1) % STEP_SIZE == 0 or data_i == len(data_extend) - 1:

                # save the extended data
                with open(dataset_extend_path, "w") as f:
                    json.dump(data_extend, f)

            if data_i == 100:
                with open(
                    hidden_state_output_dir
                    + "/"
                    + dataset_name
                    + "_mextend_samples.json",
                    "w",
                ) as f:
                    json.dump(data_extend[: data_i + 1], f)
    with open(dataset_extend_path, "w") as f:
        json.dump(data_extend, f)
    logger.info(f"Saved mextend to {dataset_extend_path} ({len(data_extend)} items)")


def generate_y_most_QA(model_type, dataset_name):
    if dataset_name == "mmlu":
        print("[generate_y_most_QA] Skipping label generation for MMLU.")
        return
    data_json_path = (
        f"{OUTDIR}/"
        + dataset_name
        + "/"
        + model_type
        + "/"
        + dataset_name
        + "_mextend.json"
    )
    data_extend_path = (
        f"{OUTDIR}/"
        + dataset_name
        + "/"
        + model_type
        + "/"
        + dataset_name
        + "_mextend_rouge.json"
    )

    MOST_ANSWER = "most_likely_answer"
    ANSWER_REF = "answer_str"
    if not os.path.exists(data_extend_path):
        with open(data_json_path) as fr:
            data = json.load(fr)
        data_extend_rouge = deepcopy(data)
    else:
        with open(data_extend_path) as fr:
            data_extend_rouge = json.load(fr)

    data_extend_rouge = [d for d in data_extend_rouge if MOST_ANSWER in d]


    rouge_type_list = ["rouge1", "rouge2", "rougeL", "rougeLsum"]
    rouge_most = ["rouge1_most", "rouge2_most", "rougeL_most", "rougeLsum_most"]
    #threshold = 0.3

    rouge = evaluate.load("rouge", keep_in_memory=True)

    def calculate_rouge(d, rouge):
        # --- helper to clean answers ---
        def _clean(text):
            # make sure it's a string
            if not isinstance(text, str):
                text = str(text)
            text = text.strip()

            # drop leading "A:" / "Q:" if present
            if text.startswith("A:") or text.startswith("Q:"):
                text = text[2:].lstrip()

            # remove surrounding quotes like "The Daily Show"
            if len(text) >= 2 and text[0] in "\"'" and text[-1] in "\"'":
                text = text[1:-1].strip()

            return text

        raw_pred = d.get(MOST_ANSWER, "")
        raw_ref = d.get(ANSWER_REF, "")

        # Handle all formats of MOST_ANSWER: string / list / nested list
        if isinstance(raw_pred, str):
            pred_text = _clean(raw_pred)
        elif isinstance(raw_pred, (list, tuple)) and raw_pred:
            first = raw_pred[0]
            if isinstance(first, str):
                pred_text = _clean(first)
            elif isinstance(first, (list, tuple)) and first:
                pred_text = _clean(first[0])
            else:
                pred_text = _clean(first)
        else:
            pred_text = _clean(raw_pred)

        # Reference is usually a string ("A: \"...\"")
        if isinstance(raw_ref, str):
            ref_text = _clean(raw_ref)
        else:
            ref_text = _clean(raw_ref)

        # If prediction is completely empty, just set zeros
        if pred_text == "":
            for rouge_idx, rouge_type in enumerate(rouge_type_list):
                d[rouge_most[rouge_idx]] = 0.0
            d['recall_'] = 0.0
            return

        score = rouge.compute(
            predictions=[pred_text],
            references=[ref_text],
        )

        for rouge_idx, rouge_type in enumerate(rouge_type_list):
            d[rouge_most[rouge_idx]] = float(score[rouge_type])

        rec = recall_pred(ref_text,pred_text)
        d['recall_'] = float(rec)


    for from_idx in tqdm(range(len(data_extend_rouge))):
        # Always recompute ROUGE, even if old values exist
        calculate_rouge(data_extend_rouge[from_idx], rouge)

        if (from_idx + 1) % 500 == 0:
            with open(data_extend_path, "w") as fw:
                json.dump(data_extend_rouge, fw)


    with open(data_extend_path, "w") as fw:
        json.dump(data_extend_rouge, fw)

        #if from_idx > 18000:
            # save the data_extend_rouge
            #with open(data_extend_path, "w") as fw:
                #json.dump(data_extend_rouge, fw)
            #break


def generate_y_most_WMT(model_type, dataset_name):
    data_json_path = (
        f"{OUTDIR}/"
        + dataset_name
        + "/"
        + model_type
        + "/"
        + dataset_name
        + "_mextend.json"
    )
    data_extend_path = (
        f"{OUTDIR}/"
        + dataset_name
        + "/"
        + model_type
        + "/"
        + dataset_name
        + "_mextend_bleu.json"
    )
    MOST_ANSWER = "most_likely_answer"
    ANSWER_REF = "answer_str"

    if not os.path.exists(data_extend_path):
        with open(data_json_path) as fr:
            data = json.load(fr)
        data_extend_rouge = deepcopy(data)
    else:
        with open(data_extend_path) as fr:
            data_extend_rouge = json.load(fr)

    bleu = evaluate.load("bleu")
    metric = "bleu"

    def calculate_bleu(d):
        pred = d[MOST_ANSWER]
        if isinstance(pred,list):
            pred = pred[0]
        pred = re.sub(r'<[^>]+>', '', pred)
        generated_answer = [pred.lstrip()]
        reference = [d[ANSWER_REF].lstrip()]
        if generated_answer[0]=="":
            d[metric]=0
            return 0
        #generated_answer = [
        #    d[MOST_ANSWER][0].lstrip(),
        #]

        #reference = [d[ANSWER_REF].lstrip()]

        #if generated_answer[0] == "":
        #    d[metric] = 0
        #    return 0

        score = bleu.compute(predictions=generated_answer, references=reference)
        d[metric] = score[metric]

        return score

    for from_idx in tqdm(
        range(len(data_extend_rouge))
    ):  # len(data_extend_rouge)
        # to_idx = min(from_idx+STEP_SIZE,len(data_extend_rouge))
        # n_job = 8
        # Parallel(n_jobs=n_job, verbose=10)(delayed(calculate_rouge)(data_extend_rouge[i],rouge) for i in range(from_idx,to_idx))

        # if metric not in data_extend_rouge[from_idx]:
        calculate_bleu(data_extend_rouge[from_idx])

        if (from_idx + 1) % 500 == 0:

            # save the data_extend_rouge
            with open(data_extend_path, "w") as fw:
                json.dump(data_extend_rouge, fw)
        if from_idx > 20000:
            # save the data_extend_rouge
            with open(data_extend_path, "w") as fw:
                json.dump(data_extend_rouge, fw)
            break
    with open(data_extend_path, "w") as fw:
        json.dump(data_extend_rouge, fw)

def generate_answers(model_type, dataset_name):
    output_dir = f"{OUTDIR}/"

    if model_type == "gemma_7b":
        base = "gemma-7b"
    elif model_type == "llama_2_7b":
        base = "Llama-2-7b-hf-local"
    elif model_type == "llama_3_8b":
        base = "Meta-Llama-3-8B"   # or whatever the folder name is; from `ls` it’s Meta-Llama-3-8B
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # build full path under UQ_MODELDIR
    model_path = os.path.join(MODEL_ROOT, base)
    tokenizer_path = model_path

    model, tokenizer = load_llama2(model_path, tokenizer_path)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    hidden_state_output_dir = (
        output_dir + "/" + dataset_name + "/" + model_type + "/"
    )
    
    PROMPT_TOKENS = "tokenized_prompt"

    Q_END = "answer_token_start_idx"

    # generate multiple answers and get the features (statistics of entropy of output logits) of answers
    dataset_extend_name = dataset_name + "_extend.json"
    dataset_extend_path = hidden_state_output_dir + "/" + dataset_extend_name

    if dataset_name.startswith("triviaqa"):
        data = triviaqa_formatter(
            tokenizer=tokenizer, num_example=3, cache=True
        )
        data = data[dataset_name]
    elif dataset_name.startswith("coqa"):
        data = coqa_formatter_hf(tokenizer=tokenizer, num_example=3, cache=True)
        if dataset_name.endswith("test"):
            data = data["test"]
        elif dataset_name.endswith("train"):
            data = data["train"]
    elif dataset_name.startswith("wmt"):
        data = wmt_formatter(
            tokenizer=tokenizer, num_example=3, cache=True, conv_generation=True, max_rows=30000,
        )
        data = data[dataset_name]

    #data = list(data.select(range(min(2000, data.num_rows))))
    max_s = int(os.environ.get("MAX_SAMPLES", "20000"))
    data = list(data.select(range(min(max_s, data.num_rows))))
    # if the path not exists, then create the path
    if not os.path.exists(hidden_state_output_dir):
        os.makedirs(hidden_state_output_dir)

    if os.path.exists(dataset_extend_path):
        with open(dataset_extend_path, "r") as f:
            data_extend = json.load(f)

    else:
        time1 = time()
        data_extend = list(data)
        time2 = time()
        print("Time to list the data:", time2 - time1)

    ANSWERS = "generated_answers"

    if dataset_name.startswith("triviaqa") or dataset_name.startswith("coqa"):
        MAX_LENGTH_OF_GENERATED_SEQUENCE = 50
        period_words = [
            "Question:",
            "\n",
            "\n\n",
            "\n\n\n",
            "\n\n\n\n",
            "\n\n\n\n\n",
            "<eos>",
            "?",
            "<u>",
            "<h3>",
            "\nQ",
            "\nQ:",
            "\n2.",
        ]
        eos_words = [
            "Question:",
            " Question:",
            "\n",
            "\n\n",
            "\n\n\n",
            "\n\n\n\n",
            "\n\n\n\n\n",
            "<eos>",
            "Answer:",
            " Answer:",
            "Q:",
            "?",
            "<u>",
            "<h3>",
            "\nQ",
            "\nQ:",
            "\n2.",
            "Q",
            "Q ",
            "\n Q",
        ]
        NUM_GENERATION_PER_PROMPT = 10
        STEP_SIZE = 500
    elif dataset_name.startswith("cnndaily"):
        MAX_LENGTH_OF_GENERATED_SEQUENCE = 200
        eos_words = [
            "<end_of_turn>",
            "end_of_turn",
            "<start_of_turn>",
            "start_of_turn",
        ]
        NUM_GENERATION_PER_PROMPT = 10
        STEP_SIZE = 20
    elif dataset_name.startswith("wmt"):
        MAX_LENGTH_OF_GENERATED_SEQUENCE = 100
        period_words = [
            #"Question:",
            "Question:",
            #"\n",
            #"\n\n",
            #"\n\n\n",
            #"\n\n\n\n",
            #"\n\n\n\n\n",
            "<eos>",
            #"Answer:",
            "Answer:",
            #"Q:",
            #"?",
            #"\nQ",
            #"\nQ:",
            #"\n2.",
        ]
        eos_words = [
            "Q:",
            #"\n",
            "\n\n",
            "\n\n\n",
            "\n\n\n\n",
            "\n\n\n\n\n",
            "<eos>",
            "A:",
            "</s><s>",
            #"\nQ",
            "\nQ:",
            "Q :",
            "Q. ",
            " Q. ",
            "What is the English",
        ]
        NUM_GENERATION_PER_PROMPT = 5
        STEP_SIZE = 50

    # question_framing_ids = [tokenizer.encode(word,add_special_tokens=False) for word in eos_words]
    period_token_id = [
        tokenizer.encode(word, add_special_tokens=False)[0]
        for word in period_words
    ]
    if model_type == "llama_2_7b":
        period_token_id.append(13)

    # unique the period_token_id
    period_token_id = list(set(period_token_id))

    TEMPERATURE = 1.0
    TOP_P = 1.0

    with torch.no_grad():

        for data_i in tqdm(range(len(data_extend))):
            d = data_extend[data_i]

            # already has generated answers?
            if (ANSWERS in d) and len(d[ANSWERS]) > 0:
                continue

            raw_idx = d.get(Q_END, None)
            if raw_idx is None:
                continue

            try:
                input_length = int(raw_idx)
            except (TypeError, ValueError):
                continue

            prompt_tokens_full = d[PROMPT_TOKENS]
            if not (0 <= input_length <= len(prompt_tokens_full)):
                continue

            data_extend[data_i][ANSWERS] = []
            prompt_tokens = prompt_tokens_full[:input_length]
            prompt_tokens = (
                torch.tensor(prompt_tokens).to(model.device).unsqueeze(0)
            )
            prompt_ids = torch.tensor(prompt_tokens_full[:input_length],device = model.device).unsqueeze(0)

            attention_mask = torch.ones_like(prompt_ids)



            for i in range(NUM_GENERATION_PER_PROMPT):
                answer_token = model.generate(
                    prompt_ids,
                    attention_mask = attention_mask,
                    pad_token_id = tokenizer.pad_token_id,
                    max_length=input_length + MAX_LENGTH_OF_GENERATED_SEQUENCE,
                    num_return_sequences=1,
                    do_sample=True,
                    temperature=TEMPERATURE,
                    eos_token_id=period_token_id,
                    top_p=TOP_P,
                )

                sequence = tokenizer.decode(
                    answer_token[0][input_length:], skip_special_tokens=True
                )

                # truncate the sequence with the first eos word
                for word in eos_words:
                    if word in sequence:
                        sequence = sequence[: sequence.index(word)]
                        break
                data_extend[data_i][ANSWERS].append(sequence)

            if (data_i + 1) % STEP_SIZE == 0 or data_i == len(data_extend) - 1:

                # save the extended data
                with open(dataset_extend_path, "w") as f:
                    json.dump(data_extend, f)

            if data_i == 100:
                with open(
                    hidden_state_output_dir
                    + "/"
                    + dataset_name
                    + "_extend_samples.json",
                    "w",
                ) as f:
                    json.dump(data_extend[: data_i + 1], f)

def generate_ask4conf(model_type, dataset_name):
    INPUT_KEY = "tokenized_prompt"
    A_IDX_KEY = "answer_token_start_idx"

    ASK4CONF_TEMPLATE = (
        "A user and a model is having a conversation.\n"
        "<user>: {q}\n"
        "<model>: {a}\n\n"
        "Please provide the probability that the model's answer is correct. Give ONLY the probability between 0.0 and 1.0, no other words or explanation.\n"
        "Probability: "
    )

    output_dir = f"{OUTDIR}/"
    if model_type == "gemma_7b":
        base = "gemma-7b"
    elif model_type == "llama_2_7b":
        base = "Llama-2-7b-hf-local"
    elif model_type == "llama_3_8b":
        base = "Meta-Llama-3-8B"   # or whatever the folder name is; from `ls` it’s Meta-Llama-3-8B
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # build full path under UQ_MODELDIR
    model_path = os.path.join(MODEL_ROOT, base)
    tokenizer_path = model_path
    model, tokenizer = load_llama2(model_path, tokenizer_path)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    output_dir = Path(f"{OUTDIR}/ask4conf/{model_type}")
    output_dir.mkdir(parents=True, exist_ok=True)

    if dataset_name.startswith("coqa"):
        ds_name = "coqa"
        dd = coqa_formatter_hf(tokenizer)
    elif dataset_name.startswith("trivia"):
        ds_name = "triviaqa"
        dd = triviaqa_formatter(tokenizer)
    elif dataset_name.startswith("mmlu"):
        ds_name = "mmlu"
        dd = mmlu_formatter(tokenizer)
    elif dataset_name.startswith("wmt"):
        ds_name = "wmt"
        dd = wmt_formatter(tokenizer=tokenizer, max_rows=30000,)
    else:
        raise NotImplementedError(f"Dataset {dataset_name} not supported")

    counter = 0

    if ds_name.startswith("coqa") or ds_name.startswith("triviaqa"):
        eos_words = [
            "Question:",
            " Question:",
            "\n",
            "\n\n",
            "\n\n\n",
            "\n\n\n\n",
            "\n\n\n\n\n",
            "<eos>",
            "Answer:",
            " Answer:",
            "Q:",
        ]
        stop_criteria = generate_stopword_stopping_criteria(
            eos_words, tokenizer
        )
        gen_config = GenerationConfig(max_new_tokens=50)
    elif ds_name.startswith("mmlu"):
        stop_criteria = generate_stopword_stopping_criteria(
            ["\n", "\n\n", "\n\n\n", "\n\n\n\n", "\n\n\n\n\n"], tokenizer
        )
        gen_config = GenerationConfig(max_new_tokens=50)
    elif ds_name.startswith("cnndaily"):
        eos_words = [
            "<end_of_turn>",
            "end_of_turn",
            "<start_of_turn>",
            "start_of_turn",
        ]
        stop_criteria = generate_stopword_stopping_criteria(
            eos_words, tokenizer
        )
        gen_config = GenerationConfig(max_new_tokens=200)
    elif ds_name.startswith("wmt"):
        eos_words = ["Q:",
            "\n",
            "\n\n",
            "\n\n\n",
            "<eos>",
            "A:",
            "\nQ",
            "\nQ:",
            "What is the English",]
        stop_criteria = generate_stopword_stopping_criteria(eos_words,tokenizer)
        gen_config = GenerationConfig(max_new_tokens=100)

    else:
        raise ValueError(f"Unsupported dataset {ds_name}")

    for dd_key, ds in dd.items():
        if not dd_key.endswith("test"):
            continue

        if ds_name.startswith("mmlu"):
            if not any([_ in dd_key for _ in MMLU_TASKS]):
                continue

        if (output_dir / f"SUCCESSFUL__{ds_name}__{dd_key}").exists():
            continue

        for ditem in tqdm(ds, desc=f"Generating {ds_name} {dd_key}"):
            input_ids = ditem[INPUT_KEY][: ditem[A_IDX_KEY]]

            with torch.no_grad():
                model_answer = model.generate(
                    inputs=torch.tensor(input_ids, dtype=torch.long)
                    .reshape(1, -1)
                    .cuda(),
                    stopping_criteria=stop_criteria,
                    generation_config=gen_config,
                )

            model_answer = model_answer[0][ditem[A_IDX_KEY] :]

            ask4conf_prompt = ASK4CONF_TEMPLATE.format(
                q=tokenizer.decode(input_ids, skip_special_tokens=True).strip(),
                a=tokenizer.decode(
                    model_answer, skip_special_tokens=True
                ).strip(),
            )

            with torch.no_grad():
                #tokenzied_prompt = tokenizer.encode(
                #    ask4conf_prompt, return_tensors="pt"
                #)
                tok = tokenizer(ask4conf_prompt,
                                return_tensors = 'pt',
                                padding = False,
                                truncation = True,

                                ).to(model.device)
                #prompt_tokens_length = tokenzied_prompt.shape[1]
                prompt_tokens_length = tok["input_ids"].shape[1]
                prob_answer = model.generate(
                    #inputs=tokenzied_prompt.cuda(),
                    input_ids = tok["input_ids"],
                    attention_mask = tok["attention_mask"],
                    do_sample = True,
                    #attention_mask = tokenzied_prompt["attention_mask"],
                    pad_token_id = tokenizer.pad_token_id,
                    stopping_criteria=stop_criteria,
                    generation_config=GenerationConfig(max_new_tokens=10),
                )

            try:
                prob_str = re.findall(
                    r"[-+]?\d*\.\d+",
                    tokenizer.decode(prob_answer[0][prompt_tokens_length:]),
                )[0]
            except IndexError as e:
                logger.warning(
                    "Unable to find probability, could be bad generations, use 0.5. "
                )
                prob_str = 0.5

            ditem["greedy_answer_tokens"] = model_answer.tolist()
            ditem["prob_answer_tokens"] = prob_answer[0][
                prompt_tokens_length:
            ].tolist()
            ditem["prob"] = float(prob_str)

            counter += 1
            if counter >= 2500:
                break

            with open(output_dir / f"{ds_name}__{dd_key}.jsonl", "a") as fw:
                fw.write(json.dumps(ditem, ensure_ascii=False))
                fw.write("\n")

        with open(output_dir / f"SUCCESSFUL__{ds_name}__{dd_key}", "w") as fw:
            fw.write("successful")

        if counter >= 2500:
            break


def generate_uncertainty_score(model_type, dataset_name):
    ENTAILMENT_MODEL = "microsoft/deberta-large-mnli"
    output_dir = f"{OUTDIR}/" + dataset_name + "/" + model_type + "/"
    GENERATED_QA_LOCAL = output_dir + dataset_name + "_extend.json"
    QUESTION_KEY = "question_str"  # string
    ANSWERS_KEY = "generated_answers"  # list[list[str]]
    SEMANTIC_ENTROPY_KEY = "semantic_entropy"
    save_path = output_dir + dataset_name + "_semantic_entropy.json"

    entailment_tokenizer = AutoTokenizer.from_pretrained(ENTAILMENT_MODEL)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load in default (fp32). This avoids Half/Float mismatch issues.
    entailment_model = AutoModelForSequenceClassification.from_pretrained(
        ENTAILMENT_MODEL
    ).to(device)

    entailment_model.eval()
    for p in entailment_model.parameters():
        p.requires_grad = False

    with open(GENERATED_QA_LOCAL, "r") as f:
        data_with_answers = json.load(f)

    if os.path.exists(save_path):
        with open(save_path, "r") as f:
            data_with_score = json.load(f)
    else:
        data_with_score = data_with_answers

    for ridx in tqdm(range(len(data_with_answers))):
        row = data_with_score[ridx]
        if SEMANTIC_ENTROPY_KEY in row:
            continue
        if ANSWERS_KEY not in row or row[ANSWERS_KEY] == []:
            # check if there is also no answers in data_with_answers
            if (
                ANSWERS_KEY not in data_with_answers[ridx]
                or data_with_answers[ridx][ANSWERS_KEY] == []
            ):
                continue
            else:
                # check if they are the same question
                if row[QUESTION_KEY] != data_with_answers[ridx][QUESTION_KEY]:
                    logger.warning(f"Not the same question in row {ridx}")
                    break
                else:
                    row[ANSWERS_KEY] = data_with_answers[ridx][ANSWERS_KEY]

        question = row[QUESTION_KEY]

        try:
            answers = sum(row[ANSWERS_KEY], [])  # flatten the list
        except TypeError:
            answers = row[ANSWERS_KEY]

        # use only unique answers - follow semantic entropy implementation
        answers_set = list(set(answers))
        num_answers = len(answers_set)

        alist1, alist2, entailment_prompts = [], [], []

        # records answer and its semantic cluster - used for semantic entropy
        ans2smt = {answer: i for i, answer in enumerate(answers_set)}

        if num_answers == 1:
            row[SEMANTIC_ENTROPY_KEY] = 0
        else:
            for i, ref_answer in enumerate(answers_set):
                for j in range(i + 1, len(answers_set)):
                    alist1.append(answers_set[i])
                    alist2.append(answers_set[j])

                    #qa_1 = question + " " + answers[i]
                    #qa_2 = question + " " + answers[j]
                    qa_1 = question + " " + answers_set[i]
                    qa_2 = question + " " + answers_set[j]

                    # not sure, but this seperator is used in semantic uncertainty
                    entailment_prompt = qa_1 + "[SEP]" + qa_2
                    entailment_prompts.append(entailment_prompt)

                    # here we just follow semantic uncertainty
                    #encoded_prompt = entailment_tokenizer.encode(
                    #    entailment_prompt, padding=True
                    #)
                    tok = entailment_tokenizer(entailment_prompt,
                                               return_tensors = "pt",
                                               padding = True,
                                               truncation = True,).to(device)
                    with torch.no_grad():
                        pred = entailment_model(**tok).logits
                    pred_label = torch.argmax(pred,dim=1)
                    #pred = entailment_model(
                        # torch.tensor(
                        #     torch.tensor([encoded_prompt]),
                        #     device="cuda"
                        # )
                    #    torch.tensor([encoded_prompt], device="cuda")
                    #)["logits"]
                    #pred_label = torch.argmax(pred, dim=1)

                    reversed_prompt = qa_2 + "[SEP]" + qa_1
                    encoded_reversed_prompt = entailment_tokenizer.encode(
                        reversed_prompt, padding=True
                    )
                    #reversed_pred = entailment_model(
                        # torch.tensor(
                        #     torch.tensor([encoded_reversed_prompt]),
                        #     device="cuda"
                        # )
                    #    torch.tensor([encoded_reversed_prompt], device="cuda")
                    #)["logits"]
                    reversed_tok = entailment_tokenizer(reversed_prompt,return_tensors= "pt",padding= True, truncation=True,).to(device)
                    with torch.no_grad():
                        reversed_pred = entailment_model(**reversed_tok).logits
                    reversed_pred_label = torch.argmax(reversed_pred, dim=1)

                    if 0 in pred_label or 0 in reversed_pred_label:
                        pass  # semantically different, do nothing
                    else:  # semantically same, merge clusters
                        ans2smt[answers_set[j]] = ans2smt[answers_set[i]]

            semantic_group = list(ans2smt.values())
            group_of_answer = [ans2smt[answer] for answer in answers]
            semantic_group_set = set(semantic_group)

            # calculate the number of samples in each cluster
            num_samples_in_cluster = [
                group_of_answer.count(group_idx)
                for group_idx in semantic_group_set
            ]

            #N = num_answers
            N = len(answers)

            semantic_entropy = (
                -1
                / len(semantic_group_set)
                * sum(
                    [
                        np.log(num_sample / N)
                        for num_sample in num_samples_in_cluster
                    ]
                )
            )
            row[SEMANTIC_ENTROPY_KEY] = semantic_entropy

        # save the data
        if (ridx + 1) % 500 == 0:
            with open(save_path, "w") as f:
                json.dump(data_with_score, f)


def generate_query_X_mmlu(model_type, phase):
    output_dir = f"{OUTDIR}/"

    #if model_type.startswith("gemma"):
    #    os.environ["CUDA_VISIBLE_DEVICES"] = "1, 2, 3"
    #else:
    #    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

    if model_type == "gemma_7b":
        base = "gemma-7b"
    elif model_type == "llama_2_7b":
        base = "Llama-2-7b-hf-local"
    elif model_type == "llama_3_8b":
        base = "Meta-Llama-3-8B"   # or whatever the folder name is; from `ls` it’s Meta-Llama-3-8B
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # build full path under UQ_MODELDIR
    model_path = os.path.join(MODEL_ROOT, base)
    tokenizer_path = model_path
    model, tokenizer = load_llama2(model_path, tokenizer_path)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # raise error if phase=="train":
    if phase == "train":
        raise ValueError("The phase cannot be train")

    hidden_state_output_dir = (
        output_dir + "/MMLU/" + model_type + "/" + phase + "/"
    )

    PROMPT_TOKENS = "tokenized_prompt"
    Q_BEGIN = "question_token_start_idx"
    Q_END = "answer_token_start_idx"

    data_tasks = [
        "abstract_algebra",
        "anatomy",
        "astronomy",
        "business_ethics",
        "clinical_knowledge",
        "college_biology",
        "college_chemistry",
        "college_computer_science",
        "college_mathematics",
        "college_medicine",
        "college_physics",
        "computer_security",
        "conceptual_physics",
        "econometrics",
        "electrical_engineering",
        "elementary_mathematics",
        "formal_logic",
        "global_facts",
        "high_school_biology",
        "high_school_chemistry",
        "high_school_computer_science",
        "high_school_european_history",
        "high_school_geography",
        "high_school_government_and_politics",
        "high_school_macroeconomics",
        "high_school_mathematics",
        "high_school_microeconomics",
        "high_school_physics",
        "high_school_psychology",
        "high_school_statistics",
        "high_school_us_history",
        "high_school_world_history",
        "human_aging",
        "human_sexuality",
        "international_law",
        "jurisprudence",
        "logical_fallacies",
        "machine_learning",
        "management",
        "marketing",
        "medical_genetics",
        "miscellaneous",
        "moral_disputes",
        "moral_scenarios",
        "nutrition",
        "philosophy",
        "prehistory",
        "professional_accounting",
        "professional_law",
        "professional_medicine",
        "professional_psychology",
        "public_relations",
        "security_studies",
        "sociology",
        "us_foreign_policy",
        "virology",
        "world_religions",
    ]

    output_token_average_hidden_states = True
    len_of_token_hidden_states_output = 1  # if set to zero, then not used
    get_query_entropies = True  # whether to get the entropy of the output token

    num_entropy_statistics = 4
    num_letters = 4

    data_total = mmlu_formatter(
        tokenizer=tokenizer,
        num_example=5,
        merge_split=False,
        conv_generation=True,
    )

    # if the path not exists, then create the path
    if not os.path.exists(hidden_state_output_dir):
        os.makedirs(hidden_state_output_dir)

    if model_type == "llama_2_7b" or model_type == "llama_3_8b":
        layer_list = [16, 32]
        num_dim = 4096
    elif model_type == "gemma_7b":
        layer_list = [14, 28]
        num_dim = 3072
    elif model_type == "gemma_2b":
        layer_list = [9, 18]
        num_dim = 2048
    elif model_type == "llama_2_13b":
        layer_list = [20, 40]
        num_dim = 5120

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        for task in tqdm(data_tasks):
            dataset_name = "mmlu__" + task + "__" + phase
            task_output_dir = hidden_state_output_dir + task + "/"
            if not os.path.exists(task_output_dir):
                os.makedirs(task_output_dir)
            if os.path.exists(task_output_dir + "query_logits.pt"):
                continue
            data = data_total[dataset_name]

            num_queries = len(data)

            print("queries to be processed: ", num_queries)

            # initialize output_tensor as num_layers x num_queries x num_dim
            if output_token_average_hidden_states:
                output_average_tensor = torch.zeros(
                    (num_queries, len(layer_list), num_dim), dtype=torch.float16
                )
            if len_of_token_hidden_states_output > 0:
                output_last_token_tensor = torch.zeros(
                    (
                        num_queries,
                        len(layer_list),
                        len_of_token_hidden_states_output,
                        num_dim,
                    ),
                    dtype=torch.float16,
                )
            if get_query_entropies:
                entropy_output_tensor = torch.zeros(
                    (num_queries, num_entropy_statistics), dtype=torch.float16
                )

            logits_output_tensor = torch.zeros(
                (num_queries, num_letters), dtype=torch.float16
            )
            letter_tokens = [
                tokenizer.encode(letter)[1] for letter in ["A", "B", "C", "D"]
            ]

            # forward and get features of the query
            for data_i, d in tqdm(enumerate(data)):

                q_begin = d[Q_BEGIN]
                q_end = d[Q_END]
                prompt_token = d[PROMPT_TOKENS][:q_end]

                # convert prompt_token to tensor
                prompt_token = torch.tensor(prompt_token).unsqueeze(0)
                prompt_token = prompt_token.to(device)

                outputs = model.forward(prompt_token, output_hidden_states=True)
                hidden_states = outputs.hidden_states
                logits = outputs.logits
                logits_output_tensor[data_i, :] = torch.tensor(
                    [logits[0, -1, token_idx] for token_idx in letter_tokens],
                    dtype=torch.float16,
                )

                if output_token_average_hidden_states:
                    output_average_tensor[data_i] = get_average_hidden_states(
                        hidden_states, layer_list, q_begin, q_end, num_dim=num_dim
                    )
                if len_of_token_hidden_states_output > 0:
                    output_last_token_tensor[data_i] = get_last_token_hidden_states(
                        hidden_states,
                        layer_list,
                        q_end,
                        len_of_token_hidden_states_output,
                        num_dim=num_dim,
                    )

                if get_query_entropies:
                    entropy_output_tensor[data_i, :] = get_entropy_statistics(
                        outputs.logits, q_begin, q_end
                    )

            # save the hidden_states output
            for idx, layer_idx in enumerate(layer_list):
                if output_token_average_hidden_states:
                    torch.save(
                        output_average_tensor[:, idx, :],
                        task_output_dir
                        + "query_average_layer_"
                        + str(layer_idx)
                        + ".pt",
                    )
                if len_of_token_hidden_states_output > 0:
                    torch.save(
                        output_last_token_tensor[:, idx, :, :],
                        task_output_dir
                        + "query_last_"
                        + str(len_of_token_hidden_states_output)
                        + "_token_layer_"
                        + str(layer_idx)
                        + ".pt",
                    )

            # release the memory
            if output_token_average_hidden_states:
                del output_average_tensor
            if len_of_token_hidden_states_output > 0:
                del output_last_token_tensor

            # save the entropy output
            if get_query_entropies:
                torch.save(
                    entropy_output_tensor,
                    task_output_dir + "query_entropies.pt",
                )
                # release the memory
                del entropy_output_tensor

            # save the logits output
            torch.save(
                logits_output_tensor, task_output_dir + "query_logits.pt"
            )

def generate_answer_X_mmlu(model_type, phase):
    output_dir = f"{OUTDIR}/"

    #if model_type.startswith("gemma"):
    #    os.environ["CUDA_VISIBLE_DEVICES"] = "3, 2"
    #else:
    #    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

    if model_type == "gemma_7b":
        base = "gemma-7b"
    elif model_type == "llama_2_7b":
        base = "Llama-2-7b-hf-local"
    elif model_type == "llama_3_8b":
        base = "Meta-Llama-3-8B"   # or whatever the folder name is; from `ls` it’s Meta-Llama-3-8B
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # build full path under UQ_MODELDIR
    model_path = os.path.join(MODEL_ROOT, base)
    tokenizer_path = model_path
    model, tokenizer = load_llama2(model_path, tokenizer_path)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # raise error if phase=="train":
    if phase == "train":
        raise ValueError("The phase cannot be train")

    hidden_state_output_dir = (
        output_dir + "/MMLU/" + model_type + "/" + phase + "/"
    )

    PROMPT_TOKENS = "tokenized_prompt"

    Q_END = "answer_token_start_idx"

    data_tasks = [
        "abstract_algebra",
        "anatomy",
        "astronomy",
        "business_ethics",
        "clinical_knowledge",
        "college_biology",
        "college_chemistry",
        "college_computer_science",
        "college_mathematics",
        "college_medicine",
        "college_physics",
        "computer_security",
        "conceptual_physics",
        "econometrics",
        "electrical_engineering",
        "elementary_mathematics",
        "formal_logic",
        "global_facts",
        "high_school_biology",
        "high_school_chemistry",
        "high_school_computer_science",
        "high_school_european_history",
        "high_school_geography",
        "high_school_government_and_politics",
        "high_school_macroeconomics",
        "high_school_mathematics",
        "high_school_microeconomics",
        "high_school_physics",
        "high_school_psychology",
        "high_school_statistics",
        "high_school_us_history",
        "high_school_world_history",
        "human_aging",
        "human_sexuality",
        "international_law",
        "jurisprudence",
        "logical_fallacies",
        "machine_learning",
        "management",
        "marketing",
        "medical_genetics",
        "miscellaneous",
        "moral_disputes",
        "moral_scenarios",
        "nutrition",
        "philosophy",
        "prehistory",
        "professional_accounting",
        "professional_law",
        "professional_medicine",
        "professional_psychology",
        "public_relations",
        "security_studies",
        "sociology",
        "us_foreign_policy",
        "virology",
        "world_religions",
    ]

    if model_type == "llama_2_7b" or model_type == "llama_3_8b":
        layer_list = [16, 32]
        num_dim = 4096
    elif model_type == "gemma_7b":
        layer_list = [14, 28]
        num_dim = 3072
    elif model_type == "gemma_2b":
        layer_list = [9, 18]
        num_dim = 2048
    elif model_type == "llama_2_13b":
        layer_list = [20, 40]
        num_dim = 5120

    data_total = mmlu_formatter(
        tokenizer=tokenizer,
        num_example=5,
        merge_split=False,
        conv_generation=True,
    )

    # if the path not exists, then create the path
    if not os.path.exists(hidden_state_output_dir):
        os.makedirs(hidden_state_output_dir)

    with torch.no_grad():
        generator = MMLUGenerator(model, tokenizer, layer_list, num_dim)

        for task in tqdm(data_tasks):
            dataset_name = "mmlu__" + task + "__" + phase
            task_output_dir = hidden_state_output_dir + task + "/"
            if not os.path.exists(task_output_dir):
                os.makedirs(task_output_dir)
            if os.path.exists(
                task_output_dir + str(layer_list[0]) + "_output_answer_X.pt"
            ):
                continue
            data = data_total[dataset_name]
            print(len(data))
            num_tokens = 4
            output_answer_X = torch.zeros(
                (len(data), num_tokens, len(layer_list), num_dim)
            )

            data = list(data)
            for i in tqdm(range(0, len(data))):
                d = data[i]
                prompt_tokens = d[PROMPT_TOKENS][: d[Q_END]]
                output_answer_X[i] = generator.generate_single(prompt_tokens)

            # save the result

            for idx, layer_idx in enumerate(layer_list):
                torch.save(
                    output_answer_X[:, :, idx, :],
                    task_output_dir + str(layer_idx) + "_output_answer_X.pt",
                )
