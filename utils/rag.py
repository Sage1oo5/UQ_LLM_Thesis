"""
utils/rag.py — Dense retriever + corpus builders for all datasets.

CORPUS STRATEGY PER DATASET:
    TriviaQA: Wikipedia articles (real-world, no answer leakage)
    CoQA:     Story passages from the dataset (these ARE the evidence — not cheating,
              CoQA questions are specifically about these stories)
    MMLU:     Wikipedia articles filtered by subject (real-world)
    WMT:      Bilingual parallel corpus (standard for translation)

USAGE:
    # Build Wikipedia corpus for TriviaQA :
    python -c "from utils.rag import build_triviaqa_wiki_corpus; build_triviaqa_wiki_corpus()"

    # Build and index:
    python test_retriever.py --dataset triviaqa --rebuild
"""

import json
import os
import re
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
from loguru import logger

DATA_ROOT = os.environ.get("UQ_DATADIR", "./data")




class DenseRetriever:


    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.embeddings = None   # np.ndarray, shape (n_chunks, dim)
        self.chunks = []         # list of passage strings
        self.model_name = model_name

    def build_index(self, passages: List[str], batch_size: int = 256):
        logger.info(f"Encoding {len(passages)} passages (batch_size={batch_size})...")
        self.chunks = passages
        self.embeddings = self.model.encode(
            passages, batch_size=batch_size, show_progress_bar=True,
            normalize_embeddings=True,
        )
        logger.info(f"Index built: {self.embeddings.shape}")

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 0.0) -> List[Dict]:
        if self.embeddings is None or len(self.embeddings) == 0:
            return []
        q_vec = self.model.encode([query], normalize_embeddings=True)
        scores = (q_vec @ self.embeddings.T).flatten()
        top_ids = np.argsort(scores)[::-1][:top_k]
        results = []
        for i in top_ids:
            if scores[i] >= min_score:
                results.append({
                    "passage": self.chunks[i],
                    "score": float(scores[i]),
                    "index": int(i),
                })
        return results

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        np.save(os.path.join(path, "embeddings.npy"), self.embeddings)
        with open(os.path.join(path, "chunks.json"), "w") as f:
            json.dump(self.chunks, f)
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump({"model_name": self.model_name}, f)
        logger.info(f"Saved index to {path}: {len(self.chunks)} chunks")

    @classmethod
    def load(cls, path: str) -> "DenseRetriever":
        with open(os.path.join(path, "config.json")) as f:
            config = json.load(f)
        retriever = cls(model_name=config["model_name"])
        retriever.embeddings = np.load(os.path.join(path, "embeddings.npy"))
        with open(os.path.join(path, "chunks.json")) as f:
            retriever.chunks = json.load(f)
        logger.info(f"Loaded index from {path}: {len(retriever.chunks)} chunks")
        return retriever




def chunk_text(text: str, chunk_size: int = 256, overlap: int = 64) -> List[str]:
    words = text.split()
    if len(words) <= chunk_size:
        return [text.strip()] if text.strip() else []
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk.strip())
        start += chunk_size - overlap
    return chunks




def build_triviaqa_wiki_corpus(
    chunk_size: int = 256,
    overlap: int = 64,
    save_path: str = None,
) -> List[str]:

    # Check cache
    if save_path and os.path.exists(save_path):
        logger.info(f"Loading cached TriviaQA evidence corpus from {save_path}")
        with open(save_path) as f:
            return json.load(f)

    logger.info("Building TriviaQA corpus from evidence pages (entity_pages)...")
    logger.info("This uses the curated Wikipedia pages bundled with TriviaQA.")

    from datasets import load_dataset

    try:
        ds = load_dataset("trivia_qa", "rc", split="train",
                          trust_remote_code=True)
    except Exception as e:
        logger.warning(f"Failed to load trivia_qa 'rc' config: {e}")
        logger.info("Falling back to generic Wikipedia...")
        return _build_triviaqa_generic_wiki(
            chunk_size=chunk_size, overlap=overlap, save_path=save_path
        )

    all_chunks = []
    seen_titles = set()
    doc_count = 0

    for i, sample in enumerate(ds):
        entity_pages = sample.get("entity_pages", {})
        titles = entity_pages.get("title", [])
        contexts = entity_pages.get("wiki_context", [])

        for title, context in zip(titles, contexts):
            if not context or not title:
                continue
            if title in seen_titles:
                continue
            seen_titles.add(title)
            doc_count += 1

            chunks = chunk_text(context, chunk_size=chunk_size, overlap=overlap)
            for chunk in chunks:
                all_chunks.append(f"{title}: {chunk}")

        if (i + 1) % 10000 == 0:
            logger.info(f"  Processed {i+1}/{len(ds)} samples, "
                        f"{doc_count} unique docs, {len(all_chunks)} chunks")

    logger.info(f"TriviaQA evidence corpus: {doc_count} documents → {len(all_chunks)} chunks")

   
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(all_chunks, f)
        logger.info(f"Cached corpus to {save_path}")

    return all_chunks


def _build_triviaqa_generic_wiki(
    max_articles: int = 100_000,
    chunk_size: int = 256,
    overlap: int = 64,
    save_path: str = None,
) -> List[str]:

    from datasets import load_dataset

    logger.info(f"Downloading generic Wikipedia (first {max_articles} articles)...")

    try:
        wiki = load_dataset(
            "wikipedia", "20220301.en",
            split="train", streaming=True, trust_remote_code=True,
        )
    except Exception:
        try:
            wiki = load_dataset(
                "wikimedia/wikipedia", "20231101.en",
                split="train", streaming=True, trust_remote_code=True,
            )
        except Exception as e2:
            logger.error(f"Failed to load any Wikipedia dataset: {e2}")
            return build_triviaqa_qa_corpus()

    all_chunks = []
    n_processed = 0

    for article in wiki:
        if n_processed >= max_articles:
            break
        title = article.get("title", "")
        text = article.get("text", "")
        if len(text.split()) < 50:
            continue
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        for chunk in chunks:
            all_chunks.append(f"{title}: {chunk}")
        n_processed += 1
        if n_processed % 10000 == 0:
            logger.info(f"Processed {n_processed}/{max_articles} articles, "
                        f"{len(all_chunks)} chunks so far")

    logger.info(f"Generic Wikipedia corpus: {n_processed} articles → {len(all_chunks)} chunks")

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(all_chunks, f)

    return all_chunks


def build_triviaqa_qa_corpus() -> List[str]:
    """
    FALLBACK ONLY, Q+A fact cards from TriviaQA train split.

    """
    import datasets
    logger.warning("Using Q+A corpus (answer leakage — results are upper bound)")
    ds = datasets.load_from_disk(str(Path(DATA_ROOT) / "trivia_qa"))
    train = ds["train"]
    passages = []
    for item in train:
        q = item["question"]
        ans = item["answer"]
        if ans["value"] == "<unk>":
            continue
        # Build fact card: question | answer | aliases
        parts = [q, ans["value"]] + ans.get("aliases", [])
        passages.append(" | ".join(parts))
    logger.info(f"TriviaQA Q+A corpus: {len(passages)} fact cards")
    return passages






def build_corpus(dataset: str, use_wiki: bool = True) -> List[str]:
    """

    Args:
        dataset: "triviaqa"
    """
    cache_dir = "retriever_corpus_cache"
    os.makedirs(cache_dir, exist_ok=True)

    if dataset == "triviaqa":
        if use_wiki:
            return build_triviaqa_wiki_corpus(
                save_path=f"{cache_dir}/triviaqa_evidence.json"
            )
        else:
            return build_triviaqa_qa_corpus()
    elif dataset == "coqa":
        return build_coqa_corpus()
    elif dataset.startswith("mmlu"):
        if use_wiki:
            return build_mmlu_corpus(
                save_path=f"{cache_dir}/mmlu_wiki.json"
            )
        else:
            return build_mmlu_qa_corpus()
    elif dataset.startswith("wmt"):
        return build_wmt_corpus()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")