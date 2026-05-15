"""
utils/rag.py — Retrieval module for selective RAG experiments.

WHAT THIS FILE DOES:
    1. DenseRetriever: encodes passages into vectors, finds similar ones
    2. build_*_corpus(): reads YOUR datasets and extracts text for retrieval

ONE-TIME SETUP (builds the index once, reused in all experiments):
    python test_retriever.py --dataset coqa --rebuild
    python test_retriever.py --dataset triviaqa --rebuild
    python test_retriever.py --dataset wmt14 --rebuild
    python test_retriever.py --dataset mmlu --rebuild
"""

import json
import os
import numpy as np
from pathlib import Path
from loguru import logger

DATA_ROOT = os.environ.get("UQ_DATADIR", "./data")




class DenseRetriever:


    def __init__(self, corpus=None, model_name="all-MiniLM-L6-v2",
                 chunk_size=256, chunk_overlap=64):

        self.model_name = model_name       
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunks = []                   
        self.embeddings = None             # numpy array, shape (n_chunks, 384)
        self._model = None                 

        if corpus is not None:
            self._build_index(corpus)

    @property
    def model(self):

        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _chunk_text(self, text):

        words = text.split()                         
        if len(words) <= self.chunk_size:              
            return [text]

        chunks = []
        start = 0
        while start < len(words):
            end = start + self.chunk_size              
            chunk = " ".join(words[start:end])         
            if len(chunk.split()) >= 20:               
                chunks.append(chunk)
            start += self.chunk_size - self.chunk_overlap  
        return chunks

    def _build_index(self, corpus):

        logger.info(f"Chunking {len(corpus)} documents...")
        for doc in corpus:
            if doc and doc.strip():                    # skip empty strings
                self.chunks.extend(self._chunk_text(doc))

        if len(self.chunks) == 0:
            logger.error("No chunks created! Corpus was empty or all whitespace.")
            self.embeddings = np.array([])
            return

        logger.info(f"Encoding {len(self.chunks)} chunks...")

        self.embeddings = self.model.encode(
            self.chunks,
            show_progress_bar=True,
            batch_size=256,
            normalize_embeddings=True,      
        )
        self.embeddings = np.array(self.embeddings, dtype=np.float32)
        logger.info(f"Index built: {self.embeddings.shape}")

    def retrieve(self, query, top_k=5, min_score=0.0):

        if self.embeddings is None or len(self.embeddings) == 0:
            logger.warning("Empty index — no passages to search.")
            return []

       
        query_emb = self.model.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)
        # query_emb shape: (1, 384)


        scores = (self.embeddings @ query_emb.T).squeeze()


        top_idx = np.argsort(scores)[-top_k:][::-1]

        results = []
        for i in top_idx:
            s = float(scores[i])
            if s >= min_score:
                results.append({"passage": self.chunks[i], "score": s})
        return results

    def save(self, path):
        
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "embeddings.npy", self.embeddings)
        with open(path / "chunks.json", "w") as f:
            json.dump(self.chunks, f)
        with open(path / "config.json", "w") as f:
            json.dump({
                "model_name": self.model_name,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
            }, f)
        logger.info(f"Index saved to {path}: {len(self.chunks)} chunks")

    @classmethod
    def load(cls, path):
       
        path = Path(path)
        with open(path / "config.json") as f:
            config = json.load(f)
        r = cls(
            model_name=config["model_name"],
            chunk_size=config["chunk_size"],
            chunk_overlap=config["chunk_overlap"],
        )
        r.embeddings = np.load(path / "embeddings.npy", allow_pickle=True)
        with open(path / "chunks.json") as f:
            r.chunks = json.load(f)
        logger.info(f"Loaded index from {path}: {len(r.chunks)} chunks")
        return r






def build_triviaqa_corpus():
    """
    TriviaQA dataset fields (from data_entry.py line 317):
        question: str                — "Who painted the Mona Lisa?"
        answer: dict                 — {"value": "da Vinci", "aliases": ["Leonardo",...]}

    The evidence documents (entity_pages, search_results) are EMPTY
    in your download. So we use training Q+A pairs as "fact cards".

    Example fact card:
        "Who painted the Mona Lisa? | da Vinci | Leonardo da Vinci | Leonardo"

    We use ONLY the train split to avoid leaking test answers.
    """
    import datasets

    trivia_path = str(Path(DATA_ROOT) / "trivia_qa")
    logger.info(f"Loading TriviaQA from: {trivia_path}")
    dd = datasets.load_from_disk(trivia_path)
    logger.info(f"  Splits: {list(dd.keys())}")

    
    train_key = None
    for key in dd:
        if "train" in key.lower():
            train_key = key
            break
    if train_key is None:
        train_key = list(dd.keys())[0]
        logger.warning(f"No train split found, using '{train_key}'")

    split = dd[train_key]
    logger.info(f"  Using '{train_key}': {len(split)} items, fields: {split.column_names}")

    corpus = []
    for item in split:
        q = item.get("question", "")
        answer = item.get("answer", {})

        if isinstance(answer, dict):
            a_value = answer.get("value", "")
            aliases = answer.get("aliases", [])
        else:
            a_value = str(answer) if answer else ""
            aliases = []

        
        parts = [p for p in [q, a_value] + list(aliases) if p]
        if parts:
            corpus.append(" | ".join(parts))

    logger.info(f"TriviaQA corpus: {len(corpus)} fact cards")
    if len(corpus) > 0:
        logger.info(f"  First card: {corpus[0][:120]}...")
    return corpus


