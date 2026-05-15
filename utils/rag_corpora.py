"This file will deal with all the datasets corpus"
from loguru import logger
import datasets
import os

def build_triviaqa_corpus(max_articles=50000):
    """Download Wikipedia lead paragraphs as knowledge source."""
    import datasets
    
    wiki = datasets.load_dataset(
        "wikipedia", "20220301.en",
        split="train",
        streaming=True,      # streams, doesn't download all 20GB
    )
    
    corpus = []
    for i, article in enumerate(wiki):
        if i >= max_articles:
            break
        text = article.get("text", "")
        if text:
            corpus.append(text[:2000])  # first 2000 chars = lead section
    
    logger.info(f"Wikipedia corpus: {len(corpus)} articles")
    return corpus

def build_coqa_corpus(data_path = '/data/ramit/datasets/coqa'):

    
    # Load the RAW dataset (same path your formatter uses)
    #COQA_LOCAL = os.environ.get("UQ_DATADIR", "data_local") + "/coqa"
    dd = datasets.load_from_disk(data_path)
    
    corpus = []
    seen = set()
    
    for split_name in dd:
        for item in dd[split_name]:
            story = item["story"]             # ← THIS is the passage
            if story and story not in seen:
                corpus.append(story)
                seen.add(story)
    
    logger.info(f"CoQA corpus: {len(corpus)} stories")
    return corpus

def build_mmlu_corpus():
    """
    MMLU doesn't come with evidence documents.
    We use Wikipedia as an external knowledge source.

    TWO OPTIONS:
    
    Option A (recommended to start): Use a pre-built Wikipedia subset
    that covers the MMLU topics. The 'wikipedia' dataset on HuggingFace
    has ~6M articles. We take the first 2000 chars of each.
    
    Option B (simpler but less coverage): Use the MMLU question+answer
    pairs from the TRAINING split as pseudo-documents. This is a form
    of "closed-book retrieval" — retrieving from the training set itself.
    """
    # OPTION B (start with this — no large download needed):
    # Use MMLU auxiliary_train split as corpus
    import datasets
    
    corpus = []
    # Load MMLU auxiliary train (has ~100K examples across all subjects)
    try:
        dd = datasets.load_dataset("cais/mmlu", "all", split="auxiliary_train")
        for item in dd:
            q = item.get("question", "")
            choices = item.get("choices", [])
            answer_idx = item.get("answer", 0)
            if q and choices:
                # Build a "fact" from the question + correct answer
                answer_text = choices[answer_idx] if answer_idx < len(choices) else ""
                fact = f"{q} The answer is: {answer_text}"
                corpus.append(fact)
    except Exception as e:
        logger.warning(f"Could not load MMLU auxiliary_train: {e}")
        logger.info("Falling back to empty corpus — MMLU RAG will be skipped")

    logger.info(f"MMLU corpus: {len(corpus)} documents")
    return corpus


def build_wmt_corpus(data_path="data_local/wmt"):
    """
    WMT is translation. Retrieval for translation means finding
    similar translations from a translation memory (TM).

    We use the WMT training set itself as the TM:
    "Given a new French sentence, find similar French sentences
    in the training data and use their English translations as hints."
    """
    import datasets
    dd = datasets.load_from_disk(data_path)

    corpus = []
    train = dd.get("train", [])

    # Cap at 50K to keep index manageable
    limit = min(50000, len(train))
    for idx, item in enumerate(train):
        if idx >= limit:
            break
        fr = item.get("fr", item.get("translation", {}).get("fr", ""))
        en = item.get("en", item.get("translation", {}).get("en", ""))
        if fr and en:
            # Store both — query will be French, we want to find similar Fr
            # and then the associated En becomes the "hint"
            corpus.append(f"French: {fr} English: {en}")

    logger.info(f"WMT corpus: {len(corpus)} translation pairs")
    return corpus

    