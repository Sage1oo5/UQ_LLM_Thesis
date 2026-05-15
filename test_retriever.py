"""
test_retriever.py — Build retrieval index and test it interactively.

USAGE:
    # Build index with Wikipedia corpus :
    python test_retriever.py --dataset triviaqa --rebuild


    # Interactive test (after building):
    python test_retriever.py --dataset triviaqa --interactive

    # Build for datasets:
    python test_retriever.py --dataset triviaqa --rebuild
 
"""

import argparse
from utils.rag import DenseRetriever, build_corpus
from loguru import logger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True,
                        choices=["triviaqa", "coqa", "mmlu", "wmt"])
    parser.add_argument("--rebuild", action="store_true",
                        help="Rebuild index from scratch")
    parser.add_argument("--no-wiki", action="store_true",
                        help="Use Q+A fallback instead of Wikipedia")
    parser.add_argument("--interactive", action="store_true",
                        help="Interactive query mode")
    parser.add_argument("--max-articles", type=int, default=100_000,
                        help="Max Wikipedia articles for TriviaQA/MMLU")
    args = parser.parse_args()

    index_path = f"retriever_index/{args.dataset}"

    if args.rebuild:
        logger.info(f"Building corpus for {args.dataset}...")
        passages = build_corpus(args.dataset, use_wiki=not args.no_wiki)
        logger.info(f"Corpus: {len(passages)} passages")

        retriever = DenseRetriever()
        retriever.build_index(passages)
        retriever.save(index_path)
    else:
        retriever = DenseRetriever.load(index_path)

    if args.interactive:
        print("\nInteractive retrieval (type 'quit' to exit):")
        while True:
            query = input("\nQuery: ").strip()
            if query.lower() in ("quit", "exit", "q"):
                break
            results = retriever.retrieve(query, top_k=5, min_score=0.1)
            for i, r in enumerate(results):
                print(f"  [{i+1}] (sim={r['score']:.3f}) {r['passage'][:150]}...")
    else:
        
        test_queries = {
            "triviaqa": "Who painted the ceiling of the Sistine Chapel?",
            "coqa": "What is the main topic of the story?",
            "mmlu": "What is the mitochondria?",
            "wmt": "Comment dit-on bonjour en anglais?",
        }
        query = test_queries.get(args.dataset, "test query")
        results = retriever.retrieve(query, top_k=3, min_score=0.1)
        print(f"\nTest query: {query}")
        for i, r in enumerate(results):
            print(f"  [{i+1}] (sim={r['score']:.3f}) {r['passage'][:150]}...")


if __name__ == "__main__":
    main()
