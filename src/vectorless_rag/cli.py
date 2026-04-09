from __future__ import annotations

import argparse

from .pipeline import VectorlessRAG


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Vectorless RAG (PageIndex) CLI")
    parser.add_argument("--docs", nargs="+", required=True, help="Input .md/.txt documents")
    parser.add_argument("--query", required=True, help="Question to answer")
    parser.add_argument("--top-k", type=int, default=5, help="Top matching pages per hop")
    parser.add_argument("--max-hops", type=int, default=2, help="Iterative retrieval hops")
    parser.add_argument(
        "--use-openai",
        action="store_true",
        help="Use OpenAI chat model (requires OPENAI_API_KEY)",
    )
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI model")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rag = VectorlessRAG.from_openai(model=args.model) if args.use_openai else VectorlessRAG()
    rag.ingest_files(args.docs)
    print(rag.answer(query=args.query, top_k=args.top_k, max_hops=args.max_hops))


if __name__ == "__main__":
    main()
