from __future__ import annotations

import argparse
import sys

from .config import DEFAULT_EMBED_MODEL, DEFAULT_LLM_MODEL
from .loaders import discover_files, load_chunks
from .rag import answer_question, format_source
from .store import VectorStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="embedded_rag",
        description="Local RAG assistant for embedded engineering docs, code, and logs.",
    )
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL, help="Ollama embedding model")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Index files or folders into the vector store")
    ingest.add_argument("paths", nargs="+", help="Files or directories to ingest")
    ingest.add_argument("--chunk-size", type=int, default=1200)
    ingest.add_argument("--overlap", type=int, default=180)

    ask = subparsers.add_parser("ask", help="Ask a question against the indexed knowledge")
    ask.add_argument("question")
    ask.add_argument("--model", default=DEFAULT_LLM_MODEL, help="Ollama answer model")
    ask.add_argument("--mode", default="General", choices=["General", "Datasheet", "Code Debug", "Logs"])
    ask.add_argument("--top-k", type=int, default=6)
    ask.add_argument("--show-sources", action="store_true", help="Print retrieved chunks")

    subparsers.add_parser("stats", help="Show vector store statistics")
    subparsers.add_parser("reset", help="Delete all indexed chunks")

    args = parser.parse_args(argv)
    store = VectorStore(embed_model=args.embed_model)

    if args.command == "ingest":
        files = discover_files(args.paths)
        if not files:
            print("No supported files found.", file=sys.stderr)
            return 1
        print(f"Reading {len(files)} files...")
        chunks = load_chunks(files, chunk_size=args.chunk_size, overlap=args.overlap)
        print(f"Embedding {len(chunks)} chunks with {args.embed_model} (local Ollama)...")
        added = store.add_chunks(chunks)
        print(f"Indexed {added} chunks. Store now holds {store.count()} chunks.")
        return 0

    if args.command == "ask":
        if store.count() == 0:
            print("Vector store is empty. Run `python -m embedded_rag ingest <path>` first.", file=sys.stderr)
            return 1
        answer, contexts = answer_question(store, args.question, args.model, top_k=args.top_k, mode=args.mode)
        print(answer)
        print("\nSources:")
        for index, item in enumerate(contexts, start=1):
            print(f"  [{index}] {format_source(item['metadata'])} (score {item['score']:.3f})")
        if args.show_sources:
            for index, item in enumerate(contexts, start=1):
                print(f"\n--- Source {index}: {format_source(item['metadata'])} ---")
                print(item["text"][:1200])
        return 0

    if args.command == "stats":
        print(f"Indexed chunks: {store.count()}")
        print(f"Store path: {store.db_path}")
        return 0

    if args.command == "reset":
        store.reset()
        print("Vector store cleared.")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
