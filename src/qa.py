"""CLI interface for retrieval-augmented QA."""
from __future__ import annotations

import argparse
from typing import List

from langchain_core.documents import Document

from utils import DEFAULT_INDEX_DIR, format_citations, generate_answer, load_vectorstore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Query the local RAG index via CLI.")
    parser.add_argument("--question", help="Question to ask. If omitted, the CLI prompts interactively.")
    parser.add_argument(
        "--index_dir",
        "--index_path",
        dest="index_dir",
        default=str(DEFAULT_INDEX_DIR),
        help="Directory containing the FAISS index (alias: --index_path).",
    )
    parser.add_argument("--top_k", type=int, default=4, help="Number of chunks to retrieve.")
    return parser.parse_args()


def fetch_documents(question: str, index_dir: str, top_k: int) -> List[Document]:
    vectorstore = load_vectorstore(index_dir)
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    return retriever.invoke(question)


def main() -> None:
    args = parse_args()
    question = args.question or input("Enter your question: ").strip()
    if not question:
        raise ValueError("Question cannot be empty.")

    docs = fetch_documents(question, args.index_dir, args.top_k)
    answer = generate_answer(question, docs)
    citations = format_citations(docs)

    print("\n=== Answer ===")
    print(answer)
    print("\n=== Sources ===")
    if citations:
        for cite in citations:
            print(f"- {cite}")
    else:
        print("- No sources found.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")

