"""Ingestion pipeline: load documents, chunk, embed, and persist FAISS index."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from bootstrap import ensure_request_ca_bundle

ensure_request_ca_bundle()

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from tqdm import tqdm

from utils import DEFAULT_INDEX_DIR, get_embeddings

SUPPORTED_EXTENSIONS = {".txt", ".md"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a FAISS index from local docs.")
    parser.add_argument(
        "--data_dir",
        default="data",
        help="Directory containing .txt/.md files to ingest.",
    )
    parser.add_argument(
        "--index_dir",
        "--index_path",
        dest="index_dir",
        default=str(DEFAULT_INDEX_DIR),
        help="Output directory where the FAISS index will be stored (alias: --index_path).",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=800,
        help="Character count per chunk before embedding.",
    )
    parser.add_argument(
        "--chunk_overlap",
        type=int,
        default=120,
        help="Overlap between consecutive chunks.",
    )
    return parser.parse_args()


def load_documents(data_dir: Path) -> List[Document]:
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data directory '{data_dir}' does not exist. Add .txt/.md files first."
        )

    docs: List[Document] = []
    files = sorted(
        [p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    )
    if not files:
        raise ValueError(
            f"No supported documents found under '{data_dir}'. Add 10-20 .txt/.md files."
        )

    for path in tqdm(files, desc="Loading documents"):
        loader = TextLoader(str(path), autodetect_encoding=True)
        loaded_docs = loader.load()
        for doc in loaded_docs:
            doc.metadata["source"] = str(path)
        docs.extend(loaded_docs)
    return docs


def split_documents(docs: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=["\n\n", "\n", " ", ""]
    )
    return splitter.split_documents(docs)


def persist_metadata(index_dir: Path, summary: dict) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    report_path = index_dir / "ingest_report.json"
    report_path.write_text(json.dumps(summary, indent=2))


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    index_dir = Path(args.index_dir)

    docs = load_documents(data_dir)
    chunks = split_documents(docs, args.chunk_size, args.chunk_overlap)

    print(f"Loaded {len(docs)} documents -> {len(chunks)} chunks. Building index…")
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    index_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_dir))
    persist_metadata(
        index_dir,
        {
            "data_dir": str(data_dir),
            "index_dir": str(index_dir),
            "num_documents": len(docs),
            "num_chunks": len(chunks),
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
            "embedding_model": embeddings.model_name,
        },
    )

    print(f"FAISS index saved to {index_dir} (chunks: {len(chunks)}).")


if __name__ == "__main__":
    main()

