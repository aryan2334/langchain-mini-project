"""Utility helpers shared across the LangChain mini project."""
from __future__ import annotations

import os
import textwrap
from pathlib import Path
from typing import List, Optional
import warnings

from bootstrap import ensure_request_ca_bundle

ensure_request_ca_bundle()

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_INDEX_DIR = Path("index")


def get_embeddings(model_name: str = EMBED_MODEL_NAME) -> HuggingFaceEmbeddings:
    """Instantiate the embedding model used throughout the project."""
    return HuggingFaceEmbeddings(model_name=model_name)


def load_vectorstore(index_dir: Optional[str] = None) -> FAISS:
    """Load a persisted FAISS index from disk."""
    path = Path(index_dir or DEFAULT_INDEX_DIR)
    if not path.exists():
        raise FileNotFoundError(
            f"Vector store not found at '{path}'. Run ingest.py before querying."
        )
    embeddings = get_embeddings()
    return FAISS.load_local(
        str(path), embeddings, allow_dangerous_deserialization=True
    )


def choose_llm(temperature: float = 0.0):
    """Return a ChatOpenAI instance if an API key is available, else None."""
    if not os.getenv("OPENAI_API_KEY"):
        return None

    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        warnings.warn(
            "langchain-openai is not installed; falling back to mock LLM.", stacklevel=2
        )
        return None

    return ChatOpenAI(model="gpt-4o-mini", temperature=temperature)


PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a precise assistant that answers strictly from the provided context. "
            "Cite sources inline as [source] where source equals the filename.",
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion: {question}\n\n"
            "Respond with a concise answer followed by a short list of cited sources.",
        ),
    ]
)


def prepare_context(docs: List[Document]) -> str:
    """Format retrieved documents into a single context string."""
    if not docs:
        return "(no supporting context retrieved)"

    formatted_chunks = []
    for idx, doc in enumerate(docs, 1):
        source = Path(doc.metadata.get("source", f"chunk-{idx}")).name
        chunk = doc.page_content.strip()
        formatted_chunks.append(f"[{source} | chunk {idx}]\n{chunk}")
    return "\n\n".join(formatted_chunks)


def format_citations(docs: List[Document]) -> List[str]:
    """Return human-friendly source citations from retrieved docs."""
    citations = []
    for idx, doc in enumerate(docs, 1):
        source = Path(doc.metadata.get("source", f"chunk-{idx}")).name
        snippet = _shorten(doc.page_content)
        citations.append(f"[{idx}] {source}: {snippet}")
    return citations


def generate_answer(question: str, docs: List[Document]) -> str:
    """Run the LLM (or fallback) against retrieved context."""
    llm = choose_llm()
    context = prepare_context(docs)
    if llm:
        chain = PROMPT | llm | StrOutputParser()
        return chain.invoke({"question": question, "context": context})
    return mock_answer(question, docs)


def mock_answer(question: str, docs: List[Document]) -> str:
    """Deterministic fallback used when no paid API key is configured."""
    if not docs:
        return (
            "Mock answer: no context was retrieved, so I cannot answer this question. "
            "Please add more documents or adjust the query."
        )

    lines = [
        "Mock answer (deterministic fallback — no OpenAI key detected).",
        f"Question: {question.strip() or 'n/a'}",
        "Key points grounded in retrieved context:",
    ]

    for idx, doc in enumerate(docs, 1):
        source = Path(doc.metadata.get("source", f"chunk-{idx}")).name
        snippet = _shorten(doc.page_content, 220)
        lines.append(f"  {idx}. {snippet} [{source}]")

    lines.append("Confidence: derived directly from retrieved snippets above.")
    return "\n".join(lines)


def _shorten(text: str, width: int = 160) -> str:
    text = " ".join(text.split())
    return textwrap.shorten(text, width=width, placeholder="…")

