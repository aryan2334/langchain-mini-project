"""Streamlit UI for the LangChain RAG prototype."""
from __future__ import annotations

import streamlit as st

from utils import DEFAULT_INDEX_DIR, format_citations, generate_answer, load_vectorstore

st.set_page_config(page_title="LangChain Mini RAG", layout="wide")

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "index_dir" not in st.session_state:
    st.session_state.index_dir = str(DEFAULT_INDEX_DIR)

st.title("📚 LangChain Mini RAG")
st.write("Load your FAISS index, ask a question, and review grounded answers.")

with st.sidebar:
    st.header("Configuration")
    st.session_state.index_dir = st.text_input(
        "Index directory", value=st.session_state.index_dir, help="Where ingest.py saved the FAISS store."
    )
    top_k = st.slider("Top-K chunks", min_value=1, max_value=8, value=4, step=1)
    load_index = st.button("Load index")

    if load_index:
        try:
            st.session_state.vectorstore = load_vectorstore(st.session_state.index_dir)
            st.success("Index loaded.")
        except Exception as exc:  # pylint: disable=broad-except
            st.session_state.vectorstore = None
            st.error(f"Failed to load index: {exc}")

question = st.text_area("Question", placeholder="Ask something grounded in your documents…")
run_query = st.button("Run query", type="primary")

if run_query:
    if st.session_state.vectorstore is None:
        st.warning("Load the index before running a query.")
    elif not question.strip():
        st.warning("Please enter a question.")
    else:
        retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": top_k})
        with st.spinner("Retrieving context and generating answer…"):
            docs = retriever.invoke(question)
            answer = generate_answer(question, docs)
            citations = format_citations(docs)

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Sources")
        if citations:
            for cite in citations:
                st.markdown(f"- {cite}")
        else:
            st.caption("No supporting context found.")

st.divider()
st.caption(
    "Tip: ensure 10–20 high-quality .txt/.md documents live under ./data before running ingestion."
)

