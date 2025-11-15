# LangChain Mini RAG Project

A compact Retrieval-Augmented Generation (RAG) starter kit built with LangChain. The project ingests 10–20 public `.txt`/`.md` documents, indexes them with FAISS + MiniLM embeddings, and exposes both a CLI and Streamlit UI for grounded question answering with citations.

## Project Structure
```
langchain-mini-project/
├─ data/                  # Add 10–20 source documents here (.txt/.md)
├─ src/
│  ├─ ingest.py           # Build FAISS index from local docs
│  ├─ qa.py               # CLI interface for RAG QA
│  ├─ app_streamlit.py    # Minimal Streamlit UI
│  └─ utils.py            # Shared helpers (embeddings, prompts, citations)
├─ README.md
├─ requirements.txt
├─ approach_note.md
└─ .gitignore
```

## Prerequisites
- Python 3.10+
- 10–20 `.txt` or `.md` files placed in `data/`
- (Optional) `OPENAI_API_KEY` for real LLM calls. Without it, a deterministic mock responder is used.

## Installation
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Create a `.env` file (or export variables directly) with `OPENAI_API_KEY=sk-...` when you want to use OpenAI.

## Ingestion Workflow
1. Populate `data/` with 10–20 small public documents.
2. Run the ingestion script:
   ```bash
   python src/ingest.py --data_dir ./data --index_path ./index \
       --chunk_size 800 --chunk_overlap 120
   ```
3. The script creates a FAISS index plus `ingest_report.json` under the chosen index directory.

## CLI Question Answering
```bash
python src/qa.py --index_path ./index --question "What are the key themes?" --top_k 4
```
- If `--question` is omitted, the CLI prompts interactively.
- Output includes the grounded answer followed by formatted source citations.

## Streamlit UI
```bash
streamlit run src/app_streamlit.py
```
Inside the UI:
- Use the sidebar to select `Top-K` and click **Load index**.
- Enter a question, click **Run query**, and review the answer plus citations.

## Architecture
```
          +------------------+
          |  User Interfaces |
          | CLI / Streamlit  |
          +--------+---------+
                   |
                   v
        +----------------------+
        |  RAG Orchestration   |
        | utils.generate_answer|
        +----------+-----------+
                   |
        +----------+-----------+
        | Retrieval (FAISS)    |
        | MiniLM embeddings    |
        +----------+-----------+
                   |
        +----------+-----------+
        | Local Docs (data/)   |
        +----------------------+
```

## Design Decisions
- **FAISS + MiniLM**: Fast, CPU-friendly semantic search with high-quality sentence-transformer embeddings.
- **Recursive chunking**: Balances semantic coherence with coverage for small docs.
- **Mock LLM fallback**: Guarantees offline functionality when no paid APIs are configured.
- **Single source of truth in `utils.py`**: Shared embeddings, prompts, and citation formatting keep CLI + UI logic minimal.
- **Metadata persistence**: `ingest_report.json` captures ingestion parameters for reproducibility.

## Troubleshooting
- **TLS warnings in sandboxed environments:** If you see repeated `CERTIFICATE_VERIFY_FAILED` warnings while running ingestion or the CLI, the local SSL bootstrap falls back to cached embeddings so the pipeline still completes. These warnings appear only in restricted sandboxes; on a normal workstation with standard CA certificates the requests to Hugging Face succeed quietly.
- **Vector store not found:** Run `python src/ingest.py --data_dir ./data --index_path ./index` again after adding documents. Both the CLI and Streamlit UI expect the resulting files under `./index`.
- **No OpenAI key:** The system automatically switches to the deterministic mock answer generator, so QA remains functional offline.

## Next Steps
- Add automated tests around ingestion + retrieval.
- Extend Streamlit UI with history, feedback capture, or highlighting.
- Support additional vector stores (e.g., Chroma) behind the same interface.

