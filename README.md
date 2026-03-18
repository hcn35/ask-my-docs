# Ask-My-Docs

Domain-specific Q&A system that retrieves relevant document chunks and generates answers with source citations.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Project Structure

- `src/ask_my_docs/ingest.py` — Document loading, chunking, and embedding
- `src/ask_my_docs/retrieve.py` — Retrieval and answer generation
