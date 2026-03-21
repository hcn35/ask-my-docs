"""Document ingestion pipeline: load, chunk, embed, and store documents."""

import sys
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

import chromadb


# ---------------------------------------------------------------------------
# Step 1: Load documents from a file or directory
# ---------------------------------------------------------------------------

def load_documents(path: str):
    """Load PDFs and Markdown files from a file path or directory.

    Returns a list of LangChain Document objects, each carrying the text
    content and metadata (source filename, page number for PDFs).
    """
    path = Path(path)

    if path.is_file():
        return _load_single_file(path)

    if path.is_dir():
        docs = []
        for file in sorted(path.rglob("*")):
            if file.suffix.lower() in (".pdf", ".md", ".txt"):
                docs.extend(_load_single_file(file))
        return docs

    raise FileNotFoundError(f"Path not found: {path}")


def _load_single_file(file_path: Path):
    """Pick the right loader based on file extension."""
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        loader = PyPDFLoader(str(file_path))
    elif suffix in (".md", ".txt"):
        loader = TextLoader(str(file_path))
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    return loader.load()


# ---------------------------------------------------------------------------
# Step 2: Chunk documents into overlapping pieces
# ---------------------------------------------------------------------------

def chunk_text(docs, chunk_size=600, chunk_overlap=100):
    """Split documents into smaller overlapping chunks.

    Uses RecursiveCharacterTextSplitter which tries to split at paragraph
    breaks, then sentences, then words — keeping chunks coherent.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(docs)


# ---------------------------------------------------------------------------
# Step 3: Embed chunks and store in ChromaDB
# ---------------------------------------------------------------------------

PERSIST_DIR = "chroma_data"


def embed_and_store(chunks, collection_name="docs", persist_dir=PERSIST_DIR):
    """Embed text chunks and store them in a ChromaDB collection.

    Uses ChromaDB's built-in all-MiniLM-L6-v2 embedding model (ONNX)
    for persistent vector storage on disk. No API key needed.
    """
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection(name=collection_name)

    # Prepare data for ChromaDB
    ids = [f"{c.metadata.get('source', 'unknown')}_{i}" for i, c in enumerate(chunks)]
    documents = [c.page_content for c in chunks]
    metadatas = [c.metadata for c in chunks]

    # Add in batches (ChromaDB handles deduplication by ID)
    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    print(f"Stored {len(chunks)} chunks in collection '{collection_name}'")
    return collection


# ---------------------------------------------------------------------------
# Step 4: Convenience function — run the full pipeline
# ---------------------------------------------------------------------------

def ingest(path: str, collection_name="docs"):
    """Run the full ingestion pipeline: load → chunk → embed → store."""
    print(f"Loading documents from: {path}")
    docs = load_documents(path)
    print(f"Loaded {len(docs)} document(s)")

    chunks = chunk_text(docs)
    print(f"Split into {len(chunks)} chunks")

    collection = embed_and_store(chunks, collection_name)
    return collection


# ---------------------------------------------------------------------------
# Step 5: CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m ask_my_docs.ingest <path> [collection_name]")
        sys.exit(1)

    doc_path = sys.argv[1]
    col_name = sys.argv[2] if len(sys.argv) > 2 else "docs"
    ingest(doc_path, col_name)
