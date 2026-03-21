"""Retrieval pipeline: query ChromaDB for relevant chunks."""

import sys

import chromadb

from ask_my_docs.ingest import PERSIST_DIR


# ---------------------------------------------------------------------------
# Step 1: Retrieve relevant chunks from ChromaDB
# ---------------------------------------------------------------------------

def retrieve(query, collection_name="docs", n_results=3, persist_dir=PERSIST_DIR):
    """Search ChromaDB for chunks most similar to the query.

    Returns a list of result dicts, each containing:
      - text: the chunk content
      - source: source filename from metadata
      - distance: similarity distance (lower = more relevant)
    """
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_collection(name=collection_name)

    results = collection.query(query_texts=[query], n_results=n_results)

    # Unpack ChromaDB's nested list format into a clean list of dicts
    output = []
    for i in range(len(results["documents"][0])):
        output.append({
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i].get("source", "unknown"),
            "distance": results["distances"][0][i],
        })

    return output


# ---------------------------------------------------------------------------
# Step 2: Pretty-print results for interactive use
# ---------------------------------------------------------------------------

def ask(query, collection_name="docs", n_results=3):
    """Ask a question and print the most relevant chunks with sources."""
    print(f"\nQuestion: {query}\n")

    results = retrieve(query, collection_name, n_results)

    if not results:
        print("No results found. Have you ingested documents first?")
        return results

    for i, result in enumerate(results, 1):
        # Convert distance to a simple relevance label
        dist = result["distance"]
        if dist < 1.0:
            relevance = "high"
        elif dist < 1.3:
            relevance = "medium"
        else:
            relevance = "low"

        print(f"--- Result {i} (source: {result['source']}, relevance: {relevance}) ---")
        print(result["text"])
        print()

    return results


# ---------------------------------------------------------------------------
# Step 3: CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m ask_my_docs.retrieve \"your question here\" [collection_name]")
        sys.exit(1)

    question = sys.argv[1]
    col_name = sys.argv[2] if len(sys.argv) > 2 else "docs"
    ask(question, col_name)
