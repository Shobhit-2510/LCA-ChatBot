"""Phase A driver — extract -> clean -> chunk -> embed -> Chroma.

Runs the full ingestion pipeline over every book registered in config.BOOKS,
writes the tagged chunks (one combined file across all books) to
data/processed/chunks.jsonl, embeds them with bge-large-en-v1.5, and
persists the vectors to a single cosine Chroma collection at config.CHROMA_DIR.

Usage:
    python -m phase_a_ingestion.build_index                 # full (re)build of all books
    python -m phase_a_ingestion.build_index --add FILE.pdf  # incrementally add one
        book to the EXISTING store without re-embedding the others
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys

from langchain_chroma import Chroma

import config
from phase_a_ingestion.extract import extract
from phase_a_ingestion.clean import clean_pages
from phase_a_ingestion.chunk import chunk_pages
from phase_a_ingestion.embed import get_embeddings

CHUNKS_OUT = config.DATA_PROCESSED / "chunks.jsonl"  # Output chunks file
COLLECTION = "lca_book"  # Chroma collection name
EMBED_BATCH = 256  # Batch size for embedding (memory/speed trade-off)


def _ingest_book(book: dict) -> list:
    """Extract -> clean -> chunk a single registered book into Documents."""
    pdf_path = config.DATA_RAW / book["file"]  # Resolve PDF path from registry
    if not pdf_path.exists():  # Skip missing files with a clear message
        print(f"  ! skipping '{book['source']}' — file not found: {pdf_path}")
        return []

    print(f"\n[{book['source']}]  ({book['file']})")
    print("  [1/3] Extracting text ...")
    pages, chapter_index = extract(str(pdf_path))  # Pages + chapter index from TOC
    toc_note = f"{len(chapter_index)} TOC entries" if chapter_index else "no TOC (tagging by source)"
    print(f"        {len(pages)} pages, {toc_note}")

    print("  [2/3] Cleaning headers/footers, hyphenation, ligatures ...")
    cleaned = clean_pages(pages, chapter_index)  # Remove headers, footers, fix formatting
    print(f"        {len(cleaned)} non-empty pages after cleaning")

    print(f"  [3/3] Chunking (size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP}) ...")
    docs = chunk_pages(cleaned, chapter_index, source=book["source"], book=book["book"])
    print(f"        {len(docs)} chunks produced")
    return docs


def run_ingestion() -> list:  # Extract, clean, and chunk every registered book
    if not config.BOOKS:  # No books registered in config
        sys.exit("No books registered — add entries to config.BOOKS")

    docs: list = []
    for book in config.BOOKS:  # Ingest each registered book into one combined list
        docs.extend(_ingest_book(book))

    if not docs:  # Nothing ingested (all files missing / empty)
        sys.exit("No chunks produced — check that the PDFs exist in data/raw/")

    for i, d in enumerate(docs):  # Reassign globally-unique chunk ids across books
        d.metadata["chunk_id"] = i

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)  # Create output directory
    with open(CHUNKS_OUT, "w", encoding="utf-8") as f:  # Write chunks to JSONL
        for d in docs:
            f.write(json.dumps({"text": d.page_content, "metadata": d.metadata}) + "\n")
    print(f"\nTotal {len(docs)} chunks from {len(config.BOOKS)} book(s) -> {CHUNKS_OUT}")

    return docs


def build_vector_store(docs: list) -> Chroma:  # Embed and persist chunks to vector store
    """Embed chunks with bge-large-en-v1.5 and persist to a cosine Chroma."""
    for d in docs:  # Clean metadata (Chroma can't store None values)
        if d.metadata.get("book_page") is None:  # Remove missing book_page keys
            d.metadata.pop("book_page", None)

    """
    If the Chroma directory already exists, remove it to ensure a clean rebuild.
    This prevents issues with stale or corrupted vector data and ensures that the new embeddings are stored correctly.
    """
    if config.CHROMA_DIR.exists():  
        print(f"      removing existing store at {config.CHROMA_DIR} (rebuild)")
        shutil.rmtree(config.CHROMA_DIR)

    print(f"[4/4] Embedding {len(docs)} chunks with {config.EMBEDDING_MODEL} ...")
    print("      (first run downloads the model, ~1.3 GB; CPU embedding is slow)")
    store = Chroma(  # Create Chroma vector store
        collection_name=COLLECTION,  # Collection name
        embedding_function=get_embeddings(),  # BGE embeddings
        persist_directory=str(config.CHROMA_DIR),  # Save location
        collection_metadata={"hnsw:space": "cosine"},  # Use cosine similarity (paper's choice)
    )

    for i in range(0, len(docs), EMBED_BATCH):  # Embed in batches
        batch = docs[i : i + EMBED_BATCH]  # Get batch
        store.add_documents(batch)  # Embed and add to Chroma
        print(f"      embedded {min(i + EMBED_BATCH, len(docs))}/{len(docs)}")

    print(f"      persisted -> {config.CHROMA_DIR}  (collection '{COLLECTION}')")
    return store


def add_books(files: list[str]) -> Chroma:
    """Incrementally ingest the named book file(s) into the EXISTING store.

    Only the new books are embedded; the books already in Chroma are left
    untouched. New chunk ids continue after the current maximum so they stay
    globally unique, and the new chunk records are appended to chunks.jsonl.
    """
    if not config.CHROMA_DIR.exists() or not CHUNKS_OUT.exists():
        sys.exit("No existing store — run a full build first (without --add).")

    # Map requested filenames to their registry entries
    by_file = {b["file"]: b for b in config.BOOKS}
    books = []
    for f in files:
        if f not in by_file:
            sys.exit(f"'{f}' is not registered in config.BOOKS — add it there first.")
        books.append(by_file[f])

    # Read existing chunks once: find the max chunk_id and which books are present
    existing = [json.loads(l) for l in open(CHUNKS_OUT, encoding="utf-8")]
    next_id = max((r["metadata"].get("chunk_id", -1) for r in existing), default=-1) + 1
    present = {r["metadata"].get("book") for r in existing}

    # Ingest only the requested (and not-yet-present) books
    new_docs: list = []
    for book in books:
        if book["book"] in present:
            print(f"  ! '{book['book']}' is already in the store — skipping (rebuild to replace)")
            continue
        new_docs.extend(_ingest_book(book))

    if not new_docs:
        sys.exit("Nothing to add (book missing, empty, or already present).")

    for d in new_docs:  # Continue chunk ids after the existing maximum
        d.metadata["chunk_id"] = next_id
        next_id += 1
        if d.metadata.get("book_page") is None:  # Chroma can't store None
            d.metadata.pop("book_page", None)

    # Open the existing collection WITHOUT wiping, then embed only the new docs
    store = Chroma(
        collection_name=COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
    )
    print(f"[add] Embedding {len(new_docs)} new chunks with {config.EMBEDDING_MODEL} ...")
    for i in range(0, len(new_docs), EMBED_BATCH):
        batch = new_docs[i : i + EMBED_BATCH]
        store.add_documents(batch)
        print(f"      embedded {min(i + EMBED_BATCH, len(new_docs))}/{len(new_docs)}")

    with open(CHUNKS_OUT, "a", encoding="utf-8") as f:  # Append new chunk records
        for d in new_docs:
            f.write(json.dumps({"text": d.page_content, "metadata": d.metadata}) + "\n")
    print(f"      appended {len(new_docs)} chunks -> {CHUNKS_OUT}")
    print(f"      store now holds {len(existing) + len(new_docs)} chunks total")
    return store


def main() -> None:  # Run full Phase A pipeline (or an incremental add)
    ap = argparse.ArgumentParser(description="Build or extend the LCA vector store")
    ap.add_argument(
        "--add",
        nargs="+",
        metavar="FILE.pdf",
        help="incrementally add these data/raw PDFs to the existing store "
        "(must already be registered in config.BOOKS); skips a full re-embed",
    )
    args = ap.parse_args()

    if args.add:  # Incremental path — embed only the new book(s)
        store = add_books(args.add)
    else:  # Full (re)build of every registered book
        docs = run_ingestion()  # Extract, clean, chunk
        if docs:  # Show a sample chunk
            sample = docs[len(docs) // 2]  # Get middle chunk
            print("\nSample chunk metadata:", sample.metadata)
        store = build_vector_store(docs)  # Embed and persist to Chroma

    q = "What is a functional unit in LCA?"  # Test query
    hits = store.similarity_search(q, k=3)  # Retrieve top-3 similar chunks
    print(f"\nSanity query: {q!r}")
    for h in hits:  # Display results
        meta = h.metadata
        print(f"  -> {meta.get('chapter')} | pdf p.{meta.get('pdf_page')}")
        print(f"     {h.page_content[:120]!r}")

# Run the main function if this script is executed directly, if imported as a module, the main function will not run automatically.
if __name__ == "__main__":
    main()
