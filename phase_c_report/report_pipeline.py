"""Phase C — turn an uploaded LCA study (PDF) into a fixed-template report.

Pipeline (reuses Phase A ingestion + Phase B LLM building blocks):

    PDF -> extract -> clean -> chunk
        -> embed into an EPHEMERAL Chroma store (never touches chroma_db/)
        -> per-section MMR retrieval (template.SECTION_QUERIES)
        -> union + dedup the retrieved chunks
        -> single LLM call fills template.TEMPLATE, marking gaps
        -> split the completed Markdown from the appended stage-data JSON

This deliberately differs from the paper, which uses a code-interpreter agent
over a CSV of LCIA results. Here the input is an arbitrary PDF and the carbon
table is filled only from numbers the study actually contains; everything else
is marked with template.GAP_SENTINEL.

Public API:
    generate_report(pdf, filename=..., model=..., provider=..., use_graph=...) -> dict
        {"markdown": str, "stage_data": list[dict] | None,
         "sources": list[dict], "graph_facts": list[dict]}
"""

from __future__ import annotations

import json
import re
import tempfile
import uuid
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

import config
from phase_a_ingestion.extract import extract
from phase_a_ingestion.clean import clean_pages
from phase_a_ingestion.chunk import chunk_pages
from phase_a_ingestion.embed import get_embeddings
from phase_b_query.rag_pipeline import format_context, _text
from phase_b_query.llm import build_llm, infer_provider
from phase_b_query import graph_store
from phase_c_report.tables import extract_tables
from phase_c_report.template import TEMPLATE, SECTION_QUERIES, GAP_SENTINEL
from phase_c_report.prompt import PROMPT

FETCH_K = 20  # MMR candidate pool per section query (re-ranked to REPORT_TOP_K)
_UPLOAD_BOOK = "upload"  # Metadata tag for the (single) uploaded study


def _merge_tables(cleaned: list[dict], tables: dict[int, list[str]]) -> list[dict]:
    """Append each page's Markdown tables to its cleaned text.

    Tables are merged AFTER cleaning so the line-collapsing in clean_pages does
    not mangle the Markdown pipes. Pages that the cleaner dropped (e.g. a page
    that is nothing but a table) are re-added so their tables survive. The pdf
    page order is preserved.
    """
    by_page = {p["pdf_page"]: p for p in cleaned}
    for pdf_page, mds in tables.items():
        block = "\n\n".join(mds)
        if pdf_page in by_page:  # Attach tables to the existing cleaned page
            by_page[pdf_page]["text"] += "\n\n" + block
        else:  # Page had no body text after cleaning — keep it for its table(s)
            by_page[pdf_page] = {
                "pdf_page": pdf_page, "book_page": None, "text": block,
            }
    return [by_page[p] for p in sorted(by_page)]


def _build_chunks(pdf_path: str, filename: str) -> list[Document]:
    """Extract -> clean -> (merge tables) -> chunk the PDF into tagged Documents."""
    pages, chapter_index = extract(pdf_path)  # Pages + chapter index from TOC
    cleaned = clean_pages(pages, chapter_index)  # Strip headers/footers, fix glyphs
    tables = extract_tables(pdf_path)  # Structured tables via pdfplumber (report-only)
    merged = _merge_tables(cleaned, tables)  # Fold tables back into their pages
    # source = the uploaded file's name so citations point back to the study.
    return chunk_pages(merged, chapter_index, source=filename, book=_UPLOAD_BOOK)


def _ephemeral_store(docs: list[Document]) -> Chroma:
    """Embed chunks into a throwaway in-memory Chroma collection.

    No persist_directory is passed, so nothing is written to disk and the
    curated chroma_db/ reference library is left untouched.
    """
    for d in docs:  # Chroma can't store None metadata values
        if d.metadata.get("book_page") is None:
            d.metadata.pop("book_page", None)

    store = Chroma(
        collection_name=f"report_{uuid.uuid4().hex}",  # Unique, ephemeral
        embedding_function=get_embeddings(),  # Same BGE model as indexing
        collection_metadata={"hnsw:space": "cosine"},  # Match the paper's metric
    )
    store.add_documents(docs)
    return store


def _retrieve(store: Chroma, docs: list[Document]) -> list[Document]:
    """Run every section query through MMR and union+dedup the hits.

    Falls back to the first chunks of the study if retrieval returns nothing
    (e.g. a very short document), so the LLM always has some context.
    """
    seen: set = set()
    out: list[Document] = []
    for query in SECTION_QUERIES:
        hits = store.max_marginal_relevance_search(
            query,
            k=config.REPORT_TOP_K,  # Keep per query
            fetch_k=FETCH_K,  # Candidates before re-ranking
            lambda_mult=config.MMR_LAMBDA,  # Relevance vs diversity
        )
        for d in hits:
            key = d.metadata.get("chunk_id", d.page_content)  # Unique per chunk
            if key not in seen:
                seen.add(key)
                out.append(d)
    return out or docs[: config.REPORT_TOP_K]


def _sources(docs: list[Document]) -> list[dict]:
    """Unique, order-preserved page references for display."""
    seen, out = set(), []
    for d in docs:
        m = d.metadata
        key = (m.get("chapter"), m.get("pdf_page"))
        if key not in seen:
            seen.add(key)
            out.append({
                "source": m.get("source"),
                "chapter": m.get("chapter"),
                "pdf_page": m.get("pdf_page"),
                "book_page": m.get("book_page"),
            })
    return out


# Match the LAST ```json ... ``` fenced block the model appends after the report.
_JSON_BLOCK = re.compile(r"```json\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _split_report(raw: str) -> tuple[str, list[dict] | None]:
    """Separate the Markdown report from the appended stage-data JSON block."""
    matches = list(_JSON_BLOCK.finditer(raw))
    if not matches:
        return raw.strip(), None  # No chart data emitted
    block = matches[-1]  # The stage-data block is appended last
    report = raw[: block.start()].strip()  # Everything before it is the report
    try:
        data = json.loads(block.group(1))
    except (json.JSONDecodeError, ValueError):
        return report, None
    # Keep only well-formed rows that carry a numeric carbon value.
    rows = [
        r for r in data
        if isinstance(r, dict) and isinstance(r.get("kg_co2e"), (int, float))
    ]
    return report, (rows or None)


def generate_report(
    pdf: str | bytes,
    filename: str = "uploaded_study.pdf",
    model: str | None = None,
    provider: str | None = None,
    use_graph: bool | None = None,
) -> dict:
    """Generate a fixed-template carbon-footprint report from an uploaded PDF.

    `pdf` is either a path to a PDF or its raw bytes. When `model` is given
    (e.g. from the Streamlit picker) that model writes the report; otherwise
    the configured default is used. `provider` is inferred from the model id
    when omitted.

    `use_graph` overrides the graph toggle for this call: None → config.USE_GRAPH
    (default); True/False → force the LCA knowledge graph on/off. When on, the
    canonical concept relationships linked from the report's section queries are
    prepended to the retrieved study context to steer the template filling.
    """
    # Resolve bytes -> a temp file path (extract() needs a path on disk).
    tmp_path: Path | None = None
    if isinstance(pdf, (bytes, bytearray)):
        tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        tmp.write(pdf)
        tmp.close()
        pdf_path = tmp.name
        tmp_path = Path(pdf_path)
    else:
        pdf_path = str(pdf)

    try:
        docs = _build_chunks(pdf_path, filename)
        if not docs:
            raise ValueError(
                "No readable text found in the PDF (it may be scanned or "
                "image-only)."
            )
        store = _ephemeral_store(docs)
        retrieved = _retrieve(store, docs)
        context = format_context(retrieved)  # Source-tagged context block

        # Hybrid GraphRAG: prepend canonical LCA concept relationships linked
        # from the section queries. Falls back silently to pure vector RAG when
        # the graph is disabled (config/use_graph) or its artifacts are missing.
        graph_block, graph_facts = graph_store.graph_context_multi(
            SECTION_QUERIES, use_graph=use_graph
        )
        if graph_block:
            context = f"Knowledge graph (concept relationships):\n{graph_block}\n\n{context}"

        messages = PROMPT.format_messages(
            template=TEMPLATE, gap=GAP_SENTINEL, context=context
        )
        # A report is long, so use the larger report cap rather than the chat one.
        prov = provider or (config.LLM_PROVIDER if model is None else infer_provider(model))
        mdl = model or config.LLM_MODEL
        llm = build_llm(prov, mdl, config.REPORT_MAX_TOKENS)
        response = llm.invoke(messages)

        markdown, stage_data = _split_report(_text(response.content))
        return {
            "markdown": markdown,
            "stage_data": stage_data,
            "sources": _sources(retrieved),
            "graph_facts": graph_facts,  # graph relationships used (for UI display)
        }
    finally:
        if tmp_path is not None:  # Clean up the temp file we created
            tmp_path.unlink(missing_ok=True)
