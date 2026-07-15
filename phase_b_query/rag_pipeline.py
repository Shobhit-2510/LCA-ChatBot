"""RAG pipeline — wires retriever + prompt + LLM into one answer() call.

The Phase B entry point used by both the Streamlit UI and the evaluation
harness. Retrieves the top-10 MMR chunks, grounds Claude on them, and
returns the answer plus its source chunks (chapter/page) for citation.

Public API:
    answer(question, history=None) -> {"answer": str, "sources": list[dict]}
    format_context(docs) -> str
"""

from __future__ import annotations

from langchain_core.documents import Document

from phase_b_query.retriever import get_retriever
from phase_b_query.prompt import PROMPT
from phase_b_query.llm import get_llm, build_llm, infer_provider
from phase_b_query import graph_store


def _cite(meta: dict) -> str: # meta = {'source': 'Hauschild ...', 'chapter': 'Chapter 1', 'pdf_page': 5, 'book_page': 3}
    """Human-readable citation, preferring the printed book page.

    With multiple books in the store, the source label is prefixed so the
    reader knows WHICH book a chapter/page refers to.
    """
    page = meta.get("book_page") or meta.get("pdf_page")  # Use book page if available
    label = f"{meta.get('chapter', 'Unknown')}, p.{page}"  # "Chapter_name, p.X"
    source = meta.get("source")  # Citation label of the source book
    return f"{source} — {label}" if source else label


def format_context(docs: list[Document]) -> str:
    """Lay out retrieved chunks with source tags so Claude can cite them."""
    # Convert list of chunks into a single formatted string with source labels
    return "\n\n".join(  # Join all chunks separated by double newlines for readability
        f"[Source {i}: {_cite(d.metadata)}]\n{d.page_content}"  # Format: [Source 1: Chapter, p.X]\nchunk text
        for i, d in enumerate(docs, start=1)  # Loop through each document, numbering from 1
    )


def _sources(docs: list[Document]) -> list[dict]:
    """Unique source references, order-preserved, for display.

    Input:

    docs = [
    Document(..., metadata={"chapter": "Basics", "pdf_page": 10, "book_page": 5}),
    Document(..., metadata={"chapter": "Basics", "pdf_page": 10, "book_page": 5}),  # Duplicate!
    Document(..., metadata={"chapter": "Methods", "pdf_page": 25, "book_page": 20}),
    ]

    Output:
    [
        {"chapter": "Basics", "pdf_page": 10, "book_page": 5},
        {"chapter": "Methods", "pdf_page": 25, "book_page": 20},
    ]
"""
    seen, out = set(), []
    for d in docs:
        m = d.metadata
        # Include book in the key so the same chapter/page in two different
        # books is not wrongly collapsed into one citation.
        key = (m.get("book"), m.get("chapter"), m.get("pdf_page"))  # Unique key
        if key not in seen:  # Avoid duplicates
            seen.add(key)
            out.append({  # Add source metadata
                "book": m.get("book"),
                "source": m.get("source"),
                "chapter": m.get("chapter"),
                "pdf_page": m.get("pdf_page"),
                "book_page": m.get("book_page"),
            })
    return out


def _text(content) -> str:
    """Extract answer text from an AIMessage (string or block list)."""
    if isinstance(content, str):  # Simple case: content is plain string
        return content.strip() # return copy of string with leading and trailing whitespace removed.
    # Complex case: content is list of blocks with type and text fields
    parts = [
        b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text" # Extract text from blocks of type "text"
    ]
    return "".join(parts).strip()  # Join all text parts in single string and trim whitespace


def answer(
    question: str,
    history: list | None = None,
    model: str | None = None,
    provider: str | None = None,
    use_graph: bool | None = None,
) -> dict:
    """Answer a question grounded in the retrieved book chunks.

    When `model` is given (e.g. from the Streamlit picker), that model answers;
    otherwise the configured default is used. `provider` is inferred from the
    model id when omitted.

    `use_graph` overrides the graph toggle for this call: None → config.USE_GRAPH
    (default); True/False → force the knowledge graph on/off. The evaluation
    harness uses this to produce the pure-RAG (False) and RAG+graph (True)
    answers for its 3-way comparison from a single code path.
    """
    docs = get_retriever().invoke(question)  # Retrieve top-10 MMR chunks
    context = format_context(docs)  # Format chunks with source tags

    # Hybrid GraphRAG: link the question to graph entities and prepend a compact
    # "how these concepts connect" block. Falls back silently to pure vector RAG
    # when the graph is disabled (config or use_graph=False) or its artifacts are
    # missing.
    graph_block, graph_facts = graph_store.graph_context(question, use_graph=use_graph)
    if graph_block:
        context = f"Knowledge graph (concept relationships):\n{graph_block}\n\n{context}"

    messages = PROMPT.format_messages(context=context, question=question)  # Fill prompt template
    if history:  # Include conversation history if provided
        messages = [messages[0], *history, messages[1]]  # Inject history between system and human # messages[0] is system message, messages[1] is human message, history goes in between

    # Default to config; otherwise build the requested model (cached per id).
    llm = get_llm() if model is None else build_llm(provider or infer_provider(model), model)
    response = llm.invoke(messages)  # Call the LLM to generate answer
    # Return answer + chunk sources + the graph facts used (for UI display).
    return {
        "answer": _text(response.content),
        "sources": _sources(docs),
        "graph_facts": graph_facts,
    }
