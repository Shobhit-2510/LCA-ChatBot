"""Streamlit chat UI (Step 6).

A grounded chat over the Hauschild LCA textbook. Features implemented:
  1. Chat box — ask a question, get a grounded answer
  2. Conversation history — prior turns are re-sent so follow-ups stay in context
  4. Source display — the chapter/page each answer came from

(PDF upload, feature 3, is intentionally out of scope here.)

Usage:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os
import sys

# Fix sys.path so imports work (Streamlit adds app/ but not project root)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # added root directory to path for imports

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

import config
from phase_b_query.rag_pipeline import answer
from phase_b_query import graph_store

# Configure page metadata
st.set_page_config(page_title="Chat-LCA", page_icon="🤖")
st.title("Chat-LCA")  # Page title
st.caption("grounded in your registered LCA reference library")  # Subtitle

# Sidebar: pick which model answers. Defaults to the configured chat model
# when it's in the list, else the first entry.
with st.sidebar:
    default_idx = (
        config.CHAT_MODELS.index(config.LLM_MODEL)
        if config.LLM_MODEL in config.CHAT_MODELS else 0
    )
    model = st.selectbox("Chat model", config.CHAT_MODELS, index=default_idx)

    # Retrieval-mode toggle: pure vector RAG vs hybrid RAG + knowledge graph.
    # Only shown when the graph was actually built; otherwise there is nothing
    # to toggle and the chatbot is pure-vector RAG regardless.
    use_graph = config.USE_GRAPH
    if graph_store.has_artifacts():
        mode = st.radio(
            "Retrieval mode",
            ["RAG + Knowledge graph", "RAG only"],
            index=0 if config.USE_GRAPH else 1,
            help="Add LCA knowledge-graph relationships to vector retrieval, or "
                 "use vector retrieval alone.",
        )
        use_graph = mode == "RAG + Knowledge graph"

    # Link to the second page where users turn an uploaded LCA study into a
    # fixed-template carbon footprint report (Streamlit renders nav buttons for
    # discovered pages automatically; this is an explicit, labelled shortcut).
    st.page_link(
        "pages/1_Report_Generator.py",
        label="📄 Report Generator",
        help="Upload an LCA study (PDF) and generate a carbon footprint report",
    )


def render_sources(sources: list[dict]) -> None:
    """Display source citations (chapter/page) in a collapsible section."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):  # Collapsible sources box
        for s in sources:
            page = s.get("book_page") or s.get("pdf_page")  # Use book page if available
            book = s.get("source")  # Citation label of the source book
            label = f"**{s.get('chapter', 'Unknown')}** — p.{page}"
            # Prefix the book so the reader knows which reference it came from
            st.markdown(f"- {book} — {label}" if book else f"- {label}")


def render_graph_facts(facts: list[dict]) -> None:
    """Show the knowledge-graph relationships used, in a collapsible section."""
    if not facts:
        return
    with st.expander(f"🕸️ Knowledge graph ({len(facts)} connections)"):
        for f in facts:
            rel = f.get("relation", "related_to").replace("_", " ")
            cite = f" _( {f['citation']} )_" if f.get("citation") else ""
            st.markdown(f"- **{f['subject']}** —{rel}→ **{f['object']}**{cite}")


def to_lc_history(messages: list[dict]) -> list:
    """Convert chat history to LangChain message objects for context."""
    history = []
    for m in messages:  # Iterate through conversation history
        if m["role"] == "user":
            history.append(HumanMessage(content=m["content"]))  # User turn
        else:
            history.append(AIMessage(content=m["content"]))  # Assistant turn
    return history


# Initialize conversation history in session state (persists across reruns)
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display prior conversation turns
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):  # User or assistant message bubble
        st.markdown(msg["content"])  # Show message text
        if msg["role"] == "assistant":  # If assistant, also show model + sources
            if msg.get("model"):
                st.caption(f"answered by {msg['model']}")  # Which model produced this turn
            render_graph_facts(msg.get("graph_facts", []))
            render_sources(msg.get("sources", []))

# Handle new question from user
question = st.chat_input("Ask a question about LCA…")  # Input box for user question
if question:
    # Show user's question immediately
    with st.chat_message("user"): # create a user message bubble
        st.markdown(question) # display the user's question in the bubble

    # Convert prior turns to LangChain format for context (history excludes this question)
    history = to_lc_history(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question}) # Save user question to history (for next turn's context)

    # Get RAG answer with loading indicator
    with st.chat_message("assistant"):
        with st.spinner(f"Searching the textbook… ({model})"):
            # Pass the retrieval-mode toggle so the graph can be forced on/off per call.
            result = answer(question, history=history, model=model, use_graph=use_graph)
        st.markdown(result["answer"])  # Display answer
        st.caption(f"answered by {model}")  # Show which model produced this answer
        render_graph_facts(result.get("graph_facts", []))  # Graph connections used
        render_sources(result["sources"])  # Display sources

    # Save assistant response to history (for next turn's context)
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "graph_facts": result.get("graph_facts", []),  # Persist for history replay
        "model": model,  # Record which model answered this turn
    })
