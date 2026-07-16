"""Report Generator page — upload an LCA study (PDF) -> fixed-template report.

A second Streamlit page (auto-discovered via the app/pages/ folder) that turns
an uploaded LCA study or article into a Product Carbon Footprint Study Report
following the paper's fixed Appendix D template, using RAG over the uploaded
document.

Notes / details beyond the paper (the paper used a code-interpreter agent over
a CSV of LCIA results):
  * Input is an arbitrary PDF processed by RAG; fields the study doesn't cover
    are marked "[Information not provided]" rather than invented.
  * The uploaded study is embedded into an EPHEMERAL store, so it never enters
    the curated chroma_db/ reference library used by the chat page.
  * Output is Markdown (rendered + downloadable) — the same cross-platform
    choice the paper makes over .docx.

Reached from the sidebar nav. The chat lives on the home page (streamlit_app.py).
"""

from __future__ import annotations

import os
import sys

# Fix sys.path so imports work (Streamlit adds app/pages but not project root).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import matplotlib.pyplot as plt
import streamlit as st

import config
from phase_c_report.report_pipeline import generate_report
from phase_c_report.docx_export import markdown_to_docx
from phase_b_query import graph_store

_DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

st.set_page_config(page_title="Report Generator — Chat-LCA", page_icon="📄")
st.title("📄 Carbon Footprint Report Generator")
st.caption(
    "Upload an LCA study (PDF) and generate a Product Carbon Footprint Study "
    "Report in the paper's fixed ISO 14067 template."
)

# Sidebar: model picker (same pattern as the chat page).
with st.sidebar:
    default_idx = (
        config.CHAT_MODELS.index(config.LLM_MODEL)
        if config.LLM_MODEL in config.CHAT_MODELS else 0
    )
    model = st.selectbox("Report model", config.CHAT_MODELS, index=default_idx)

    # Retrieval-mode toggle: pure vector RAG vs hybrid RAG + knowledge graph.
    # Only shown when the graph was actually built (same pattern as the chat page).
    use_graph = config.USE_GRAPH
    if graph_store.has_artifacts():
        mode = st.radio(
            "Retrieval mode",
            ["RAG + Knowledge graph", "RAG only"],
            index=0 if config.USE_GRAPH else 1,
            help="Add LCA knowledge-graph relationships to the study context, or "
                 "use vector retrieval alone.",
        )
        use_graph = mode == "RAG + Knowledge graph"


def render_sources(sources: list[dict]) -> None:
    """Show the study passages the report was grounded in."""
    if not sources:
        return
    with st.expander(f"Sources used ({len(sources)})"):
        for s in sources:
            page = s.get("book_page") or s.get("pdf_page")
            st.markdown(f"- **{s.get('chapter', 'Unknown')}** — p.{page}")


def render_graph_facts(facts: list[dict]) -> None:
    """Show the knowledge-graph relationships used, in a collapsible section."""
    if not facts:
        return
    with st.expander(f"🕸️ Knowledge graph ({len(facts)} connections)"):
        for f in facts:
            rel = f.get("relation", "related_to").replace("_", " ")
            cite = f" _( {f['citation']} )_" if f.get("citation") else ""
            st.markdown(f"- **{f['subject']}** —{rel}→ **{f['object']}**{cite}")


def render_pie(stage_data: list[dict]) -> None:
    """Pie chart of each life cycle stage's share of carbon emissions."""
    labels = [r["stage"] for r in stage_data]
    values = [r["kg_co2e"] for r in stage_data]
    fig, ax = plt.subplots()
    ax.pie(values, labels=labels, autopct="%1.1f%%", startangle=90)
    ax.axis("equal")  # Keep the pie circular
    ax.set_title("Carbon emissions by life cycle stage")
    st.pyplot(fig)


uploaded = st.file_uploader(
    "Upload an LCA study / article (PDF)", type=["pdf"]
)

if uploaded is not None and st.button("Generate report", type="primary"):
    with st.spinner(f"Reading the study and writing the report… ({model})"):
        try:
            result = generate_report(
                uploaded.getvalue(), filename=uploaded.name, model=model,
                use_graph=use_graph,
            )
        except Exception as exc:  # Surface extraction/LLM errors to the user
            st.error(f"Could not generate the report: {exc}")
            st.stop()
    # Stash the result so it survives the rerun a download_button click causes.
    # The report is rendered below from session_state, NOT from this block, so
    # downloading the .md/.docx no longer wipes the report off the page.
    result["model"] = model
    st.session_state.report = result

# Render the most recent report (if any) from session_state, independent of the
# Generate button, so it persists across reruns (e.g. clicking a download).
report = st.session_state.get("report")
if report:
    st.success("Report generated.")
    st.caption(f"written by {report['model']}")

    # Optional pie chart when the study provided per-stage carbon numbers.
    if report["stage_data"]:
        render_pie(report["stage_data"])

    st.markdown(report["markdown"])

    # Offer both formats side by side.
    col_md, col_docx = st.columns(2)
    with col_md:
        st.download_button(
            "Download report (.md)",
            data=report["markdown"],
            file_name="carbon_footprint_report.md",
            mime="text/markdown",
        )
    with col_docx:
        st.download_button(
            "Download report (.docx)",
            data=markdown_to_docx(report["markdown"]),
            file_name="carbon_footprint_report.docx",
            mime=_DOCX_MIME,
        )

    render_graph_facts(report.get("graph_facts", []))  # Graph connections used, if any
    render_sources(report["sources"])

    st.info(
        "This is an automatically generated draft. Fields marked "
        "**[Information not provided]** were not found in the uploaded study "
        "and need manual completion (e.g. system boundary diagram, "
        "producer details)."
    )
