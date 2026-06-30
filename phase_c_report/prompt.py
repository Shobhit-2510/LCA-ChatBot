"""Phase C — the report-generation prompt.

Instructs the LLM to fill the fixed Appendix D template (template.TEMPLATE)
using ONLY the retrieved passages from the uploaded study, mark anything the
source does not cover with the gap sentinel, and emit the per-stage carbon
numbers as a fenced JSON block so the UI can draw a pie chart.

Public API:
    PROMPT : ChatPromptTemplate with {template}, {gap}, {context} placeholders
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

# System message: role + the strict grounding/gap rules (mirrors the paper's
# Chat-LCA, which refuses to invent non-compliant content).
SYSTEM = (
    "You are an LCA report-writing assistant. You convert a life cycle "
    "assessment study into a Product Carbon Footprint Study Report that "
    "follows a FIXED template exactly.\n"
    "Rules:\n"
    "1. Use ONLY the information in the provided context. Do not invent data.\n"
    "2. Keep every heading and table row of the template exactly as given; "
    "fill in the blanks beneath/within them.\n"
    "3. For any field the context does not cover, write the marker "
    "verbatim: {gap}\n"
    "4. For the 'Carbon emissions by life cycle stage' table, fill only "
    "stages whose numbers appear in the context; mark the rest with the gap "
    "marker. Compute the Total and Percentage columns only if the underlying "
    "numbers are present.\n"
    "5. Output the report as plain Markdown and nothing before it."
)

# Human message: the template, the gap marker, the retrieved context, and the
# request to append a machine-readable stage-data block for charting.
HUMAN = (
    "Fill in the following report template.\n\n"
    "=== TEMPLATE START ===\n{template}\n=== TEMPLATE END ===\n\n"
    "Context retrieved from the uploaded study (numeric data such as per-stage "
    "carbon emissions may appear as Markdown tables):\n{context}\n\n"
    "After the completed Markdown report, append the per-stage carbon data as "
    "a single fenced code block labelled json, in exactly this shape (omit "
    "stages with no numeric value; if no stage numbers exist at all, output an "
    "empty array []):\n"
    "```json\n"
    '[{{"stage": "Raw Material Acquisition", "kg_co2e": 13328.5, "percent": 47.2}}]\n'
    "```\n"
    "Do not wrap the report itself in a code block."
)

PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM), ("human", HUMAN)]
)
