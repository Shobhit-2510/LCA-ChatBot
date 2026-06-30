"""Phase C — extract tables from the uploaded study with pdfplumber.

PyMuPDF's get_text() (used by phase_a_ingestion.extract) flattens tables into
messy reading-order text, which loses the row/column structure the report needs
(e.g. the carbon-footprint-by-stage numbers). pdfplumber detects table grids,
so here we pull each page's tables and render them as Markdown so the LLM sees
structured data.

This is report-only: the main book ingestion stays text-only by design (see the
"Limitations" note in the README).

Public API:
    extract_tables(pdf_path) -> dict[int, list[str]]
        maps 1-based pdf_page -> list of Markdown table strings on that page
"""

from __future__ import annotations

import pdfplumber


def _cell(value) -> str:
    """Normalize one table cell to a single-line Markdown-safe string."""
    if value is None:
        return ""
    # Collapse internal newlines (tables often wrap text) and escape pipes so
    # they don't break the Markdown column layout.
    return " ".join(str(value).split()).replace("|", r"\|")


def _to_markdown(rows: list[list]) -> str | None:
    """Render a table (list of rows) as a Markdown table, or None if trivial.

    The first row is treated as the header. Rows are padded/truncated to the
    width of the widest row so the Markdown stays well-formed.
    """
    cleaned = [[_cell(c) for c in row] for row in rows if row]
    cleaned = [row for row in cleaned if any(c for c in row)]  # Drop blank rows
    if len(cleaned) < 2:  # Need a header + at least one data row
        return None
    width = max(len(row) for row in cleaned)
    if width < 2:  # Need at least two columns to be a real table
        return None

    def _pad(row: list[str]) -> list[str]:
        return (row + [""] * width)[:width]  # Pad short rows, clip long ones

    header = _pad(cleaned[0])
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for row in cleaned[1:]:
        lines.append("| " + " | ".join(_pad(row)) + " |")
    return "\n".join(lines)


def extract_tables(pdf_path: str) -> dict[int, list[str]]:
    """Return {pdf_page: [markdown_table, ...]} for every page with tables."""
    out: dict[int, list[str]] = {}
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):  # 1-based, matches extract()
            mds = []
            for raw in page.extract_tables() or []:
                md = _to_markdown(raw)
                if md:
                    mds.append(md)
            if mds:
                out[i] = mds
    return out
