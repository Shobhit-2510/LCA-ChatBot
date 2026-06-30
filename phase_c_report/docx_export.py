"""Phase C — render the generated Markdown report to a .docx file.

The report generator emits a constrained Markdown subset (the fixed Appendix D
template): ATX headings (#, ##, ###, ####), bullet lists (- / *), one or more
GitHub-flavored tables, and plain paragraphs with optional **bold** spans. This
module renders exactly that subset to a Word document with python-docx, so the
user can download a .docx alongside the .md.

We hand-roll the conversion (rather than pull in pandoc / a full Markdown
engine) because the input shape is known and small, keeping it pure-Python with
a single dependency already used nowhere else.

Public API:
    markdown_to_docx(markdown) -> bytes   # the .docx file contents
"""

from __future__ import annotations

import re
from io import BytesIO

from docx import Document

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")  # ATX heading: leading #'s + text
_BULLET = re.compile(r"^[-*]\s+(.*)$")  # Unordered list item
_BOLD = re.compile(r"\*\*(.+?)\*\*")  # Inline **bold** span


def _is_table_row(line: str) -> bool:
    """A Markdown table row is a stripped line bounded by pipes."""
    s = line.strip()
    return s.startswith("|") and s.endswith("|") and len(s) > 1


def _is_separator(line: str) -> bool:
    """The |---|---| row directly under a table header."""
    cells = _split_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c != "")


def _split_row(line: str) -> list[str]:
    """Split a `| a | b |` row into trimmed cell strings."""
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _add_runs(paragraph, text: str) -> None:
    """Add text to a paragraph, turning **bold** spans into bold runs."""
    pos = 0
    for m in _BOLD.finditer(text):
        if m.start() > pos:
            paragraph.add_run(text[pos:m.start()])  # Plain text before the span
        paragraph.add_run(m.group(1)).bold = True  # The emphasized text
        pos = m.end()
    if pos < len(text):
        paragraph.add_run(text[pos:])  # Trailing plain text


def _add_table(doc: Document, rows: list[list[str]]) -> None:
    """Render parsed table rows (header first) as a Word table."""
    width = max(len(r) for r in rows)
    table = doc.add_table(rows=0, cols=width)
    table.style = "Table Grid"
    for i, row in enumerate(rows):
        cells = table.add_row().cells
        padded = (row + [""] * width)[:width]
        for cell, value in zip(cells, padded):
            # Replace the cell's default empty paragraph contents with our runs.
            _add_runs(cell.paragraphs[0], value)
            if i == 0:  # Bold the header row
                for run in cell.paragraphs[0].runs:
                    run.bold = True


def markdown_to_docx(markdown: str) -> bytes:
    """Convert the report Markdown to a .docx file and return its bytes."""
    doc = Document()
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:  # Blank line — nothing to add
            i += 1
            continue

        # Table block: gather consecutive pipe rows, skip the separator row.
        if _is_table_row(line):
            block = []
            while i < len(lines) and _is_table_row(lines[i]):
                if not _is_separator(lines[i]):
                    block.append(_split_row(lines[i]))
                i += 1
            if block:
                _add_table(doc, block)
            continue

        heading = _HEADING.match(stripped)
        if heading:
            level = len(heading.group(1))  # Number of leading '#'
            doc.add_heading(heading.group(2).strip(), level=min(level, 4))
            i += 1
            continue

        bullet = _BULLET.match(stripped)
        if bullet:
            para = doc.add_paragraph(style="List Bullet")
            _add_runs(para, bullet.group(1).strip())
            i += 1
            continue

        # Default: a normal paragraph.
        _add_runs(doc.add_paragraph(), stripped)
        i += 1

    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
