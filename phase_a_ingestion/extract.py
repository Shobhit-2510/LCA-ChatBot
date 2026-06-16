"""Step 1 — extract raw text from the book PDF.

PyMuPDF (fitz) reads page by page. The book ships with a rich embedded
table of contents, so chapters are mapped from the TOC (reliable) rather
than parsed from running headers (fragile).

Public API:
    extract(pdf_path) -> (pages, chapter_index)
        pages         : list[{"pdf_page": int, "text": str}]   # pdf_page is 1-based
        chapter_index : list[(start_pdf_page, chapter_title)]   # sorted ascending
    chapter_for_page(chapter_index, pdf_page) -> str
"""

from __future__ import annotations

import bisect
import re

import fitz  # PyMuPDF

# Word/Acrobat auto-generate internal anchor bookmarks (OLE_LINK, _Toc/_Ref/_Hlk
# digits, bookmarkN). Some PDFs (e.g. the ILCD Handbook) expose ONLY these as
# their TOC — they are not real chapters and must be dropped, otherwise chunks
# get cited as "OLE_LINK6, p.40".
_JUNK_BOOKMARK = re.compile(r"^(?:OLE_LINK|_Toc|_Ref|_Hlk|bookmark)\d*$", re.IGNORECASE)


def _is_real_chapter(title: str) -> bool:
    """True if a TOC title looks like a human chapter heading, not an anchor."""
    t = title.strip()
    if not t:  # Empty title
        return False
    if _JUNK_BOOKMARK.match(t):  # Known auto-generated anchor name
        return False
    # Anchor-like tokens (e.g. "OLE_LINK6", "SECTION_A1") have no lowercase
    # letter and no space but do contain digits/underscores. Real titles like
    # "Introduction" or "INTRODUCTION TO LCA" are kept.
    if not re.search(r"[a-z\s]", t) and re.search(r"[_\d]", t):
        return False
    return True


def build_chapter_index(doc: fitz.Document) -> list[tuple[int, str]]:
    """Map PDF pages to chapter titles using the embedded TOC.

    Uses top-level (level 1) TOC entries, filtering out auto-generated anchor
    bookmarks that aren't real chapters. Anything before the first numbered
    chapter (Preface, Contents, Editors...) is labelled "Front Matter". If a
    book has no usable TOC, this returns an empty list and the caller falls
    back to tagging chunks by the book's source label.
    TOC page numbers from PyMuPDF are 1-based PDF page numbers.
    """
    index: list[tuple[int, str]] = []  # List of (page_number, chapter_title) tuples
    for level, title, page in doc.get_toc():  # Extract TOC entries from PDF
        if level == 1 and _is_real_chapter(title):  # Keep real top-level chapters only
            index.append((page, title.strip()))  # Store page number and chapter title
    index.sort(key=lambda x: x[0])  # Sort by page number for binary search lookups
    return index


def chapter_for_page(chapter_index: list[tuple[int, str]], pdf_page: int) -> str:
    """Return the chapter title whose span contains `pdf_page` (1-based)."""
    if not chapter_index:  # Empty index, return placeholder
        return "Unknown"
    starts = [start for start, _ in chapter_index]  # Extract starting page numbers
    pos = bisect.bisect_right(starts, pdf_page) - 1  # Binary search: find chapter containing this page
    if pos < 0:  # Page before first chapter (front matter)
        return "Front Matter"
    return chapter_index[pos][1]  # Return chapter title for this page's range


def extract(pdf_path: str) -> tuple[list[dict], list[tuple[int, str]]]:
    """Read the PDF page by page; return raw page texts + chapter index."""
    doc = fitz.open(pdf_path)  # Open the PDF with PyMuPDF
    chapter_index = build_chapter_index(doc)  # Extract chapter boundaries from embedded TOC
    pages: list[dict] = []  # List to store all pages
    for i in range(doc.page_count):  # Iterate through each page (0-based in loop)
        text = doc[i].get_text("text")  # Extract plain text in reading order
        pages.append({"pdf_page": i + 1, "text": text})  # Store with 1-based page number
    doc.close()  # Close PDF and free memory
    return pages, chapter_index  # Return pages and chapter mapping
