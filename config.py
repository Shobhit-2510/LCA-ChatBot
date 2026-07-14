"""Central configuration — the paper's exact settings live here.

These are constants only (no logic) so every module shares one source of
truth. Adjust here, not in the pipeline code.
"""

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent  # Project root directory
DATA_RAW = ROOT / "data" / "raw"  # Where to put the book PDF
DATA_PROCESSED = ROOT / "data" / "processed"  # Cleaned text and chunks output
CHROMA_DIR = ROOT / "chroma_db"  # Persisted vector database for retrieval

# ── Source books (drop PDFs in data/raw, register them here) ─────────────
# Every book is ingested into the SAME Chroma collection so retrieval spans
# all of them. For each book:
#   file   - PDF filename inside data/raw/
#   book   - short stable id stored in metadata (disambiguates colliding
#            chapter names like "1 Introduction" across different books)
#   source - human-readable citation label shown to users and in the eval set
# Books with an embedded table of contents get per-chapter tags automatically;
# books without one fall back to being tagged by their `source` label so their
# chunks are still retrieved AND used for QA generation.
BOOKS = [
    {
        "file": "Textbook.pdf",
        "book": "hauschild",
        "source": "Hauschild et al., LCA: Theory and Practice",
    },
    {
        "file": "Textbook_2.pdf",
        "book": "ilcd",
        "source": "European Commission – JRC, ILCD Handbook: General Guide for LCA (2010)",
    },
    {
        "file": "Textbook_3.pdf",
        "book": "guinee",
        "source": "Guinée et al., Handbook on LCA: Operational Guide to the ISO Standards (2002)",
    },
    {
        "file": "The_New_International_Standard.pdf",
        "book": "finkbeiner",
        "source": "Finkbeiner et al., The New International Standards for LCA: ISO 14040 & 14044, Int J LCA 11(2):80–85 (2006)",
    },
]

# ── Phase A: chunking (paper's exact settings) ───────────────────────────
CHUNK_SIZE = 1000  # Text chunk size in characters
CHUNK_OVERLAP = 200  # Overlap between chunks for continuity

# ── Phase A: embeddings ──────────────────────────────────────────────────
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"  # Model to convert text to vectors

# ── Phase B: retrieval (paper's settings) ────────────────────────────────
SEARCH_TYPE = "mmr"  # Maximum Marginal Relevance (balance relevance + diversity)
TOP_K = 10  # Number of chunks to retrieve per question
MMR_LAMBDA = 0.5  # Weight: 0=diversity, 1=relevance, 0.5=balanced

# ── Phase B: LLM (swap freely; compare per the plan) ─────────────────────
# To compare providers, change these two lines and re-run the eval. Each
# generator's answers are written to model-tagged files (e.g.
# eval_results.<model>.json), so switching never reuses another model's cache.
#   Anthropic: LLM_PROVIDER="anthropic", LLM_MODEL="claude-opus-4-8"
#   OpenAI   : LLM_PROVIDER="openai",    LLM_MODEL="gpt-5.4" (use the exact id
#              your OpenAI account serves; check platform.openai.com → Models)
LLM_PROVIDER = "openai"  # "anthropic" | "openai"
LLM_MODEL = "gpt-5.4"  # Model id for the provider above # Model for chatbot answers # Default model for evaluation 
LLM_MAX_TOKENS = 1024  # Max tokens per response

# Models offered in the Streamlit model picker. Edit this list freely; the
# provider for each is inferred from the id (gpt-* -> openai, claude-* ->
# anthropic) via phase_b_query.llm.infer_provider.
CHAT_MODELS = [
    "gpt-5.4",
    "claude-opus-4-8",
    "claude-sonnet-4-6",
]

# ── Phase C: report generation (PDF -> RAG -> fixed template) ─────────────
# A filled carbon-footprint report is far longer than a chat answer, so it
# needs a larger output cap than LLM_MAX_TOKENS (1024). REPORT_TOP_K is the
# number of chunks fetched per per-section retrieval query; kept small because
# several queries run (one per template section) and their hits are unioned.
REPORT_MAX_TOKENS = 4096  # Max output length for a generated report
REPORT_TOP_K = 6  # Chunks retrieved per section query (from the uploaded study)

# QA-set generation is pinned to one model regardless of the eval generator
# above, so the test set stays fixed while you compare answer models.
QA_GEN_PROVIDER = "anthropic"
QA_GEN_MODEL = "claude-sonnet-4-6"

# ── Phase A2 + B: Knowledge Graph (GraphRAG) ─────────────────────────────
# A NetworkX graph of LCA entities/relationships, extracted offline from the
# same chunks and used ONLINE to augment vector retrieval (hybrid GraphRAG).
# The whole graph path is gated by USE_GRAPH; when False (or the graph files
# are missing) the chatbot behaves exactly as the pure-vector version.
GRAPH_DIR = ROOT / "graph"  # Persisted graph artifacts (committed like chroma_db)
USE_GRAPH = True  # Master on/off switch for hybrid graph retrieval

# Phase A2 extraction (offline, one-time). Pinned to Claude Haiku so the
# ~8,911-chunk extraction is cheap; separate from the chat/eval models.
GRAPH_EXTRACT_PROVIDER = "anthropic"
GRAPH_EXTRACT_MODEL = "claude-haiku-4-5-20251001"  # Cheapest Claude for bulk extraction
GRAPH_EXTRACT_MAX_TOKENS = 1500  # Enough for a chunk's worth of JSON triples
GRAPH_MERGE_THRESHOLD = 0.92  # Cosine ≥ this ⇒ two node names are the same entity

# Phase B online retrieval from the graph
GRAPH_HOPS = 1  # Traversal depth from each linked entity
GRAPH_MAX_ENTITIES = 5  # Max question entities linked into the graph
GRAPH_MAX_FACTS = 30  # Max relationship facts injected into the prompt
GRAPH_LINK_THRESHOLD = 0.55  # Min cosine to link a question to a graph node

# ── Evaluation ───────────────────────────────────────────────────────────
BERTSCORE_TARGET = 0.80  # Target BERTScore F1 from paper
