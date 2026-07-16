"""Phase B — load the knowledge graph and expose hybrid-retrieval helpers.

Used by rag_pipeline.answer() to augment vector retrieval: a question is
linked to graph entities, their neighborhood is traversed, and the resulting
relationship facts are formatted into a compact block that is prepended to the
LLM context. Everything degrades gracefully — if the graph artifacts are
missing (config.USE_GRAPH off or files absent), is_available() is False and
the caller falls back to pure vector RAG.

Public API:
    is_available() -> bool
    link_entities(question) -> list[str]
    neighborhood(nodes, hops=..) -> list[dict]   # {subject, relation, object, citation}
    format_graph_context(facts) -> str
    graph_context(question, use_graph=None) -> (str, list[dict])  # link+traverse+format
"""

from __future__ import annotations

import json
import pickle
from functools import lru_cache

import numpy as np

import config
from phase_a_ingestion.embed import get_embeddings

_GRAPH_PATH = config.GRAPH_DIR / "lca_graph.pkl"
_EMB_PATH = config.GRAPH_DIR / "node_embeddings.npz"
_INDEX_PATH = config.GRAPH_DIR / "node_index.json"


def _artifacts_exist() -> bool:
    """True if all three graph files are on disk (independent of the config toggle)."""
    return _GRAPH_PATH.exists() and _EMB_PATH.exists() and _INDEX_PATH.exists()


def is_available() -> bool:
    """True only if graph retrieval is enabled (config) AND all artifacts exist.

    This is the DEFAULT policy. Callers that want to force the graph on or off
    for one call (e.g. the 3-way evaluation) pass `use_graph` to graph_context.
    """
    return config.USE_GRAPH and _artifacts_exist()


def has_artifacts() -> bool:
    """True if the graph files exist, regardless of the config.USE_GRAPH toggle.

    The UI uses this to decide whether offering a "RAG vs RAG+graph" choice is
    meaningful: the user can force the graph on for a call even when USE_GRAPH
    defaults it off, but only if the graph was actually built.
    """
    return _artifacts_exist()


@lru_cache(maxsize=1)
def _load():
    """Load (graph, node_names, node_embeddings) once, cached."""
    with open(_GRAPH_PATH, "rb") as fh:
        graph = pickle.load(fh)
    with open(_INDEX_PATH, encoding="utf-8") as fh:
        names = json.load(fh)
    embs = np.load(_EMB_PATH)["embeddings"].astype(np.float32)
    return graph, names, embs


def link_entities(question: str) -> list[str]:
    """Return graph node names most relevant to the question.

    Embeds the question with the same BGE model used to embed node names and
    keeps nodes whose cosine similarity clears config.GRAPH_LINK_THRESHOLD, up
    to config.GRAPH_MAX_ENTITIES. (BGE vectors are L2-normalized ⇒ cosine=dot.)

    Gates only on the artifacts existing — the config/per-call toggle is applied
    upstream in graph_context, so this stays reusable when the graph is forced on.
    """
    if not _artifacts_exist():
        return []
    _, names, embs = _load()
    if embs.shape[0] == 0:
        return []
    q = np.array(get_embeddings().embed_query(question), dtype=np.float32)
    sims = embs @ q
    order = np.argsort(sims)[::-1][: config.GRAPH_MAX_ENTITIES]
    return [names[i] for i in order if float(sims[i]) >= config.GRAPH_LINK_THRESHOLD]


def neighborhood(nodes: list[str], hops: int | None = None) -> list[dict]:
    """BFS out from the seed nodes, returning relationship facts.

    Traverses both directions up to `hops` (config.GRAPH_HOPS), ranks facts by
    edge weight (confidence), and caps the result at config.GRAPH_MAX_FACTS.
    Each fact: {subject, relation, object, citation, weight}.
    """
    if not _artifacts_exist() or not nodes:
        return []
    hops = config.GRAPH_HOPS if hops is None else hops
    graph, _, _ = _load()

    # Collect the set of nodes within `hops` of any seed (undirected reach).
    frontier = {n for n in nodes if n in graph}
    visited = set(frontier)
    for _ in range(hops):
        nxt = set()
        for n in frontier:
            nxt.update(graph.successors(n))
            nxt.update(graph.predecessors(n))
        nxt -= visited
        visited |= nxt
        frontier = nxt
        if not frontier:
            break

    # Gather every edge incident to a seed node (the facts worth showing).
    seeds = {n for n in nodes if n in graph}
    facts: list[dict] = []
    seen = set()
    for u, v, data in graph.edges(data=True):
        if u not in seeds and v not in seeds:
            continue
        key = (u, data.get("relation"), v)
        if key in seen:
            continue
        seen.add(key)
        cites = data.get("citations") or []
        facts.append(
            {
                "subject": u,
                "relation": data.get("relation", "related_to"),
                "object": v,
                "citation": cites[0] if cites else "",
                "weight": data.get("weight", 1),
            }
        )
    facts.sort(key=lambda f: f["weight"], reverse=True)
    return facts[: config.GRAPH_MAX_FACTS]


def format_graph_context(facts: list[dict]) -> str:
    """Render facts as compact one-line relationships for the prompt."""
    if not facts:
        return ""
    lines = []
    for f in facts:
        rel = f["relation"].replace("_", " ")
        cite = f" ({f['citation']})" if f.get("citation") else ""
        lines.append(f"- {f['subject']} —{rel}→ {f['object']}{cite}")
    return "\n".join(lines)


def graph_context(question: str, use_graph: bool | None = None) -> tuple[str, list[dict]]:
    """Convenience: link → traverse → format. Returns (context_block, facts).

    use_graph overrides the config toggle for THIS call: None → use
    config.USE_GRAPH (default); True/False → force graph on/off (used by the
    3-way evaluation to produce RAG and RAG+graph answers from one code path).
    Either way the graph artifacts must exist, or ("", []) is returned.
    """
    enabled = config.USE_GRAPH if use_graph is None else use_graph
    if not enabled or not _artifacts_exist():
        return "", []
    nodes = link_entities(question)
    facts = neighborhood(nodes)
    return format_graph_context(facts), facts


def graph_context_multi(
    queries: list[str], use_graph: bool | None = None
) -> tuple[str, list[dict]]:
    """Like graph_context, but link across SEVERAL queries and merge the facts.

    Used by the report generator, whose retrieval is driven by a list of
    per-section queries (template.SECTION_QUERIES) rather than one question. The
    entities linked by every query are pooled, their shared neighborhood is
    traversed once, and the facts are ranked/capped by neighborhood(). Returns
    ("", []) when the graph is disabled or its artifacts are missing.
    """
    enabled = config.USE_GRAPH if use_graph is None else use_graph
    if not enabled or not _artifacts_exist():
        return "", []
    seed: list[str] = []
    seen: set = set()
    for q in queries:
        for name in link_entities(q):  # pool entities linked by each section query
            if name not in seen:
                seen.add(name)
                seed.append(name)
    facts = neighborhood(seed)  # one traversal over the pooled seeds (ranked + capped)
    return format_graph_context(facts), facts
