"""Driver — build the LCA knowledge graph from chunks.jsonl (offline, one-time).

Pipeline:
  1. Stream data/processed/chunks.jsonl and extract triples per chunk with
     Claude Haiku (phase_a2_graph.extract_graph). Every chunk's result is
     checkpointed to data/processed/graph_triples.jsonl so a crash or
     rate-limit can --resume without re-spending on chunks already done.
  2. Canonicalize entity names: apply the seeded alias map, then merge
     near-duplicate surface forms via BGE embedding similarity
     (config.GRAPH_MERGE_THRESHOLD) so "system boundaries" == "system boundary".
  3. Assemble a networkx.MultiDiGraph. Each node carries its type, an
     occurrence count, and provenance citations; each edge carries a weight
     (how often asserted → confidence) and provenance.
  4. Persist graph/lca_graph.pkl, graph/node_embeddings.npz, graph/node_index.json.
  5. Print node/edge counts by type.

Run:
    python -m phase_a2_graph.build_graph --limit 200      # smoke test
    python -m phase_a2_graph.build_graph                  # full corpus
    python -m phase_a2_graph.build_graph --resume         # continue after a stop
    python -m phase_a2_graph.build_graph --graph-only      # rebuild graph from
                                                            # existing checkpoint,
                                                            # no LLM calls
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import networkx as nx
import numpy as np

import config
from phase_a2_graph import ontology
from phase_a2_graph.extract_graph import build_extractor
from phase_a_ingestion.embed import get_embeddings

CHUNKS_PATH = config.DATA_PROCESSED / "chunks.jsonl"
TRIPLES_PATH = config.DATA_PROCESSED / "graph_triples.jsonl"  # extraction checkpoint
GRAPH_PATH = config.GRAPH_DIR / "lca_graph.pkl"
EMB_PATH = config.GRAPH_DIR / "node_embeddings.npz"
INDEX_PATH = config.GRAPH_DIR / "node_index.json"


# ── Provenance helper ────────────────────────────────────────────────────
def _cite(meta: dict) -> str:
    """Short human citation for a triple's source chunk (book, chapter, page)."""
    page = meta.get("book_page") or meta.get("pdf_page")
    chapter = meta.get("chapter", "Unknown")
    book = meta.get("book", "")
    return f"{book}:{chapter}, p.{page}"


# ── Step 1: extraction with checkpointing ────────────────────────────────
def _load_chunks(limit: int | None) -> list[dict]:
    rows = []
    with open(CHUNKS_PATH, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def _done_chunk_ids() -> set:
    """Chunk ids already present in the checkpoint file (for --resume)."""
    done = set()
    if TRIPLES_PATH.exists():
        with open(TRIPLES_PATH, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        done.add(json.loads(line)["chunk_id"])
                    except (json.JSONDecodeError, KeyError):
                        continue
    return done


def extract_all(limit: int | None, resume: bool, workers: int) -> None:
    """Extract triples for every chunk, appending records to the checkpoint."""
    chunks = _load_chunks(limit)
    done = _done_chunk_ids() if resume else set()
    if not resume and TRIPLES_PATH.exists():
        TRIPLES_PATH.unlink()  # fresh run wipes the old checkpoint

    todo = [c for c in chunks if c["metadata"]["chunk_id"] not in done]
    print(f"Extraction: {len(todo)} chunks to process "
          f"({len(done)} already done, {len(chunks)} total).")
    if not todo:
        return

    extractor = build_extractor()
    config.GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    written = 0
    # Append-mode so every completed chunk is durable immediately.
    with open(TRIPLES_PATH, "a", encoding="utf-8") as out:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(extractor, c["text"]): c for c in todo
            }
            for fut in as_completed(futures):
                c = futures[fut]
                meta = c["metadata"]
                try:
                    triples = fut.result()
                except Exception:
                    triples = []
                record = {
                    "chunk_id": meta["chunk_id"],
                    "citation": _cite(meta),
                    "triples": triples,
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                written += 1
                if written % 50 == 0:
                    print(f"  ... {written}/{len(todo)} chunks extracted")
    print(f"Extraction complete: {written} chunks written to {TRIPLES_PATH.name}.")


# ── Step 2: canonicalization ─────────────────────────────────────────────
def _norm(name: str) -> str:
    """Alias-map canonicalization + whitespace/case normalization."""
    alias = ontology.canonical_alias(name)
    if alias:
        return alias
    return " ".join(name.split()).strip()


def _merge_by_embedding(names: list[str], counts: Counter) -> dict[str, str]:
    """Greedily merge near-duplicate names by BGE cosine similarity.

    Returns a map {name -> canonical_rep}. Names are processed most-frequent
    first so the popular surface form becomes each cluster's representative.
    BGE embeddings are L2-normalized, so cosine == dot product.
    """
    if not names:
        return {}
    embs = np.array(get_embeddings().embed_documents(names), dtype=np.float32)
    order = sorted(range(len(names)), key=lambda i: counts[names[i]], reverse=True)

    reps: list[int] = []          # indices chosen as cluster representatives
    mapping: dict[str, str] = {}
    thr = config.GRAPH_MERGE_THRESHOLD
    for i in order:
        assigned = None
        for r in reps:
            if float(embs[i] @ embs[r]) >= thr:
                assigned = r
                break
        if assigned is None:
            reps.append(i)
            mapping[names[i]] = names[i]
        else:
            mapping[names[i]] = names[assigned]
    return mapping


# ── Step 3: graph assembly ───────────────────────────────────────────────
def _read_records() -> list[dict]:
    records = []
    with open(TRIPLES_PATH, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_graph() -> nx.MultiDiGraph:
    """Assemble the graph from the extraction checkpoint."""
    records = _read_records()

    # First pass: collect raw name occurrences + a majority type per name.
    name_counts: Counter = Counter()
    type_votes: dict[str, Counter] = defaultdict(Counter)
    for rec in records:
        for t in rec["triples"]:
            s, o = _norm(t["subject"]), _norm(t["object"])
            name_counts[s] += 1
            name_counts[o] += 1
            type_votes[s][t["subject_type"]] += 1
            type_votes[o][t["object_type"]] += 1

    names = list(name_counts)
    merge = _merge_by_embedding(names, name_counts)  # name -> canonical rep

    def rep(name: str) -> str:
        return merge.get(_norm(name), _norm(name))

    G = nx.MultiDiGraph()

    # Second pass: add nodes (with merged type votes/provenance) and edges.
    node_types: dict[str, Counter] = defaultdict(Counter)
    node_cites: dict[str, set] = defaultdict(set)
    node_count: Counter = Counter()
    # edge key (subj, obj, rel) -> {weight, citations}
    edges: dict[tuple, dict] = {}

    for rec in records:
        cite = rec["citation"]
        for t in rec["triples"]:
            s, o = rep(t["subject"]), rep(t["object"])
            if s == o:
                continue
            node_types[s][t["subject_type"]] += 1
            node_types[o][t["object_type"]] += 1
            node_cites[s].add(cite)
            node_cites[o].add(cite)
            node_count[s] += 1
            node_count[o] += 1
            key = (s, o, t["relation"])
            e = edges.setdefault(key, {"weight": 0, "citations": set()})
            e["weight"] += 1
            e["citations"].add(cite)

    for name in node_count:
        ntype = node_types[name].most_common(1)[0][0] if node_types[name] else "Concept"
        G.add_node(
            name,
            type=ntype,
            count=node_count[name],
            citations=sorted(node_cites[name])[:10],  # cap provenance list
        )
    for (s, o, rel), e in edges.items():
        G.add_edge(
            s, o,
            key=rel,
            relation=rel,
            weight=e["weight"],
            citations=sorted(e["citations"])[:10],
        )
    return G


# ── Step 4: persistence ──────────────────────────────────────────────────
def persist(G: nx.MultiDiGraph) -> None:
    config.GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    with open(GRAPH_PATH, "wb") as fh:
        pickle.dump(G, fh, protocol=pickle.HIGHEST_PROTOCOL)

    nodes = list(G.nodes())
    if nodes:
        embs = np.array(get_embeddings().embed_documents(nodes), dtype=np.float32)
    else:
        embs = np.zeros((0, 1), dtype=np.float32)
    np.savez_compressed(EMB_PATH, embeddings=embs)
    with open(INDEX_PATH, "w", encoding="utf-8") as fh:
        json.dump(nodes, fh, ensure_ascii=False)


# ── Step 5: stats ────────────────────────────────────────────────────────
def print_stats(G: nx.MultiDiGraph) -> None:
    print("\n── Knowledge graph summary ──────────────────────────────")
    print(f"Nodes: {G.number_of_nodes()}   Edges: {G.number_of_edges()}")
    by_type = Counter(d.get("type", "?") for _, d in G.nodes(data=True))
    print("Nodes by type:")
    for typ, n in by_type.most_common():
        print(f"  {typ:18s} {n}")
    by_rel = Counter(d.get("relation", "?") for _, _, d in G.edges(data=True))
    print("Edges by relation:")
    for rel, n in by_rel.most_common():
        print(f"  {rel:18s} {n}")
    top = sorted(G.nodes(data=True), key=lambda x: x[1].get("count", 0), reverse=True)[:10]
    print("Top entities:")
    for name, d in top:
        print(f"  {d.get('count', 0):4d}  {name}  [{d.get('type')}]")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the LCA knowledge graph.")
    ap.add_argument("--limit", type=int, default=None, help="only process first N chunks")
    ap.add_argument("--resume", action="store_true", help="continue from checkpoint")
    ap.add_argument("--workers", type=int, default=4, help="parallel extraction calls")
    ap.add_argument("--graph-only", action="store_true",
                    help="skip extraction; rebuild graph from existing checkpoint")
    args = ap.parse_args()

    if not args.graph_only:
        extract_all(args.limit, args.resume, args.workers)

    if not TRIPLES_PATH.exists():
        print("No triples checkpoint found; nothing to build.")
        return

    print("Building graph from checkpoint ...")
    G = build_graph()
    persist(G)
    print_stats(G)
    print(f"\nSaved: {GRAPH_PATH.name}, {EMB_PATH.name}, {INDEX_PATH.name} in {config.GRAPH_DIR}")


if __name__ == "__main__":
    main()
