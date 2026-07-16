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

from __future__ import annotations  # allow "int | None" style type hints on older Pythons

import argparse   # parse command-line flags (--limit, --resume, ...)
import json       # read/write the JSONL chunk and checkpoint files
import pickle     # serialize the finished graph object to disk
from collections import Counter, defaultdict          # Counter = tally; defaultdict = auto-initializing dict
from concurrent.futures import ThreadPoolExecutor, as_completed  # run LLM calls in parallel threads

import networkx as nx  # graph data structure library
import numpy as np     # numeric arrays, used for embedding math

import config  # project-wide settings (paths, thresholds, model names)
from phase_a2_graph import ontology                     # alias map + node/relation vocabulary
from phase_a2_graph.extract_graph import build_extractor  # factory for the per-chunk triple extractor
from phase_a_ingestion.embed import get_embeddings        # the BGE embedding model (shared with Phase A)

CHUNKS_PATH = config.DATA_PROCESSED / "chunks.jsonl"  # input: the same chunks Phase A embedded
TRIPLES_PATH = config.DATA_PROCESSED / "graph_triples.jsonl"  # extraction checkpoint (one line per chunk)
GRAPH_PATH = config.GRAPH_DIR / "lca_graph.pkl"       # output: the pickled networkx graph
EMB_PATH = config.GRAPH_DIR / "node_embeddings.npz"   # output: one embedding vector per node
INDEX_PATH = config.GRAPH_DIR / "node_index.json"     # output: node names in the same order as the embeddings


# ── Provenance helper ────────────────────────────────────────────────────
def _cite(meta: dict) -> str:
    """Short human citation for a triple's source chunk (book, chapter, page)."""
    page = meta.get("book_page") or meta.get("pdf_page")  # prefer the printed page, fall back to the PDF page
    chapter = meta.get("chapter", "Unknown")              # chapter name, or "Unknown" if missing
    book = meta.get("book", "")                           # short book id
    return f"{book}:{chapter}, p.{page}"                  # assemble e.g. "hauschild:Chapter 3, p.42"


# ── Step 1: extraction with checkpointing ────────────────────────────────
def _load_chunks(limit: int | None) -> list[dict]:
    rows = []  # accumulator for the parsed chunk objects
    with open(CHUNKS_PATH, encoding="utf-8") as fh:  # open the chunks file
        for line in fh:            # read it line by line (JSONL = one JSON object per line)
            line = line.strip()    # drop the trailing newline / stray spaces
            if line:               # skip blank lines
                rows.append(json.loads(line))  # parse the line and store the chunk
            if limit and len(rows) >= limit:   # stop early if a --limit was requested
                break
    return rows  # list of chunk dicts


def _done_chunk_ids() -> set:
    """Chunk ids already present in the checkpoint file (for --resume)."""
    done = set()  # set of chunk ids we have already processed
    if TRIPLES_PATH.exists():  # only if a checkpoint file exists
        with open(TRIPLES_PATH, encoding="utf-8") as fh:  # open the checkpoint
            for line in fh:          # walk each saved record
                line = line.strip()  # trim whitespace
                if line:             # skip blanks
                    try:
                        done.add(json.loads(line)["chunk_id"])  # record that this chunk id is done
                    except (json.JSONDecodeError, KeyError):    # tolerate a truncated/corrupt last line
                        continue                                # ...just skip it
    return done  # the set of already-finished chunk ids


def extract_all(limit: int | None, resume: bool, workers: int) -> None:
    """Extract triples for every chunk, appending records to the checkpoint."""
    chunks = _load_chunks(limit)              # load the input chunks (optionally capped)
    done = _done_chunk_ids() if resume else set()  # on --resume, find what is already finished; else nothing
    if not resume and TRIPLES_PATH.exists():  # a fresh (non-resume) run...
        TRIPLES_PATH.unlink()                 # ...deletes the old checkpoint so we start clean

    todo = [c for c in chunks if c["metadata"]["chunk_id"] not in done]  # keep only chunks not yet processed
    print(f"Extraction: {len(todo)} chunks to process "  # progress banner
          f"({len(done)} already done, {len(chunks)} total).")
    if not todo:  # nothing left to do
        return    # ...exit early

    extractor = build_extractor()                      # build the LLM extractor callable once
    config.GRAPH_DIR.mkdir(parents=True, exist_ok=True)  # make sure the output directory exists

    written = 0  # counter of records written this run
    # Append-mode so every completed chunk is durable immediately.
    with open(TRIPLES_PATH, "a", encoding="utf-8") as out:  # open the checkpoint for appending
        with ThreadPoolExecutor(max_workers=workers) as pool:  # a pool of worker threads for parallel LLM calls
            futures = {  # submit every chunk to the pool; map each future back to its chunk
                pool.submit(extractor, c["text"]): c for c in todo
            }
            for fut in as_completed(futures):  # iterate results as each thread finishes
                c = futures[fut]               # recover the chunk this result belongs to
                meta = c["metadata"]           # its metadata (chunk_id, book, page, ...)
                try:
                    triples = fut.result()     # get the extracted triples (may raise)
                except Exception:              # any failure in that chunk
                    triples = []               # ...treat as no triples, keep going
                record = {                     # the checkpoint record for this chunk
                    "chunk_id": meta["chunk_id"],   # which chunk (so --resume can skip it)
                    "citation": _cite(meta),        # human-readable source citation
                    "triples": triples,             # the extracted triples themselves
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")  # append the record as one JSON line
                out.flush()                    # force it to disk now, so a crash loses nothing
                written += 1                   # count it
                if written % 50 == 0:          # every 50 chunks...
                    print(f"  ... {written}/{len(todo)} chunks extracted")  # ...print progress
    print(f"Extraction complete: {written} chunks written to {TRIPLES_PATH.name}.")  # final summary


# ── Step 2: canonicalization ─────────────────────────────────────────────
def _norm(name: str) -> str:
    """Alias-map canonicalization + whitespace/case normalization."""
    alias = ontology.canonical_alias(name)  # is this a known synonym? (e.g. "gwp")
    if alias:                               # if yes...
        return alias                        # ...use its canonical form
    return " ".join(name.split()).strip()   # else collapse internal whitespace and trim


def _merge_by_embedding(names: list[str], counts: Counter) -> dict[str, str]:
    """Greedily merge near-duplicate names by BGE cosine similarity.

    Returns a map {name -> canonical_rep}. Names are processed most-frequent
    first so the popular surface form becomes each cluster's representative.
    BGE embeddings are L2-normalized, so cosine == dot product.
    """
    if not names:  # no names at all
        return {}  # ...nothing to merge
    embs = np.array(get_embeddings().embed_documents(names), dtype=np.float32)  # embed every name into a vector
    order = sorted(range(len(names)), key=lambda i: counts[names[i]], reverse=True)  # indices, most-frequent first

    reps: list[int] = []          # indices chosen as cluster representatives
    mapping: dict[str, str] = {}  # result: each name -> its representative name
    thr = config.GRAPH_MERGE_THRESHOLD  # cosine cutoff above which two names are "the same"
    for i in order:               # walk names from most to least frequent
        assigned = None           # which existing cluster this name joins (None = new cluster)
        for r in reps:            # compare against every current representative
            if float(embs[i] @ embs[r]) >= thr:  # dot product == cosine (vectors are normalized)
                assigned = r      # close enough — join that representative's cluster
                break             # stop at the first match
        if assigned is None:      # no representative was close enough
            reps.append(i)        # ...this name starts a new cluster
            mapping[names[i]] = names[i]  # ...and represents itself
        else:                     # it matched an existing cluster
            mapping[names[i]] = names[assigned]  # ...point it at that representative
    return mapping  # full name -> representative map


# ── Step 3: graph assembly ───────────────────────────────────────────────
def _read_records() -> list[dict]:
    records = []  # accumulator for checkpoint records
    with open(TRIPLES_PATH, encoding="utf-8") as fh:  # open the extraction checkpoint
        for line in fh:            # read line by line
            line = line.strip()    # trim whitespace
            if line:               # skip blanks
                records.append(json.loads(line))  # parse and store the record
    return records  # list of {chunk_id, citation, triples}


def build_graph() -> nx.MultiDiGraph:
    """Assemble the graph from the extraction checkpoint."""
    records = _read_records()  # load every extracted-triple record

    # First pass: collect raw name occurrences + a majority type per name.
    name_counts: Counter = Counter()               # how often each name appears
    type_votes: dict[str, Counter] = defaultdict(Counter)  # per name, a tally of its proposed types
    for rec in records:            # over every chunk record
        for t in rec["triples"]:   # over every triple in that chunk
            s, o = _norm(t["subject"]), _norm(t["object"])  # normalize both endpoint names
            name_counts[s] += 1    # count the subject occurrence
            name_counts[o] += 1    # count the object occurrence
            type_votes[s][t["subject_type"]] += 1  # vote for the subject's type
            type_votes[o][t["object_type"]] += 1   # vote for the object's type

    names = list(name_counts)                      # every distinct normalized name
    merge = _merge_by_embedding(names, name_counts)  # name -> canonical rep (near-duplicate merge)

    def rep(name: str) -> str:                     # helper: fully resolve a raw name to its representative
        return merge.get(_norm(name), _norm(name)) # normalize, then map to the merge representative

    G = nx.MultiDiGraph()  # directed graph allowing multiple edges between the same two nodes

    # Second pass: add nodes (with merged type votes/provenance) and edges.
    node_types: dict[str, Counter] = defaultdict(Counter)  # per merged node, type-vote tally
    node_cites: dict[str, set] = defaultdict(set)          # per merged node, set of source citations
    node_count: Counter = Counter()                        # per merged node, total occurrences
    # edge key (subj, obj, rel) -> {weight, citations}
    edges: dict[tuple, dict] = {}  # accumulate edges keyed by (subject, object, relation)

    for rec in records:            # walk the records again, now merging into final nodes/edges
        cite = rec["citation"]     # this chunk's citation string
        for t in rec["triples"]:   # over each triple
            s, o = rep(t["subject"]), rep(t["object"])  # resolve both endpoints to representatives
            if s == o:             # after merging, endpoints may collapse to the same node
                continue           # ...skip such self-loops
            node_types[s][t["subject_type"]] += 1  # tally the subject node's type
            node_types[o][t["object_type"]] += 1   # tally the object node's type
            node_cites[s].add(cite)  # remember where the subject node was seen
            node_cites[o].add(cite)  # remember where the object node was seen
            node_count[s] += 1     # count the subject occurrence on the merged node
            node_count[o] += 1     # count the object occurrence on the merged node
            key = (s, o, t["relation"])  # an edge is unique per (subject, object, relation)
            e = edges.setdefault(key, {"weight": 0, "citations": set()})  # get or create this edge's record
            e["weight"] += 1       # one more assertion of this fact → higher confidence
            e["citations"].add(cite)  # remember this source too

    for name in node_count:        # create a graph node for every merged name
        ntype = node_types[name].most_common(1)[0][0] if node_types[name] else "Concept"  # winning type, else default
        G.add_node(                # add the node with its attributes
            name,                  # node id = the representative name
            type=ntype,            # its majority-voted type
            count=node_count[name],  # how many times it occurred
            citations=sorted(node_cites[name])[:10],  # cap provenance list at 10 for size
        )
    for (s, o, rel), e in edges.items():  # create a graph edge for every accumulated fact
        G.add_edge(                # add the directed, labeled edge
            s, o,                  # from subject to object
            key=rel,               # multigraph key = the relation (keeps parallel relations distinct)
            relation=rel,          # store the relation label as an attribute too
            weight=e["weight"],    # confidence = how often asserted
            citations=sorted(e["citations"])[:10],  # cap provenance list at 10
        )
    return G  # the assembled knowledge graph


# ── Step 4: persistence ──────────────────────────────────────────────────
def persist(G: nx.MultiDiGraph) -> None:
    config.GRAPH_DIR.mkdir(parents=True, exist_ok=True)  # ensure the output directory exists
    with open(GRAPH_PATH, "wb") as fh:  # open the graph file in binary write mode
        pickle.dump(G, fh, protocol=pickle.HIGHEST_PROTOCOL)  # serialize the graph with the fastest protocol

    nodes = list(G.nodes())  # the node names, in a fixed order
    if nodes:                # if the graph has nodes
        embs = np.array(get_embeddings().embed_documents(nodes), dtype=np.float32)  # embed each node name
    else:                    # empty graph
        embs = np.zeros((0, 1), dtype=np.float32)  # ...an empty embedding array
    np.savez_compressed(EMB_PATH, embeddings=embs)  # save node embeddings (compressed .npz)
    with open(INDEX_PATH, "w", encoding="utf-8") as fh:  # open the index file
        json.dump(nodes, fh, ensure_ascii=False)  # save node names so row N of embs maps to nodes[N]


# ── Step 5: stats ────────────────────────────────────────────────────────
def print_stats(G: nx.MultiDiGraph) -> None:
    print("\n── Knowledge graph summary ──────────────────────────────")  # header line
    print(f"Nodes: {G.number_of_nodes()}   Edges: {G.number_of_edges()}")  # overall size
    by_type = Counter(d.get("type", "?") for _, d in G.nodes(data=True))   # tally nodes per type
    print("Nodes by type:")            # section header
    for typ, n in by_type.most_common():  # most common type first
        print(f"  {typ:18s} {n}")       # print "TypeName  count", left-padded to 18 chars
    by_rel = Counter(d.get("relation", "?") for _, _, d in G.edges(data=True))  # tally edges per relation
    print("Edges by relation:")        # section header
    for rel, n in by_rel.most_common():  # most common relation first
        print(f"  {rel:18s} {n}")       # print "relation  count"
    top = sorted(G.nodes(data=True), key=lambda x: x[1].get("count", 0), reverse=True)[:10]  # 10 most frequent nodes
    print("Top entities:")             # section header
    for name, d in top:                # over the top entities
        print(f"  {d.get('count', 0):4d}  {name}  [{d.get('type')}]")  # print "count  name  [type]"


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the LCA knowledge graph.")  # set up the CLI parser
    ap.add_argument("--limit", type=int, default=None, help="only process first N chunks")  # optional cap
    ap.add_argument("--resume", action="store_true", help="continue from checkpoint")        # resume flag
    ap.add_argument("--workers", type=int, default=4, help="parallel extraction calls")      # thread count
    ap.add_argument("--graph-only", action="store_true",  # skip the expensive extraction step
                    help="skip extraction; rebuild graph from existing checkpoint")
    args = ap.parse_args()  # parse the actual command-line arguments

    if not args.graph_only:  # unless we were told to skip extraction...
        extract_all(args.limit, args.resume, args.workers)  # ...run step 1 (LLM extraction)

    if not TRIPLES_PATH.exists():  # no checkpoint to build from
        print("No triples checkpoint found; nothing to build.")  # ...warn the user
        return  # ...and stop

    print("Building graph from checkpoint ...")  # status message
    G = build_graph()   # steps 2–3: canonicalize + assemble the graph
    persist(G)          # step 4: write graph + embeddings + index to disk
    print_stats(G)      # step 5: print a summary
    print(f"\nSaved: {GRAPH_PATH.name}, {EMB_PATH.name}, {INDEX_PATH.name} in {config.GRAPH_DIR}")  # confirm outputs


if __name__ == "__main__":  # only run when executed directly (not when imported)
    main()                  # start the driver
