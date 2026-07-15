"""Build a small RELATIONAL / multi-hop QA subset (targets the knowledge graph).

The main QA set (generate_qa) draws each pair from ONE chunk, so its answers
live inside a single retrieved passage — the ideal case for pure vector RAG, and
a setting where the graph has little to add. This module instead builds pairs
that require **connecting two facts**, the scenario hybrid GraphRAG is meant to
win: questions whose answer needs a two-hop chain `A →r1→ B →r2→ C`.

Method (kept fair — the graph selects the topic, the TEXT grounds the answer):
  1. Walk the knowledge graph for 2-hop paths through a bridge entity B, using
     only SPECIFIC relations (not the generic related_to / has_property) and
     skipping mega-hub bridges, so the connection is genuinely informative.
  2. Recover the ACTUAL source passages behind both edges by mapping their
     provenance citations back to chunks.jsonl. The reference answer is grounded
     ONLY in that source text — never in the graph triples — so RAG and RAG+graph
     are graded on the same footing (no circular advantage for the graph).
  3. Ask the pinned QA model (config.QA_GEN_MODEL) to write ONE self-contained
     question requiring both hops plus a concise, passage-grounded answer; it may
     flag a path as unsupported, in which case the path is dropped.

Output: data/processed/qa_multihop.jsonl
    {"question", "reference", "book", "source", "hops", "path"}

Evaluate it with the 3-way runner via its --qa-file flag:
    python -m evaluation.run_eval --qa-file data/processed/qa_multihop.jsonl

Usage:
    python -m evaluation.generate_multihop_qa --num 20
    python -m evaluation.generate_multihop_qa --num 30 --seed 7
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
from collections import defaultdict

from pydantic import BaseModel, Field

import config
from phase_b_query.llm import build_llm

GRAPH_PATH = config.GRAPH_DIR / "lca_graph.pkl"
CHUNKS_IN = config.DATA_PROCESSED / "chunks.jsonl"
QA_OUT = config.DATA_PROCESSED / "qa_multihop.jsonl"

# Relations too generic to make an informative hop.
_GENERIC_RELATIONS = {"related_to", "has_property"}
# Bridge entities so ubiquitous that a path through them isn't really multi-hop.
_HUB_STOPLIST = {"Life Cycle Assessment", "Impact Category", "Life Cycle Inventory"}
_MAX_BRIDGE_COUNT = 400  # Skip bridges more frequent than this (too generic)
_MAX_GROUND_CHARS = 4000  # Cap the source text handed to the QA model


class MultiHopQA(BaseModel):
    """Structured output for one multi-hop pair."""

    supported: bool = Field(
        description="True only if the passages actually support connecting the two facts"
    )
    question: str = Field(
        description="A self-contained question that REQUIRES both facts (both hops) to answer"
    )
    answer: str = Field(description="A concise answer grounded ONLY in the passages")


_INSTRUCTION = (
    "You are creating a RELATIONAL exam question for a life-cycle-assessment "
    "course. Two facts, extracted from an LCA corpus, form a chain through a "
    "shared concept:\n\n"
    "  Fact 1: {a} — {r1} — {b}\n"
    "  Fact 2: {b} — {r2} — {c}\n\n"
    "Write ONE self-contained question whose answer REQUIRES BOTH facts (i.e. the "
    "reader must connect {a} to {c} via {b}); do not give away the chain in the "
    "wording, and do not say 'according to the text'. Then write a concise answer "
    "grounded ONLY in the passages below. If the passages do not actually support "
    "this connection, set supported=false.\n\nPassages:\n{text}"
)


def _cite_key(meta: dict) -> str:
    """Reconstruct build_graph's citation string from a chunk's metadata."""
    page = meta.get("book_page") or meta.get("pdf_page")
    chapter = meta.get("chapter", "Unknown")
    book = meta.get("book", "")
    return f"{book}:{chapter}, p.{page}"


def _load_citation_index() -> dict[str, list[str]]:
    """Map each citation string -> list of chunk texts that produced it."""
    idx: dict[str, list[str]] = defaultdict(list)
    with open(CHUNKS_IN, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            idx[_cite_key(row["metadata"])].append(row["text"])
    return idx


def _ground_text(citations: list[str], cite_index: dict[str, list[str]]) -> str:
    """Gather source passages behind a set of citations, capped in length."""
    seen: set[str] = set()
    parts: list[str] = []
    total = 0
    for cite in citations:
        for text in cite_index.get(cite, []):
            if text in seen:
                continue
            seen.add(text)
            parts.append(text)
            total += len(text)
            if total >= _MAX_GROUND_CHARS:
                return "\n\n---\n\n".join(parts)
    return "\n\n---\n\n".join(parts)


def _find_paths(graph, rng: random.Random, want: int) -> list[dict]:
    """Find candidate 2-hop paths A -r1-> B -r2-> C through informative bridges."""
    counts = {n: d.get("count", 0) for n, d in graph.nodes(data=True)}
    bridges = [
        b
        for b in graph.nodes()
        if b not in _HUB_STOPLIST and counts.get(b, 0) <= _MAX_BRIDGE_COUNT
    ]
    rng.shuffle(bridges)

    paths: list[dict] = []
    seen_triples: set[tuple] = set()
    for b in bridges:
        # incoming A -r1-> B (specific relation, cited, weight >= 2)
        ins = [
            (u, data)
            for u, _, data in graph.in_edges(b, data=True)
            if data.get("relation") not in _GENERIC_RELATIONS
            and data.get("weight", 1) >= 2
            and data.get("citations")
        ]
        # outgoing B -r2-> C
        outs = [
            (v, data)
            for _, v, data in graph.out_edges(b, data=True)
            if data.get("relation") not in _GENERIC_RELATIONS
            and data.get("weight", 1) >= 2
            and data.get("citations")
        ]
        if not ins or not outs:
            continue
        rng.shuffle(ins)
        rng.shuffle(outs)
        for (a, e1) in ins:
            for (c, e2) in outs:
                if a == c or a == b or c == b:
                    continue
                key = (a, b, c)
                if key in seen_triples:
                    continue
                seen_triples.add(key)
                paths.append(
                    {
                        "a": a, "b": b, "c": c,
                        "r1": e1["relation"], "r2": e2["relation"],
                        "citations": list(dict.fromkeys(e1["citations"] + e2["citations"])),
                        "book": e1["citations"][0].split(":", 1)[0],
                    }
                )
                break  # one path per (a, b) is plenty; keep them diverse
        if len(paths) >= want * 3:  # oversample; many drop at grounding/LLM stage
            break
    rng.shuffle(paths)
    return paths


def generate(num: int, seed: int) -> list[dict]:
    """Generate up to `num` grounded multi-hop QA pairs; append to QA_OUT."""
    if not GRAPH_PATH.exists():
        raise SystemExit(f"No graph found — build it first ({GRAPH_PATH}).")
    with open(GRAPH_PATH, "rb") as fh:
        graph = pickle.load(fh)

    rng = random.Random(seed)
    cite_index = _load_citation_index()
    candidates = _find_paths(graph, rng, num)
    print(f"Found {len(candidates)} candidate 2-hop paths; targeting {num} pairs "
          f"with {config.QA_GEN_MODEL} ...")

    llm = build_llm(config.QA_GEN_PROVIDER, config.QA_GEN_MODEL).with_structured_output(MultiHopQA)

    out: list[dict] = []
    for p in candidates:
        if len(out) >= num:
            break
        text = _ground_text(p["citations"], cite_index)
        if len(text) < 400:  # not enough source to ground a fair answer
            continue
        prompt = _INSTRUCTION.format(
            a=p["a"], r1=p["r1"].replace("_", " "), b=p["b"],
            r2=p["r2"].replace("_", " "), c=p["c"], text=text[:_MAX_GROUND_CHARS],
        )
        try:
            res: MultiHopQA = llm.invoke(prompt)
        except Exception as e:  # noqa: BLE001 — skip on any model/parse error
            print(f"  skipped ({type(e).__name__})")
            continue
        if not res.supported or not res.question.strip() or not res.answer.strip():
            continue
        path_str = f"{p['a']} -[{p['r1']}]-> {p['b']} -[{p['r2']}]-> {p['c']}"
        out.append(
            {
                "question": res.question.strip(),
                "reference": res.answer.strip(),
                "book": p["book"],
                "source": None,
                "hops": 2,
                "path": path_str,
            }
        )
        print(f"  [{len(out)}/{num}] {path_str}")

    QA_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(QA_OUT, "a", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(out)} multi-hop pairs -> {QA_OUT}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a multi-hop (relational) QA subset")
    ap.add_argument("--num", type=int, default=20, help="target number of pairs (default 20)")
    ap.add_argument("--seed", type=int, default=42, help="random seed for path selection")
    args = ap.parse_args()
    generate(args.num, args.seed)


if __name__ == "__main__":
    main()
