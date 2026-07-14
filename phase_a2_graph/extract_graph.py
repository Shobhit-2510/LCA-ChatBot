"""Extract (subject, relation, object) triples from one chunk with Claude Haiku.

A hand-rolled JSON prompt (rather than LLMGraphTransformer) is used for tight
control over the closed ontology and to keep dependencies light. The model is
asked to return ONLY a JSON array of typed triples; anything it cannot ground
in the chunk it must omit. Robust JSON parsing tolerates the stray prose or
markdown fences a model occasionally wraps around the array.

Public API:
    build_extractor()                     -> callable(text) -> list[Triple]
    extract_triples(text, llm)            -> list[Triple]
    Triple = {subject, subject_type, relation, object, object_type}
"""

from __future__ import annotations

import json
import re

import config
from phase_b_query.llm import build_llm
from phase_a2_graph import ontology

# One system prompt, reused for every chunk. Lists the closed vocabulary so the
# model stays on-ontology and returns machine-parseable output.
_SYSTEM = (
    "You are an information-extraction engine for Life Cycle Assessment (LCA) text.\n"
    "From the passage, extract factual relationships between LCA concepts as triples.\n\n"
    "Return ONLY a JSON array (no prose, no markdown fences). Each element is:\n"
    '{"subject": str, "subject_type": str, "relation": str, "object": str, "object_type": str}\n\n'
    f"subject_type / object_type MUST be one of: {', '.join(ontology.NODE_TYPES)}.\n"
    f"relation MUST be one of: {', '.join(ontology.RELATION_TYPES)}.\n\n"
    "Rules:\n"
    "- Use concise canonical names (e.g. 'Global Warming Potential', not 'the GWP metric').\n"
    "- Only extract relationships explicitly supported by THIS passage.\n"
    "- Prefer specific relations (emits, contributes_to, covers, part_of) over related_to.\n"
    "- Skip boilerplate, author names, page furniture. If nothing substantive, return [].\n"
    "- Never invent facts not present in the passage."
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def build_extractor():
    """Return a cached-LLM extractor callable: text -> list[Triple]."""
    llm = build_llm(
        config.GRAPH_EXTRACT_PROVIDER,
        config.GRAPH_EXTRACT_MODEL,
        max_tokens=config.GRAPH_EXTRACT_MAX_TOKENS,
    )
    return lambda text: extract_triples(text, llm)


def _content_text(content) -> str:
    """Flatten an AIMessage content (str or block list) to plain text."""
    if isinstance(content, str):
        return content
    return "".join(
        b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
    )


def _parse_json_array(raw: str) -> list:
    """Best-effort parse of a JSON array from a model response.

    Handles: clean arrays, ```json fenced blocks, and arrays embedded in stray
    prose (grabs the outermost [...] span). Returns [] on any failure.
    """
    raw = raw.strip()
    if not raw:
        return []
    fence = _FENCE_RE.search(raw)
    if fence:
        raw = fence.group(1).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("["), raw.rfind("]")
        if start == -1 or end == -1 or end <= start:
            return []
        try:
            data = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            return []
    return data if isinstance(data, list) else []


_NODE_SET = set(ontology.NODE_TYPES)
_REL_SET = set(ontology.RELATION_TYPES)


def _valid(triple) -> bool:
    """Keep only well-formed, on-ontology, non-empty triples."""
    if not isinstance(triple, dict):
        return False
    subj = str(triple.get("subject", "")).strip()
    obj = str(triple.get("object", "")).strip()
    rel = str(triple.get("relation", "")).strip()
    if not subj or not obj or subj.lower() == obj.lower():
        return False
    if rel not in _REL_SET:
        return False
    if triple.get("subject_type") not in _NODE_SET or triple.get("object_type") not in _NODE_SET:
        return False
    return True


def extract_triples(text: str, llm) -> list[dict]:
    """Extract validated triples from one chunk of text.

    Returns a list of {subject, subject_type, relation, object, object_type}.
    Never raises on model/parse errors — returns [] so the driver can continue
    and checkpoint progress across ~8,911 chunks.
    """
    try:
        resp = llm.invoke([("system", _SYSTEM), ("human", text)])
    except Exception:
        return []
    triples = _parse_json_array(_content_text(resp.content))
    out = []
    for t in triples:
        if _valid(t):
            out.append(
                {
                    "subject": str(t["subject"]).strip(),
                    "subject_type": t["subject_type"],
                    "relation": str(t["relation"]).strip(),
                    "object": str(t["object"]).strip(),
                    "object_type": t["object_type"],
                }
            )
    return out
