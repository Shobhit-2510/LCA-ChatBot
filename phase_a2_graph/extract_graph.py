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

from __future__ import annotations  # allow "list[dict]" style type hints on older Pythons

import json  # standard-library JSON parser, used to read the model's array output
import re    # regular expressions, used to strip ```json ... ``` markdown fences

import config  # project-wide settings (model names, token limits, paths)
from phase_b_query.llm import build_llm      # factory that returns a configured LLM client
from phase_a2_graph import ontology           # the closed node/relation vocabulary

# One system prompt, reused for every chunk. Lists the closed vocabulary so the
# model stays on-ontology and returns machine-parseable output.
_SYSTEM = (  # build the whole system prompt by concatenating these string pieces
    "You are an information-extraction engine for Life Cycle Assessment (LCA) text.\n"  # role given to the model
    "From the passage, extract factual relationships between LCA concepts as triples.\n\n"  # the task
    "Return ONLY a JSON array (no prose, no markdown fences). Each element is:\n"  # required output format
    '{"subject": str, "subject_type": str, "relation": str, "object": str, "object_type": str}\n\n'  # shape of one triple
    f"subject_type / object_type MUST be one of: {', '.join(ontology.NODE_TYPES)}.\n"  # inject allowed node types
    f"relation MUST be one of: {', '.join(ontology.RELATION_TYPES)}.\n\n"  # inject allowed relation types
    "Rules:\n"  # begin the list of extraction rules
    "- Use concise canonical names (e.g. 'Global Warming Potential', not 'the GWP metric').\n"  # keep names clean
    "- Only extract relationships explicitly supported by THIS passage.\n"  # no outside knowledge
    "- Prefer specific relations (emits, contributes_to, covers, part_of) over related_to.\n"  # avoid the vague fallback
    "- Skip boilerplate, author names, page furniture. If nothing substantive, return [].\n"  # ignore noise
    "- Never invent facts not present in the passage."  # anti-hallucination instruction
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)  # matches a ```json ... ``` block; group(1) = inside


def build_extractor():
    """Return a cached-LLM extractor callable: text -> list[Triple]."""
    llm = build_llm(  # create the LLM client once, so every call reuses it
        config.GRAPH_EXTRACT_PROVIDER,        # which provider (e.g. anthropic)
        config.GRAPH_EXTRACT_MODEL,           # which model (cheap Haiku for bulk extraction)
        max_tokens=config.GRAPH_EXTRACT_MAX_TOKENS,  # cap the response length
    )
    return lambda text: extract_triples(text, llm)  # return a function that only needs the text


def _content_text(content) -> str:
    """Flatten an AIMessage content (str or block list) to plain text."""
    if isinstance(content, str):  # some providers return a plain string
        return content            # ...in which case there is nothing to flatten
    return "".join(  # otherwise content is a list of blocks; join their text together
        b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"  # keep only text blocks
    )


def _parse_json_array(raw: str) -> list:
    """Best-effort parse of a JSON array from a model response.

    Handles: clean arrays, ```json fenced blocks, and arrays embedded in stray
    prose (grabs the outermost [...] span). Returns [] on any failure.
    """
    raw = raw.strip()  # drop leading/trailing whitespace and newlines
    if not raw:        # empty response
        return []      # ...nothing to parse
    fence = _FENCE_RE.search(raw)  # look for a ```json ... ``` wrapper
    if fence:                      # if the model wrapped the array in a fence
        raw = fence.group(1).strip()  # ...keep only the content inside the fence
    try:
        data = json.loads(raw)     # first attempt: parse the whole string as JSON
    except json.JSONDecodeError:   # failed — there is likely stray prose around it
        start, end = raw.find("["), raw.rfind("]")  # find the first "[" and the last "]"
        if start == -1 or end == -1 or end <= start:  # no valid bracket span found
            return []              # ...give up
        try:
            data = json.loads(raw[start : end + 1])  # second attempt: parse just the [...] slice
        except json.JSONDecodeError:  # still not valid JSON
            return []              # ...give up
    return data if isinstance(data, list) else []  # only return it if it really is a list


_NODE_SET = set(ontology.NODE_TYPES)      # set of valid node types for O(1) membership checks
_REL_SET = set(ontology.RELATION_TYPES)   # set of valid relation types for O(1) membership checks


def _valid(triple) -> bool:
    """Keep only well-formed, on-ontology, non-empty triples."""
    if not isinstance(triple, dict):  # the model may emit a non-object element
        return False                  # ...reject anything that is not a dict
    subj = str(triple.get("subject", "")).strip()  # read subject, coerce to str, trim spaces
    obj = str(triple.get("object", "")).strip()    # read object, coerce to str, trim spaces
    rel = str(triple.get("relation", "")).strip()  # read relation, coerce to str, trim spaces
    if not subj or not obj or subj.lower() == obj.lower():  # empty ends, or self-loop (subject == object)
        return False                  # ...reject
    if rel not in _REL_SET:           # relation is not in the closed vocabulary
        return False                  # ...reject
    if triple.get("subject_type") not in _NODE_SET or triple.get("object_type") not in _NODE_SET:  # bad type label
        return False                  # ...reject
    return True                       # passed every check — keep this triple


def extract_triples(text: str, llm) -> list[dict]:
    """Extract validated triples from one chunk of text.

    Returns a list of {subject, subject_type, relation, object, object_type}.
    Never raises on model/parse errors — returns [] so the driver can continue
    and checkpoint progress across ~8,911 chunks.
    """
    try:
        resp = llm.invoke([("system", _SYSTEM), ("human", text)])  # call the model: system rules + the chunk text
    except Exception:  # network error, rate limit, etc.
        return []      # ...swallow it so the driver can keep going
    triples = _parse_json_array(_content_text(resp.content))  # flatten the response then parse its JSON array
    out = []           # collected clean triples go here
    for t in triples:  # walk every triple the model returned
        if _valid(t):  # keep only the well-formed, on-ontology ones
            out.append(  # rebuild the triple with trimmed strings so stored data is tidy
                {
                    "subject": str(t["subject"]).strip(),       # cleaned subject name
                    "subject_type": t["subject_type"],          # validated subject type
                    "relation": str(t["relation"]).strip(),     # cleaned relation label
                    "object": str(t["object"]).strip(),         # cleaned object name
                    "object_type": t["object_type"],            # validated object type
                }
            )
    return out  # list of validated triples for this chunk (possibly empty)
