"""LCA ontology — the allowed node/relation types that constrain extraction.

Because the corpus is prose (no ready-made table of entities), the graph is
extracted by an LLM. Left unconstrained, an LLM invents inconsistent labels
("GWP" vs "Global Warming Potential" vs "global-warming potential") and
off-topic node types, which fragments the graph. This module pins:

  * NODE_TYPES / RELATION_TYPES — the closed vocabulary the extractor MUST use;
  * ALIASES — hand-seeded synonym → canonical-name map applied before the
    embedding-based merge in build_graph, so the most common LCA synonyms
    collapse deterministically (embeddings handle the long tail).

The vocabulary is anchored on the concepts already enumerated by the Phase C
ISO 14067 report template (phase_c_report/template.py): life-cycle stages,
functional unit, system boundary, allocation, impact categories, GWP /
characterization factors.

Public API:
    NODE_TYPES      : list[str]
    RELATION_TYPES  : list[str]
    ALIASES         : dict[str, str]   (lowercased alias -> canonical name)
    canonical_alias(name) -> str | None
"""

from __future__ import annotations  # allow "str | None" style type hints on older Pythons

# Entity categories. Keep this list short and LCA-specific: a small closed set
# gives the LLM less room to drift and keeps the graph interpretable.
NODE_TYPES = [  # the only entity types the extractor is allowed to use
    "MethodologyPhase",   # Goal Definition, Scope, LCI, LCIA, Interpretation
    "LifeCycleStage",     # Raw Material Acquisition, Production, Use, End of Life
    "ImpactCategory",     # Global Warming, Acidification, Eutrophication, ...
    "LCIAMethod",         # ReCiPe, CML, TRACI, ILCD, ...
    "Concept",            # functional unit, system boundary, allocation, cut-off
    "Material",           # steel, concrete, biofuel, ...
    "Process",            # manufacturing, transport, incineration, ...
    "Flow",               # CO2, CH4, energy, water (emissions / resource flows)
    "Standard",           # ISO 14040, ISO 14044, ISO 14067
    "Sector",             # buildings, food, electromobility, ...
]

# Directed relationship labels. Every extracted edge MUST use one of these.
RELATION_TYPES = [  # the only edge labels the extractor is allowed to use
    "part_of",         # Production part_of Life Cycle; Goal part_of LCA
    "precedes",        # Raw Material Acquisition precedes Production
    "emits",           # Process emits Flow (CO2)
    "consumes",        # Process consumes Material / energy
    "contributes_to",  # Flow (CO2) contributes_to ImpactCategory (Global Warming)
    "measured_by",     # ImpactCategory measured_by characterization factor / GWP
    "covers",          # LCIAMethod covers ImpactCategory
    "defined_in",      # Concept / stage defined_in Standard (ISO 14044)
    "has_property",    # generic attribute link
    "related_to",      # fallback association when no specific relation fits
]

# Seeded synonyms → canonical surface form. Keys are lowercased; the value is
# the display name used for the node. The embedding merge in build_graph.py
# catches near-duplicates this table does not list.
_RAW_ALIASES = {  # maps: canonical display name -> list of surface forms that mean it
    "Life Cycle Assessment": ["lca", "life cycle assessment", "life-cycle assessment", "lca methodology"],
    "Life Cycle Costing": ["lcc", "life cycle costing"],
    "Social Life Cycle Assessment": ["s-lca", "social lca", "social life cycle assessment"],
    "Global Warming Potential": ["gwp", "global warming potential", "global-warming potential", "climate change"],
    "Life Cycle Impact Assessment": ["lcia", "life cycle impact assessment", "impact assessment"],
    "Life Cycle Inventory": ["lci", "life cycle inventory", "inventory analysis", "inventory"],
    "Functional Unit": ["functional unit", "functional units", "declared unit", "declaratory unit"],
    "System Boundary": ["system boundary", "system boundaries"],
    "Impact Category": ["impact category", "impact categories"],
    "Characterization Factor": ["characterization factor", "characterisation factor", "characterization factors"],
    "Allocation": ["allocation", "allocation procedure"],
    "Cut-off Criteria": ["cut-off criteria", "cut off criteria", "cutoff criteria", "cut-off"],
    "Raw Material Acquisition": ["raw material acquisition", "raw materials acquisition", "raw material extraction"],
    "End of Life": ["end of life", "end-of-life", "eol", "disposal"],
    "Carbon Dioxide": ["co2", "carbon dioxide", "co₂"],
    "Methane": ["ch4", "methane", "ch₄"],
    "ISO 14040": ["iso 14040", "iso14040"],
    "ISO 14044": ["iso 14044", "iso14044"],
    "ISO 14067": ["iso 14067", "iso14067"],
    "Goal and Scope Definition": ["goal and scope", "goal definition", "goal and scope definition"],
    "Life Cycle Interpretation": ["interpretation", "life cycle interpretation"],
}

# Flatten to {lowercased alias: canonical} for O(1) lookup.
ALIASES: dict[str, str] = {}  # the reverse index: alias -> canonical name
for canonical, aliases in _RAW_ALIASES.items():  # walk each canonical name and its alias list
    for alias in aliases:                        # walk each alias in that list
        ALIASES[alias.lower()] = canonical        # store lowercased alias -> canonical name


def canonical_alias(name: str) -> str | None:
    """Return the canonical name for a known synonym, else None."""
    return ALIASES.get(name.strip().lower())  # trim + lowercase, then look up; None if unknown
