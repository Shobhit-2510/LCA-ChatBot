"""Phase C — the fixed carbon-footprint report template (paper Appendix D).

The paper (Zhang et al., *Intelligent application of LLM to LCA*) generates a
product carbon-footprint report by filling a FIXED template derived from
ISO 14067:2018. Appendix D of the paper lists that template with 28 numbered
blanks. We reproduce it here verbatim (numbers dropped — the LLM fills the
prose instead) so the LLM always returns the SAME structure.

How this differs from the paper (decided here, NOT specified by the paper):
  * The paper feeds a CSV of LCIA results to a code-interpreter agent. We
    instead fill this template from an uploaded PDF via RAG, so any field the
    source does not cover is marked with GAP_SENTINEL rather than invented.
  * SECTION_QUERIES maps the template's sections to natural-language retrieval
    queries run against the uploaded study; the paper does not specify such a
    mapping.

Public API:
    TEMPLATE        : str   — the blank report template (markdown)
    SECTION_QUERIES : list[str] — retrieval queries, one per template concern
    GAP_SENTINEL    : str   — marker for information the source does not provide
"""

from __future__ import annotations

# Marker the LLM must use for any blank the uploaded study does not cover.
# Mirrors the paper's behavior: Chat-LCA does not "take the liberty of writing
# non-compliant content", leaving unknown blanks for manual completion.
GAP_SENTINEL = "[Information not provided]"

# The fixed report structure (paper Appendix D, ISO 14067:2018). The LLM fills
# each blank from the retrieved context and keeps every heading exactly as-is.
TEMPLATE = """## Product Carbon Footprint Study Report

## Basic Information
- Product Name:
- Product Specification Model:
- Producer Name:
- Report No:
- Reporting organization: (if any)
- Date:

## I. General Information
- Producer Name:
- Address:
- Legal representative:
- Product Name:
- Product Function:
- Based on the standard:

## II. Quantitative Purpose
(Enter quantitative purpose here)

## III. Scope of Quantification
### 1. Functional or Declaratory Units
Functional or declarative units in ( ).

### 2. System Boundary
(Requires user-supplied system boundary maps)

### 3. Cut off Criteria
The rounding criteria used are based on ( ) and the rules are as follows:

### 4. Time Scale
(Annual).

## IV. Inventory Analysis
### 1. Description of Data Sources
- Primary data: ( )
- Secondary data: ( )

### 2. Principles and Procedures for Allocation
- Basis of allocation:
- Allocation Procedure:
- Specific allocations:

### 3. Data Quality Evaluation (optional)
(Complete the data quality assessment: data sources, completeness, data
representativeness (temporal, geographic, technological) and accuracy.)

## V. Impact Assessment
### 1. Impact Type and Characterization Factor Selection
Generally choose the 100-year global warming potential (GWP) given by the
Intergovernmental Panel on Climate Change (IPCC).

### 2. Product Carbon Footprint Results Calculation
(fill in calculations here)

Table 1: Carbon emissions by life cycle stage

| Life cycle stage | Carbon footprint (kg-CO2e) | Percentage (%) |
| --- | --- | --- |
| Raw Material Acquisition |  |  |
| Production |  |  |
| Distribution |  |  |
| Use |  |  |
| End of life |  |  |
| Total |  |  |

## VI. Interpretation of Results
### 1. Description of Results
(Describe, per functional unit, the life cycle carbon footprint and the share
of each life cycle stage, referencing Table 1.)

### 2. Statement of Assumptions and Limitations
(Describe assumptions and limitations related to scope, data selection and
scenario setting.)

### 3. Suggestions for Improvement
(insert suggestions for improvement here)
"""

# Natural-language retrieval queries — one per template concern. Each is run
# against the uploaded study's ephemeral vector store; the union of their hits
# becomes the grounding context for a single report-generation call.
SECTION_QUERIES = [
    "product name, producer, and general information of the study",
    "goal, scope, and quantitative purpose of the assessment",
    "functional unit or declared unit",
    "system boundary and life cycle stages considered",
    "cut-off criteria and time scale of the study",
    "data sources, primary and secondary data, allocation procedure",
    "data quality assessment and representativeness",
    "impact category, global warming potential, characterization factors",
    "carbon footprint results by life cycle stage and percentages",
    "assumptions, limitations, and uncertainties",
    "conclusions and suggestions for improvement or carbon reduction",
]
