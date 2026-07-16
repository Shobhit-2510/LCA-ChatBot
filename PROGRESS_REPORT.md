# Project Progress Report — LCA ChatBot

**Prepared by:** Shobhit Kumar
**Date:** 15 July 2026
**Reporting period:** 8 June 2026 – 15 July 2026
**Purpose:** Work summary submitted in support of stipend disbursement

---

## 1. Overview

This project replicates and extends the methodology of a peer-reviewed paper:

> Zhang, X., Guo, X., Zhao, J., Xiong, J., & Tian, Y. (2025). *Intelligent
> application of large language model to life cycle assessment methodology.*
> Journal of Cleaner Production, 529, 146776.

That paper builds an LLM toolchain for Life Cycle Assessment (LCA) in three
parts: **(1)** a Retrieval-Augmented Generation (RAG) question-answering
assistant ("Chat-LCA"), **(2)** natural-language retrieval of life-cycle
inventory databases, and **(3)** automated carbon-footprint report generation.

During this reporting period I designed, built, and quantitatively validated
**Part 1 — the RAG question-answering assistant** — adapting the paper's
pipeline from its original Chinese, 600-paper corpus to an English knowledge
base built from authoritative LCA textbooks and standards. The system is
complete end-to-end: it ingests source PDFs into a vector knowledge base,
retrieves the most relevant passages for a user's question, and uses a large
language model (LLM) to generate a cited, source-grounded answer through a chat
interface.

I then went on to build **Part 3 — Automated Report Generation** (the paper's
third pillar). A second interface lets a user upload an arbitrary LCA study
(PDF) and, through the same RAG machinery, receive a **Product Carbon Footprint
Study Report** filled into the paper's fixed ISO 14067:2018 template, with
downloads in both Markdown and Word (`.docx`) formats. Part 3 is functional
end-to-end; its formal evaluation is the planned next step.

Beyond the paper's scope, I also added a **knowledge-graph enhancement (hybrid
GraphRAG)**: an LCA concept graph, extracted offline from the same corpus, is
fused into retrieval at query time to better answer relational, multi-hop
questions. This goes beyond the paper's pure-vector pipeline while remaining fully
bypassable, so the system never regresses below the validated RAG baseline.

**Headline result:** the paper's central claim is that a RAG-grounded LLM beats
an ungrounded baseline and reaches a BERTScore of ~0.85. My replication
**reproduces this claim on an independent English corpus** — across a 770-pair
test set spanning all four books, RAG outperforms the no-retrieval baseline on
every metric and every model tested, and both fully-evaluated models clear the
project's pre-set target of **BERTScore recall ≥ 0.80 with RAG** (0.926 for GPT,
0.921 for Claude Sonnet — both on the full 770-pair, four-book test set).

---

## 2. Relationship to the Source Paper

LCA is an expertise-heavy methodology, and the paper argues that a
general-purpose LLM, used naively, "hallucinates" on niche LCA questions. Its
solution — which this project adopts — is RAG: before answering, the system
retrieves exact passages from a trusted knowledge base and constrains the model
to answer only from them. This yields traceable, cited answers and, unlike
fine-tuning, needs no GPU training and is updated by simply adding documents.

My work follows the paper's pipeline and settings closely, with deliberate
adaptations to an English, textbook-grounded setting:

| Aspect | Source paper | This replication |
|--------|--------------|------------------|
| Knowledge source | 600 Chinese papers (CNKI) | 4 authoritative English LCA texts/standards |
| Language / embedding | Chinese / `acge_text_embedding` | English / `BAAI/bge-large-en-v1.5` |
| Vector DB / retrieval | Chroma / MMR, top-k = 10 | Chroma / MMR, top-k = 10 (same) |
| Chunking | 1000 chars, 200 overlap | 1000 chars, 200 overlap (same) |
| Answer LLMs | GLM-4, Ernie, Qwen, DeepSeek-R1 | Claude (Opus, Sonnet), OpenAI GPT |
| Metrics | BERTScore, cosine, ROUGE-L | Same (recall, per paper Eq. 4 & 7) |
| Retrieval | Vector (MMR) only | Vector (MMR) + optional knowledge graph (§5b) |

Everything other than language, corpus, answer model, and the optional graph
augmentation is held identical, so the comparison is fair.

---

## 3. System Architecture

The system follows the paper's two-phase design (its Fig. 3), plus one added
offline phase (A2) for the knowledge-graph extension.

**Phase A — Ingestion (offline, once):** each PDF is extracted with PyMuPDF,
cleaned (headers, footers, page numbers, broken hyphenation removed), split into
overlapping 1000-character chunks that preserve sentence boundaries, embedded
into semantic vectors, and stored in a Chroma database.

**Phase A2 — Knowledge-graph build (offline, once):** from the *same* chunks, a
cheap LLM extracts typed LCA relationship triples under a closed ontology; the
entities are canonicalized and assembled into a `networkx` graph persisted
alongside the vector store. This phase is optional — the graph is a strict
add-on and can be skipped entirely (§5b).

**Phase B — Query (per question):** the system retrieves the top-10 passages
using **Maximum Marginal Relevance (MMR)** — the paper's Eq. 1, which rewards
relevance and penalises redundancy. When the graph is enabled, it also links the
question to graph entities and prepends a compact block of their relationships
(hybrid GraphRAG). Both are inserted into the prompt as grounding context, and
the LLM is instructed to answer only from that context and cite chapter/page.

---

## 4. Work Completed (Part 1)

**Ingestion pipeline.** A modular extraction → cleaning → chunking → embedding
pipeline. Beyond the paper's single corpus, I added **multi-book support**: a
central registry ingests several PDFs into one shared collection so retrieval
spans all of them. Four documents are registered — Hauschild et al. (*LCA:
Theory and Practice*), the EC-JRC *ILCD Handbook*, Guinée et al. (*Handbook on
LCA*), and Finkbeiner et al. (*ISO 14040 & 14044*). Robust chapter tagging
attributes every chunk for citation, and an incremental `--add` flag indexes a
new PDF in seconds without re-embedding everything. **Result: 8,911 indexed,
citation-tagged chunks.**

**Query pipeline.** An end-to-end RAG orchestrator (retrieval → prompt assembly →
generation → citation extraction), an MMR retriever, and a prompt template
enforcing source-grounded answers. A **provider-agnostic LLM layer** supports
both Anthropic (Claude) and OpenAI (GPT) models, generalising the paper's
multi-model comparison to current frontier models.

**User interface.** A **Streamlit chat application** with natural-language input,
conversation history for follow-ups, and inline source citations — reproducing
the features of the paper's interface (its Fig. 8).

**Evaluation framework.** Reproducing the paper's Section 4.1: an automated
generator (`generate_qa`) samples passages and asks an LLM to write
self-contained Q&A pairs (**770 generated** across the four books), with the
generation model pinned so the test set stays fixed. An evaluator (`run_eval`)
answers each question both **with RAG** and with a **no-retrieval baseline** and
scores both on the paper's three metrics — BERTScore (recall, Eq. 4), ROUGE-L
(recall, Eq. 7), and cosine similarity (Eq. 3). Results are cached and resumed by
`(model, question)` so re-runs cost no extra LLM calls, and a `--merge` mode
computes correct pair-weighted cross-book scores. A `--sample N` flag draws a
reproducible random subset (e.g. a random 50 of the 770 pairs) for quick
spot-checks, re-scoring from cache without touching the full-coverage results.
**1,790 answers scored.**

Throughout, the code is thoroughly commented, configuration is centralised, and
the method's **limitations are documented honestly** (text-only ingestion;
figures and equations are not interpreted; tables are flattened).

---

## 5. Work Completed (Part 3 — Automated Report Generation)

Building on the same RAG foundation, I implemented the paper's third pillar: a
**Product Carbon Footprint report generator**. Delivered as a second Streamlit
page, it turns an uploaded LCA study (PDF) into a report that follows the paper's
**fixed ISO 14067:2018 template** (its Appendix D), reproduced verbatim so the
output structure is always identical.

**Pipeline.** The uploaded PDF is run through the *same* Phase A ingestion
(extract → clean → chunk), then embedded into an **ephemeral, in-memory vector
store** that never touches the curated reference library. A set of per-section
retrieval queries (functional unit, system boundary, data sources, carbon
footprint by life cycle stage, etc.) pull the most relevant passages via MMR,
and a single LLM call fills the template from that context.

**Faithful grounding.** As in the paper's Chat-LCA — which refuses to "write
non-compliant content" — any field the study does not cover is marked
**`[Information not provided]`** rather than invented, so the report never
fabricates carbon numbers or producer details.

**Deliberate adaptation.** The paper filled its template with a code-interpreter
agent reading a CSV of LCIA results; here the input is an arbitrary PDF processed
by RAG, so the per-stage carbon table is populated only from figures the study
actually contains. To recover those figures, report ingestion adds a
**pdfplumber table extractor** (the main book pipeline stays text-only by
design). When the study provides per-stage numbers, the page also renders a
**pie chart** of each life cycle stage's share.

**Output.** The report renders as Markdown with download buttons for both `.md`
and a **Word `.docx`** (a hand-rolled Markdown→docx renderer covering the
template's heading/list/table subset), the same cross-platform choice the paper
makes over native `.docx`.

Part 3 is functional end-to-end. Unlike Part 1 it is **not yet quantitatively
evaluated** — building the reporting-quality evaluation (fill-completeness,
fill-accuracy, key-data coverage, readability, relevance) is the planned next
step.

---

## 5b. Extension — Knowledge Graph (Hybrid GraphRAG)

Beyond replicating the paper, I extended Part 1 with a **knowledge graph** of LCA
concepts to strengthen retrieval on relational questions. Pure vector search finds
passages that *look like* the question; a graph captures *how concepts connect*
(e.g. `CO₂ —contributes_to→ Global Warming`, `LCIA method —covers→ impact
category`), which helps multi-hop questions whose answer is scattered across
chunks that individually don't match the query.

**Offline build (Phase A2).** From the *same* 8,911 chunks, a cheap model (Claude
Haiku) extracts typed `(subject, relation, object)` triples, constrained to a
**closed LCA ontology** so the model can't invent inconsistent labels. The
vocabulary is:

- **10 node types** — `MethodologyPhase`, `LifeCycleStage`, `ImpactCategory`,
  `LCIAMethod`, `Concept`, `Material`, `Process`, `Flow`, `Standard`, `Sector`.
- **10 relation types** — `part_of`, `precedes`, `emits`, `consumes`,
  `contributes_to`, `measured_by`, `covers`, `defined_in`, `has_property`,
  `related_to`.

Entity names are canonicalized — a hand-seeded alias
map plus an **embedding-similarity merge** (BGE cosine ≥ 0.92) collapses
near-duplicate surface forms ("system boundaries" = "system boundary"). The
result is a `networkx` directed multigraph whose nodes carry a type, frequency,
and provenance citations, and whose edges carry a confidence weight — **~18,300
nodes and ~36,000 edges** over the four books. Extraction is checkpointed and
resumable.

**Online use (Phase B).** Each question is embedded, linked to its most similar
graph nodes, and their neighborhood is traversed; the resulting relationship
facts (ranked by confidence) are prepended to the retrieved passages before the
LLM answers. The facts used are surfaced in the chat UI for transparency.

**Runtime toggle (both pages).** Beyond the global `USE_GRAPH` config default,
each answer call takes a per-call `use_graph` override, exposed as a **Retrieval
mode** radio ("RAG only" vs "RAG + Knowledge graph") in the sidebar of *both* the
chat page and the Report Generator page. This lets a user compare pure-vector RAG
against hybrid GraphRAG live, without restarting the app. The radio appears only
when the graph artifacts exist (`graph_store.has_artifacts()`); otherwise both
pages run pure-vector RAG. The report path pools the entities linked by all of its
per-section retrieval queries into a single graph traversal
(`graph_context_multi`), so the report is grounded with canonical LCA concept
relationships in addition to the uploaded study's passages.

**Safe by design.** The entire path is behind the `USE_GRAPH` switch (and the
per-call `use_graph` override) and degrades silently to pure-vector RAG when off
or when the artifacts are absent — so the enhancement can only help, never regress
the validated baseline.

**Evaluation of the graph's contribution.** The evaluator was extended to a
**3-way comparison** — no-RAG vs RAG (vector only) vs RAG+graph — by making the
graph a per-call toggle, so each condition is isolated with the same model. On
the general, single-chunk QA set the graph's effect is within noise (its exact
LCA terms lift lexical recall / ROUGE-L, but the semantic metrics are unchanged),
which is expected: those answers already sit inside one retrieved passage, giving
pure RAG little headroom. To test the scenario the graph actually targets, I added
a **relational, multi-hop QA generator** (`generate_multihop_qa`) that seeds
questions from graph 2-hop paths `A→B→C` but grounds every reference answer in the
real source passages (so neither condition is unfairly favoured). On this
relational set the graph's margin over pure RAG **flips consistently positive on
all three metrics** — directional confirmation that GraphRAG helps most on
multi-hop questions, albeit by small amounts when the questions are also
answerable from the model's own knowledge. Sharpening this (relevance-ranked
facts, harder cross-book/numeric questions, larger n) is the planned next step.

---

## 6. Results

All results from `data/processed/eval_results.json`. RAG is compared directly against an
ungrounded no-retrieval baseline (higher is better). RAG+Graph adds the hybrid knowledge-graph
layer. All BERTScore values are **recall**.

| Model | Books (n) | Metric | **RAG** | RAG+Graph | No-RAG |
|-------|-----------|--------|--------:|----------:|-------:|
| claude-sonnet-4-6 | all 4 books (770) | BERTScore (R) | **0.921** | 0.918 | 0.880 |
| | | Cosine | **0.745** | 0.739 | 0.689 |
| | | ROUGE-L | 0.760 | **0.785** | 0.528 |
| gpt-5.4 | all 4 books (770) | BERTScore (R) | **0.926** | 0.924 | 0.886 |
| | | Cosine | **0.763** | 0.755 | 0.706 |
| | | ROUGE-L | **0.690** | 0.723 | 0.492 |

**RAG beats the baseline on every metric, for both models** — the same effect the paper
reports across its four LLMs. On the full 770-pair, four-book test set, **both models clear
the 0.80 BERTScore target with RAG** (recall 0.926 for GPT, 0.921 for Claude Sonnet),
while the no-RAG baselines sit below it. The largest gains are on ROUGE-L
(e.g. 0.690 vs. 0.492 for GPT; 0.760 vs. 0.528 for Claude Sonnet) — the expected signature
of retrieval, where the model reproduces the source's actual phrasing rather than paraphrasing
from memory. RAG+Graph delivers an additional lift on ROUGE-L for both models (0.785 vs.
0.760 for Claude Sonnet; 0.723 vs. 0.690 for GPT), with BERTScore and cosine within rounding
of pure-vector RAG. **In short, the paper's central result transfers to an independent English
corpus and to current frontier models.**

---

## 7. Activity Summary

35+ commits over 8 June – 15 July 2026; ~2,900 lines of Python across 24 modules
in six packages (ingestion, graph, query, report, application, evaluation); 4
source documents → 8,911 chunks; 770 single-chunk Q&A pairs plus a 50-pair
relational multi-hop subset generated, scored under a 3-way comparison (no-RAG /
RAG / RAG+graph) across 3 LLMs and 2 providers; Part 3 report generator built with
a fixed ISO 14067 template, `.md`/`.docx` export, and per-stage pie charts; a
hybrid GraphRAG knowledge graph (~18,300 nodes / ~36,000 edges) extracted and
fused into retrieval.

---

## 8. Status and Planned Next Phase

**Part 1 is functional and validated:** a user can ask an LCA question and
receive a source-grounded, cited answer, with quality quantitatively shown to
beat the baseline and meet the target.

**Part 3 is functional:** a user can upload an LCA study (PDF) and receive a
fixed-template Product Carbon Footprint report, grounded in the study, with any
missing field flagged rather than invented, downloadable as Markdown or Word.

**Knowledge-graph extension is functional and evaluated:** a hybrid GraphRAG layer
augments retrieval with an LCA concept graph, fully gated behind `USE_GRAPH` so it
never regresses the validated baseline. A 3-way evaluation (no-RAG / RAG /
RAG+graph), including a purpose-built relational multi-hop QA subset, shows the
graph's benefit is directionally positive on multi-hop questions; sharpening that
signal (relevance-ranked facts, harder questions, larger n) is the next step.

**Next — evaluate Part 3.** With the report generator built, the remaining work
is its quantitative evaluation along the paper's reporting dimensions
(fill-completeness, fill-accuracy, key-data coverage, readability, relevance),
mirroring the RAG evaluation already done for Part 1. Candidate refinements
include an interactive gap-filling loop that flags missing inputs and
re-generates. *(The paper's Part 2 — Text2SQL inventory-database retrieval —
remains out of scope; the project advances from Part 1 to Part 3.)*

---

*All figures are drawn from the project's source code, version-control history,
and evaluation artifacts; the methodology follows Zhang et al. (2025), J. Cleaner
Production 529, 146776.*
