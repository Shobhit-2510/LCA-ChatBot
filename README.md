---
title: Chat-LCA
emoji: 🤖
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

![Banner](./assets/banner.svg)

# LCA ChatBot

`Python 3.11` · `Streamlit` · `ChromaDB` · `NetworkX` · `LangChain` · `Anthropic Claude & OpenAI` · `ISO 14067 DOCX` · `Educational Use`

A **Hybrid Vector-Graph Retrieval-Augmented Generation (RAG)** assistant and **ISO 14067 Carbon Footprint Report Generator** for Life Cycle Assessment (LCA), grounded in four authoritative LCA textbooks and standards.

---

## Overview & Key Engineering Highlights

- **4-Textbook Authoritative Corpus**: Ingests PDFs from Hauschild et al. (*LCA: Theory and Practice*), European Commission JRC (*ILCD Handbook*, 2010), Guinée et al. (*Handbook on LCA*), and Finkbeiner et al. (*ISO 14040 & 14044*), chunked at `1000` chars (`200` overlap) using `PyMuPDF` and `pdfplumber`.
- **Hybrid Vector + Knowledge Graph Retrieval**: Combines `ChromaDB` Maximum Marginal Relevance (`mmr`, `k=10`, `lambda=0.5`) over `BAAI/bge-large-en-v1.5` embeddings with a `NetworkX` 1-hop Knowledge Graph extracted via `claude-haiku-4-5-20251001` (cosine entity-merge threshold `0.92`, link threshold `0.55`, max `30` facts).
- **Multi-Provider LLM & Citation Grounding**: Supports swappable `OpenAI` (`gpt-5.4`) and `Anthropic` (`claude-opus-4-8`, `claude-sonnet-4-6`) models via `langchain-openai` and `langchain-anthropic` with page-level textbook citations.
- **ISO 14067 Carbon Footprint Report Generator**: `phase_c_report` structures goal & scope, LCI, LCIA, and interpretation sections from user-provided data and exports formatted **Markdown** and **DOCX** (`python-docx`) reports.
- **Automated Evaluation Suite**: Benchmarked across `n=770` synthetic Q&A pairs (`data/processed/eval_results.json`) using `bert-score`, `rouge-score`, and cosine similarity against a No-RAG baseline.

---

## Architecture & Pipeline

```mermaid
flowchart LR
    subgraph Ingestion ["Phase A: Ingestion & Graph"]
        PDF["4 LCA Textbook PDFs"] --> Parse["PyMuPDF & pdfplumber<br/>(Chunk 1000 / Overlap 200)"]
        Parse --> Embed["BAAI/bge-large-en-v1.5"]
        Embed --> Chroma[("ChromaDB<br/>Vector Store")]
        Parse --> KGExtract["Claude Haiku 4.5<br/>Entity & Relation Extraction"]
        KGExtract --> NX[("NetworkX<br/>Knowledge Graph")]
    end

    subgraph Query ["Phase B: Hybrid Query"]
        User["User Query<br/>(Streamlit UI)"] --> Vec["MMR Vector Search<br/>(k=10, lambda=0.5)"]
        User --> GraphQ["1-Hop Graph Traversal<br/>(Max 5 Entities / 30 Facts)"]
        Chroma --> Vec
        NX --> GraphQ
        Vec --> Context["Merged Context + Citations"]
        GraphQ --> Context
        Context --> LLM["ChatOpenAI / ChatAnthropic<br/>(gpt-5.4 / Claude 4.6 / 4.8)"]
        LLM --> Answer["Grounded Answer + Sources"]
    end

    subgraph Report ["Phase C: ISO 14067 Report"]
        User --> RepPipe["Report Pipeline<br/>(Top-K=6, 4096 Tokens)"]
        Chroma --> RepPipe
        RepPipe --> Export["Markdown & DOCX Export<br/>(python-docx)"]
    end
```

---

## Repository Structure

| Module / File | Responsibility |
| :--- | :--- |
| `app/streamlit_app.py` | Streamlit web UI entry point (Chat Q&A + ISO 14067 Report Generator) |
| `phase_a_ingestion/` | PDF parsing (`PyMuPDF`, `pdfplumber`), chunking, and `ChromaDB` indexing |
| `phase_a2_graph/` | Knowledge Graph extraction (`claude-haiku-4-5-20251001`) and `NetworkX` entity merging |
| `phase_b_query/` | `rag_pipeline.py`, `retriever.py`, `graph_store.py`, `llm.py`, and `prompt.py` |
| `phase_c_report/` | `report_pipeline.py`, `template.py`, `tables.py`, `prompt.py`, and `docx_export.py` |
| `evaluation/` | Q&A generation (`claude-sonnet-4-6`), BERTScore / ROUGE-L / Cosine evaluation scripts |
| `config.py` | Central configuration for books, embeddings, ChromaDB, LLMs, and graph thresholds |
| `Dockerfile` | `python:3.11-slim` container exposing Streamlit on port `7860` |

---

## Verified Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend / UI** | `Streamlit` |
| **Orchestration** | `LangChain`, `langchain-community`, `langchain-text-splitters` |
| **Embeddings** | `BAAI/bge-large-en-v1.5` (`sentence-transformers`, `langchain-huggingface`) |
| **Vector Database** | `ChromaDB` (`chromadb`, `langchain-chroma`) |
| **Knowledge Graph** | `NetworkX` (file-backed graph store in `graph/`) |
| **LLMs** | `OpenAI` (`gpt-5.4` via `langchain-openai`), `Anthropic` (`claude-opus-4-8`, `claude-sonnet-4-6`, `claude-haiku-4-5-20251001` via `langchain-anthropic`) |
| **PDF & Document Processing** | `PyMuPDF` (`fitz`), `pdfplumber`, `python-docx` |
| **Evaluation & Visualization** | `bert-score`, `rouge-score`, `scikit-learn`, `matplotlib` |
| **Runtime & Packaging** | `Python 3.11`, `Docker`, `python-dotenv`, `tqdm` |

---

## Evaluation Results

Benchmarked on `n=770` Q&A pairs across all 4 textbooks (`data/processed/eval_results.json`), comparing **RAG** and **RAG+Graph** against an ungrounded **No-RAG** baseline:

| Model | Provider | Metric | RAG | RAG+Graph | No-RAG |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `claude-sonnet-4-6` | Anthropic | BERTScore (R) | **0.921** | 0.918 | 0.880 |
| `claude-sonnet-4-6` | Anthropic | Cosine Similarity | **0.745** | 0.739 | 0.689 |
| `claude-sonnet-4-6` | Anthropic | ROUGE-L | 0.760 | **0.785** | 0.528 |
| `gpt-5.4` | OpenAI | BERTScore (R) | **0.926** | 0.924 | 0.886 |
| `gpt-5.4` | OpenAI | Cosine Similarity | **0.763** | 0.755 | 0.706 |
| `gpt-5.4` | OpenAI | ROUGE-L | 0.690 | **0.723** | 0.492 |

---

## Local Setup & Run Commands

### 1. Install Dependencies

```bash
git clone https://github.com/Shobhit-2510/LCA-ChatBot
cd LCA-ChatBot
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create a `.env` file in the project root with your API keys:

```env
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
```

### 3. Run the Streamlit App

```bash
streamlit run app/streamlit_app.py
```

### 4. Run with Docker

```bash
docker build -t lca-chatbot .
docker run -p 7860:7860 --env-file .env lca-chatbot
```

---

## License

This project uses copyrighted LCA textbook material for educational purposes. Refer to the respective textbook usage terms.
