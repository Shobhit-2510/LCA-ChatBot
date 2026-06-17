"""Scoring metrics (Evaluation Part 2).

Three metrics from the plan, comparing a model answer to its reference.
Following the paper, BERTScore and ROUGE-L use the RECALL value (not F1):
  * BERTScore  — semantic match via a neural model, recall (Eq. 4); target >= 0.80
  * Cosine     — embed both answers, measure the angle (Eq. 3); sanity check
  * ROUGE-L    — recall via longest common subsequence, R_LCS = LCS/u (Eq. 7)

Each function takes parallel lists (predictions, references) and returns the
mean score; evaluate() runs all three at once.

Note: the first BERTScore call downloads roberta-large (~1.4 GB).
"""

from __future__ import annotations

import numpy as np

# Sentinel for empty answers (works around bert-score bug in transformers 5.x)
_EMPTY = "[no answer]"


def _safe(texts: list[str]) -> list[str]:
    """
    Replace empty strings with placeholder to avoid bert-score crash.

    _EMPTY = "[no answer]"

    texts = [
        "Carbon footprint is the total greenhouse gas emissions.",  # normal
        "",                                                          # empty string
        "   ",                                                       # only spaces
        "LCA stands for Life Cycle Assessment.",                     # normal
        None,            # (if a None ever sneaks in)
    ]

    _safe(texts)

    Result:
    [
        "Carbon footprint is the total greenhouse gas emissions.",  # kept as-is
        "[no answer]",                                              # "" → placeholder
        "[no answer]",                                              # "   " → placeholder
        "LCA stands for Life Cycle Assessment.",                   # kept as-is
        "[no answer]",                                              # None → placeholder
    ]
    """
    return [t if t and t.strip() else _EMPTY for t in texts]


def bertscore_recall(predictions: list[str], references: list[str]) -> float:
    """Mean BERTScore recall (paper Eq. 4 — the metric the paper reports)."""
    from bert_score import score

    r, _, _ = score(_safe(predictions), _safe(references), lang="en")  # Recall, precision, F1
    return float(r.mean())  # Paper uses the recall value of BERTScore


def cosine_sim(predictions: list[str], references: list[str]) -> float:
    """Mean cosine similarity using BGE embeddings."""
    from phase_a_ingestion.embed import get_embeddings

    emb = get_embeddings()  # Get BGE embedding model
    p = np.array(emb.embed_documents(_safe(predictions)))  # Embed predictions
    r = np.array(emb.embed_documents(_safe(references)))  # Embed references
    # Compute cosine similarity (dot product of L2-normalized vectors)
    sims = np.sum(p * r, axis=1) / (
        np.linalg.norm(p, axis=1) * np.linalg.norm(r, axis=1)
    )
    return float(sims.mean())  # Return mean cosine similarity


def rouge_l(predictions: list[str], references: list[str]) -> float:
    """Mean ROUGE-L recall (paper Eq. 7 — R_LCS = LCS(S,T)/u)."""
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)  # Create ROUGE scorer
    scores = [
        scorer.score(ref, pred)["rougeL"].recall  # Recall per pair (LCS / reference length)
        for pred, ref in zip(predictions, references)
    ]
    return float(np.mean(scores)) if scores else 0.0  # Return mean


def evaluate(predictions: list[str], references: list[str]) -> dict:
    """Compute all three metrics: BERTScore recall, cosine, and ROUGE-L recall."""
    return {
        "bertscore_recall": bertscore_recall(predictions, references),  # Semantic recall
        "cosine": cosine_sim(predictions, references),  # Embedding cosine distance
        "rouge_l": rouge_l(predictions, references),  # Word-overlap recall (LCS)
    }
