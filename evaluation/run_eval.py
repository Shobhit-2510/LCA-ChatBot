"""Evaluation runner — grade three conditions: no-RAG vs RAG vs RAG+graph.

For each QA pair, get three answers from the SAME model so the comparison
isolates each effect:
  * no-RAG   — the model alone, no context (baseline)
  * RAG      — vector retrieval only, knowledge graph OFF
  * RAG+graph — hybrid GraphRAG: vector retrieval PLUS graph relationship facts
then score all three against the reference with BERTScore / cosine / ROUGE-L.
Reproduces the paper's headline claim (RAG beats no-RAG, BERTScore >= 0.80) and
measures the graph's incremental contribution on top of pure RAG.

That means up to 3 LLM calls per pair; with a 45 req/min limiter a 240-pair run
takes ~15 min, so answering is rate-limited AND checkpointed — each pair's
answers are appended to eval_predictions.jsonl as they finish, and re-running
resumes from where it left off. Records cached before the graph existed hold
baseline+rag; re-running generates only the missing rag_graph answer for them.

Usage:
    python -m evaluation.run_eval --limit 240                       # all books
    python -m evaluation.run_eval --books ilcd                      # one book
    python -m evaluation.run_eval --books finkbeiner --model gpt-5.4

There are exactly two output files, shared across every book/model run — each
record is tagged INSIDE the file with its book + model + provider, so nothing
collides and re-running resumes by (model, question):

    data/processed/eval_predictions.jsonl   (one line per answered pair)
    data/processed/eval_results.json        (one row per model+book-filter run)
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from collections import deque
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import config
from phase_b_query.llm import get_llm, infer_provider
from phase_b_query.rag_pipeline import answer, _text
from evaluation import metrics

QA_IN = config.DATA_PROCESSED / "qa_pairs.jsonl"
PREDS_OUT = config.DATA_PROCESSED / "eval_predictions.jsonl"  # one shared file
RESULTS_OUT = config.DATA_PROCESSED / "eval_results.json"  # one shared file (list of rows)

MAX_WORKERS = 6  # Number of parallel workers for answering
RATE_PER_MIN = 45  # Requests per minute limit (org cap is 50 for Opus)

# System message for no-RAG baseline (Claude answering from its own knowledge)
_BASELINE_SYSTEM = (
    "You are an LCA expert assistant. Answer the question concisely from your "
    "own knowledge."
)


class RateLimiter:
    """Thread-safe sliding-window rate limiter (requests per minute)."""

    def __init__(self, rate_per_min: int):
        self.rate = rate_per_min
        self.calls: deque[float] = deque()  # Timestamps of recent calls
        self.lock = threading.Lock()

    def acquire(self) -> None:
        """Block until we're under the rate limit, then record a call."""
        while True:
            with self.lock:
                now = time.monotonic()
                # Remove timestamps older than 60 seconds
                while self.calls and now - self.calls[0] >= 60:
                    self.calls.popleft()
                # If we're under the limit, record this call and return
                if len(self.calls) < self.rate:
                    self.calls.append(now)
                    return
                # Otherwise, calculate how long to wait
                wait = 60 - (now - self.calls[0])
            time.sleep(max(wait, 0.05))  # Sleep then retry


_limiter = RateLimiter(RATE_PER_MIN)  # Shared rate limiter for all threads


def baseline_answer(question: str) -> str:
    """Answer without retrieval (no-RAG baseline for comparison)."""
    _limiter.acquire()  # Wait for rate limit slot
    resp = get_llm().invoke([("system", _BASELINE_SYSTEM), ("human", question)])
    return _text(resp.content)


def rag_answer(question: str) -> str:
    """Answer with pure vector RAG — retrieval only, knowledge graph OFF."""
    _limiter.acquire()  # Wait for rate limit slot
    return answer(question, use_graph=False)["answer"]  # Vector RAG, no graph


def rag_graph_answer(question: str) -> str:
    """Answer with hybrid GraphRAG — vector retrieval PLUS the knowledge graph."""
    _limiter.acquire()  # Wait for rate limit slot
    return answer(question, use_graph=True)["answer"]  # Vector RAG + graph facts


_CONDITIONS = ("baseline", "rag", "rag_graph")  # no-RAG, vector RAG, RAG+graph


def _complete(rec: dict) -> bool:
    """True if a cached record has an answer for all three conditions."""
    return all(rec.get(k) for k in _CONDITIONS)


def _load_checkpoint(model: str) -> dict[str, dict]:
    """Predictions already made by `model`, keyed by question (for resume)."""
    if not PREDS_OUT.exists():
        return {}
    done = {}
    for line in open(PREDS_OUT, encoding="utf-8"):
        rec = json.loads(line)
        if rec.get("model") == model:  # Only this model's answers
            done[rec["question"]] = rec  # Key by question, not position
    return done


def _save_results(row: dict) -> None:
    """Upsert one result row into the shared list, replacing same model+books."""
    rows = []
    if RESULTS_OUT.exists():
        try:
            loaded = json.loads(RESULTS_OUT.read_text(encoding="utf-8"))
            rows = loaded if isinstance(loaded, list) else []
        except json.JSONDecodeError:
            rows = []
    key = (row["model"], tuple(row["books"]))  # One row per model + book-filter
    rows = [r for r in rows if (r.get("model"), tuple(r.get("books", []))) != key]
    rows.append(row)
    RESULTS_OUT.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def _expected_book_counts() -> dict[str, int]:
    """How many QA pairs each book has (the coverage a merge must fully match)."""
    counts: dict[str, int] = {}
    for line in open(QA_IN, encoding="utf-8"):
        b = json.loads(line).get("book")
        if b:
            counts[b] = counts.get(b, 0) + 1
    return counts


def merge_all(only_model: str | None = None) -> list[dict]:
    """Re-score a model's cached predictions across ALL books (no LLM calls).

    Reads eval_predictions.jsonl, groups by model, and upserts one merged row per
    model whose `books` lists every evaluated book by name. A merge is only
    allowed when the model has FULLY evaluated every book that has QA pairs;
    otherwise it raises, naming the books still missing or partially answered.
    Pass only_model to merge one model; omit to merge every fully-covered model.
    """
    if not PREDS_OUT.exists():
        raise SystemExit(f"No predictions yet — run an evaluation first ({PREDS_OUT}).")

    expected = _expected_book_counts()  # book -> required pair count
    all_books = sorted(expected)

    by_model: dict[str, list[dict]] = {}
    for line in open(PREDS_OUT, encoding="utf-8"):
        rec = json.loads(line)
        if only_model and rec.get("model") != only_model:
            continue
        by_model.setdefault(rec["model"], []).append(rec)

    if not by_model:
        raise SystemExit(f"No cached predictions for model {only_model!r}.")

    def _missing_books(recs: list[dict]) -> list[str]:
        """Book ids this model hasn't fully evaluated yet (missing or partial)."""
        have: dict[str, int] = {}
        for r in recs:
            have[r.get("book")] = have.get(r.get("book"), 0) + 1
        return [b for b, need in sorted(expected.items()) if have.get(b, 0) < need]

    out = []
    skipped = []
    for model, recs in by_model.items():
        missing = _missing_books(recs)
        if missing:
            have = {b: sum(1 for r in recs if r.get("book") == b) for b in missing}
            detail = ", ".join(f"{b} ({have[b]}/{expected[b]})" for b in missing)
            msg = f"{model}: not fully evaluated — missing {detail}"
            if only_model:  # Explicit target must be complete — hard error
                raise SystemExit(
                    f"Cannot merge — {msg}.\n"
                    f"Evaluate the remaining book(s) first, e.g.\n"
                    f"  python -m evaluation.run_eval --model {model} --books {' '.join(missing)}"
                )
            skipped.append(msg)  # Bulk mode — skip incomplete models
            continue

        print(f"\nMerging {model}: {len(recs)} predictions across {all_books}")
        references = [r["reference"] for r in recs]
        row = {
            "model": model,
            "provider": recs[0].get("provider"),
            "books": all_books,  # Every book by name (full coverage guaranteed)
            "n": len(recs),
            "no_rag": metrics.evaluate([r["baseline"] for r in recs], references),
            "rag": metrics.evaluate([r["rag"] for r in recs], references),
            "target_bertscore": config.BERTSCORE_TARGET,
        }
        # Only score the graph condition if every cached record carries it
        # (records from pre-graph runs won't, and shouldn't be scored as blanks).
        if all(r.get("rag_graph") for r in recs):
            row["rag_graph"] = metrics.evaluate([r["rag_graph"] for r in recs], references)
        _print_table(row)
        _save_results(row)
        out.append(row)

    for s in skipped:  # Tell the user which models were not merged and why
        print(f"  skipped {s}")
    if not out:
        raise SystemExit(
            f"No model has fully evaluated all books {all_books} — nothing to merge."
        )
    print(f"\nSaved {len(out)} merged row(s) -> {RESULTS_OUT}")
    return out


def run(
    limit: int,
    books: set[str] | None = None,
    sample: int | None = None,
    seed: int = 42,
    qa_file: str | None = None,
) -> dict:
    """Evaluate RAG vs baseline on QA pairs: answer both, score both, show results.

    books: if given, only score pairs whose `book` id is in this set (see
    config.BOOKS). All runs share one predictions file and one results file;
    records are tagged by model/book so they never collide.

    sample: if given, randomly draw this many pairs (after the `books` filter)
    instead of taking the first `limit`. Reproducible via `seed`. A sampled run
    is print-only — it does NOT upsert eval_results.json, because a random subset
    would share the (model, books) key of the real full-coverage row and silently
    overwrite it. New answers are still checkpointed to eval_predictions.jsonl.

    qa_file: read pairs from this JSONL instead of the default qa_pairs.jsonl
    (e.g. the multi-hop subset from generate_multihop_qa). Like sampling, these
    runs are print-only — an ad-hoc set shouldn't overwrite the canonical rows —
    but their answers are still cached in eval_predictions.jsonl by (model,
    question), so re-runs are free.
    """
    qa_path = Path(qa_file) if qa_file else QA_IN
    if not qa_path.exists():
        hint = "" if qa_file else " — run evaluation.generate_qa first"
        raise SystemExit(f"Missing QA file {qa_path}{hint}")

    pairs = [json.loads(l) for l in open(qa_path, encoding="utf-8")]  # Load all QA pairs
    if books:  # Keep only pairs tagged with one of the requested book ids
        pairs = [p for p in pairs if p.get("book") in books]
        if not pairs:
            raise SystemExit(
                f"No QA pairs tagged with {sorted(books)} in {QA_IN}. "
                f"Generate them first: python -m evaluation.generate_qa "
                f"--books {' '.join(sorted(books))}"
            )
        print(f"Filtered to {len(pairs)} pairs for book(s) {sorted(books)}")

    if qa_file:  # Ad-hoc QA file (e.g. multi-hop subset) — score it all, print-only
        print(f"Loaded {len(pairs)} pairs from {qa_path.name} — "
              f"print-only, eval_results.json untouched")
    elif sample is not None:  # Random sample (reproducible) instead of first-N
        total = len(pairs)
        n = min(sample, total)
        pairs = random.Random(seed).sample(pairs, n)
        print(f"Randomly sampled {n} of {total} pairs (seed={seed}) — "
              f"print-only, eval_results.json untouched")
    else:
        pairs = pairs[:limit]  # Apply limit after filtering

    model = config.LLM_MODEL
    done = _load_checkpoint(model)  # This model's cached answers, keyed by question
    # A pair is "done" only when all THREE conditions are present. Records cached
    # before the 3-way change hold baseline+rag but no rag_graph, so they are
    # re-queued and only the missing rag_graph answer is generated (see below).
    todo = [qa for qa in pairs if not _complete(done.get(qa["question"], {}))]
    print(
        f"Evaluating {len(pairs)} QA pairs (no-RAG vs RAG vs RAG+graph) — "
        f"{len(pairs) - len(todo)} cached, {len(todo)} to answer, {MAX_WORKERS}-way / {RATE_PER_MIN} rpm"
    )

    if todo:
        # Warm up singletons on main thread so workers don't race to initialize
        from phase_b_query.retriever import get_retriever
        from phase_b_query import graph_store

        get_retriever().invoke("warmup")  # Initialize Chroma client and embeddings
        get_llm()  # Initialize LLM
        graph_store.graph_context("warmup", use_graph=True)  # Load graph once, not per-thread

        def answer_one(qa) -> dict:
            """Answer one QA pair under all three conditions (tagged in-record).

            Reuses any answer already cached for this pair (e.g. baseline+rag from
            a pre-graph run) and only generates the missing condition(s), so a
            2/3-cached pair costs just one new LLM call (the RAG+graph answer).
            """
            q = qa["question"]
            prev = done.get(q, {})
            return {
                "model": config.LLM_MODEL,  # Which generator produced the answers
                "provider": config.LLM_PROVIDER,
                "book": qa.get("book"),  # Which book this pair came from
                "question": q,  # Stable key across runs
                "reference": qa["reference"],
                "baseline": prev.get("baseline") or baseline_answer(q),  # no-RAG
                "rag": prev.get("rag") or rag_answer(q),  # vector RAG, graph off
                "rag_graph": prev.get("rag_graph") or rag_graph_answer(q),  # RAG + graph
            }

        # Answer all pairs in parallel, appending to the shared file as we go
        with open(PREDS_OUT, "a", encoding="utf-8") as ckpt:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                futures = [pool.submit(answer_one, qa) for qa in todo]
                for n, fut in enumerate(as_completed(futures), start=1):
                    rec = fut.result()
                    ckpt.write(json.dumps(rec) + "\n")
                    ckpt.flush()  # Persist after each answer (resumable)
                    done[rec["question"]] = rec
                    if n % 10 == 0 or n == len(todo):
                        print(f"  answered {n}/{len(todo)} (total cached {len(done)})")

    # Gather this run's predictions (in pair order) and score them
    ordered = [done[qa["question"]] for qa in pairs if qa["question"] in done]
    references = [r["reference"] for r in ordered]  # Ground truth answers
    base_preds = [r["baseline"] for r in ordered]  # no-RAG (baseline) answers
    rag_preds = [r["rag"] for r in ordered]  # vector RAG answers (graph off)
    rag_graph_preds = [r["rag_graph"] for r in ordered]  # RAG + knowledge graph

    print(f"\nScoring {len(ordered)} pairs × 3 conditions "
          f"(first BERTScore call downloads roberta-large) ...")
    # Score all three conditions with all three metrics.
    # Label the row with the actual books scored (names, not "all")
    scored_books = sorted({r.get("book") for r in ordered if r.get("book")})
    results = {
        "model": config.LLM_MODEL,  # Which generator these scores grade
        "provider": config.LLM_PROVIDER,
        "books": sorted(books) if books else scored_books,  # Book names in this run
        "n": len(ordered),
        "no_rag": metrics.evaluate(base_preds, references),  # Baseline scores
        "rag": metrics.evaluate(rag_preds, references),  # Vector RAG scores
        "rag_graph": metrics.evaluate(rag_graph_preds, references),  # RAG+graph scores
        "target_bertscore": config.BERTSCORE_TARGET,
    }

    _print_table(results)  # Display results
    if sample is not None or qa_file is not None:  # Print-only (see run() docstring)
        why = "sampled run" if sample is not None else f"ad-hoc file {qa_path.name}"
        print(f"\n({why} — eval_results.json not written; "
              "it would overwrite the full-coverage row for this model)")
    else:
        _save_results(results)  # Upsert into the shared results list
        print(f"\nSaved -> {RESULTS_OUT}  (model={results['model']}, books={results['books']})")
    return results


def _print_table(r: dict) -> None:
    """Print the 3-way metrics table: no-RAG vs RAG vs RAG+graph.

    Tolerant of rows without a rag_graph block (e.g. legacy merged rows): the
    RAG+KG column and its gap are simply omitted for those.
    """
    has_kg = "rag_graph" in r
    header = f"\n{'metric':<18}{'no-RAG':>10}{'RAG':>10}"
    if has_kg:
        header += f"{'RAG+KG':>10}{'KG-RAG':>10}"  # last col = graph's gain over pure RAG
    print(header)
    print("-" * (len(header) - 1))
    for k in ("bertscore_recall", "cosine", "rouge_l"):
        line = f"{k:<18}{r['no_rag'][k]:>10.3f}{r['rag'][k]:>10.3f}"
        if has_kg:
            line += f"{r['rag_graph'][k]:>10.3f}{r['rag_graph'][k] - r['rag'][k]:>+10.3f}"
        print(line)
    # BERTScore target pass/fail for each grounded condition
    tgt = r["target_bertscore"]
    conds = [("RAG", "rag")] + ([("RAG+KG", "rag_graph")] if has_kg else [])
    marks = "   ".join(
        f"{label} {'PASS' if r[key]['bertscore_recall'] >= tgt else 'below'}"
        for label, key in conds
    )
    print(f"\nBERTScore target {tgt}: {marks}  (n={r['n']})")


def main() -> None:
    """CLI entry point for evaluation runner."""
    ap = argparse.ArgumentParser(description="Run RAG vs no-RAG evaluation")
    ap.add_argument("--limit", type=int, default=240, help="QA pairs to score (first N)")
    ap.add_argument(
        "--sample",
        type=int,
        metavar="N",
        help=(
            "randomly sample N pairs (after the --books filter) instead of the "
            "first --limit. Reproducible via --seed. Print-only: does not write "
            "eval_results.json (a subset would overwrite the full-coverage row). "
            "Example: --sample 50 scores a random 50 of the 770 pairs."
        ),
    )
    ap.add_argument(
        "--seed", type=int, default=42, help="random seed for --sample (default 42)"
    )
    ap.add_argument(
        "--qa-file",
        metavar="PATH",
        help=(
            "score pairs from this JSONL instead of the default qa_pairs.jsonl "
            "(e.g. data/processed/qa_multihop.jsonl from generate_multihop_qa). "
            "Print-only; --books is ignored. Answers are still cached by "
            "(model, question) so re-runs are free."
        ),
    )
    ap.add_argument(
        "--books",
        nargs="+",
        metavar="BOOK_ID",
        help=(
            "only score pairs tagged with these book ids (see config.BOOKS, e.g. "
            "ilcd guinee). Results are tagged by book inside the shared files. "
            "Omit to score pairs from all books."
        ),
    )
    ap.add_argument(
        "--model",
        metavar="MODEL_ID",
        help=(
            "generator to evaluate (e.g. gpt-4o, claude-opus-4-8); overrides "
            "config.LLM_MODEL for this run. Provider is inferred from the id "
            "(gpt*/o* -> openai, claude* -> anthropic) unless --provider is given."
        ),
    )
    ap.add_argument(
        "--provider",
        choices=["anthropic", "openai"],
        help="override the provider (only needed if it can't be inferred from --model)",
    )
    ap.add_argument(
        "--merge",
        action="store_true",
        help=(
            "don't answer anything — re-score cached predictions across ALL books "
            "and write one merged row (books=['all']) per model. With --model, "
            "merge only that model; otherwise merge every model present."
        ),
    )
    args = ap.parse_args()

    # Merge mode: aggregate existing predictions, no answering, then exit.
    if args.merge:
        merge_all(args.model)
        return

    # Override the active generator for this run, BEFORE any LLM is built.
    if args.model:
        config.LLM_MODEL = args.model
        config.LLM_PROVIDER = args.provider or infer_provider(args.model)
    elif args.provider:
        config.LLM_PROVIDER = args.provider
    print(f"Evaluating generator: {config.LLM_PROVIDER} / {config.LLM_MODEL}")

    # Validate book ids against the registry so typos fail loudly. A custom
    # --qa-file carries its own (possibly non-registry) book tags, so the filter
    # is skipped for it.
    known = {b["book"] for b in config.BOOKS}
    books = set(args.books) if args.books else None
    if args.qa_file:
        books = None
    elif books and (unknown := books - known):
        raise SystemExit(f"Unknown book id(s): {sorted(unknown)}. Known: {sorted(known)}")

    run(args.limit, books, sample=args.sample, seed=args.seed, qa_file=args.qa_file)


if __name__ == "__main__":
    main()
