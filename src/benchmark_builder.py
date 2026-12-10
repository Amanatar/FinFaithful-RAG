"""
FinFaithful-RAG: Benchmark Builder & Ground-Truth Evaluation Suite (Phase 3 / Modular Entrypoint)

Thin backwards-compatible facade delegating dataset definitions and zero-ML validation
to `src/benchmarks/`. Heavy neural models (SentenceTransformer / OpenAI client) load lazily
only when calling legacy retrieval or LLM generation helpers.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

load_dotenv()

try:
    from benchmarks import (
        BENCHMARK_120_DATA,
        BENCHMARK_DIR,
        DATA_DIR,
        DEFAULT_COMPANIES,
        OUTPUT_DIR,
        QUESTION_TEMPLATES,
        REPO_ROOT,
        SEC_INDEX_DIR,
        build_sec_10k_benchmark_120,
        validate_sec_10k_benchmark_120,
    )
except ImportError:  # pragma: no cover
    from .benchmarks import (
        BENCHMARK_120_DATA,
        BENCHMARK_DIR,
        DATA_DIR,
        DEFAULT_COMPANIES,
        OUTPUT_DIR,
        QUESTION_TEMPLATES,
        REPO_ROOT,
        SEC_INDEX_DIR,
        build_sec_10k_benchmark_120,
        validate_sec_10k_benchmark_120,
    )

_CLIENT = None
_EMBED_MODEL = None


def get_client():
    """Lazy OpenAI/NVIDIA client initializer for legacy ask_rag / judge_answer."""
    global _CLIENT
    if _CLIENT is None:
        from openai import OpenAI

        _CLIENT = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=os.getenv("NVIDIA_API_KEY") or "nvapi-placeholder-mock",
        )
    return _CLIENT


def get_embed_model():
    """Lazy SentenceTransformer loader so importing benchmarks adds zero overhead."""
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        from sentence_transformers import SentenceTransformer

        _EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBED_MODEL


def load_index(ticker: str):
    import faiss

    index_path = OUTPUT_DIR / f"{ticker}_faiss.index"
    meta_path = OUTPUT_DIR / f"{ticker}_meta.pkl"
    if not index_path.exists() or not meta_path.exists():
        return None, None
    index = faiss.read_index(str(index_path))
    with open(meta_path, "rb") as f:
        meta_data = pickle.load(f)
    return index, meta_data


def retrieve(ticker: str, query: str, k: int = 4):
    index, meta_data = load_index(ticker)
    if index is None:
        return []
    q_vec = get_embed_model().encode([query]).astype("float32")
    distances, indices = index.search(q_vec, k)
    results = []
    for i, idx in enumerate(indices[0]):
        if idx < 0 or idx >= len(meta_data["chunks"]):
            continue
        results.append(
            {
                "text": meta_data["chunks"][idx],
                "src": meta_data["meta"][idx]["source"],
                "score": float(distances[0][i]),
            }
        )
    return results


def ask_rag(ticker: str, query: str):
    ctx = retrieve(ticker, query)
    if not ctx:
        return f"[INSUFFICIENT_FILING_EVIDENCE] No index found for {ticker}.", []

    context_str = "\n\n".join([f"Source: {c['src']}\n{c['text']}" for c in ctx])
    prompt = (
        f"You are a strict financial auditor AI analyzing SEC filings for {ticker}.\n"
        "Rules:\n"
        "1. Answer ONLY using the provided context.\n"
        "2. If the answer is not present, say exactly: "
        '"[INSUFFICIENT_FILING_EVIDENCE] Information not found in the provided filings."\n'
        "3. Do not invent numbers or hallucinate.\n"
        "4. Cite the source file names in your answer.\n\n"
        f"Context:\n{context_str}\n\nQuestion: {query}\n\nAnswer:"
    )
    completion = get_client().chat.completions.create(
        model="meta/llama-3.1-70b-instruct",
        messages=[
            {"role": "system", "content": "You are a highly accurate financial AI assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        top_p=0.7,
        max_tokens=1024,
        stream=False,
    )
    return completion.choices[0].message.content, ctx


def judge_answer(question: str, answer: str, context: List[Dict[str, Any]]):
    context_str = "\n".join([c["text"] for c in context])
    judge_prompt = f"""You are an expert AI evaluator. Grade the AI's answer based on the context.

Context:
{context_str}

Question: {question}
AI Answer: {answer}

Score the answer from 1 to 5 on:
1. Faithfulness (Does it only use the context?)
2. Relevance (Does it answer the question?)

Respond ONLY with a JSON object like this:
{{"faithfulness_score": X, "relevance_score": Y, "reason": "brief reason"}}
"""
    try:
        completion = get_client().chat.completions.create(
            model="meta/llama-3.1-70b-instruct",
            messages=[{"role": "user", "content": judge_prompt}],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        return completion.choices[0].message.content
    except Exception:
        return '{"faithfulness_score": 0, "relevance_score": 0, "reason": "Judge failed"}'


def build_benchmark(companies: List[Tuple[str, str]], questions_per_company: int):
    from ticker_lookup import get_company_name

    benchmark = []
    question_id = 1
    categories = list(QUESTION_TEMPLATES.items())
    per_category = max(1, questions_per_company // len(categories))

    for ticker, sector in companies:
        company_name = get_company_name(ticker)
        for category, templates in categories:
            for template_index in range(per_category):
                question_template, expected_section = templates[template_index % len(templates)]
                benchmark.append(
                    {
                        "id": f"{ticker}_{question_id:03d}",
                        "ticker": ticker,
                        "company_name": company_name,
                        "sector": sector,
                        "question_type": category,
                        "question": question_template,
                        "answerable": category != "unanswerable",
                        "expected_source_section": expected_section,
                    }
                )
                question_id += 1
    return benchmark


def ensure_company_ready(ticker: str):
    from pipeline_manager import run_full_pipeline

    index, meta = load_index(ticker)
    if index is not None and meta is not None:
        return
    run_full_pipeline(ticker, progress_callback=lambda msg: print(f"[{ticker}] {msg}"))


def run_evaluation(benchmark: List[Dict[str, Any]], ensure_pipeline: bool = True):
    results = []
    for item in benchmark:
        ticker = item["ticker"]
        if ensure_pipeline:
            ensure_company_ready(ticker)

        print(f"\n[EVAL] {item['id']}: {item['question']}")
        start_time = time.time()
        answer, context = ask_rag(ticker, item["question"])
        latency = round(time.time() - start_time, 2)
        judge_result = judge_answer(item["question"], answer, context)
        results.append(
            {
                **item,
                "ai_answer": answer,
                "retrieved_sources": ", ".join([c["src"] for c in context]),
                "latency_seconds": latency,
                "judge_scores": judge_result,
            }
        )
    return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build and validate FinFaithful-RAG SEC 10-K Ground-Truth Benchmark."
    )
    parser.add_argument(
        "--build-120",
        action="store_true",
        default=True,
        help="Generate and validate data/eval/sec_10k_benchmark_120.jsonl (Default: True).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Run strict ground-truth verification pass on existing benchmark dataset.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=str(DATA_DIR / "sec_10k_benchmark_120.jsonl"),
        help="Target output path for benchmark JSONL.",
    )
    parser.add_argument("--questions-per-company", type=int, default=20)
    parser.add_argument("--companies", nargs="*", default=[t for t, _ in DEFAULT_COMPANIES])
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--skip-pipeline", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.build_120 or args.validate_only:
        out_path = Path(args.output_path)
        print("=" * 70)
        print("FinFaithful-RAG: 120-Question Ground-Truth Suite (Modular Benchmark)")
        print("=" * 70)

        is_valid, stats = validate_sec_10k_benchmark_120(BENCHMARK_120_DATA)
        print(f"* Total Benchmark Items   : {stats['total']}")
        print(f"* Verified Valid Records  : {stats['passed']}")
        print(f"* Validation Failures     : {stats['failed']}")
        print(f"* SEC Corpus Chunks       : {stats['index_chunks_count']}")
        print(f"* Category Breakdown      : {stats['category_counts']}")
        print(f"* Primary Tickers         : {stats['primary_ticker_counts']}")

        if not is_valid:
            print("\n[FAIL] VALIDATION ERRORS DETECTED:")
            for err in stats["errors"]:
                print(f"  - {err}")
            sys.exit(1)

        print("\n[OK] STRICT GROUND-TRUTH VERIFICATION: PASSED (120/120)")
        if not args.validate_only:
            written_path = build_sec_10k_benchmark_120(out_path, validate=False)
            print(f"[SAVED] Benchmark written to {written_path}")

    if args.evaluate:
        companies = [(t, next((s for tk, s in DEFAULT_COMPANIES if tk == t), "General")) for t in args.companies]
        benchmark = build_benchmark(companies, args.questions_per_company)
        results = run_evaluation(benchmark, ensure_pipeline=not args.skip_pipeline)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        results_path = OUTPUT_DIR / "benchmark_results.csv"
        with open(results_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"Saved legacy evaluation results to {results_path}")


if __name__ == "__main__":
    main()
