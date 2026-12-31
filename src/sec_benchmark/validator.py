"""Ground-Truth Schema & Index Consistency Validator for FinFaithful-RAG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .benchmark_data_120 import BENCHMARK_120_DATA

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "eval"
BENCHMARK_DIR = REPO_ROOT / "data" / "benchmark"
OUTPUT_DIR = REPO_ROOT / "outputs"
SEC_INDEX_DIR = REPO_ROOT / "artifacts" / "sec_index"


def validate_sec_10k_benchmark_120(
    benchmark_data: Optional[List[Dict[str, Any]]] = None,
    index_path: Optional[Path] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Performs a strict ground-truth verification pass on the 120-question benchmark.
    Checks schema completeness, existence of all gold_chunk_ids in the index,
    and presence of key_numbers as substrings in the text of gold_chunk_ids.
    """
    if benchmark_data is None:
        benchmark_data = BENCHMARK_120_DATA
    if index_path is None:
        index_path = SEC_INDEX_DIR / "chunks_metadata.parquet"

    if not index_path.exists():
        raise FileNotFoundError(f"SEC index file not found at {index_path}")

    df_meta = pd.read_parquet(index_path)
    chunk_map = {r["global_chunk_id"]: r["text"] for _, r in df_meta.iterrows()}

    required_fields = [
        "question_id", "category", "tickers", "primary_ticker", "fiscal_year",
        "item_section", "question", "ground_truth_answer", "key_numbers",
        "unit", "gold_chunk_ids", "must_abstain", "abstention_reason",
    ]

    passed = 0
    failed = 0
    errors = []
    category_counts: Dict[str, int] = {}
    primary_ticker_counts: Dict[str, int] = {}

    for item in benchmark_data:
        qid = item.get("question_id", "UNKNOWN")
        cat = item.get("category", "UNKNOWN")
        category_counts[cat] = category_counts.get(cat, 0) + 1
        pt = item.get("primary_ticker", "UNKNOWN")
        primary_ticker_counts[pt] = primary_ticker_counts.get(pt, 0) + 1

        missing = [f for f in required_fields if f not in item]
        if missing:
            failed += 1
            errors.append(f"[{qid}] Missing fields: {missing}")
            continue

        missing_chunks = [cid for cid in item["gold_chunk_ids"] if cid not in chunk_map]
        if missing_chunks:
            failed += 1
            errors.append(f"[{qid}] Gold chunks not in index: {missing_chunks}")
            continue

        if not item["must_abstain"]:
            combined_text = "\n".join(chunk_map[cid] for cid in item["gold_chunk_ids"])
            missing_nums = [n for n in item["key_numbers"] if n not in combined_text]
            if missing_nums:
                failed += 1
                errors.append(f"[{qid}] Key numbers {missing_nums} not in gold chunk text")
                continue
        else:
            if not item["abstention_reason"]:
                failed += 1
                errors.append(f"[{qid}] Adversarial question missing abstention_reason")
                continue
            if len(item["gold_chunk_ids"]) != 0:
                failed += 1
                errors.append(f"[{qid}] Adversarial question should have empty gold_chunk_ids")
                continue

        passed += 1

    stats = {
        "total": len(benchmark_data),
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "category_counts": category_counts,
        "primary_ticker_counts": primary_ticker_counts,
        "index_chunks_count": len(chunk_map),
    }
    return (failed == 0), stats


def build_sec_10k_benchmark_120(
    output_path: Optional[Path] = None,
    validate: bool = True,
) -> Path:
    """Builds, validates, and serializes the 120-question benchmark to JSONL."""
    if output_path is None:
        output_path = DATA_DIR / "sec_10k_benchmark_120.jsonl"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if validate:
        is_valid, stats = validate_sec_10k_benchmark_120(BENCHMARK_120_DATA)
        if not is_valid:
            error_msg = "\n".join(stats["errors"])
            raise ValueError(f"Benchmark validation failed with {stats['failed']} errors:\n{error_msg}")

    with open(output_path, "w", encoding="utf-8") as f:
        for item in BENCHMARK_120_DATA:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return output_path
