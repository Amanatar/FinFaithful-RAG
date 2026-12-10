"""Unit tests for deterministic numeric grounding verifier, table trimming, and modular benchmarks."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from numeric_verifier import (  # noqa: E402
    compute_verified_ratio,
    compute_verified_yoy,
    verify_numeric_grounding,
)
from generator import query_aware_trim_chunk, verify_citations  # noqa: E402
from benchmarks import BENCHMARK_120_DATA, validate_sec_10k_benchmark_120  # noqa: E402


def test_numeric_verifier_catches_parametric_leak_regression():
    """Reproduces SEC_BENCH_002: model leaks stale $96,169M vs retrieved $123,301M."""
    chunks = [
        {
            "ticker": "AAPL",
            "fiscal_year": 2026,
            "item_section": "Item 7",
            "chunk_id": "102",
            "global_chunk_id": "AAPL_2026_102",
            "text": "Consolidated Statements of Operations ($ in millions): Services net sales were $123,301 in FY2026 vs $108,829 in FY2025.",
        }
    ]
    leaked = verify_numeric_grounding(
        "Apple reported Services net sales of $96,169 million [AAPL | FY 2026 | Item 7 | Chunk 102].",
        chunks,
    )
    assert leaked["audit_status"] == "UNGROUNDED_NUMERIC_LEAK"
    assert leaked["is_grounded"] is False
    assert leaked["ungrounded_claims"] == ["$96,169 million"]

    grounded = verify_numeric_grounding(
        "Apple reported Services net sales of $123,301 million ($123.3 billion), up 13.30% YoY [AAPL | FY 2026 | Item 7 | Chunk 102].",
        chunks,
    )
    assert grounded["audit_status"] == "VERIFIED"
    assert grounded["is_grounded"] is True
    assert grounded["ungrounded_claims"] == []


def test_numeric_verifier_abstention_and_calculators():
    abst = verify_numeric_grounding("[INSUFFICIENT_FILING_EVIDENCE] Not disclosed in filing.", [])
    assert abst["audit_status"] == "ABSTAINED"
    assert abst["is_grounded"] is True

    yoy = compute_verified_yoy(123301.0, 108829.0)
    assert yoy["absolute_change"] == 14472.0
    assert yoy["yoy_pct"] == 13.3

    tax = compute_verified_ratio(29749.0, 118593.0, as_pct=True)
    assert tax is not None and 25.0 < tax < 25.2
    assert compute_verified_ratio(10.0, 0.0) is None


def test_query_aware_trimmer_preserves_table_headers():
    chunk = (
        "[AAPL | FY 2026 | Item 8 | Chunk 102]\n"
        "Apple Inc. Form 10-K table covering Net sales:\n"
        "| Product | FY2026 | FY2025 |\n"
        "| :--- | :---: | :---: |\n"
        + "\n".join(f"| Filler Line {i} | {100 + i} | {90 + i} |" for i in range(40))
        + "\n| Services | $123,301 | $108,829 |\n"
    )
    trimmed = query_aware_trim_chunk(chunk, "What was Apple Services revenue in FY2026?", max_chars=450)
    assert len(trimmed) <= 450
    assert "| Product | FY2026 | FY2025 |" in trimmed
    assert "| Services | $123,301 | $108,829 |" in trimmed


def test_verify_citations_flags_phantom_chunks():
    chunks = [{"ticker": "NVDA", "fiscal_year": "2026", "item_section": "Item 7", "chunk_id": "44", "global_chunk_id": "NVDA_2026_44"}]
    ok = verify_citations("Data Center revenue reached $184.0 billion [NVDA | FY 2026 | Item 7 | Chunk 44].", chunks)
    assert ok["is_valid"] is True
    assert ok["phantom_citations"] == []

    bad = verify_citations("Revenue was $999 billion [NVDA | FY 2026 | Item 7 | Chunk 999].", chunks)
    assert bad["is_valid"] is False
    assert bad["phantom_citations"] == ["NVDA | FY 2026 | Item 7 | Chunk 999"]


def test_modular_benchmarks_package_integrity():
    assert len(BENCHMARK_120_DATA) == 120
    is_valid, stats = validate_sec_10k_benchmark_120(BENCHMARK_120_DATA)
    assert is_valid is True
    assert stats["passed"] == 120
    assert stats["failed"] == 0
