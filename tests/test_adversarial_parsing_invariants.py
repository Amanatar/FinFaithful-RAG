"""Adversarial parsing invariants, GAAP accounting negative tests, chunk trimmer & XBRL guards."""

import pytest

from finfaithful.numeric import (
    compute_verified_ratio,
    compute_verified_yoy,
    extract_numeric_claims,
    verify_numeric_grounding,
)
from finfaithful.sec_parser import query_aware_trim_chunk


def test_gaap_parenthetical_negative_normalization_and_scale():
    # Accounting parenthetical negatives in SEC 10-K filings must match signed outputs
    chunks = [
        {
            "text": (
                "[AAPL | FY 2024 | Item 8 | Chunk 12]\n"
                "| Line Item | FY2024 ($ millions) |\n"
                "| Net Operating Loss | $(1,250) |\n"
                "| YoY Margin Delta | (4.25%) |\n"
                "| Year Reference | (2024) |\n"
            )
        }
    ]
    claims_chunk = extract_numeric_claims(chunks[0]["text"])
    vals = {round(c["value"], 3) for c in claims_chunk}
    assert -1250.0 in vals
    assert -4.25 in vals
    # Parenthetical calendar year (2024) must still be ignored as a metric claim
    assert 2024.0 not in vals

    res = verify_numeric_grounding(
        "The segment loss was -$1.25 billion, reflecting a -4.25% margin change [AAPL | FY 2024 | Item 8 | Chunk 12].",
        chunks,
    )
    assert res["is_grounded"] is True
    assert res["total_claims"] >= 2


def test_deterministic_financial_calculators_edge_cases():
    yoy = compute_verified_yoy(120.0, 100.0)
    assert yoy["yoy_pct"] == 20.0
    zero_base = compute_verified_yoy(50.0, 0.0)
    assert zero_base["yoy_pct"] is None
    assert compute_verified_ratio(25.0, 200.0, as_pct=True) == 12.5
    assert compute_verified_ratio(25.0, 0.0) is None


def test_query_aware_trimmer_preserves_giant_single_paragraph_and_tables():
    header = "[Ticker: NVDA | FY: 2025 | Section: Item 7 | Chunk: 44]"
    giant_prose = " ".join(
        [
            f"During fiscal year 2025, Data Center revenue reached $115,186 million across enterprise AI training clusters (sentence {i})."
            for i in range(45)
        ]
    )
    chunk = f"{header}\n{giant_prose}"
    trimmed = query_aware_trim_chunk(chunk, "What was NVIDIA Data Center revenue in FY2025?", max_chars=900)
    assert len(trimmed) <= 900
    assert len(trimmed) >= 350, "Trimmer wiped giant single-paragraph prose back to header-only!"
    assert "115,186" in trimmed

    assert query_aware_trim_chunk("", "anything", max_chars=500) == ""


def test_xbrl_lookup_is_offline_deterministic_and_bounded():
    pytest.importorskip("requests")
    from xbrl_lookup import query_xbrl_facts

    out_a = query_xbrl_facts("What was AAPL revenue and net income in FY 2024?", tickers=["AAPL"])
    out_b = query_xbrl_facts("What was AAPL revenue and net income in FY 2024?", tickers=["AAPL"])
    assert out_a == out_b
    assert isinstance(out_a, dict)
    assert out_a["ticker"] == "AAPL"
    assert len(out_a["facts"]) >= 1
    assert query_xbrl_facts("What was UNKNOWN_CORP revenue?", tickers=["UNKNOWN_CORP"]) is None
