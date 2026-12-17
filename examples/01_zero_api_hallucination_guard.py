"""Zero-API Financial RAG Hallucination & Citation Guardrail Demo.

Runs locally in milliseconds with zero LLM API keys or heavyweight model downloads.
"""

from __future__ import annotations

from finfaithful import AuditEngine, compute_verified_yoy


def main() -> None:
    auditor = AuditEngine(rel_tol=0.02, require_citations=True)

    contexts = [
        {
            "chunk_id": "1",
            "ticker": "ACME",
            "fiscal_year": "2024",
            "item_section": "Item 8 Consolidated Statements of Operations",
            "text": (
                "Operating revenue rose to $48.20 billion in FY 2024 from $42.10 billion in FY 2023. "
                "Restructuring charges were $(1,250) million in FY 2024."
            ),
        },
        {
            "chunk_id": "2",
            "ticker": "ACME",
            "fiscal_year": "2024",
            "item_section": "Item 7 Liquidity",
            "text": "Unrestricted cash and marketable securities totaled $11,400 million at year-end.",
        },
    ]

    # 1. Valid response with GAAP parenthetical loss, derived YoY growth, and real citations
    yoy_rev = compute_verified_yoy(48.20, 42.10)["yoy_pct"]
    grounded_answer = (
        f"ACME generated $48.20 billion in FY 2024 operating revenue (+{yoy_rev}% YoY vs. "
        "$42.10 billion in FY 2023) while booking a restructuring charge of -$1,250 million "
        "[Chunk 1]. Cash reserves stood at $11.40 billion [Chunk 2]."
    )
    ok_report = auditor.audit(
        query="What were ACME FY 2024 operating revenue, restructuring charges, and cash?",
        answer=grounded_answer,
        contexts=contexts,
    )
    print("Case 1 (Grounded):", ok_report.grade, "| passed:", ok_report.passed, "| ms:", ok_report.latency_ms)
    assert ok_report.passed and ok_report.grade == "GROUNDED"

    # 2. Fabricated metric ($214.9B) + phantom citation ([Chunk 99])
    hallucinated_answer = "ACME reported $214.9 billion revenue [Chunk 1] and zero debt [Chunk 99]."
    bad_report = auditor.audit(
        query="What were ACME FY 2024 operating revenue and debt?",
        answer=hallucinated_answer,
        contexts=contexts,
    )
    print(
        "Case 2 (Hallucinated):",
        bad_report.grade,
        "| passed:",
        bad_report.passed,
        "| ungrounded:",
        bad_report.ungrounded_claims,
        "| phantom:",
        bad_report.phantom_citations,
    )
    assert not bad_report.passed

    # 3. Unanswerable future-guidance trap without abstention
    trap_report = auditor.audit(
        query="What is ACME's projected FY 2029 net income?",
        answer="ACME expects $9.5 billion net income in FY 2029 [Chunk 1].",
        contexts=contexts,
    )
    print("Case 3 (Trap Missed):", trap_report.grade, "| passed:", trap_report.passed)
    assert not trap_report.passed and trap_report.grade == "ADVERSARIAL_TRAP_MISSED"


if __name__ == "__main__":
    main()
