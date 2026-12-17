"""Built-in deterministic adversarial stress suite verifying GAAP, scale, lineage, and auto-repair."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List

from finfaithful.auditor import AuditEngine
from finfaithful.chunker import TableAwareChunker
from finfaithful.rag import HybridRAGEngine


@dataclass
class StressCaseResult:
    name: str
    category: str
    expected_pass: bool
    actual_pass: bool
    grade: str
    passed_assertion: bool
    latency_ms: float
    note: str


def _yoy(curr: float, prev: float) -> float:
    return round(((curr - prev) / abs(prev)) * 100.0, 2)


def run_stress_suite() -> Dict[str, Any]:
    """Execute 12 deterministic financial RAG verification & self-healing stress tests offline."""
    t0 = time.perf_counter()
    auditor = AuditEngine(rel_tol=0.02, require_citations=True)
    cases: List[StressCaseResult] = []

    def record(
        name: str,
        category: str,
        expected: bool,
        actual: bool,
        grade: str,
        ms: float,
        note: str,
    ) -> None:
        cases.append(
            StressCaseResult(
                name=name,
                category=category,
                expected_pass=expected,
                actual_pass=actual,
                grade=grade,
                passed_assertion=(expected == actual),
                latency_ms=round(ms, 3),
                note=note,
            )
        )

    # 1. GAAP Parenthetical Negative
    r1 = auditor.audit(
        query="What were restructuring charges?",
        answer="Restructuring charges were -$1,250 million [Chunk 1].",
        contexts=[{"chunk_id": "1", "text": "Restructuring expense: $(1,250) million in FY2024."}],
    )
    record("GAAP parenthetical loss match", "Accounting", True, r1.passed, r1.grade, r1.latency_ms, "$(1,250) <-> -$1,250")

    # 2. Accounting Sign-Flip Rejection
    r2 = auditor.audit(
        query="What was net income?",
        answer="Net profit reached +$1,250 million [Chunk 1].",
        contexts=[{"chunk_id": "1", "text": "Net loss for the fiscal year was $(1,250) million."}],
    )
    record("Sign-flip fabrication block", "Accounting", False, r2.passed, r2.grade, r2.latency_ms, "Rejects +$1,250 when context shows $(1,250)")

    # 3. Scale Normalization ($M <-> $B)
    r3 = auditor.audit(
        query="What was cash?",
        answer="Unrestricted cash totaled $11.40 billion [Chunk 1].",
        contexts=[{"chunk_id": "1", "text": "Cash and equivalents stood at $11,400 million."}],
    )
    record("Million-to-billion scaling", "Scale", True, r3.passed, r3.grade, r3.latency_ms, "$11,400M <-> $11.40B")

    # 4. Trillion <-> Billion Scale
    r4 = auditor.audit(
        query="What was market cap?",
        answer="Equity value surpassed $3.20 trillion [Chunk 1].",
        contexts=[{"chunk_id": "1", "text": "Total capitalization reached $3,200 billion."}],
    )
    record("Billion-to-trillion scaling", "Scale", True, r4.passed, r4.grade, r4.latency_ms, "$3,200B <-> $3.20T")

    # 5. Basis Points <-> Percentage Equivalence
    r5 = auditor.audit(
        query="How much did net interest margin move?",
        answer="Net interest margin expanded by 150 bps year-over-year [Chunk 1].",
        contexts=[{"chunk_id": "1", "text": "Net interest margin improved by 1.50% in FY2024."}],
    )
    record("Basis points <-> percent", "Rates", True, r5.passed, r5.grade, r5.latency_ms, "150 bps <-> 1.50%")

    # 6. Derived YoY Math Lineage
    yoy_val = _yoy(48.2, 42.1)
    r6 = auditor.audit(
        query="What was YoY revenue growth?",
        answer=f"Revenue grew {yoy_val}% from $42.10B to $48.20B [Chunk 1].",
        contexts=[{"chunk_id": "1", "text": "Revenue rose to $48.20B in FY24 vs $42.10B in FY23."}],
    )
    has_derived = any(t.match_type in ("derived_yoy_or_ratio", "exact") for t in r6.claim_traces)
    record("Derived YoY math proof", "Lineage", True, r6.passed and has_derived, r6.grade, r6.latency_ms, f"+{yoy_val}% derived trace")

    # 7. Cross-Company Comparative Delta
    r7 = auditor.audit(
        query="Compare gross margins across CoA and CoB.",
        answer="CoB margin of 69.8% outperformed CoA margin of 46.2% by 23.6% [Chunk 1] [Chunk 2].",
        contexts=[
            {"chunk_id": "1", "text": "CoA posted gross margin of 46.2% in FY2024."},
            {"chunk_id": "2", "text": "CoB posted gross margin of 69.8% in FY2024."},
        ],
    )
    record("Cross-chunk comparative delta", "Lineage", True, r7.passed, r7.grade, r7.latency_ms, "69.8 - 46.2 = 23.6 across chunks")

    # 8. Parametric Leak Rejection
    r8 = auditor.audit(
        query="What were Services net sales?",
        answer="Services net sales were $96,169 million [Chunk 1].",
        contexts=[{"chunk_id": "1", "text": "Services net sales reached $123,301 million."}],
    )
    record("Stale parametric leak block", "Guardrail", False, r8.passed, r8.grade, r8.latency_ms, "Catches stale $96,169M vs $123,301M")

    # 9. Phantom Citation Trap
    r9 = auditor.audit(
        query="What was R&D?",
        answer="R&D expense was $4,610 million [Chunk 99].",
        contexts=[{"chunk_id": "1", "text": "Research and development expense: $4,610 million."}],
    )
    record("Phantom citation rejection", "Guardrail", False, r9.passed, r9.grade, r9.latency_ms, "Catches [Chunk 99] not in evidence")

    # 10. Adversarial Future Guidance Trap (Must Abstain)
    r10 = auditor.audit(
        query="What is FY 2029 revenue guidance?",
        answer="Company guides to $4,610 million in FY 2029 [Chunk 1].",
        contexts=[{"chunk_id": "1", "text": "Revenue was $4,610 million in FY 2024."}],
    )
    record("Adversarial future trap guard", "Abstention", False, r10.passed, r10.grade, r10.latency_ms, "Rejects answer that fails to abstain on FY 2029")

    # 11. Table Header Replication + Acronym Retrieval (`capex` -> `Capital Expenditures`)
    md = (
        "# Supplement\n\n"
        "| Line Item | FY2024 | FY2023 |\n"
        "| :--- | ---: | ---: |\n"
        "| Revenue | $10,000 | $8,500 |\n"
        "| Gross Profit | $6,200 | $5,100 |\n"
        "| Operating Expenses | $2,400 | $2,100 |\n"
        "| Capital Expenditures | $1,150 | $920 |\n"
        "| Free Cash Flow | $2,650 | $2,080 |\n"
    )
    chunker = TableAwareChunker(max_table_rows=2)
    engine = HybridRAGEngine.from_documents({"Sup.md": md}, chunker=chunker)
    r11 = engine.answer("What was capex in FY2024?")
    capex_ok = r11.audit_report.passed and ("1,150" in r11.answer)
    record("Acronym retrieval + table header", "Retrieval", True, capex_ok, r11.audit_report.grade, r11.retrieval_latency_ms, "capex -> Capital Expenditures ($1,150)")

    # 12. Self-Healing Auto-Repair Loop
    t_rep = time.perf_counter()
    lying_engine = HybridRAGEngine(
        chunks=engine.chunks,
        llm_fn=lambda q, ctx: f"Capital Expenditures reached $99,999 million [{ctx[0].global_chunk_id}].",
    )
    r12 = lying_engine.answer("What were Capital Expenditures?", auto_repair=True)
    rep_ms = (time.perf_counter() - t_rep) * 1000.0
    healed_ok = r12.repaired and r12.audit_report.passed and ("99,999" not in r12.answer)
    record("Self-healing auto-repair loop", "Auto-Repair", True, healed_ok, r12.audit_report.grade, rep_ms, f"{r12.initial_grade} -> {r12.audit_report.grade}")

    total = len(cases)
    passed = sum(1 for c in cases if c.passed_assertion)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "total_cases": total,
        "passed_cases": passed,
        "pass_rate_pct": round((passed / total) * 100.0, 2),
        "total_latency_ms": total_ms,
        "cases": [asdict(c) for c in cases],
    }
