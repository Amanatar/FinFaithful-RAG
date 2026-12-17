"""Self-Healing Auto-Repair RAG + Claim Lineage + SARIF v2.1.0 & HTML Report Demo.

Demonstrates:
1. Per-claim mathematical provenance tracing (`exact`, `basis_points`, `cross_chunk_delta`, `gaap_negative`).
2. Self-healing `HybridRAGEngine(..., auto_repair=True)` automatically catching and fixing a hallucinating LLM.
3. Emitting GitHub Code Scanning SARIF v2.1.0, PR Markdown, and standalone HTML audit trace output.
"""

from __future__ import annotations

import json

from finfaithful import (
    AuditEngine,
    HybridRAGEngine,
    TableAwareChunker,
    render_html_report,
    summary_to_markdown,
    summary_to_sarif,
)

FILINGS = {
    "CoA_10K.md": "# CoA FY2024\n\nNet interest margin expanded 1.50% in FY2024. Operating loss was $(420) million.\n",
    "CoB_10K.md": "# CoB FY2024\n\nNet interest margin expanded 2.80% in FY2024. Market cap reached $3,200 billion.\n",
}


def main() -> None:
    auditor = AuditEngine(rel_tol=0.02, require_citations=True)
    contexts = [
        {"chunk_id": "1", "text": FILINGS["CoA_10K.md"]},
        {"chunk_id": "2", "text": FILINGS["CoB_10K.md"]},
    ]

    # 1. Inspect claim-by-claim provenance across GAAP negative, bps <-> %, trillion scale & cross-chunk delta
    report = auditor.audit(
        query="Compare net interest margins and CoB valuation",
        answer=(
            "CoA margin improved 150 bps with operating loss -$420 million [Chunk 1], while "
            "CoB margin of 2.80% surpassed CoA by 1.30% at a $3.20 trillion valuation [Chunk 2]."
        ),
        contexts=contexts,
    )
    print("Provenance Grade:", report.grade, "| Passed:", report.passed)
    for t in report.claim_traces:
        print(f"  - {t.claim:<16} | {t.match_type:<20} | chunk={t.source_chunk_id} | {t.derivation}")
    assert report.passed and report.grade == "GROUNDED"

    # 2. Self-healing generation loop automatically fixes a hallucinating generator
    hallucinating_engine = HybridRAGEngine.from_documents(
        FILINGS,
        chunker=TableAwareChunker(),
        auditor=auditor,
        llm_fn=lambda q, ctx: f"CoB market cap was $99.9 trillion and margin rose 88% [{ctx[0].global_chunk_id}].",
    )
    healed = hallucinating_engine.answer("What was CoB market cap?", auto_repair=True)
    print("\nSelf-Healing Backend:", healed.engine_backend)
    print("Initial -> Final Grade:", f"{healed.initial_grade} -> {healed.audit_report.grade}")
    assert healed.repaired and healed.audit_report.passed

    # 3. Generate CI artifacts (SARIF v2.1.0, PR Markdown, HTML Trace)
    bad = auditor.audit("Cash?", "Cash was $777 billion [Chunk 99].", contexts)
    batch = auditor.audit_batch([{"query": "Cash?", "answer": bad.answer, "contexts": contexts}])
    sarif = summary_to_sarif(batch, source_uri="ci_eval.jsonl")
    md = summary_to_markdown(batch)
    html_doc = render_html_report(report)
    assert sarif["version"] == "2.1.0" and len(sarif["runs"][0]["results"]) == 1
    assert "FF001" in json.dumps(sarif) and "FAILED" in md and "basis_points" in html_doc
    print("\nSARIF v2.1.0 rules & PR Markdown generated cleanly.")


if __name__ == "__main__":
    main()
