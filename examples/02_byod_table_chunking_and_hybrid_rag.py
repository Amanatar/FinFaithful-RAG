"""Bring-Your-Own-Document (BYOD) Table-Header-Preserving Chunker & Hybrid RRF RAG Demo.

Demonstrates splitting a multi-row financial schedule without losing column headers,
indexing into HybridRAGEngine (BM25 + TF-IDF RRF), and running audited local Q&A.
"""

from __future__ import annotations

from finfaithful import AuditEngine, HybridRAGEngine, TableAwareChunker

SAMPLE_FILING_MD = """# NovaCorp FY 2024 Annual Financial Supplement

## Consolidated Statements of Operations (in $ millions)

| Line Item | FY2024 | FY2023 | YoY Change |
| :--- | :---: | :---: | :---: |
| Cloud Infrastructure Revenue | $18,400 | $14,150 | +30.0% |
| Enterprise Licensing Revenue | $9,200 | $8,900 | +3.4% |
| Total Revenue | $27,600 | $23,050 | +19.7% |
| Cost of Revenue | $8,120 | $7,240 | +12.2% |
| Gross Profit | $19,480 | $15,810 | +23.2% |
| Research and Development | $4,610 | $3,850 | +19.7% |
| Sales and Marketing | $3,420 | $3,180 | +7.5% |
| General and Administrative | $1,590 | $1,490 | +6.7% |
| Operating Income | $9,860 | $7,290 | +35.3% |
| Net Income | $8,140 | $6,020 | +35.2% |

## Management Commentary on Capital Allocation

Management repurchased $2,100 million of common stock during FY2024 and ended the year
with $6,850 million in cash and short-term investments against $1,200 million of long-term debt.
"""


def main() -> None:
    chunker = TableAwareChunker(max_table_rows=4, max_prose_chars=600)
    chunks = chunker.chunk_document(SAMPLE_FILING_MD, doc_title="NovaCorp 10-K", source_id="NOVA")

    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    print(f"Created {len(chunks)} total chunks ({len(table_chunks)} table slices).")
    assert len(table_chunks) == 3
    for tc in table_chunks:
        assert "| Line Item | FY2024 | FY2023 |" in tc.text, "Every table slice must keep column headers!"

    engine = HybridRAGEngine.from_documents(
        {"NovaCorp_FY2024_10K.md": SAMPLE_FILING_MD},
        chunker=chunker,
        auditor=AuditEngine(require_citations=True),
    )

    resp = engine.answer("What were NovaCorp's Research and Development expense and Net Income in FY2024?")
    print("\n--- Grounded Answer ---")
    print("Backend:", resp.engine_backend, "| Retrieval latency ms:", resp.retrieval_latency_ms)
    print("Audit Grade:", resp.audit_report.grade, "| Valid Citations:", resp.audit_report.valid_citations)
    print(resp.answer)
    assert resp.audit_report.passed and resp.audit_report.grade == "GROUNDED"
    assert "4,610" in resp.answer or "8,140" in resp.answer

    trap_resp = engine.answer("What is NovaCorp's proprietary FY2029 wafer pricing bill-of-materials cost?")
    print("\n--- Trap Query Response ---")
    print("Audit Grade:", trap_resp.audit_report.grade, "| Abstained:", trap_resp.audit_report.abstained)
    assert trap_resp.audit_report.passed and trap_resp.audit_report.grade == "ABSTAINED"


if __name__ == "__main__":
    main()
