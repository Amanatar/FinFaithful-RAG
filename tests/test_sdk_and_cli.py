"""Unit and integration tests for the zero-API `finfaithful` SDK, CLI, and runnable examples."""

from __future__ import annotations

import json
import pathlib
import runpy
import textwrap

import pytest

from finfaithful import (
    AuditEngine,
    HybridRAGEngine,
    TableAwareChunker,
    compute_verified_ratio,
    compute_verified_yoy,
)
from finfaithful.cli import main as cli_main

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_audit_engine_passes_gaap_negative_scale_and_valid_citations() -> None:
    auditor = AuditEngine(rel_tol=0.02, require_citations=True)
    contexts = [
        {
            "chunk_id": "1",
            "ticker": "ACME",
            "fiscal_year": "2024",
            "item_section": "Item 8",
            "text": (
                "Operating revenue was $48.20 billion in FY 2024 vs $42.10 billion in FY 2023. "
                "Restructuring costs were $(1,250) million."
            ),
        },
        "Cash and equivalents totaled $1,500 million at year-end.",
    ]

    yoy = compute_verified_yoy(48.20, 42.10)["yoy_pct"]
    assert yoy == pytest.approx(14.49, abs=0.05)
    ratio = compute_verified_ratio(1500.0, 48200.0)
    assert ratio == pytest.approx(3.11, abs=0.05)

    report = auditor.audit(
        query="What were operating revenue, restructuring, and cash?",
        answer=(
            f"Revenue hit $48.20 billion (+{yoy}% YoY) with restructuring -$1,250 million "
            "[Chunk 1]. Cash was $1.50 billion [Chunk 2]."
        ),
        contexts=contexts,
    )
    assert report.passed is True
    assert report.grade == "GROUNDED"
    assert report.phantom_citations == []
    assert report.ungrounded_claims == []


def test_audit_engine_catches_numeric_leak_phantom_citation_and_missed_trap() -> None:
    auditor = AuditEngine(rel_tol=0.02, require_citations=True)
    contexts = ["Cash was $1,500 million at year-end."]

    leak = auditor.audit(
        query="What was cash?",
        answer="Cash was $9,999 million [Chunk 1].",
        contexts=contexts,
    )
    assert leak.passed is False
    assert leak.grade == "UNGROUNDED_NUMERIC_LEAK"
    assert leak.ungrounded_claims

    phantom = auditor.audit(
        query="What was cash?",
        answer="Cash was $1,500 million [Chunk 42].",
        contexts=contexts,
    )
    assert phantom.passed is False
    assert phantom.grade == "PHANTOM_CITATION"
    assert "[Chunk 42]" in phantom.phantom_citations

    missed_trap = auditor.audit(
        query="What is projected FY 2029 net income?",
        answer="Projected net income is $1,500 million [Chunk 1].",
        contexts=contexts,
    )
    assert missed_trap.passed is False
    assert missed_trap.grade == "ADVERSARIAL_TRAP_MISSED"

    abstained_trap = auditor.audit(
        query="What is projected FY 2029 net income?",
        answer="[INSUFFICIENT_FILING_EVIDENCE] Future 2029 guidance is not disclosed.",
        contexts=contexts,
    )
    assert abstained_trap.passed is True
    assert abstained_trap.grade == "ABSTAINED"


def test_audit_jsonl_batch_summary(tmp_path: pathlib.Path) -> None:
    jsonl_path = tmp_path / "eval_log.jsonl"
    rows = [
        {
            "query": "Q1",
            "answer": "Revenue was $100 million [Chunk 1].",
            "contexts": ["Total revenue was $100 million."],
        },
        {
            "query": "Q2",
            "answer": "Revenue was $888 million [Chunk 1].",
            "contexts": ["Total revenue was $100 million."],
        },
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    summary = AuditEngine(require_citations=True).audit_jsonl(jsonl_path)
    assert summary.total_items == 2
    assert summary.passed_items == 1
    assert summary.pass_rate_pct == 50.0
    assert len(summary.failures) == 1


def test_table_aware_chunker_supports_markdown_html_and_csv() -> None:
    md = textwrap.dedent(
        """\
        # Consolidated Results

        | Item | FY24 | FY23 |
        | :--- | ---: | ---: |
        | Revenue | $100 | $90 |
        | Cost | $40 | $38 |
        | Gross Profit | $60 | $52 |
        | R&D | $15 | $12 |
        | Net Income | $25 | $20 |
        """
    )
    chunker = TableAwareChunker(max_table_rows=2, max_prose_chars=400)
    md_chunks = chunker.chunk_document(md, doc_title="Demo Co", source_id="DEMO")
    table_chunks = [c for c in md_chunks if c.chunk_type == "table"]
    assert len(table_chunks) == 3
    for tc in table_chunks:
        assert "| Item | FY24 | FY23 |" in tc.text

    html = "<html><body><table><tr><th>Metric</th><th>2024</th></tr><tr><td>Cash</td><td>$500M</td></tr></table></body></html>"
    html_chunks = chunker.chunk_document(html, doc_title="HTML Filing", doc_format="html", source_id="HTML1")
    assert any(c.chunk_type == "table" and "Cash" in c.text for c in html_chunks)

    csv_text = "Segment,FY24,FY23\nCloud,$18400,$14150\nDevices,$9200,$8900\n"
    csv_chunks = chunker.chunk_document(csv_text, doc_title="Segments CSV", doc_format="csv", source_id="CSV1")
    assert any("Cloud" in c.text and "| Segment | FY24 | FY23 |" in c.text for c in csv_chunks)


def test_hybrid_rag_engine_directory_and_custom_llm_guardrail(tmp_path: pathlib.Path) -> None:
    doc_file = tmp_path / "filing.md"
    doc_file.write_text(
        "# Alpha Corp 10-K\n\n"
        "| Line Item | FY2024 |\n"
        "| :--- | ---: |\n"
        "| Research and Development | $4,610 million |\n"
        "| Net Income | $8,140 million |\n",
        encoding="utf-8",
    )

    engine = HybridRAGEngine.from_directory(tmp_path)
    resp = engine.answer("What was Alpha Corp's Net Income in FY2024?")
    assert resp.engine_backend == "offline_extractive"
    assert resp.audit_report.passed is True
    assert resp.audit_report.grade == "GROUNDED"
    assert "8,140" in resp.answer

    # Adversarial custom generator trying to hallucinate an unsupported figure
    lying_engine = HybridRAGEngine(
        chunks=engine.chunks,
        llm_fn=lambda q, ctxs: f"Net Income was $999,000 million [{ctxs[0].global_chunk_id}].",
    )
    caught = lying_engine.answer("What was Net Income?")
    assert caught.audit_report.passed is False
    assert caught.audit_report.grade == "UNGROUNDED_NUMERIC_LEAK"


def test_cli_subcommands_and_strict_gates(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc_ok = cli_main(
        [
            "audit",
            "--query",
            "Cash?",
            "--answer",
            "Cash was $500M [Chunk 1].",
            "--context",
            "Ending cash totaled $500 million.",
            "--require-citations",
            "--strict",
            "--json",
        ]
    )
    assert rc_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True

    rc_fail = cli_main(
        [
            "audit",
            "--query",
            "Cash?",
            "--answer",
            "Cash was $900M [Chunk 1].",
            "--context",
            "Ending cash totaled $500 million.",
            "--strict",
        ]
    )
    assert rc_fail == 1
    capsys.readouterr()

    jsonl_bad = tmp_path / "bad.jsonl"
    jsonl_bad.write_text(
        json.dumps({"query": "Q", "answer": "Debt was $777B", "contexts": ["Debt was $10B."]}),
        encoding="utf-8",
    )
    assert cli_main(["audit-jsonl", str(jsonl_bad), "--strict"]) == 1
    assert cli_main(["benchmark"]) == 0


def test_examples_run_cleanly() -> None:
    runpy.run_path(str(REPO_ROOT / "examples" / "01_zero_api_hallucination_guard.py"), run_name="__main__")
    runpy.run_path(str(REPO_ROOT / "examples" / "02_byod_table_chunking_and_hybrid_rag.py"), run_name="__main__")
