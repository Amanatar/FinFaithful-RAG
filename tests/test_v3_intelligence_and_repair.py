"""Tests for FinFaithful v2.3 claim-level lineage, self-healing auto-repair, SARIF/HTML reporters & stress suite."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import runpy

import pytest

from finfaithful import (
    AuditEngine,
    HybridRAGEngine,
    TableAwareChunker,
    render_html_report,
    run_stress_suite,
    summary_to_markdown,
    summary_to_sarif,
)
from finfaithful.cli import main as cli_main

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_claim_traces_cover_bps_trillion_gaap_signflip_and_cross_chunk() -> None:
    auditor = AuditEngine(rel_tol=0.02, require_citations=True)
    contexts = [
        {
            "chunk_id": "1",
            "text": "Operating loss was $(1,250) million. Net interest margin expanded 1.50%. Revenue was 42.10B.",
        },
        {
            "chunk_id": "2",
            "text": "Peer margin reached 2.80% on $3,200 billion equity value.",
        },
    ]

    ok = auditor.audit(
        query="Compare loss, margins, and peer valuation.",
        answer=(
            "Operating loss was -$1,250 million as margin improved 150 bps [Chunk 1], while "
            "peer margin of 2.80% outperformed by 1.30% at a $3.20 trillion value [Chunk 2]."
        ),
        contexts=contexts,
    )
    assert ok.passed is True
    assert ok.grade == "GROUNDED"
    types = {t.match_type for t in ok.claim_traces}
    assert "gaap_negative" in types
    assert "basis_points" in types
    assert "scale_equivalent" in types
    assert "cross_chunk_delta" in types

    # Sign flip from $(1,250) loss -> +$1,250 profit must fail cleanly
    flipped = auditor.audit(
        query="What was operating income?",
        answer="Company posted operating profit of +$1,250 million [Chunk 1].",
        contexts=[contexts[0]],
    )
    assert flipped.passed is False
    assert flipped.grade == "UNGROUNDED_NUMERIC_LEAK"


def test_financial_alias_retrieval_and_self_healing_auto_repair() -> None:
    doc = (
        "# Alpha Corp 10-K\n\n"
        "| Metric | FY2024 | FY2023 |\n"
        "| :--- | ---: | ---: |\n"
        "| Research and Development | $4,610 | $3,850 |\n"
        "| Capital Expenditures | $1,150 | $920 |\n"
        "| Free Cash Flow | $2,650 | $2,080 |\n"
    )
    engine = HybridRAGEngine.from_documents({"Alpha.md": doc}, chunker=TableAwareChunker(max_table_rows=2))
    chunks, _ = engine.retrieve("What was capex and fcf in FY2024?", top_k=2)
    assert any("Capital Expenditures" in c.text for c in chunks)

    # Case A: LLM revises cleanly on critique feedback
    calls = {"n": 0}

    def fickle_llm(q: str, ctxs):
        calls["n"] += 1
        if calls["n"] == 1:
            return f"Capital Expenditures reached $99,999 million [{ctxs[0].global_chunk_id}]."
        return f"Capital Expenditures were $1,150 million [{ctxs[0].global_chunk_id}]."

    revising_engine = HybridRAGEngine(chunks=engine.chunks, llm_fn=fickle_llm)
    res_llm_healed = revising_engine.answer("What was capex in FY2024?", auto_repair=True, max_repair_attempts=1)
    assert res_llm_healed.repaired is True
    assert res_llm_healed.initial_grade == "UNGROUNDED_NUMERIC_LEAK"
    assert res_llm_healed.audit_report.passed is True
    assert res_llm_healed.engine_backend == "custom_llm_fn->repaired"

    # Case B: Stubborn hallucinating LLM triggers deterministic extractive fallback
    stubborn_engine = HybridRAGEngine(
        chunks=engine.chunks,
        llm_fn=lambda q, ctxs: f"Capital Expenditures reached $99,999 million [{ctxs[0].global_chunk_id}].",
    )
    res_fallback = stubborn_engine.answer("What was capex in FY2024?", auto_repair=True, max_repair_attempts=1)
    assert res_fallback.repaired is True
    assert res_fallback.audit_report.passed is True
    assert "99,999" not in res_fallback.answer
    assert res_fallback.engine_backend.endswith("->extractive_repair")


def test_sarif_markdown_html_reporters_and_stress_cli(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stress = run_stress_suite()
    assert stress["passed_cases"] == stress["total_cases"]
    assert cli_main(["stress-test"]) == 0
    capsys.readouterr()

    jsonl_path = tmp_path / "log.jsonl"
    jsonl_path.write_text(
        json.dumps({"query": "Cash?", "answer": "Cash was $777B [Chunk 99].", "contexts": ["Cash: $5B."]}),
        encoding="utf-8",
    )
    html_out = tmp_path / "trace.html"
    rc = cli_main(
        [
            "audit-jsonl",
            str(jsonl_path),
            "--require-citations",
            "--format",
            "sarif",
            "--html-out",
            str(html_out),
            "--strict",
        ]
    )
    assert rc == 1
    sarif = json.loads(capsys.readouterr().out)
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["results"][0]["ruleId"] == "FF001"
    assert html_out.exists() and "FINFAITHFUL GUARDRAIL TRACE" in html_out.read_text(encoding="utf-8")

    auditor = AuditEngine(require_citations=True)
    batch = auditor.audit_jsonl(jsonl_path)
    assert "FAILED" in summary_to_markdown(batch)
    assert sarif["version"] == summary_to_sarif(batch)["version"]
    assert "<html" in render_html_report(batch)

    runpy.run_path(str(REPO_ROOT / "examples" / "03_self_healing_rag_and_sarif_ci.py"), run_name="__main__")


def test_currency_scale_mismatch_blocked_and_unit_equivalence_allowed() -> None:
    auditor = AuditEngine(rel_tol=0.02, require_citations=True)
    ctx = [{"chunk_id": "1", "text": "Capital expenditure totaled $1,577 million in FY24."}]

    equiv = auditor.audit(
        query="What was FY24 capital expenditure?",
        answer="Capital expenditure was $1.577 billion in FY24 [Chunk 1].",
        contexts=ctx,
    )
    assert equiv.passed and equiv.grade == "GROUNDED"

    mismatch = auditor.audit(
        query="What was FY24 capital expenditure?",
        answer="Capital expenditure was $1,577 billion in FY24 [Chunk 1].",
        contexts=ctx,
    )
    assert not mismatch.passed and mismatch.grade == "UNGROUNDED_NUMERIC_LEAK"


def test_financebench_150_zero_api_eval(tmp_path: pathlib.Path) -> None:
    fb_path = REPO_ROOT / "benchmarks" / "run_financebench.py"
    spec = importlib.util.spec_from_file_location("run_financebench", fb_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    summary = mod.run_financebench_eval(
        data_path=REPO_ROOT / "benchmarks" / "data" / "financebench_open_150.jsonl",
        out_path=tmp_path / "fb_summary.json",
    )
    assert summary["total_filings"] == 150
    assert summary["llm_api_calls"] == 0
    assert summary["gaap_negative_equivalence_pct"] == 100.0
    assert summary["gaap_sign_flip_catch_pct"] == 100.0
    assert summary["scale_equivalence_pass_pct"] == 100.0
    assert summary["scale_mismatch_catch_pct"] == 100.0
    assert summary["bps_equivalence_pass_pct"] == 100.0
    assert summary["bps_conversion_error_catch_pct"] == 100.0
