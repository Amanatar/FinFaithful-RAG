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
        "# Alpha Corp 10-K ($ in millions)\n\n"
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
        out_path=tmp_path / "fb_report.json",
    )
    assert summary["total_filings"] == 150
    assert summary["llm_api_calls"] == 0
    assert summary["evaluation_mode"] == "unmodified_real_contexts_zero_synthetic_stubs"
    assert summary["gold_zero_rows"] == 1
    assert summary["gold_grounding_pct"] >= 85.0
    assert summary["subtle_fab_total"] >= 300
    assert summary["subtle_fab_catch_pct"] >= 92.0
    assert summary["subtle_fab_false_accept_pct"] < 8.0
    excl_ids = {item["financebench_id"] for item in summary["v24_to_v25_qualitative_exclusions"]}
    assert {"financebench_id_01077", "financebench_id_00601", "financebench_id_00606"}.issubset(excl_ids)
    assert summary["gaap_eligible_filings"] >= 100
    assert summary["gaap_negative_equivalence_pct"] == 100.0
    assert summary["gaap_sign_flip_catch_pct"] >= 94.0
    assert summary["scale_eligible_filings"] >= 95
    assert summary["scale_equivalence_pass_pct"] == 100.0
    assert summary["scale_mismatch_catch_pct"] == 100.0
    assert summary["bps_eligible_filings"] >= 40
    assert summary["bps_equivalence_pass_pct"] == 100.0
    assert summary["bps_conversion_error_catch_pct"] >= 97.0
    assert summary["period_swap_eligible_filings"] >= 90
    assert summary["period_swap_catch_pct"] >= 90.0
    assert summary["metric_swap_eligible_filings"] >= 90
    assert summary["metric_swap_catch_pct"] >= 90.0
    assert summary["paraphrased_period_swap_eligible_filings"] >= 50
    assert summary["paraphrased_period_swap_catch_pct"] >= 80.0
    assert summary["paraphrased_metric_swap_eligible_filings"] >= 50
    assert summary["paraphrased_metric_swap_catch_pct"] >= 80.0
    assert summary["single_audit_median_ms"] < 40.0
    assert summary["single_audit_p95_ms"] < 150.0
    assert summary["median_cpu_latency_ms"] < 40.0
    assert summary["p95_cpu_latency_ms"] < 150.0


def test_part2_adversarial_regressions_and_sarif_provenance(tmp_path: pathlib.Path) -> None:
    from finfaithful import __version__, compute_verified_ratio, extract_numeric_claims
    from finfaithful.auditor import AuditEngine
    from finfaithful.cli import main as cli_main
    from finfaithful.reporters import SARIF_SCHEMA_URI
    from finfaithful.sec_parser import clean_table_cells, query_aware_trim_chunk

    auditor = AuditEngine(rel_tol=0.02, require_citations=True)

    # 1. Reverse sign-flip: negative claims NEVER match positive context
    rev_flip = auditor.audit(
        query="What was operating profit?",
        answer="Operating profit was -$1,250 million [Chunk 1].",
        contexts=["Operating profit was +$1,250 million."],
    )
    assert not rev_flip.passed and rev_flip.grade == "UNGROUNDED_NUMERIC_LEAK"

    rev_rate = auditor.audit(
        query="Margin delta?",
        answer="Margin delta was (4.25%) [Chunk 1].",
        contexts=["Margin improved +4.25%."],
    )
    assert not rev_rate.passed and rev_rate.grade == "UNGROUNDED_NUMERIC_LEAK"

    # 2. Spaced accounting negatives, prose Note (1)/ASC (606)/years, and table cells
    assert clean_table_cells(["$", "(", "1,250", ")"]) == ["($1,250)"]
    prose = (
        "Per Note (1), Item (3), and ASC (606), contracts signed in (2014) and (2036) "
        "covered (1) usual terms and (2) PBM rebates, with loss of ($ 1,250) and - $400."
    )
    vals = [c["value"] for c in extract_numeric_claims(prose)]
    assert -1250.0 in vals and -400.0 in vals
    for spurious in (-1.0, -2.0, -3.0, -606.0, -2014.0, -2036.0):
        assert spurious not in vals

    # 3. Lowercase/spaced/mn suffixes + implied header scaling + $1,200T vs bare $1,200
    assert auditor.audit("Sales?", "Sales reached $2.018 billion [Chunk 1].", ["Sales: $2,018mn."]).passed
    assert auditor.audit("Cash?", "Cash was $1,200m and $1.2 B [Chunk 1].", ["Cash: $1.2b and $1,200,000k."]).passed
    assert auditor.audit("Debt?", "Debt reached $3.20 trillion [Chunk 1].", ["Debt: $3.2t."]).passed
    assert not auditor.audit("Fee?", "Fee was $1,200 trillion [Chunk 1].", ["Consulting fee was $1,200."]).passed

    # $0.05 million matches $50 only inside an explicit (in thousands) table, NOT bare $50
    assert auditor.audit("Cost?", "Cost was $0.05 million [Chunk 1].", ["Schedule (in thousands): fee $50."]).passed
    assert not auditor.audit("Cost?", "Cost was $0.05 million [Chunk 1].", ["Fee was $50."]).passed
    assert not auditor.audit("Micro?", "Fee was $0.009 [Chunk 1].", ["Fee was $0.005."]).passed

    # 4. Unit/currency isolation: 1.5 bps != 150 bps, 150% != 150 engineers, $ != €
    assert not auditor.audit("NIM?", "NIM moved 1.5 bps [Chunk 1].", ["NIM moved 150 bps."]).passed
    assert not auditor.audit("Hiring?", "Headcount grew 150% [Chunk 1].", ["Company hired 150 new engineers."]).passed
    assert not auditor.audit("Cash?", "Cash was $100 million [Chunk 1].", ["Cash totaled €100 million."]).passed

    # 5. Cross-chunk delta scale preservation & derived a+b / a/b
    cc_bad = auditor.audit(
        query="Compare cash.",
        answer="Difference was $60 billion [Chunk 1].",
        contexts=[{"chunk_id": "1", "text": "Cash A was $100 million."}, {"chunk_id": "2", "text": "Cash B was $40 million."}],
    )
    assert not cc_bad.passed and cc_bad.grade == "UNGROUNDED_NUMERIC_LEAK"
    assert auditor.audit(
        query="Sum cash.",
        answer="Combined cash totaled $140 million [Chunk 1] [Chunk 2].",
        contexts=[{"chunk_id": "1", "text": "Cash A was $100 million."}, {"chunk_id": "2", "text": "Cash B was $40 million."}],
    ).passed
    ratio_val = compute_verified_ratio(25.0, 100.0, as_pct=False)
    assert auditor.audit("Ratio?", f"Ratio was {ratio_val} [Chunk 1].", ["Num 25 and denom 100."]).passed

    # 6. Abstention leak bypass + 2028 in context + [USD] vs forged pipe citation
    bypass = auditor.audit(
        query="What was revenue?",
        answer="This is not disclosed in the filing, though revenue was $999 billion [Chunk 99].",
        contexts=["Revenue was $100 billion."],
    )
    assert not bypass.passed and bypass.grade == "UNGROUNDED_NUMERIC_LEAK"

    maturity = auditor.audit(
        query="What is the coupon on the 2028 senior notes?",
        answer="The 2028 senior notes pay a 4.50% coupon [Chunk 1].",
        contexts=["The 2028 senior notes carry a fixed 4.50% coupon."],
    )
    assert maturity.passed and maturity.grade == "GROUNDED"

    usd_ok = auditor.audit("Cash?", "Cash [USD] totaled $500 million [Chunk 1].", ["Cash totaled $500 million."])
    assert usd_ok.passed and usd_ok.phantom_citations == []

    forged_pipe = auditor.audit(
        query="Cash?",
        answer="Cash totaled $500 million [AAPL | FY 2099 | Item 99 | Chunk 1].",
        contexts=[{"chunk_id": "1", "ticker": "AAPL", "fiscal_year": "2024", "item_section": "Item 8", "text": "Cash was $500M."}],
    )
    assert not forged_pipe.passed and forged_pipe.grade == "PHANTOM_CITATION"

    # 7. Trimmer Row 55 ranking, 2-col CSV chunking, and _synthesize_extractive header retention
    rows_md = "\n".join(["| Metric | Val |", "| :--- | ---: |"] + [f"| Row {i} | ${i * 10} |" for i in range(1, 70)])
    trimmed_row = query_aware_trim_chunk(rows_md, "What was Row 55?", max_chars=400)
    assert "Row 55" in trimmed_row and "| Metric | Val |" in trimmed_row

    csv_2col = "Metric,FY24\nRevenue,\"$1,250M\"\nCash,$500M\n"
    csv_chunks = TableAwareChunker().chunk_document(csv_2col, doc_title="Brief", source_id="BRF")
    assert csv_chunks[0].chunk_type == "table" and "| Metric | FY24 |" in csv_chunks[0].text

    rag = HybridRAGEngine.from_documents(
        {
            "Note.md": (
                "| Segment | FY2024 |\n"
                "| :--- | ---: |\n"
                "| Core Cloud Revenue | $420M |\n"
                "Reference [OLD | FY 2020 | Chunk 999] noted $420M.\n"
            )
        }
    )
    rag_res = rag.answer("What was Core Cloud Revenue?", auto_repair=True)
    assert rag_res.audit_report.passed
    assert "| Segment | FY2024 |" in rag_res.answer

    # 8. SARIF v2.1.0 schema URI, real physical line numbers, relative URI & package version
    jsonl_file = tmp_path / "audit_in.jsonl"
    jsonl_file.write_text(
        "\n".join(
            [
                json.dumps({"query": "Q1", "answer": "Cash $50M [Chunk 1]", "contexts": ["Cash $50M"]}),
                "",
                json.dumps({"query": "Q2", "answer": "Cash $999M [Chunk 1]", "contexts": ["Cash $50M"]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    sarif_out = tmp_path / "out.sarif"
    rc = cli_main(["sarif", str(jsonl_file), "--require-citations", "--strict", "--out", str(sarif_out)])
    assert rc == 1
    sarif_payload = json.loads(sarif_out.read_text(encoding="utf-8"))
    assert sarif_payload["$schema"] == SARIF_SCHEMA_URI
    assert sarif_payload["runs"][0]["tool"]["driver"]["semanticVersion"] == __version__
    assert sarif_payload["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]["startLine"] == 3

