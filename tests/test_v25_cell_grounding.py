"""Tests for v2.5 structured TableCell binding, DerivationDAG, 4-state verdicts & tiered tolerances."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

from finfaithful import AuditEngine, AuditResult, TableCell, normalize_period, summary_to_sarif
from finfaithful.cli import main as cli_main
from finfaithful.table_index import extract_table_cells_from_chunks


def test_normalize_period_canonical_forms() -> None:
    assert normalize_period("FY 2023") == "FY2023"
    assert normalize_period("Fiscal Year 2024") == "FY2024"
    assert normalize_period("Q3 2024") == "Q3 2024"
    assert normalize_period("Nine Months Ended September 30, 2023") == "9M 2023"
    assert normalize_period("Three Months Ended September 30, 2023") == "Q3 2023"
    assert normalize_period("Twelve Months Ended December 31, 2022") == "FY2022"


def test_table_cell_parsing_markdown_html_and_sec_multiline() -> None:
    md_chunk = {
        "chunk_id": "1",
        "text": (
            "# Income Statement ($ in millions)\n\n"
            "| Line Item | FY2023 | FY2022 |\n"
            "| :--- | ---: | ---: |\n"
            "| Total Revenue | $10,500 | $9,200 |\n"
            "| Operating Income | $2,100 | $1,840 |\n"
        ),
    }
    html_chunk = {
        "chunk_id": "2",
        "text": (
            "(in thousands)\n"
            "<table><tr><th>Item</th><th>Q3 2024</th><th>Q3 2023</th></tr>"
            "<tr><td>Cash Equivalents</td><td>4,200</td><td>3,800</td></tr></table>"
        ),
    }
    sec_multiline = {
        "chunk_id": "3",
        "text": (
            "CONSOLIDATED BALANCE SHEETS\n"
            "$ in millions, except per share data\n"
            "December 2,\n"
            "2022\n"
            "December 3,\n"
            "2021\n"
            "Cash and cash equivalents.......... $\n"
            "876,560\n"
            "$\n"
            "1,117,400\n"
            "Purchases of property and equipment\n"
            "(442)\n"
            "(348)\n"
        ),
    }

    cells = extract_table_cells_from_chunks([md_chunk, html_chunk, sec_multiline])
    assert any(isinstance(c, TableCell) and c.row_label == "Total Revenue" and c.period_norm == "FY2023" and c.canonical_value == 10.5e9 for c in cells)
    assert any(c.table_id.startswith("Chunk 2_html") and c.row_label == "Cash Equivalents" and c.period_norm == "Q3 2024" and c.canonical_value == 4.2e6 for c in cells)
    assert any(c.row_label == "Cash and cash equivalents" and c.period_norm == "FY2022" and c.canonical_value == 876_560e6 for c in cells)
    assert any(c.row_label == "Purchases of property and equipment" and c.is_cash_outflow_row and c.value == -442.0 for c in cells)

    auditor = AuditEngine(require_citations=True)
    html_ok = auditor.audit("What were Cash Equivalents in Q3 2024?", "Cash Equivalents were $4,200 thousand in Q3 2024 [Chunk 2].", [html_chunk])
    assert html_ok.passed and html_ok.claim_traces[0].verdict == "GROUNDED"


def test_period_swap_and_metric_swap_refuted_with_provenance() -> None:
    auditor = AuditEngine(require_citations=True)
    ctx = [
        {
            "chunk_id": "1",
            "text": (
                "# Segment Financials ($ in millions)\n\n"
                "| Metric | FY2023 | FY2022 |\n"
                "| :--- | ---: | ---: |\n"
                "| Total Revenue | $12,400 | $10,800 |\n"
                "| Cost of Sales | $7,200 | $6,500 |\n"
                "| Net Income | $2,600 | $1,950 |\n"
            ),
        }
    ]

    period_swap = auditor.audit(
        query="What was Total Revenue in FY2023?",
        answer="In FY2023, Total Revenue was $10,800 million [Chunk 1].",
        contexts=ctx,
    )
    assert not period_swap.passed
    assert period_swap.verdict_counts["REFUTED"] == 1
    tr_ps = period_swap.claim_traces[0]
    assert tr_ps.verdict == "REFUTED"
    assert tr_ps.conflict_reason == "period_swap"
    assert tr_ps.expected_value == "$12,400"
    assert tr_ps.row_label == "Total Revenue"

    metric_swap = auditor.audit(
        query="What was Net Income in FY2023?",
        answer="In FY2023, Net Income was $7,200 million [Chunk 1].",
        contexts=ctx,
    )
    assert not metric_swap.passed
    assert metric_swap.verdict_counts["REFUTED"] == 1
    tr_ms = metric_swap.claim_traces[0]
    assert tr_ms.verdict == "REFUTED"
    assert tr_ms.conflict_reason == "metric_swap"
    assert tr_ms.expected_value == "$2,600"


def test_derivation_dag_horizontal_vertical_and_3op_ratios() -> None:
    auditor = AuditEngine(require_citations=True)
    ctx = [
        {
            "chunk_id": "1",
            "text": (
                "# Financial Summary ($ in millions)\n\n"
                "| Metric | FY2023 | FY2022 | FY2021 |\n"
                "| :--- | ---: | ---: | ---: |\n"
                "| Total Revenue | $20,000 | $16,000 | $10,000 |\n"
                "| Operating Income | $4,400 | $3,200 | $1,800 |\n"
                "| Depreciation and Amortization | $600 | $500 | $400 |\n"
                "| Operating Cash Flow | $5,100 | $4,100 | $2,500 |\n"
                "| Purchases of Property | $(1,300) | $(900) | $(700) |\n"
                "| Total Current Assets | $9,000 | $8,200 | $7,000 |\n"
                "| Inventories | $1,640 | $1,500 | $1,400 |\n"
                "| Total Current Liabilities | $4,600 | $4,100 | $3,500 |\n"
                "| Total Assets | $25,000 | $23,000 | $21,000 |\n"
                "| Net Income | $3,600 | $2,800 | $1,900 |\n"
            ),
        }
    ]

    ans = (
        "YoY revenue growth was 25.0% and multi-year CAGR was 41.42% on FY2023 revenue delta of $4,000 million [Chunk 1]. "
        "EBITDA reached $5,000 million, FCF stood at $3,800 million, operating margin hit 22.0% (up 2.0%), "
        "quick ratio was 1.60, and ROA on average assets equaled 15.0% [Chunk 1]."
    )
    res = auditor.audit(query="Compute growth, CAGR, EBITDA, FCF, operating margin, quick ratio, and ROA.", answer=ans, contexts=ctx)
    assert isinstance(res, AuditResult)
    assert res.passed is True
    assert res.grade == "GROUNDED"
    assert res.verdict_counts["DERIVED_VERIFIED"] == len(res.claim_traces) == 9
    assert all(t.formula_str for t in res.claim_traces)


def test_tiered_strict_vs_relaxed_tolerances_and_list_marker_isolation() -> None:
    strict_auditor = AuditEngine(strictness="strict", require_citations=True)
    relaxed_auditor = AuditEngine(strictness="relaxed", rel_tol=0.025, require_citations=True)
    ctx = [{"chunk_id": "1", "text": "Total capitalization stood at $3,200 billion in FY2024."}]

    # $3.264T differs from $3,200B by 2.0% -> blocked in strict, allowed in relaxed
    rep_strict = strict_auditor.audit("Cap?", "Market cap was $3.264 trillion [Chunk 1].", ctx)
    assert not rep_strict.passed and rep_strict.claim_traces[0].verdict == "UNVERIFIED"

    rep_relaxed = relaxed_auditor.audit("Cap?", "Market cap was $3.264 trillion [Chunk 1].", ctx)
    assert rep_relaxed.passed and rep_relaxed.claim_traces[0].verdict == "GROUNDED"

    # Inline enumerated lists "(1) ... (2) ..." and GAAP loss laundering prevention
    enum_ok = strict_auditor.audit(
        query="List risk factors.",
        answer="Key factors: (1) pricing pressure and (2) litigation totaling $4.3 billion [Chunk 1].",
        contexts=[{"chunk_id": "1", "text": "Litigation settlement reserve was $4.3 billion."}],
    )
    assert enum_ok.passed and len(enum_ok.claim_traces) == 1

    # Arbitrary table sums must never launder a direct literal opposite-sign GAAP flip
    ctx_gaap = (
        "# Statement ($ in millions)\n"
        "| Item | FY2023 |\n"
        "| :--- | ---: |\n"
        "| Current Assets | $15,754 |\n"
        "| Raw Materials | $1,227 |\n"
        "| Special Charge | $(16,820) |\n"
    )
    no_launder = strict_auditor.audit("Verify gain.", "Reported positive gain totaled +$16,820 million [Chunk 1].", [ctx_gaap])
    assert not no_launder.passed and no_launder.claim_traces[0].verdict == "REFUTED"


def test_sarif_provenance_cli_strictness_and_zero_heavy_core_imports(tmp_path: pathlib.Path, capsys) -> None:
    auditor = AuditEngine(strictness="strict", require_citations=True)
    ctx = [{"chunk_id": "1", "text": "| Metric | FY2024 | FY2023 |\n| :--- | ---: | ---: |\n| Net Income | $2,000 | $1,500 |"}]
    bad = auditor.audit("Net Income FY2024?", "In FY2024, Net Income was $1,500 [Chunk 1].", ctx)
    d = bad.to_dict()
    assert "verdict_counts" in d and d["strictness"] == "strict"
    assert d["claim_traces"][0]["verdict"] == "REFUTED" and d["claim_traces"][0]["expected_value"] == "$2,000"

    jsonl_p = tmp_path / "swap.jsonl"
    jsonl_p.write_text(json.dumps({"query": "Net Income FY2024?", "answer": "In FY2024, Net Income was $1,500 [Chunk 1].", "contexts": ctx}) + "\n", encoding="utf-8")
    batch = auditor.audit_jsonl(jsonl_p)
    sarif = summary_to_sarif(batch)
    res0 = sarif["runs"][0]["results"][0]
    assert "REFUTED" in res0["message"]["text"] and res0["properties"]["claim_provenance"][0]["expected_value"] == "$2,000"

    # CLI --strictness relaxed passes a 2.0% literal difference when explicit table says $3,200B vs $3.264T
    j2 = tmp_path / "rel.jsonl"
    j2.write_text(json.dumps({"query": "Cap?", "answer": "Cap was $3.264 trillion [Chunk 1].", "contexts": ["Cap $3,200 billion."]}) + "\n", encoding="utf-8")
    assert cli_main(["audit-jsonl", str(j2), "--strictness", "strict", "--strict"]) == 1
    capsys.readouterr()
    assert cli_main(["audit-jsonl", str(j2), "--strictness", "relaxed", "--strict"]) == 0
    capsys.readouterr()

    # Core AuditEngine must remain 100% zero-heavy-ML dependency
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from finfaithful import AuditEngine; "
                "e = AuditEngine(); r = e.audit('Rev?', 'Revenue was $10M [Chunk 1].', ['Revenue $10M']); "
                "assert r.passed; "
                "heavy = {'numpy', 'pandas', 'rank_bm25', 'sklearn', 'openai', 'torch'} & set(sys.modules); "
                "assert not heavy, f'Unexpected heavy imports: {heavy}'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_paraphrased_period_and_metric_swaps() -> None:
    auditor = AuditEngine(strictness="strict", require_citations=True)
    ctx = [
        {
            "chunk_id": "1",
            "text": (
                "Consolidated Statements of Income ($ in millions)\n"
                "| Line Item | Fiscal Year Ended December 31, 2022 | Fiscal Year Ended December 31, 2021 |\n"
                "| :--- | ---: | ---: |\n"
                "| Total Net Revenues | $17,606 | $15,785 |\n"
                "| Cost of Products Sold | $6,200 | $5,400 |\n"
                "| Net Income | $4,756 | $4,822 |\n"
            ),
        }
    ]

    # Natural LLM paraphrases ("sales" for Total Net Revenues, "in 2022" for Fiscal Year Ended Dec 31, 2022)
    ok_sales = auditor.audit("What were sales in 2022?", "Sales totaled $17,606 million in 2022 [Chunk 1].", ctx)
    assert ok_sales.passed and ok_sales.claim_traces[0].verdict == "GROUNDED"

    ok_earnings = auditor.audit("Net earnings in 2022?", "Net earnings reached $4,756 million in 2022 [Chunk 1].", ctx)
    assert ok_earnings.passed and ok_earnings.claim_traces[0].verdict == "GROUNDED"

    # Paraphrased Period-Swap: 2021 sales figure claimed in 2022
    ps_bad = auditor.audit("What were sales in 2022?", "Sales totaled $15,785 million in 2022 [Chunk 1].", ctx)
    assert not ps_bad.passed
    assert ps_bad.claim_traces[0].verdict == "REFUTED"
    assert ps_bad.claim_traces[0].conflict_reason == "period_swap"

    # Paraphrased Metric-Swap: 2022 COGS claimed as net earnings in 2022
    ms_bad = auditor.audit("Net earnings in 2022?", "Net earnings reached $6,200 million in 2022 [Chunk 1].", ctx)
    assert not ms_bad.passed
    assert ms_bad.claim_traces[0].verdict == "REFUTED"
    assert ms_bad.claim_traces[0].conflict_reason == "metric_swap"


def test_subtle_fabrication_and_anti_laundering_guards() -> None:
    auditor = AuditEngine(strictness="strict", require_citations=True)
    ctx = [
        {
            "chunk_id": "1",
            "text": (
                "Consolidated Statements ($ in millions)\n"
                "| Metric | FY2022 | FY2021 | FY2020 |\n"
                "| :--- | ---: | ---: | ---: |\n"
                "| Total Net Revenues | $6,489 | $7,500 | $7,017 |\n"
                "| Capital Expenditures | $(116) | $(131) | $(155) |\n"
                "| Net Income | $1,503 | $1,848 | $1,200 |\n"
                "| Amortization Expense | $40 | $45 | $35 |\n"
                "| Net Cash Used in Financing | $2,000 | $2,100 | $1,900 |\n"
                "| Total Assets | $20,000 | $19,000 | $18,000 |\n"
            ),
        }
    ]

    # Genuine 3-yr avg CapEx % = avg(1.788%, 1.747%, 2.209%) = 1.91% -> 1.9% passes
    ok_avg = auditor.audit(
        "What is the FY2020 - FY2022 3 year average of capex as a % of revenue?",
        "The three-year average capex as a % of revenue is 1.9% [Chunk 1].",
        ctx,
    )
    assert ok_avg.passed and ok_avg.claim_traces[0].verdict == "DERIVED_VERIFIED"

    # Subtle fabrications (+7%, -12%, +23%) MUST NOT pass via unrelated single-year ratio or Amortization/Financing
    for fake_pct in ("2.03%", "1.67%", "2.34%"):
        rep = auditor.audit(
            "What is the FY2020 - FY2022 3 year average of capex as a % of revenue?",
            f"The three-year average capex as a % of revenue is {fake_pct} [Chunk 1].",
            ctx,
        )
        assert not rep.passed, f"Subtle fabrication {fake_pct} was wrongly accepted: {rep.claim_traces}"

    # Literal +7% / -12% / +23% magnitude Perturbations on bound revenue cell blocked
    for fake_rev in ("$6,943 million", "$5,710 million", "$7,981 million"):
        rep_r = auditor.audit("What was FY2022 total revenue?", f"In FY2022, revenue was {fake_rev} [Chunk 1].", ctx)
        assert not rep_r.passed and rep_r.claim_traces[0].verdict == "REFUTED"
        assert rep_r.claim_traces[0].conflict_reason == "value_mismatch"
