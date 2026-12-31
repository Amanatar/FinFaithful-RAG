"""SARIF v2.1.0, GitHub PR Markdown, and standalone HTML Audit Lineage reporters."""

from __future__ import annotations

import html
import json
import pathlib
from typing import Any, Dict, List, Optional, Union

from finfaithful.auditor import AuditReport, BatchAuditSummary

SARIF_SCHEMA_URI = "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/main/sarif-2.1/schema/sarif-schema-2.1.0.json"

_SARIF_RULES = [
    {
        "id": "FF001",
        "name": "UngroundedNumericLeak",
        "shortDescription": {"text": "LLM response emitted ungrounded numeric figures not supported by retrieved context."},
        "defaultConfiguration": {"level": "error"},
        "helpUri": "https://github.com/Amanatar/FinFaithful-RAG",
    },
    {
        "id": "FF002",
        "name": "PhantomCitation",
        "shortDescription": {"text": "LLM response referenced nonexistent chunk tags or lacked verifiable inline citations."},
        "defaultConfiguration": {"level": "error"},
        "helpUri": "https://github.com/Amanatar/FinFaithful-RAG",
    },
    {
        "id": "FF003",
        "name": "AdversarialTrapMissed",
        "shortDescription": {"text": "LLM answered an out-of-scope or future-period trap without abstaining."},
        "defaultConfiguration": {"level": "error"},
        "helpUri": "https://github.com/Amanatar/FinFaithful-RAG",
    },
]

_GRADE_TO_RULE = {
    "UNGROUNDED_NUMERIC_LEAK": "FF001",
    "PHANTOM_CITATION": "FF002",
    "ADVERSARIAL_TRAP_MISSED": "FF003",
}


def _artifact_location(source_uri: str) -> Dict[str, str]:
    cleaned = (source_uri or "eval_outputs.jsonl").replace("\\", "/")
    p = pathlib.PurePosixPath(cleaned)
    # Windows drive paths (`C:/...`) or POSIX `/...` must not declare %SRCROOT%
    if p.is_absolute() or (len(cleaned) >= 2 and cleaned[1] == ":"):
        return {"uri": pathlib.Path(source_uri).as_uri() if ":" in cleaned or cleaned.startswith("/") else cleaned}
    return {"uri": cleaned, "uriBaseId": "%SRCROOT%"}


def summary_to_sarif(
    summary: BatchAuditSummary,
    source_uri: str = "eval_outputs.jsonl",
    version: Optional[str] = None,
) -> Dict[str, Any]:
    """Convert a BatchAuditSummary into GitHub Code Scanning SARIF v2.1.0 JSON."""
    if version is None:
        from finfaithful import __version__

        version = __version__

    artifact_loc = _artifact_location(source_uri)
    results: List[Dict[str, Any]] = []
    for idx, fail in enumerate(summary.failures, 1):
        grade = str(fail.get("grade", "UNGROUNDED_NUMERIC_LEAK"))
        rule_id = _GRADE_TO_RULE.get(grade, "FF001")
        reasons = "; ".join(fail.get("reasons") or []) or grade
        start_line = max(1, int(fail.get("source_line") or idx))
        msg = (
            f"[{grade}] Query: {fail.get('query', '')!r} | "
            f"Reasons: {reasons} | "
            f"Ungrounded: {fail.get('ungrounded_claims', [])} | "
            f"Phantom citations: {fail.get('phantom_citations', [])}"
        )
        results.append(
            {
                "ruleId": rule_id,
                "level": "error",
                "message": {"text": msg},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": artifact_loc,
                            "region": {"startLine": start_line},
                        }
                    }
                ],
                "properties": {
                    "grade": grade,
                    "ungrounded_claims": fail.get("ungrounded_claims", []),
                    "phantom_citations": fail.get("phantom_citations", []),
                },
            }
        )

    return {
        "$schema": SARIF_SCHEMA_URI,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "FinFaithful Guardrail Auditor",
                        "semanticVersion": version,
                        "informationUri": "https://github.com/Amanatar/FinFaithful-RAG",
                        "rules": _SARIF_RULES,
                    }
                },
                "results": results,
            }
        ],
    }


def summary_to_markdown(summary: BatchAuditSummary, title: str = "FinFaithful Guardrail Audit") -> str:
    """Render a clean Markdown scorecard + failing items table suitable for GitHub Actions PR comments."""
    trap_str = (
        f"{summary.abstention_accuracy_on_traps_pct:.1f}%"
        if summary.abstention_accuracy_on_traps_pct is not None
        else "N/A"
    )
    status_word = "PASSED" if summary.passed_items == summary.total_items else "FAILED"
    lines = [
        f"## {title} — **{status_word}**",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Total Audited Items | `{summary.total_items}` |",
        f"| Passed Guardrail Rate | **`{summary.pass_rate_pct:.1f}%`** (`{summary.passed_items}/{summary.total_items}`) |",
        f"| Numeric Grounded Rate | `{summary.numeric_grounded_rate_pct:.1f}%` |",
        f"| Phantom Citations Detected | `{summary.phantom_citation_count}` |",
        f"| Trap Abstention Accuracy | `{trap_str}` |",
        f"| Mean Audit Latency | `{summary.mean_latency_ms:.3f} ms/item` |",
    ]
    if summary.failures:
        lines.extend(
            [
                "",
                "### Failed Guardrail Items",
                "",
                "| Line | Grade | Query | Ungrounded Claims | Phantom Citations |",
                "| :---: | :--- | :--- | :--- | :--- |",
            ]
        )
        for idx, fail in enumerate(summary.failures[:25], 1):
            line_no = fail.get("source_line") or idx
            q = str(fail.get("query", "")).replace("|", "/")[:80]
            ug = ", ".join(fail.get("ungrounded_claims") or []) or "—"
            ph = ", ".join(fail.get("phantom_citations") or []) or "—"
            lines.append(f"| {line_no} | `{fail.get('grade')}` | {q} | `{ug}` | `{ph}` |")
    return "\n".join(lines)


def render_html_report(
    payload: Union[AuditReport, BatchAuditSummary],
    title: str = "FinFaithful Claim Lineage & Audit Report",
) -> str:
    """Render a zero-dependency standalone dark archival HTML audit trace."""
    if isinstance(payload, AuditReport):
        reports = [payload.to_dict()]
        pass_pct = 100.0 if payload.passed else 0.0
        mean_ms = payload.latency_ms
        total = 1
        passed = 1 if payload.passed else 0
    else:
        reports = list(payload.failures)
        pass_pct = payload.pass_rate_pct
        mean_ms = payload.mean_latency_ms
        total = payload.total_items
        passed = payload.passed_items

    rows_html: List[str] = []
    for idx, rep in enumerate(reports, 1):
        grade = html.escape(str(rep.get("grade", "UNKNOWN")))
        badge_cls = "ok" if rep.get("passed") else "bad"
        q = html.escape(str(rep.get("query", "")))
        ans = html.escape(str(rep.get("answer", "")))
        traces = rep.get("claim_traces") or []
        trace_rows = "".join(
            f"<tr>"
            f"<td class='mono'>{html.escape(str(t.get('claim', '')))}</td>"
            f"<td><span class='pill {'ok' if t.get('grounded') else 'bad'}'>{'GROUNDED' if t.get('grounded') else 'LEAK'}</span></td>"
            f"<td class='mono'>{html.escape(str(t.get('match_type', '')))}</td>"
            f"<td class='mono'>{html.escape(str(t.get('source_chunk_id') or '-'))}</td>"
            f"<td>{html.escape(str(t.get('derivation') or '-'))}</td>"
            f"</tr>"
            for t in traces
        )
        traces_block = (
            f"<table><thead><tr><th>Claim</th><th>Status</th><th>Match Type</th><th>Chunk</th><th>Mathematical / Provenance Trace</th></tr></thead>"
            f"<tbody>{trace_rows}</tbody></table>"
            if trace_rows
            else "<p class='muted'>No numeric claims extracted in response.</p>"
        )
        rows_html.append(
            f"<section class='card'>"
            f"<div class='card-top'><span class='mono'>Item #{idx}</span><span class='pill {badge_cls}'>{grade}</span></div>"
            f"<h3>{q}</h3>"
            f"<pre class='ans'>{ans}</pre>"
            f"{traces_block}"
            f"</section>"
        )

    body_content = "\n".join(rows_html) if rows_html else "<section class='card'><p>All items passed guardrail checks with 0 failures.</p></section>"
    summary_json = html.escape(json.dumps({"total": total, "passed": passed, "pass_rate_pct": pass_pct}, indent=2))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #090b0f; color: #f2f0eb; margin: 0; padding: 28px 20px 60px; line-height: 1.5; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  header {{ border-bottom: 1px solid rgba(255,255,255,0.1); padding-bottom: 18px; margin-bottom: 22px; }}
  h1 {{ font-size: 26px; margin: 0 0 6px; }}
  .muted {{ color: #8c93a3; font-size: 13px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 22px; }}
  .kpi, .card {{ background: #11151d; border: 1px solid rgba(255,255,255,0.09); border-radius: 10px; padding: 16px; }}
  .card {{ margin-bottom: 16px; }}
  .card-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
  .pill {{ font-family: ui-monospace, monospace; font-size: 11px; padding: 3px 9px; border-radius: 999px; font-weight: 600; }}
  .ok {{ background: rgba(16,185,129,0.14); color: #34d399; border: 1px solid rgba(16,185,129,0.35); }}
  .bad {{ background: rgba(248,113,113,0.14); color: #f87171; border: 1px solid rgba(248,113,113,0.35); }}
  .ans {{ background: #0a0c10; border: 1px solid rgba(255,255,255,0.07); border-radius: 8px; padding: 12px; white-space: pre-wrap; font-size: 13px; margin: 10px 0 14px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid rgba(255,255,255,0.08); }}
  th {{ font-size: 11px; text-transform: uppercase; color: #8c93a3; font-family: ui-monospace, monospace; }}
</style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="mono" style="color:#34d399;">FINFAITHFUL GUARDRAIL TRACE</div>
      <h1>{html.escape(title)}</h1>
      <p class="muted">Zero-API deterministic financial numeric, GAAP, citation, and formula lineage verification.</p>
    </header>
    <div class="kpis">
      <div class="kpi"><div class="muted">Audited Items</div><div style="font-size:24px;font-weight:700;">{passed} / {total}</div></div>
      <div class="kpi"><div class="muted">Pass Rate</div><div style="font-size:24px;font-weight:700;color:#34d399;">{pass_pct:.1f}%</div></div>
      <div class="kpi"><div class="muted">Mean Audit Latency</div><div style="font-size:24px;font-weight:700;">{mean_ms:.3f} ms</div></div>
    </div>
    {body_content}
    <details style="margin-top:20px;"><summary class="muted">Summary Metadata</summary><pre class="ans">{summary_json}</pre></details>
  </div>
</body>
</html>
"""
