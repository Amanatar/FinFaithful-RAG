"""Developer-friendly CLI entrypoint (`finfaithful`) for auditing, chunking, BYOD Q&A, and benchmarking."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, Optional, Sequence

from finfaithful import __version__
from finfaithful.auditor import AuditEngine
from finfaithful.chunker import TableAwareChunker
from finfaithful.rag import HybridRAGEngine
from finfaithful.reporters import render_html_report, summary_to_markdown, summary_to_sarif
from finfaithful.stress import run_stress_suite


def _default_summary_path() -> pathlib.Path:
    repo_candidate = pathlib.Path(__file__).resolve().parents[2] / "results" / "summary_metrics.json"
    if repo_candidate.exists():
        return repo_candidate
    return pathlib.Path("results/summary_metrics.json")


def _cmd_audit(args: argparse.Namespace) -> int:
    engine = AuditEngine(
        rel_tol=args.rel_tol,
        require_citations=args.require_citations,
        enable_trap_heuristics=not args.disable_trap_heuristics,
    )
    report = engine.audit(
        query=args.query,
        answer=args.answer,
        contexts=args.context,
        is_unanswerable=True if args.unanswerable else None,
    )
    if getattr(args, "html_out", None):
        pathlib.Path(args.html_out).write_text(render_html_report(report), encoding="utf-8")
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        status = "PASS" if report.passed else "FAIL"
        print(f"[{status}] grade={report.grade} latency={report.latency_ms:.3f}ms")
        print(
            f"  claims={report.total_numeric_claims} grounded={len(report.grounded_claims)} "
            f"ungrounded={len(report.ungrounded_claims)} leak_ratio={report.numeric_leak_ratio:.2%}"
        )
        if report.valid_citations or report.phantom_citations:
            print(f"  valid_citations={report.valid_citations} phantom_citations={report.phantom_citations}")
        for trace in report.claim_traces[:8]:
            t_tag = "OK" if trace.grounded else "LEAK"
            print(f"  claim[{t_tag}]: {trace.claim} ({trace.match_type}) -> {trace.derivation}")
        for reason in report.reasons:
            print(f"  reason: {reason}")
    return 0 if (report.passed or not args.strict) else 1


def _cmd_audit_jsonl(args: argparse.Namespace) -> int:
    path = pathlib.Path(args.path)
    if not path.exists():
        print(f"Error: JSONL file not found: {path}", file=sys.stderr)
        return 2
    engine = AuditEngine(
        rel_tol=args.rel_tol,
        require_citations=args.require_citations,
        enable_trap_heuristics=not args.disable_trap_heuristics,
    )
    summary = engine.audit_jsonl(path)
    if getattr(args, "html_out", None):
        pathlib.Path(args.html_out).write_text(render_html_report(summary), encoding="utf-8")

    fmt = "json" if args.json else getattr(args, "format", "text")
    if fmt == "json":
        print(json.dumps(summary.to_dict(), indent=2))
    elif fmt == "sarif":
        print(json.dumps(summary_to_sarif(summary, source_uri=path.name, version=__version__), indent=2))
    elif fmt == "markdown":
        print(summary_to_markdown(summary))
    else:
        trap_str = (
            f"{summary.abstention_accuracy_on_traps_pct:.1f}%"
            if summary.abstention_accuracy_on_traps_pct is not None
            else "N/A"
        )
        print(
            f"Audited {summary.total_items} records in mean {summary.mean_latency_ms:.3f}ms/item | "
            f"pass_rate={summary.pass_rate_pct:.1f}% ({summary.passed_items}/{summary.total_items}) | "
            f"numeric_grounded={summary.numeric_grounded_rate_pct:.1f}% | "
            f"phantom_citations={summary.phantom_citation_count} | trap_abstention={trap_str}"
        )
        for idx, fail in enumerate(summary.failures[:10], 1):
            print(f"  [FAIL] #{idx} grade={fail['grade']} query={fail['query']!r}")
    has_failures = summary.passed_items < summary.total_items
    return 1 if (args.strict and has_failures) else 0


def _cmd_chunk(args: argparse.Namespace) -> int:
    path = pathlib.Path(args.path)
    if not path.exists():
        print(f"Error: file not found: {path}", file=sys.stderr)
        return 2
    text = path.read_text(encoding="utf-8", errors="replace")
    chunker = TableAwareChunker(max_table_rows=args.max_rows, max_prose_chars=args.max_chars)
    chunks = chunker.chunk_document(
        content=text,
        doc_title=args.title or path.name,
        doc_format=args.format,
        source_id=path.stem,
    )
    if args.json:
        print(json.dumps([c.to_dict() for c in chunks], indent=2))
    else:
        print(f"Produced {len(chunks)} chunks from {path.name}:")
        for c in chunks:
            preview = c.text.replace("\n", " ")[:110]
            print(f"  - [{c.global_chunk_id}] ({c.chunk_type}, rows={len(c.row_labels)}): {preview}...")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    target = pathlib.Path(args.path)
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 2
    engine = HybridRAGEngine.from_directory(
        target,
        auditor=AuditEngine(require_citations=not args.no_require_citations),
    )
    resp = engine.answer(
        query=args.query,
        top_k=args.top_k,
        model=args.model,
        auto_repair=args.auto_repair,
    )
    if args.json:
        print(json.dumps(resp.to_dict(), indent=2))
    else:
        print(f"Backend: {resp.engine_backend} | Retrieval: {resp.retrieval_latency_ms:.3f}ms")
        print(f"Audit:   grade={resp.audit_report.grade} | passed={resp.audit_report.passed}")
        print("\nAnswer:")
        print(resp.answer)
    return 0 if (resp.audit_report.passed or not args.strict) else 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    path = pathlib.Path(args.summary) if args.summary else _default_summary_path()
    if not path.exists():
        print(f"Error: benchmark summary JSON not found: {path}", file=sys.stderr)
        return 2
    data: Dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if args.json:
        print(json.dumps(data, indent=2))
        return 0

    print(f"FinFaithful-RAG Benchmark Scorecard ({path}):")
    header = f"{'Pipeline':<16} {'Faith/5':>8} {'Rel/5':>7} {'Hit@5':>8} {'NumCov':>8} {'CitVal':>8} {'TrapAbs':>8}"
    print(header)
    print("-" * len(header))
    for name, m in data.items():
        if not isinstance(m, dict):
            continue
        print(
            f"{name:<16} "
            f"{m.get('mean_faithfulness', 0.0):>8.2f} "
            f"{m.get('mean_relevance', 0.0):>7.2f} "
            f"{m.get('mean_recall_at_5', 0.0):>8.4f} "
            f"{m.get('numeric_fact_coverage_pct', 0.0):>7.1f}% "
            f"{m.get('citation_validity_pct', 0.0):>7.1f}% "
            f"{m.get('trap_abstention_accuracy_pct', 0.0):>7.1f}%"
        )
    return 0


def _cmd_stress_test(args: argparse.Namespace) -> int:
    res = run_stress_suite()
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"FinFaithful Adversarial Financial Stress Suite: "
            f"{res['passed_cases']}/{res['total_cases']} passed ({res['pass_rate_pct']:.1f}%) "
            f"in {res['total_latency_ms']:.2f}ms"
        )
        for idx, c in enumerate(res["cases"], 1):
            tag = "PASS" if c["passed_assertion"] else "FAIL"
            print(f"  {idx:>2}. [{tag}] ({c['category']:<10}) {c['name']:<34} | {c['grade']} | {c['note']}")
    return 0 if res["passed_cases"] == res["total_cases"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="finfaithful",
        description="FinFaithful — Zero-API Financial RAG Guardrail Auditor, Table Chunker & Hybrid Engine.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # audit
    p_audit = sub.add_parser("audit", help="Audit a single (query, answer, contexts) output offline.")
    p_audit.add_argument("--query", required=True, help="User question.")
    p_audit.add_argument("--answer", required=True, help="Generated LLM response to audit.")
    p_audit.add_argument("--context", action="append", required=True, help="Context string (repeatable).")
    p_audit.add_argument("--rel-tol", type=float, default=0.02, help="Numeric relative tolerance (default: 0.02).")
    p_audit.add_argument("--require-citations", action="store_true", help="Fail if answer omits inline citations.")
    p_audit.add_argument("--unanswerable", action="store_true", help="Treat query as known adversarial trap.")
    p_audit.add_argument("--disable-trap-heuristics", action="store_true", help="Disable regex trap heuristics.")
    p_audit.add_argument("--strict", action="store_true", help="Exit with code 1 if audit fails.")
    p_audit.add_argument("--html-out", default=None, help="Optional path to save standalone HTML trace report.")
    p_audit.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    p_audit.set_defaults(func=_cmd_audit)

    # audit-jsonl
    p_jsonl = sub.add_parser("audit-jsonl", help="Batch-audit a JSONL eval log (CI/CD guardrail gate).")
    p_jsonl.add_argument("path", help="Path to JSONL log with query/answer/contexts keys.")
    p_jsonl.add_argument("--rel-tol", type=float, default=0.02, help="Numeric relative tolerance.")
    p_jsonl.add_argument("--require-citations", action="store_true", help="Require verifiable inline citations.")
    p_jsonl.add_argument("--disable-trap-heuristics", action="store_true", help="Disable regex trap heuristics.")
    p_jsonl.add_argument("--strict", action="store_true", help="Exit 1 when any record fails audit.")
    p_jsonl.add_argument(
        "--format",
        default="text",
        choices=["text", "json", "sarif", "markdown"],
        help="Output format (supports SARIF v2.1.0 for GitHub Code Scanning & PR Markdown).",
    )
    p_jsonl.add_argument("--html-out", default=None, help="Optional path to write standalone HTML audit report.")
    p_jsonl.add_argument("--json", action="store_true", help="Shortcut for --format json.")
    p_jsonl.set_defaults(func=_cmd_audit_jsonl)

    # chunk
    p_chunk = sub.add_parser("chunk", help="Split Markdown, HTML, CSV, or prose with header replication.")
    p_chunk.add_argument("path", help="Path to input document.")
    p_chunk.add_argument("--format", default="auto", choices=["auto", "markdown", "html", "csv"])
    p_chunk.add_argument("--title", default=None, help="Document title label.")
    p_chunk.add_argument("--max-rows", type=int, default=12, help="Max table data rows per chunk.")
    p_chunk.add_argument("--max-chars", type=int, default=1200, help="Max characters per prose chunk.")
    p_chunk.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    p_chunk.set_defaults(func=_cmd_chunk)

    # ask
    p_ask = sub.add_parser("ask", help="Index a local file/directory and run audited Hybrid RRF Q&A.")
    p_ask.add_argument("path", help="File or directory of Markdown/HTML/CSV/TXT filings or notes.")
    p_ask.add_argument("--query", required=True, help="Question to answer.")
    p_ask.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve.")
    p_ask.add_argument("--model", default=None, help="Optional OpenAI-compatible model name.")
    p_ask.add_argument("--no-require-citations", action="store_true", help="Allow uncited answers.")
    p_ask.add_argument("--auto-repair", action="store_true", help="Automatically heal ungrounded responses before returning.")
    p_ask.add_argument("--strict", action="store_true", help="Exit 1 if audit fails.")
    p_ask.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    p_ask.set_defaults(func=_cmd_ask)

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Print verified 480-run SEC Form 10-K benchmark scorecard.")
    p_bench.add_argument("--summary", default=None, help="Optional path to summary_metrics.json.")
    p_bench.add_argument("--json", action="store_true", help="Emit raw summary JSON.")
    p_bench.set_defaults(func=_cmd_benchmark)

    # stress-test
    p_stress = sub.add_parser("stress-test", help="Run 12 deterministic adversarial GAAP/scale/repair tests offline.")
    p_stress.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    p_stress.set_defaults(func=_cmd_stress_test)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
