"""Developer-friendly CLI entrypoint (`finfaithful`) for verification, SARIF CI gates, chunking, BYOD Q&A, and benchmarking."""

from __future__ import annotations

import argparse
import importlib.resources
import json
import pathlib
import sys
from typing import Any, Dict, Optional, Sequence

from finfaithful import __version__
from finfaithful.auditor import AuditEngine
from finfaithful.chunker import TableAwareChunker
from finfaithful.reporters import render_html_report, summary_to_markdown, summary_to_sarif


def _configure_console_encoding() -> None:
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                try:
                    stream.reconfigure(encoding="utf-8", errors="replace")
                except Exception:
                    pass


def _relative_source_uri(path: pathlib.Path) -> str:
    try:
        return path.resolve().relative_to(pathlib.Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _load_summary_metrics(custom_path: Optional[str] = None) -> tuple[Dict[str, Any], str]:
    if custom_path:
        p = pathlib.Path(custom_path)
        if not p.exists():
            raise FileNotFoundError(f"Benchmark summary JSON not found: {p}")
        return json.loads(p.read_text(encoding="utf-8")), str(p)

    pkg_file = importlib.resources.files("finfaithful.data").joinpath("summary_metrics.json")
    if pkg_file.is_file():
        return json.loads(pkg_file.read_text(encoding="utf-8")), "package:finfaithful/data/summary_metrics.json"

    repo_candidate = pathlib.Path(__file__).resolve().parents[2] / "results" / "summary_metrics.json"
    if repo_candidate.exists():
        return json.loads(repo_candidate.read_text(encoding="utf-8")), str(repo_candidate)

    raise FileNotFoundError("Benchmark summary JSON not found in package resources or results/summary_metrics.json")


def _cmd_audit(args: argparse.Namespace) -> int:
    engine = AuditEngine(
        rel_tol=args.rel_tol,
        require_citations=args.require_citations,
        enable_trap_heuristics=not args.disable_trap_heuristics,
        strictness=getattr(args, "strictness", "strict"),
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
        print(f"[{status}] grade={report.grade} strictness={report.strictness} latency={report.latency_ms:.3f}ms")
        print(
            f"  claims={report.total_numeric_claims} grounded={len(report.grounded_claims)} "
            f"ungrounded={len(report.ungrounded_claims)} leak_ratio={report.numeric_leak_ratio:.2%} "
            f"verdicts={report.verdict_counts}"
        )
        if report.valid_citations or report.phantom_citations:
            print(f"  valid_citations={report.valid_citations} phantom_citations={report.phantom_citations}")
        for trace in report.claim_traces[:8]:
            cell_info = f" [{trace.row_label} | {trace.col_header}]" if trace.row_label else ""
            formula_info = f" formula={trace.formula_str}" if trace.formula_str else ""
            print(f"  claim[{trace.verdict}]: {trace.claim} ({trace.match_type}){cell_info}{formula_info} -> {trace.derivation}")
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
        strictness=getattr(args, "strictness", "strict"),
    )
    summary = engine.audit_jsonl(path)
    if getattr(args, "html_out", None):
        pathlib.Path(args.html_out).write_text(render_html_report(summary), encoding="utf-8")

    src_uri = _relative_source_uri(path)
    fmt = "json" if getattr(args, "json", False) else getattr(args, "format", "text")
    if fmt == "json":
        payload = json.dumps(summary.to_dict(), indent=2)
        if getattr(args, "out", None):
            pathlib.Path(args.out).write_text(payload, encoding="utf-8")
        else:
            print(payload)
    elif fmt == "sarif":
        payload = json.dumps(summary_to_sarif(summary, source_uri=src_uri, version=__version__), indent=2)
        if getattr(args, "out", None):
            pathlib.Path(args.out).write_text(payload, encoding="utf-8")
        else:
            print(payload)
    elif fmt == "markdown":
        payload = summary_to_markdown(summary)
        if getattr(args, "out", None):
            pathlib.Path(args.out).write_text(payload, encoding="utf-8")
        else:
            print(payload)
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
            line_no = fail.get("source_line") or idx
            print(f"  [FAIL] line={line_no} grade={fail['grade']} query={fail['query']!r}")
    has_failures = summary.passed_items < summary.total_items
    return 1 if (args.strict and has_failures) else 0


def _cmd_sarif(args: argparse.Namespace) -> int:
    args.format = "sarif"
    args.json = False
    args.html_out = None
    return _cmd_audit_jsonl(args)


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
    from finfaithful.rag import HybridRAGEngine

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
    try:
        data, label = _load_summary_metrics(args.summary)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(data, indent=2))
        return 0

    print(f"FinFaithful-RAG Benchmark Scorecard ({label}):")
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
    from finfaithful.stress import run_stress_suite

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


def _add_single_audit_args(parser: argparse.ArgumentParser, query_required: bool) -> None:
    parser.add_argument("--query", required=query_required, default="", help="User question (optional for verify).")
    parser.add_argument("--answer", required=True, help="Generated LLM response to audit.")
    parser.add_argument("--context", action="append", required=True, help="Context string (repeatable).")
    parser.add_argument("--rel-tol", type=float, default=0.02, help="Fallback numeric tolerance when strictness=relaxed (default: 0.02).")
    parser.add_argument("--strictness", default="strict", choices=["strict", "relaxed"], help="Tiered tolerance mode: strict (0.15%% literal / 1%% derived) or relaxed.")
    parser.add_argument("--require-citations", action="store_true", help="Fail if answer omits inline citations.")
    parser.add_argument("--unanswerable", action="store_true", help="Treat query as known adversarial trap.")
    parser.add_argument("--disable-trap-heuristics", action="store_true", help="Disable regex trap heuristics.")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if audit fails.")
    parser.add_argument("--html-out", default=None, help="Optional path to save standalone HTML trace report.")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="finfaithful",
        description="FinFaithful — Zero-API Financial RAG Guardrail Auditor, Table Chunker & Hybrid Engine.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Audit a single (query, answer, contexts) output offline.")
    _add_single_audit_args(p_audit, query_required=True)
    p_audit.set_defaults(func=_cmd_audit)

    p_verify = sub.add_parser("verify", help="Verify an answer against evidence contexts offline (optional --query).")
    _add_single_audit_args(p_verify, query_required=False)
    p_verify.set_defaults(func=_cmd_audit)

    p_jsonl = sub.add_parser("audit-jsonl", help="Batch-audit a JSONL eval log (CI/CD guardrail gate).")
    p_jsonl.add_argument("path", help="Path to JSONL log with query/answer/contexts keys.")
    p_jsonl.add_argument("--rel-tol", type=float, default=0.02, help="Fallback numeric tolerance when strictness=relaxed.")
    p_jsonl.add_argument("--strictness", default="strict", choices=["strict", "relaxed"], help="Tiered tolerance mode.")
    p_jsonl.add_argument("--require-citations", action="store_true", help="Require verifiable inline citations.")
    p_jsonl.add_argument("--disable-trap-heuristics", action="store_true", help="Disable regex trap heuristics.")
    p_jsonl.add_argument("--strict", action="store_true", help="Exit 1 when any record fails audit.")
    p_jsonl.add_argument(
        "--format",
        default="text",
        choices=["text", "json", "sarif", "markdown"],
        help="Output format (supports SARIF v2.1.0 for GitHub Code Scanning & PR Markdown).",
    )
    p_jsonl.add_argument("--out", default=None, help="Optional output file path.")
    p_jsonl.add_argument("--html-out", default=None, help="Optional path to write standalone HTML audit report.")
    p_jsonl.add_argument("--json", action="store_true", help="Shortcut for --format json.")
    p_jsonl.set_defaults(func=_cmd_audit_jsonl)

    p_sarif = sub.add_parser("sarif", help="Audit a JSONL eval log directly into GitHub Code Scanning SARIF v2.1.0.")
    p_sarif.add_argument("path", help="Path to JSONL log with query/answer/contexts keys.")
    p_sarif.add_argument("--rel-tol", type=float, default=0.02, help="Fallback numeric tolerance when strictness=relaxed.")
    p_sarif.add_argument("--strictness", default="strict", choices=["strict", "relaxed"], help="Tiered tolerance mode.")
    p_sarif.add_argument("--require-citations", action="store_true", help="Require verifiable inline citations.")
    p_sarif.add_argument("--disable-trap-heuristics", action="store_true", help="Disable regex trap heuristics.")
    p_sarif.add_argument("--strict", action="store_true", help="Exit 1 when any record fails audit.")
    p_sarif.add_argument("--out", default=None, help="Optional path to write SARIF JSON.")
    p_sarif.set_defaults(func=_cmd_sarif)

    p_chunk = sub.add_parser("chunk", help="Split Markdown, HTML, CSV, or prose with header replication.")
    p_chunk.add_argument("path", help="Path to input document.")
    p_chunk.add_argument("--format", default="auto", choices=["auto", "markdown", "html", "csv"])
    p_chunk.add_argument("--title", default=None, help="Document title label.")
    p_chunk.add_argument("--max-rows", type=int, default=12, help="Max table data rows per chunk.")
    p_chunk.add_argument("--max-chars", type=int, default=1200, help="Max characters per prose chunk.")
    p_chunk.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    p_chunk.set_defaults(func=_cmd_chunk)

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

    p_bench = sub.add_parser("benchmark", help="Print verified 480-run SEC Form 10-K benchmark scorecard.")
    p_bench.add_argument("--summary", default=None, help="Optional path to summary_metrics.json.")
    p_bench.add_argument("--json", action="store_true", help="Emit raw summary JSON.")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_stress = sub.add_parser("stress-test", help="Run 12 deterministic adversarial GAAP/scale/repair tests offline.")
    p_stress.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    p_stress.set_defaults(func=_cmd_stress_test)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_console_encoding()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
