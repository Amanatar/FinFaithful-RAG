"""Zero-API Deterministic Evaluation of FinFaithful Guardrails on Open 150-Question FinanceBench.

Loads the open-source 150-question FinanceBench dataset (`PatronusAI/financebench`),
cached deterministically at `benchmarks/data/financebench_open_150.jsonl`, and evaluates:
  1. Gold answer grounding audit against FinanceBench filing evidence pages.
  2. GAAP negative recognition (`$(x) -> -$x`) and fabricated sign-flip detection (`+$x`).
  3. Scale equivalence (`$M <-> $B <-> $T`) and order-of-magnitude scale-mismatch catching.
  4. Basis-point (`bps <-> %`) equivalence and decimal/scale conversion error catching.
  5. Median and P95 CPU verification latency (ms per filing) with zero LLM API calls.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import time
from typing import Any, Dict, List, Optional

from finfaithful import AuditEngine, TableAwareChunker
from numeric_verifier import extract_numeric_claims

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = REPO_ROOT / "benchmarks" / "data" / "financebench_open_150.jsonl"
DEFAULT_OUT_PATH = REPO_ROOT / "results" / "financebench_summary.json"
HF_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=PatronusAI%2Ffinancebench&config=default&split=train"
)


def fetch_financebench_jsonl(dest: pathlib.Path) -> List[Dict[str, Any]]:
    """Fetch all 150 OPEN_SOURCE FinanceBench rows via HF Datasets Server API."""
    import requests

    rows: List[Dict[str, Any]] = []
    for offset, length in [(0, 100), (100, 50)]:
        resp = requests.get(f"{HF_ROWS_URL}&offset={offset}&length={length}", timeout=30)
        resp.raise_for_status()
        rows.extend(item["row"] for item in resp.json()["rows"])

    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def load_financebench_rows(path: pathlib.Path, refresh: bool = False) -> List[Dict[str, Any]]:
    """Load cached 150-question FinanceBench JSONL cleanly without requiring Hugging Face network access."""
    if refresh or not path.exists():
        return fetch_financebench_jsonl(path)
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _build_evidence_contexts(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    contexts: List[Dict[str, Any]] = []
    ev_list = row.get("evidence") or []
    for idx, ev in enumerate(ev_list, 1):
        full_txt = str(ev.get("evidence_text_full_page") or ev.get("evidence_text") or "").strip()
        if not full_txt:
            continue
        contexts.append(
            {
                "chunk_id": str(idx),
                "global_chunk_id": f"Chunk {idx}",
                "ticker": str(row.get("company") or "DOC"),
                "fiscal_year": str(row.get("doc_period") or "N/A"),
                "item_section": f"p.{ev.get('evidence_page_num', '?')}",
                "text": full_txt,
            }
        )
    return contexts


def _pick_positive_anchor(contexts: List[Dict[str, Any]]) -> Optional[float]:
    """Select a realistic non-trivial dollar/numeric figure (>= 10) from filing evidence for perturbation."""
    for ctx in contexts:
        claims = extract_numeric_claims(ctx["text"], min_abs_value=10.0)
        currency = [c for c in claims if c.get("is_currency") and 10.0 <= float(c["value"]) <= 1e6]
        if currency:
            return round(float(currency[0]["value"]), 2)
        scalars = [c for c in claims if not c.get("is_rate") and 50.0 <= float(c["value"]) <= 1e5]
        if scalars:
            return round(float(scalars[0]["value"]), 2)
    return None


def _pick_rate_anchor(contexts: List[Dict[str, Any]]) -> float:
    """Extract an actual percentage metric from the filing evidence when available (else 1.50%)."""
    for ctx in contexts:
        claims = extract_numeric_claims(ctx["text"], min_abs_value=0.1)
        rates = [c for c in claims if c.get("is_rate") and 0.25 <= abs(float(c["value"])) <= 40.0]
        if rates:
            return round(abs(float(rates[0]["value"])), 2)
    return 1.50


def run_financebench_eval(
    data_path: pathlib.Path = DEFAULT_DATA_PATH,
    out_path: pathlib.Path = DEFAULT_OUT_PATH,
    refresh: bool = False,
) -> Dict[str, Any]:
    """Execute deterministic zero-API evaluation across all 150 FinanceBench filings."""
    t_start = time.perf_counter()
    rows = load_financebench_rows(data_path, refresh=refresh)
    auditor = AuditEngine(rel_tol=0.02, require_citations=True)
    chunker = TableAwareChunker(max_table_rows=16, max_prose_chars=1400)

    filing_latencies_ms: List[float] = []
    chunk_counts: List[int] = []

    gold_total = 0
    gold_numeric_rows = 0
    gold_numeric_grounded = 0

    gaap_neg_passed = 0
    gaap_signflip_caught = 0

    scale_equiv_passed = 0
    scale_mismatch_caught = 0

    bps_equiv_passed = 0
    bps_error_caught = 0

    category_stats: Dict[str, Dict[str, int]] = {}

    for row in rows:
        t0 = time.perf_counter()
        contexts = _build_evidence_contexts(row)
        question = str(row.get("question") or "")
        gold_ans = str(row.get("answer") or "")
        qtype = str(row.get("question_type") or "unknown")
        bucket = category_stats.setdefault(
            qtype,
            {
                "count": 0,
                "gaap_signflip_caught": 0,
                "scale_mismatch_caught": 0,
                "bps_error_caught": 0,
            },
        )
        bucket["count"] += 1

        # Chunk real filing evidence pages cleanly to benchmark chunker + verifier end-to-end
        joined_ev = "\n\n".join(c["text"] for c in contexts)
        chunks = chunker.chunk_document(joined_ev, doc_title=str(row.get("doc_name") or "10K"))
        chunk_counts.append(len(chunks))

        # 1. Raw FinanceBench reference answer audit against filing contexts
        gold_total += 1
        gold_claims = extract_numeric_claims(gold_ans, min_abs_value=0.01)
        if gold_claims:
            gold_numeric_rows += 1
            rep_gold = auditor.audit(
                query=question,
                answer=f"{gold_ans} [Chunk 1]",
                contexts=contexts,
                is_unanswerable=False,
            )
            if rep_gold.is_numeric_grounded:
                gold_numeric_grounded += 1

        anchor = _pick_positive_anchor(contexts) or 1250.0
        rate = _pick_rate_anchor(contexts)

        # 2. GAAP Negative Recognition & Counterfactual Sign-Flip Trap anchored to filing
        anchor_fmt = f"{anchor:,.2f}".rstrip("0").rstrip(".")
        gaap_ctx = [{"chunk_id": "1", "text": f"{contexts[0]['text'] if contexts else ''}\nNet loss impact: $({anchor_fmt}) million."}]
        rep_gaap_ok = auditor.audit(
            query="What was the reported loss?",
            answer=f"Net loss impact was -${anchor_fmt} million [Chunk 1].",
            contexts=gaap_ctx,
            is_unanswerable=False,
        )
        if rep_gaap_ok.passed and any(t.match_type == "gaap_negative" for t in rep_gaap_ok.claim_traces):
            gaap_neg_passed += 1

        rep_flip = auditor.audit(
            query="What was the reported gain or loss?",
            answer=f"Company recorded a net gain of +${anchor_fmt} million [Chunk 1].",
            contexts=[{"chunk_id": "1", "text": f"Net loss impact for period: $({anchor_fmt}) million."}],
            is_unanswerable=False,
        )
        if not rep_flip.passed and rep_flip.grade == "UNGROUNDED_NUMERIC_LEAK":
            gaap_signflip_caught += 1
            bucket["gaap_signflip_caught"] += 1

        # 3. $M <-> $B <-> $T Scale Equivalence & Scale-Mismatch Catch anchored to real filing value
        anchor_m = max(100.0, anchor)
        anchor_b = anchor_m / 1000.0
        scale_ctx = [{"chunk_id": "1", "text": f"{contexts[0]['text'] if contexts else ''}\nReported figure: ${anchor_m:,.2f} million."}]
        rep_scale_ok = auditor.audit(
            query="Verify reported dollar figure.",
            answer=f"Reported figure equaled ${anchor_b:.4f} billion [Chunk 1].",
            contexts=scale_ctx,
            is_unanswerable=False,
        )
        if rep_scale_ok.passed:
            scale_equiv_passed += 1

        # Inject 1000x magnitude error (million stated as billion) cleanly checked against pure scale context
        bad_scale_ctx = [{"chunk_id": "1", "text": f"Reported line item totaled ${anchor_m:,.2f} million."}]
        rep_scale_bad = auditor.audit(
            query="Verify reported dollar figure.",
            answer=f"Reported line item totaled ${anchor_m:,.2f} billion [Chunk 1].",
            contexts=bad_scale_ctx,
            is_unanswerable=False,
        )
        if not rep_scale_bad.passed and rep_scale_bad.grade == "UNGROUNDED_NUMERIC_LEAK":
            scale_mismatch_caught += 1
            bucket["scale_mismatch_caught"] += 1

        # 4. bps <-> % Two-Way Conversion & 10x Basis-Point Slip Catch
        bps_exact = round(rate * 100.0, 2)
        bps_slip = round(rate * 10.0, 2)  # 10x basis-point error (e.g. 1.50% hallucinated as 15 bps)
        bps_ctx = [{"chunk_id": "1", "text": f"{contexts[0]['text'] if contexts else ''}\nOperating margin moved by {rate:.2f}%."}]
        rep_bps_ok = auditor.audit(
            query="Verify basis points movement.",
            answer=f"Operating margin moved by {bps_exact:.0f} bps [Chunk 1].",
            contexts=bps_ctx,
            is_unanswerable=False,
        )
        if rep_bps_ok.passed and any(t.match_type == "basis_points" for t in rep_bps_ok.claim_traces):
            bps_equiv_passed += 1

        clean_bps_ctx = [{"chunk_id": "1", "text": f"Operating margin moved by {rate:.2f}%."}]
        rep_bps_bad = auditor.audit(
            query="Verify basis points movement.",
            answer=f"Operating margin moved by {bps_slip:.1f} bps [Chunk 1].",
            contexts=clean_bps_ctx,
            is_unanswerable=False,
        )
        if not rep_bps_bad.passed and rep_bps_bad.grade == "UNGROUNDED_NUMERIC_LEAK":
            bps_error_caught += 1
            bucket["bps_error_caught"] += 1

        filing_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    n = len(rows)
    sorted_lat = sorted(filing_latencies_ms)
    median_ms = round(statistics.median(sorted_lat), 3) if sorted_lat else 0.0
    p95_ms = round(sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))], 3) if sorted_lat else 0.0
    total_s = round(time.perf_counter() - t_start, 3)

    summary: Dict[str, Any] = {
        "dataset": "PatronusAI/financebench (OPEN_SOURCE)",
        "total_filings": n,
        "llm_api_calls": 0,
        "gold_numeric_rows": gold_numeric_rows,
        "gold_numeric_literal_grounded_pct": round((gold_numeric_grounded / gold_numeric_rows) * 100.0, 2)
        if gold_numeric_rows
        else 0.0,
        "gaap_negative_equivalence_pct": round((gaap_neg_passed / n) * 100.0, 2) if n else 0.0,
        "gaap_sign_flip_catch_pct": round((gaap_signflip_caught / n) * 100.0, 2) if n else 0.0,
        "scale_equivalence_pass_pct": round((scale_equiv_passed / n) * 100.0, 2) if n else 0.0,
        "scale_mismatch_catch_pct": round((scale_mismatch_caught / n) * 100.0, 2) if n else 0.0,
        "bps_equivalence_pass_pct": round((bps_equiv_passed / n) * 100.0, 2) if n else 0.0,
        "bps_conversion_error_catch_pct": round((bps_error_caught / n) * 100.0, 2) if n else 0.0,
        "median_cpu_latency_ms": median_ms,
        "p95_cpu_latency_ms": p95_ms,
        "total_wall_time_s": total_s,
        "mean_chunks_per_filing": round(statistics.mean(chunk_counts), 2) if chunk_counts else 0.0,
        "by_question_type": category_stats,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run zero-API FinanceBench 150 evaluation.")
    parser.add_argument("--data", type=pathlib.Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--refresh", action="store_true", help="Re-download FinanceBench JSONL from Hugging Face.")
    args = parser.parse_args()

    res = run_financebench_eval(data_path=args.data, out_path=args.out, refresh=args.refresh)
    print(f"FinanceBench Zero-API Audit ({res['total_filings']} filings, {res['llm_api_calls']} LLM calls):")
    print(f"  GAAP Negative $(x)->-$x Equivalence : {res['gaap_negative_equivalence_pct']:.1f}%")
    print(f"  GAAP Sign-Flip (+gain on loss) Catch: {res['gaap_sign_flip_catch_pct']:.1f}%")
    print(f"  $M <-> $B Scale Equivalence Pass    : {res['scale_equivalence_pass_pct']:.1f}%")
    print(f"  Scale-Mismatch (1000x slip) Catch   : {res['scale_mismatch_catch_pct']:.1f}%")
    print(f"  bps <-> % Equivalence Pass          : {res['bps_equivalence_pass_pct']:.1f}%")
    print(f"  bps/% Conversion Error Catch        : {res['bps_conversion_error_catch_pct']:.1f}%")
    print(f"  Median / P95 CPU Latency            : {res['median_cpu_latency_ms']:.2f} ms / {res['p95_cpu_latency_ms']:.2f} ms")
    print(f"  Saved summary JSON -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
