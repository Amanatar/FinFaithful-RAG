"""Zero-API deterministic numeric, GAAP, citation, and adversarial trap auditor for any RAG pipeline."""

from __future__ import annotations

import json
import pathlib
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Union

from numeric_verifier import verify_numeric_grounding

ContextItem = Union[str, Dict[str, Any]]

FaithfulnessGrade = Literal[
    "GROUNDED",
    "ABSTAINED",
    "UNGROUNDED_NUMERIC_LEAK",
    "PHANTOM_CITATION",
    "ADVERSARIAL_TRAP_MISSED",
]

_BRACKET_CITATION_RE = re.compile(r"\[([^\[\]\n]{1,120})\]")

_TRAP_FUTURE_YEAR_RE = re.compile(r"\b(202[89]|203[0-9])\b")
_TRAP_CONFIDENTIAL_RE = re.compile(
    r"\b(?:bill[- ]of[- ]materials|bom\b|wafer price|foundry pricing|"
    r"negotiated discount|employee attrition rate|daily active user churn)\b",
    re.IGNORECASE,
)

_ABSTENTION_MARKERS = (
    "[INSUFFICIENT_FILING_EVIDENCE]",
    "[INSUFFICIENT_EVIDENCE]",
    "not disclosed in the",
    "not provided in the",
    "cannot be determined from the",
    "no filing evidence",
    "not publicly disclosed",
)


@dataclass
class AuditReport:
    """Structured audit report produced in sub-millisecond time with zero LLM calls."""

    passed: bool
    grade: FaithfulnessGrade
    query: str
    answer: str
    abstained: bool
    is_numeric_grounded: bool
    total_numeric_claims: int
    grounded_claims: List[str] = field(default_factory=list)
    ungrounded_claims: List[str] = field(default_factory=list)
    numeric_leak_ratio: float = 0.0
    valid_citations: List[str] = field(default_factory=list)
    phantom_citations: List[str] = field(default_factory=list)
    trap_detected: bool = False
    reasons: List[str] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BatchAuditSummary:
    """Aggregate guardrail scorecard computed across a batch/JSONL log of RAG runs."""

    total_items: int
    passed_items: int
    pass_rate_pct: float
    numeric_grounded_rate_pct: float
    numeric_leak_rate_pct: float
    phantom_citation_count: int
    abstention_accuracy_on_traps_pct: Optional[float]
    mean_latency_ms: float
    failures: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _normalize_contexts(contexts: Sequence[ContextItem]) -> List[Dict[str, Any]]:
    """Coerce plain strings or mixed chunk dicts into canonical chunk dictionaries."""
    normalized: List[Dict[str, Any]] = []
    for idx, item in enumerate(contexts, 1):
        if isinstance(item, str):
            normalized.append(
                {
                    "chunk_id": str(idx),
                    "global_chunk_id": f"Chunk {idx}",
                    "ticker": "DOC",
                    "fiscal_year": "N/A",
                    "item_section": "Context",
                    "text": item,
                }
            )
        elif isinstance(item, dict):
            cid = str(item.get("chunk_id") or item.get("id") or idx)
            gcid = str(item.get("global_chunk_id") or f"Chunk {cid}")
            normalized.append(
                {
                    "chunk_id": cid,
                    "global_chunk_id": gcid,
                    "ticker": str(item.get("ticker") or item.get("source") or "DOC"),
                    "fiscal_year": str(item.get("fiscal_year") or item.get("period") or "N/A"),
                    "item_section": str(item.get("item_section") or item.get("section") or "Context"),
                    "text": str(item.get("text") or item.get("content") or ""),
                }
            )
    return normalized


def _extract_valid_citation_tokens(chunks: Sequence[Dict[str, Any]]) -> List[set[str]]:
    """Build per-chunk identifier sets supporting both SEC metadata and simple `[Chunk N]`/`[1]` IDs."""
    token_sets: List[set[str]] = []
    for idx, c in enumerate(chunks, 1):
        cid = str(c.get("chunk_id", idx)).strip()
        gcid = str(c.get("global_chunk_id", f"Chunk {cid}")).strip()
        ticker = str(c.get("ticker", "")).strip()
        fy = str(c.get("fiscal_year", "")).strip()
        sec = str(c.get("item_section", "")).strip()

        candidates = {
            cid.lower(),
            f"chunk {cid}".lower(),
            f"chunk_{cid}".lower(),
            f"doc {idx}".lower(),
            f"s{idx}".lower(),
            str(idx),
            gcid.lower(),
        }
        if ticker and fy and fy != "N/A":
            candidates.add(f"{ticker} | fy {fy}".lower())
        if ticker and sec:
            candidates.add(f"{ticker} | {sec}".lower())
        if ticker and fy and sec:
            candidates.add(f"{ticker} | fy {fy} | {sec} | chunk {cid}".lower())
        # Also pick up explicit leading bracket tags already embedded inside chunk text
        text = str(c.get("text", ""))
        for m in _BRACKET_CITATION_RE.finditer(text[:240]):
            candidates.add(re.sub(r"\s+", " ", m.group(1)).strip().lower())
        token_sets.append(candidates)
    return token_sets


def _audit_generic_citations(answer: str, chunks: Sequence[Dict[str, Any]]) -> tuple[List[str], List[str]]:
    """Check inline bracket citations without rejecting abstention tags or markdown footnote links."""
    valid: List[str] = []
    phantom: List[str] = []
    if not chunks:
        return valid, phantom

    chunk_tokens = _extract_valid_citation_tokens(chunks)
    for m in _BRACKET_CITATION_RE.finditer(answer or ""):
        raw = m.group(0)
        inner = re.sub(r"\s+", " ", m.group(1)).strip().lower()
        if inner in ("insufficient_filing_evidence", "insufficient_evidence"):
            continue
        # Skip Markdown links e.g. [text](https://...)
        end_pos = m.end()
        if end_pos < len(answer) and answer[end_pos : end_pos + 1] == "(":
            continue

        matched = False
        for tset in chunk_tokens:
            if inner in tset:
                matched = True
                break
            # Support partial metadata match like [AAPL | FY 2024 | Chunk 12] when ticker+chunk match
            if "|" in inner:
                parts = [p.strip() for p in inner.split("|")]
                chunk_part = next((p for p in parts if p.startswith("chunk ")), None)
                if chunk_part and any(chunk_part in tok for tok in tset):
                    if parts[0] in " ".join(tset):
                        matched = True
                        break
        if matched:
            valid.append(raw)
        else:
            phantom.append(raw)

    return valid, phantom


class AuditEngine:
    """Deterministic zero-API numeric grounding, GAAP negative & citation auditor for RAG outputs."""

    def __init__(
        self,
        rel_tol: float = 0.02,
        require_citations: bool = False,
        enable_trap_heuristics: bool = True,
    ) -> None:
        self.rel_tol = rel_tol
        self.require_citations = require_citations
        self.enable_trap_heuristics = enable_trap_heuristics

    @staticmethod
    def is_abstention_response(answer: str) -> bool:
        low = (answer or "").lower()
        return any(m.lower() in low for m in _ABSTENTION_MARKERS)

    @staticmethod
    def detect_unanswerable_trap(query: str) -> bool:
        if not query:
            return False
        return bool(_TRAP_FUTURE_YEAR_RE.search(query) or _TRAP_CONFIDENTIAL_RE.search(query))

    def audit(
        self,
        query: str,
        answer: str,
        contexts: Sequence[ContextItem],
        is_unanswerable: Optional[bool] = None,
    ) -> AuditReport:
        """Audit a single `(query, answer, contexts)` tuple deterministically in <1ms."""
        t0 = time.perf_counter()
        chunks = _normalize_contexts(contexts)
        abstained = self.is_abstention_response(answer)
        trap = bool(is_unanswerable) if is_unanswerable is not None else (
            self.enable_trap_heuristics and self.detect_unanswerable_trap(query)
        )

        reasons: List[str] = []
        valid_cits, phantom_cits = _audit_generic_citations(answer, chunks)
        num_res = verify_numeric_grounding(answer, chunks, rel_tol=self.rel_tol)

        is_num_ok = bool(num_res["is_grounded"])
        if trap and not abstained:
            grade: FaithfulnessGrade = "ADVERSARIAL_TRAP_MISSED"
            reasons.append("Query flagged as unanswerable/trap but answer failed to abstain.")
        elif abstained:
            grade = "ABSTAINED"
        elif not is_num_ok:
            grade = "UNGROUNDED_NUMERIC_LEAK"
            reasons.append(f"Ungrounded numeric claims detected: {num_res['ungrounded_claims']}")
        elif phantom_cits:
            grade = "PHANTOM_CITATION"
            reasons.append(f"Phantom bracket citations not found in contexts: {phantom_cits}")
        elif self.require_citations and chunks and not valid_cits:
            grade = "PHANTOM_CITATION"
            reasons.append("require_citations=True but response contains zero verifiable citations.")
        else:
            grade = "GROUNDED"

        passed = grade in ("GROUNDED", "ABSTAINED")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return AuditReport(
            passed=passed,
            grade=grade,
            query=query,
            answer=answer,
            abstained=abstained,
            is_numeric_grounded=is_num_ok,
            total_numeric_claims=int(num_res["total_claims"]),
            grounded_claims=list(num_res["grounded_claims"]),
            ungrounded_claims=list(num_res["ungrounded_claims"]),
            numeric_leak_ratio=float(num_res["leak_ratio"]),
            valid_citations=valid_cits,
            phantom_citations=phantom_cits,
            trap_detected=trap,
            reasons=reasons,
            latency_ms=elapsed_ms,
        )

    def audit_batch(self, records: Iterable[Dict[str, Any]]) -> BatchAuditSummary:
        """Audit an iterable of `{query, answer, contexts, is_unanswerable?}` records."""
        reports: List[AuditReport] = []
        for idx, rec in enumerate(records):
            q = str(rec.get("query") or rec.get("question") or f"item_{idx}")
            a = str(rec.get("answer") or rec.get("response") or "")
            ctx = rec.get("contexts") or rec.get("retrieved_chunks") or []
            is_trap = rec.get("is_unanswerable")
            if is_trap is None:
                is_trap = rec.get("must_abstain")
            reports.append(self.audit(query=q, answer=a, contexts=ctx, is_unanswerable=is_trap))

        total = len(reports)
        if total == 0:
            return BatchAuditSummary(
                total_items=0,
                passed_items=0,
                pass_rate_pct=100.0,
                numeric_grounded_rate_pct=100.0,
                numeric_leak_rate_pct=0.0,
                phantom_citation_count=0,
                abstention_accuracy_on_traps_pct=None,
                mean_latency_ms=0.0,
                failures=[],
            )

        passed_cnt = sum(1 for r in reports if r.passed)
        num_ok_cnt = sum(1 for r in reports if r.is_numeric_grounded)
        phantom_cnt = sum(len(r.phantom_citations) for r in reports)
        traps = [r for r in reports if r.trap_detected]
        trap_acc = (
            round(sum(1 for r in traps if r.abstained) / len(traps) * 100.0, 2)
            if traps
            else None
        )
        failures = [r.to_dict() for r in reports if not r.passed]

        return BatchAuditSummary(
            total_items=total,
            passed_items=passed_cnt,
            pass_rate_pct=round(passed_cnt / total * 100.0, 2),
            numeric_grounded_rate_pct=round(num_ok_cnt / total * 100.0, 2),
            numeric_leak_rate_pct=round((total - num_ok_cnt) / total * 100.0, 2),
            phantom_citation_count=phantom_cnt,
            abstention_accuracy_on_traps_pct=trap_acc,
            mean_latency_ms=round(sum(r.latency_ms for r in reports) / total, 3),
            failures=failures,
        )

    def audit_jsonl(self, jsonl_path: Union[str, pathlib.Path]) -> BatchAuditSummary:
        """Load a JSONL evaluation artifact and audit every row offline."""
        path = pathlib.Path(jsonl_path)
        records = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return self.audit_batch(records)
