"""Zero-API deterministic numeric, GAAP, citation, and adversarial trap auditor for any RAG pipeline."""

from __future__ import annotations

import json
import pathlib
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

from finfaithful.numeric import (
    _BPS_UNITS,
    _claims_match,
    _matches_pool,
    detect_chunk_scale_and_currency,
    extract_numeric_claims,
    verify_numeric_grounding,
)

ContextItem = Union[str, Dict[str, Any]]

FaithfulnessGrade = Literal[
    "GROUNDED",
    "ABSTAINED",
    "UNGROUNDED_NUMERIC_LEAK",
    "PHANTOM_CITATION",
    "ADVERSARIAL_TRAP_MISSED",
]

_BRACKET_CITATION_RE = re.compile(r"\[([^\[\]\n]{1,180})\]")
_CITATION_KEYWORD_RE = re.compile(
    r"\b(?:chunk|doc|sec|table|source|ref|item|xbrl|companyfacts|exhibit|footnote)\b|^s\d+$",
    re.IGNORECASE,
)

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

MatchType = Literal[
    "exact",
    "gaap_negative",
    "scale_equivalent",
    "basis_points",
    "derived_yoy_or_ratio",
    "cross_chunk_delta",
    "ungrounded",
]


@dataclass
class ClaimAudit:
    """Lineage and mathematical proof for a single numeric claim inside an LLM response."""

    claim: str
    value: float
    unit: str
    grounded: bool
    match_type: MatchType
    source_chunk_id: Optional[str] = None
    source_excerpt: Optional[str] = None
    derivation: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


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
    claim_traces: List[ClaimAudit] = field(default_factory=list)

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
                    "doc_title": "",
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
                    "doc_title": str(item.get("doc_title") or ""),
                    "text": str(item.get("text") or item.get("content") or ""),
                }
            )
    return normalized


def _extract_valid_citation_tokens(chunks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build strict per-chunk metadata & exact header token descriptors."""
    descriptors: List[Dict[str, Any]] = []
    for idx, c in enumerate(chunks, 1):
        cid = str(c.get("chunk_id", idx)).strip()
        gcid = str(c.get("global_chunk_id", f"Chunk {cid}")).strip()
        ticker = str(c.get("ticker", "")).strip()
        fy = str(c.get("fiscal_year", "")).strip()
        sec = str(c.get("item_section", "")).strip()
        doc_title = str(c.get("doc_title", "")).strip()

        text = str(c.get("text", ""))
        lines = text.splitlines()
        first_line = lines[0] if lines else ""
        first_line_low = re.sub(r"\s+", " ", first_line).strip().lower()

        exact_tokens = {
            cid.lower(),
            f"chunk {cid}".lower(),
            f"chunk_{cid}".lower(),
            f"doc {idx}".lower(),
            f"s{idx}".lower(),
            str(idx),
            gcid.lower(),
        }
        if ticker and fy and fy != "N/A":
            exact_tokens.add(f"{ticker} | fy {fy}".lower())
        if ticker and sec:
            exact_tokens.add(f"{ticker} | {sec}".lower())
        if ticker and fy and sec:
            exact_tokens.add(f"{ticker} | fy {fy} | {sec} | chunk {cid}".lower())

        # Scan full header line (no truncation at 240 chars) plus any leading [Chunk ...] tag
        for scan_zone in (first_line, text[:300]):
            for m in _BRACKET_CITATION_RE.finditer(scan_zone):
                tok = re.sub(r"\s+", " ", m.group(1)).strip().lower()
                if "|" in tok or re.search(r"\d", tok) or _CITATION_KEYWORD_RE.search(tok):
                    exact_tokens.add(tok)

        descriptors.append(
            {
                "exact_tokens": exact_tokens,
                "cid_low": cid.lower(),
                "idx_str": str(idx),
                "gcid_low": gcid.lower(),
                "ticker_low": ticker.lower(),
                "fy_low": fy.lower(),
                "sec_low": sec.lower(),
                "doc_title_low": doc_title.lower(),
                "first_line_low": first_line_low,
            }
        )
    return descriptors


def _is_citation_candidate(inner_lower: str) -> bool:
    """Filter out unit/status bracket tags like [USD] or [GAAP] while keeping real citations."""
    if inner_lower in ("insufficient_filing_evidence", "insufficient_evidence"):
        return False
    if "|" in inner_lower or "_" in inner_lower:
        return True
    if re.search(r"\d", inner_lower):
        return True
    return bool(_CITATION_KEYWORD_RE.search(inner_lower))


def _pipe_citation_matches_chunk(inner_lower: str, meta: Dict[str, Any]) -> bool:
    """Validate every present field in `[Ticker | FY | Section | Chunk]` against a single chunk."""
    parts = [p.strip() for p in inner_lower.split("|") if p.strip()]
    if not parts:
        return False

    first_line_low = meta["first_line_low"]
    c_id = meta["cid_low"]
    c_idx = meta["idx_str"]
    c_gcid = meta["gcid_low"]
    c_ticker = meta["ticker_low"]
    c_fy = meta["fy_low"]
    c_sec = meta["sec_low"]
    c_doc = meta["doc_title_low"]

    matched_chunk = False
    for p in parts:
        m_ch = re.fullmatch(r"(?:chunk|global_chunk_id)[:\s_]+([a-z0-9_-]+)", p)
        if m_ch:
            tok = m_ch.group(1).strip()
            if tok not in (c_id, c_idx, c_gcid) and f"chunk_{tok}" != c_gcid:
                return False
            matched_chunk = True

    if not matched_chunk:
        return False

    # Validate leading entity / ticker / doc_title
    head = re.sub(r"^ticker\s*:\s*", "", parts[0]).strip()
    if head and c_ticker and c_ticker != "doc":
        if head != c_ticker and not re.search(rf"\b{re.escape(head)}\b", first_line_low):
            return False
    elif head and c_doc:
        if head != c_doc and head not in first_line_low:
            return False

    # Validate fiscal year whenever mentioned in citation
    for p in parts[1:]:
        m_fy = re.search(r"\b(?:fy|fiscal\s+year)[:\s]*(\d{4}|xbrl)\b", p)
        if m_fy:
            cit_fy = m_fy.group(1)
            if cit_fy != c_fy and cit_fy not in first_line_low:
                return False

    # Validate Item/Section/Page whenever mentioned in citation
    for p in parts[1:]:
        m_sec = re.search(r"\b(?:section\s*:\s*)?(item\s+\d+[a-z]?|p\.\s*\d+)\b", p)
        if m_sec:
            cit_sec = re.sub(r"\s+", " ", m_sec.group(1)).strip()
            if cit_sec != c_sec and cit_sec not in first_line_low:
                return False

    return True


def _audit_generic_citations(answer: str, chunks: Sequence[Dict[str, Any]]) -> tuple[List[str], List[str]]:
    """Check inline bracket citations without false-flagging currency tags ([USD]) or markdown links."""
    valid: List[str] = []
    phantom: List[str] = []
    if not chunks:
        return valid, phantom

    descriptors = _extract_valid_citation_tokens(chunks)
    for m in _BRACKET_CITATION_RE.finditer(answer or ""):
        raw = m.group(0)
        inner = re.sub(r"\s+", " ", m.group(1)).strip().lower()
        if not _is_citation_candidate(inner):
            continue
        end_pos = m.end()
        if end_pos < len(answer) and answer[end_pos : end_pos + 1] == "(":
            continue

        matched = any(
            (inner in meta["exact_tokens"]) or ("|" in inner and _pipe_citation_matches_chunk(inner, meta))
            for meta in descriptors
        )
        if matched:
            valid.append(raw)
        else:
            phantom.append(raw)

    return valid, phantom


class AuditEngine:
    """
    Deterministic zero-API numeric grounding, GAAP negative & citation auditor for RAG outputs.

    Note on defaults: `AuditEngine()` sets `require_citations=False` so stateless verification
    on plain strings passes without synthetic chunk tags, whereas `HybridRAGEngine` defaults to
    `AuditEngine(require_citations=True)` because its synthesis always emits bracket citations.
    """

    def __init__(
        self,
        rel_tol: float = 0.02,
        require_citations: bool = False,
        enable_trap_heuristics: bool = True,
        allow_cross_chunk_deltas: bool = True,
    ) -> None:
        self.rel_tol = rel_tol
        self.require_citations = require_citations
        self.enable_trap_heuristics = enable_trap_heuristics
        self.allow_cross_chunk_deltas = allow_cross_chunk_deltas

    @staticmethod
    def _excerpt_around(text: str, needle: str, width: int = 120) -> str:
        clean = re.sub(r"\s+", " ", text or "").strip()
        pos = clean.lower().find(needle.lower()) if needle else -1
        if pos < 0:
            return clean[:width] + ("..." if len(clean) > width else "")
        start = max(0, pos - width // 3)
        end = min(len(clean), pos + len(needle) + (2 * width) // 3)
        snippet = clean[start:end]
        return ("..." if start > 0 else "") + snippet + ("..." if end < len(clean) else "")

    @staticmethod
    def _build_chunk_derived_domains(
        chunks: Sequence[Dict[str, Any]],
    ) -> List[Tuple[str, str, Optional[float], str, List[Dict[str, Any]], List[float], List[float], List[Tuple[float, str]]]]:
        out = []
        for c in chunks:
            gcid = str(c.get("global_chunk_id") or f"Chunk {c.get('chunk_id', '?')}")
            txt = str(c.get("text") or "")
            imp_scale, imp_curr = detect_chunk_scale_and_currency(txt)
            c_claims = extract_numeric_claims(txt, min_abs_value=0.0, track_line_context=True)

            rates_pct: List[float] = []
            scalars_canon: List[float] = []
            curr_items: List[Tuple[float, str]] = []
            for cc in c_claims:
                v = float(cc["value"])
                if cc.get("is_rate"):
                    rates_pct.append(v / 100.0 if cc.get("unit") in _BPS_UNITS else v)
                else:
                    eff_scale = cc.get("scale_factor") or (None if cc.get("line_per_share") else imp_scale)
                    cv = v * float(eff_scale) if eff_scale is not None else v
                    if cc.get("is_currency"):
                        curr_items.append((cv, str(cc.get("currency") or imp_curr or "USD")))
                    else:
                        scalars_canon.append(cv)

            d_rates: List[float] = []
            d_scalars: List[float] = []
            d_curr: List[Tuple[float, str]] = []

            for i in range(len(rates_pct[:25])):
                for j in range(len(rates_pct[:25])):
                    if i == j:
                        continue
                    a, b = rates_pct[i], rates_pct[j]
                    d_rates.extend((a - b, a + b))
                    if abs(b) > 1e-6:
                        d_rates.append(((a - b) / abs(b)) * 100.0)

            for i in range(len(curr_items[:25])):
                for j in range(len(curr_items[:25])):
                    if i == j:
                        continue
                    a, ca = curr_items[i]
                    b, cb = curr_items[j]
                    if ca != cb:
                        continue
                    d_curr.append((a - b, ca))
                    d_curr.append((a + b, ca))
                    if abs(b) > 1e-6:
                        d_rates.extend((((a - b) / abs(b)) * 100.0, (a / b) * 100.0))
                        d_scalars.append(a / b)

            for i in range(len(scalars_canon[:25])):
                for j in range(len(scalars_canon[:25])):
                    if i == j:
                        continue
                    a, b = scalars_canon[i], scalars_canon[j]
                    d_scalars.extend((a - b, a + b))
                    if abs(b) > 1e-6:
                        d_rates.extend((((a - b) / abs(b)) * 100.0, (a / b) * 100.0))
                        d_scalars.append(a / b)

            out.append((gcid, txt, imp_scale, imp_curr, c_claims, d_rates, d_scalars, d_curr))
        return out

    def _trace_claim_provenance(
        self,
        answer: str,
        chunks: Sequence[Dict[str, Any]],
    ) -> List[ClaimAudit]:
        """Attribute every numeric claim strictly to source chunk, GAAP sign, scale, or derived formula."""
        ans_claims = extract_numeric_claims(answer or "", min_abs_value=0.0)
        if not ans_claims:
            return []

        per_chunk = self._build_chunk_derived_domains(chunks)
        traces: List[ClaimAudit] = []

        for ac in ans_claims:
            raw = ac["raw"]
            val = float(ac["value"])
            canon_val = float(ac["canonical_value"])
            unit = str(ac["unit"])
            a_scale = ac.get("scale_factor")
            a_curr = str(ac.get("currency") or "")
            is_currency = bool(ac.get("is_currency"))
            is_rate = bool(ac.get("is_rate"))
            trace: Optional[ClaimAudit] = None

            # Pass 1A: Literal, GAAP negative, or bps <-> % within same sign and currency
            for gcid, txt, imp_scale, imp_curr, c_claims, _, _, _ in per_chunk:
                for cc in c_claims:
                    if not _claims_match(
                        ac,
                        cc,
                        rel_tol=self.rel_tol,
                        ctx_implied_scale=imp_scale,
                        ctx_implied_currency=imp_curr,
                    ):
                        continue
                    c_val = float(cc["value"])
                    c_unit = str(cc["unit"])
                    c_eff_scale = cc.get("scale_factor") or (None if cc.get("line_per_share") else imp_scale)

                    if unit in _BPS_UNITS and c_unit not in _BPS_UNITS:
                        trace = ClaimAudit(
                            claim=raw,
                            value=val,
                            unit=unit,
                            grounded=True,
                            match_type="basis_points",
                            source_chunk_id=gcid,
                            source_excerpt=self._excerpt_around(txt, cc["raw"].split()[0]),
                            derivation=f"{raw} = {val / 100.0:.2f}% (vs {cc['raw']})",
                        )
                        break
                    if unit not in _BPS_UNITS and c_unit in _BPS_UNITS and is_rate:
                        trace = ClaimAudit(
                            claim=raw,
                            value=val,
                            unit=unit,
                            grounded=True,
                            match_type="basis_points",
                            source_chunk_id=gcid,
                            source_excerpt=self._excerpt_around(txt, cc["raw"].split()[0]),
                            derivation=f"{raw} = {val * 100.0:.0f} bps (vs {cc['raw']})",
                        )
                        break

                    if a_scale == c_eff_scale or (a_scale is None and cc.get("scale_factor") is None):
                        raw_tok = cc["raw"].split()[0].lstrip("-+$€£¥₹")
                        collapsed_txt = re.sub(r"[$€£¥₹\s]", "", txt)
                        is_gaap = val < 0 and c_val < 0 and f"({raw_tok}" in collapsed_txt
                        mtype: MatchType = "gaap_negative" if is_gaap else "exact"
                        trace = ClaimAudit(
                            claim=raw,
                            value=val,
                            unit=unit,
                            grounded=True,
                            match_type=mtype,
                            source_chunk_id=gcid,
                            source_excerpt=self._excerpt_around(txt, raw_tok),
                            derivation="GAAP parenthetical negative sign conversion" if is_gaap else "Direct literal match",
                        )
                        break
                if trace is not None:
                    break

            # Pass 1B: Scale equivalents ($11,400M <-> $11.40B, $50 in thousands <-> $0.05M) & single-chunk derived math
            if trace is None:
                for gcid, txt, imp_scale, imp_curr, c_claims, d_rates, d_scalars, d_curr in per_chunk:
                    for cc in c_claims:
                        if _claims_match(
                            ac,
                            cc,
                            rel_tol=self.rel_tol,
                            ctx_implied_scale=imp_scale,
                            ctx_implied_currency=imp_curr,
                        ):
                            trace = ClaimAudit(
                                claim=raw,
                                value=val,
                                unit=unit,
                                grounded=True,
                                match_type="scale_equivalent",
                                source_chunk_id=gcid,
                                source_excerpt=self._excerpt_around(txt, cc["raw"].split()[0]),
                                derivation=f"Scale normalized: {raw} ~= {cc['raw']}",
                            )
                            break
                    if trace is not None:
                        break

                    matched_derived = False
                    if is_rate:
                        a_pct = val / 100.0 if unit in _BPS_UNITS else val
                        matched_derived = _matches_pool([a_pct], d_rates, rel_tol=self.rel_tol)
                    elif is_currency:
                        matched_derived = any(
                            _matches_pool([canon_val], [dv], rel_tol=self.rel_tol)
                            for dv, dc in d_curr
                            if not a_curr or a_curr == dc
                        )
                    else:
                        matched_derived = _matches_pool([canon_val], d_scalars, rel_tol=self.rel_tol)

                    if matched_derived:
                        trace = ClaimAudit(
                            claim=raw,
                            value=val,
                            unit=unit,
                            grounded=True,
                            match_type="derived_yoy_or_ratio",
                            source_chunk_id=gcid,
                            source_excerpt=self._excerpt_around(txt, ""),
                            derivation=f"Derived delta / sum / ratio inside {gcid}",
                        )
                        break

            # Pass 2: Cross-chunk comparative delta / sum / % change preserving scale & currency
            if trace is None and self.allow_cross_chunk_deltas and len(per_chunk) >= 2:
                anchors: List[Tuple[str, str, float, str]] = []
                for gcid, _, imp_scale, imp_curr, c_claims, _, _, _ in per_chunk[:6]:
                    for cc in c_claims[:12]:
                        v = float(cc["value"])
                        if cc.get("is_rate"):
                            pct = v / 100.0 if cc.get("unit") in _BPS_UNITS else v
                            anchors.append((gcid, "rate", pct, ""))
                        elif cc.get("is_currency"):
                            eff = cc.get("scale_factor") or (None if cc.get("line_per_share") else imp_scale)
                            cv = v * float(eff) if eff is not None else v
                            anchors.append((gcid, "currency", cv, str(cc.get("currency") or imp_curr or "USD")))
                        else:
                            eff = cc.get("scale_factor") or (None if cc.get("line_per_share") else imp_scale)
                            cv = v * float(eff) if eff is not None else v
                            anchors.append((gcid, "scalar", cv, ""))

                for i in range(len(anchors)):
                    if trace is not None:
                        break
                    cid_a, dom_a, va, ca = anchors[i]
                    for j in range(len(anchors)):
                        cid_b, dom_b, vb, cb = anchors[j]
                        if cid_a == cid_b or dom_a != dom_b:
                            continue
                        if dom_a == "currency" and ca != cb:
                            continue

                        candidates: List[Tuple[str, float]] = []
                        if is_rate and dom_a == "rate":
                            candidates.extend((("diff", va - vb), ("sum", va + vb)))
                            if abs(vb) > 1e-6:
                                candidates.append(("pct_diff", ((va - vb) / abs(vb)) * 100.0))
                            target_val = val / 100.0 if unit in _BPS_UNITS else val
                        elif is_rate and dom_a in ("currency", "scalar") and abs(vb) > 1e-6:
                            candidates.extend((
                                ("pct_diff", ((va - vb) / abs(vb)) * 100.0),
                                ("ratio_pct", (va / vb) * 100.0),
                            ))
                            target_val = val / 100.0 if unit in _BPS_UNITS else val
                        elif is_currency and dom_a == "currency" and (not a_curr or a_curr == ca):
                            candidates.extend((("diff", va - vb), ("sum", va + vb)))
                            target_val = canon_val
                        elif not is_currency and not is_rate and dom_a in ("scalar", "currency"):
                            if dom_a == "scalar":
                                candidates.extend((("diff", va - vb), ("sum", va + vb)))
                            if abs(vb) > 1e-6:
                                candidates.append(("ratio", va / vb))
                            target_val = canon_val
                        else:
                            continue

                        for kind, cand in candidates:
                            if _matches_pool([target_val], [cand], rel_tol=self.rel_tol):
                                trace = ClaimAudit(
                                    claim=raw,
                                    value=val,
                                    unit=unit,
                                    grounded=True,
                                    match_type="cross_chunk_delta",
                                    source_chunk_id=f"{cid_a} + {cid_b}",
                                    derivation=f"Comparative cross-chunk {kind} ({va:.4g}, {vb:.4g}) = {cand:.4g}",
                                )
                                break
                        if trace is not None:
                            break

            if trace is None:
                trace = ClaimAudit(
                    claim=raw,
                    value=val,
                    unit=unit,
                    grounded=False,
                    match_type="ungrounded",
                    derivation="Not present or derivable from retrieved evidence",
                )
            traces.append(trace)
        return traces

    @staticmethod
    def is_abstention_response(answer: str) -> bool:
        low = (answer or "").lower()
        return any(m.lower() in low for m in _ABSTENTION_MARKERS)

    @staticmethod
    def detect_unanswerable_trap(
        query: str,
        contexts: Optional[Sequence[ContextItem]] = None,
    ) -> bool:
        if not query:
            return False
        if _TRAP_CONFIDENTIAL_RE.search(query):
            return True
        future_years = _TRAP_FUTURE_YEAR_RE.findall(query)
        if not future_years:
            return False
        if contexts is None:
            return True
        ctx_text = "\n".join(
            c if isinstance(c, str) else str(c.get("text") or c.get("content") or "")
            for c in contexts
        )
        return any(not re.search(rf"\b{yr}\b", ctx_text) for yr in future_years)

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
        trap = (
            bool(is_unanswerable)
            if is_unanswerable is not None
            else (self.enable_trap_heuristics and self.detect_unanswerable_trap(query, contexts=chunks))
        )

        reasons: List[str] = []
        valid_cits, phantom_cits = _audit_generic_citations(answer, chunks)
        num_res = verify_numeric_grounding(answer, chunks, rel_tol=self.rel_tol)
        claim_traces = self._trace_claim_provenance(answer, chunks)

        if claim_traces:
            grounded_list = [t.claim for t in claim_traces if t.grounded]
            ungrounded_list = [t.claim for t in claim_traces if not t.grounded]
            num_res = {
                "is_grounded": len(ungrounded_list) == 0,
                "total_claims": len(claim_traces),
                "grounded_claims": grounded_list,
                "ungrounded_claims": ungrounded_list,
                "leak_ratio": round(len(ungrounded_list) / len(claim_traces), 4),
            }

        is_num_ok = bool(num_res["is_grounded"])
        if trap and not abstained:
            grade: FaithfulnessGrade = "ADVERSARIAL_TRAP_MISSED"
            reasons.append("Query flagged as unanswerable/trap but answer failed to abstain.")
        elif not is_num_ok:
            grade = "UNGROUNDED_NUMERIC_LEAK"
            reasons.append(f"Ungrounded numeric claims detected: {num_res['ungrounded_claims']}")
        elif phantom_cits:
            grade = "PHANTOM_CITATION"
            reasons.append(f"Phantom bracket citations not found in contexts: {phantom_cits}")
        elif abstained:
            grade = "ABSTAINED"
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
            claim_traces=claim_traces,
        )

    def audit_batch(self, records: Iterable[Dict[str, Any]]) -> BatchAuditSummary:
        """Audit an iterable of `{query, answer, contexts, is_unanswerable?}` records."""
        reports: List[Tuple[int, AuditReport]] = []
        for idx, rec in enumerate(records, 1):
            q = str(rec.get("query") or rec.get("question") or f"item_{idx - 1}")
            a = str(rec.get("answer") or rec.get("response") or "")
            ctx = rec.get("contexts") or rec.get("retrieved_chunks") or []
            is_trap = rec.get("is_unanswerable")
            if is_trap is None:
                is_trap = rec.get("must_abstain")
            src_line = int(rec.get("_source_line") or rec.get("source_line") or idx)
            reports.append((src_line, self.audit(query=q, answer=a, contexts=ctx, is_unanswerable=is_trap)))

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

        passed_cnt = sum(1 for _, r in reports if r.passed)
        num_ok_cnt = sum(1 for _, r in reports if r.is_numeric_grounded)
        phantom_cnt = sum(len(r.phantom_citations) for _, r in reports)
        traps = [r for _, r in reports if r.trap_detected]
        trap_acc = round(sum(1 for r in traps if r.abstained) / len(traps) * 100.0, 2) if traps else None

        failures: List[Dict[str, Any]] = []
        for src_line, r in reports:
            if not r.passed:
                item = r.to_dict()
                item["source_line"] = src_line
                failures.append(item)

        return BatchAuditSummary(
            total_items=total,
            passed_items=passed_cnt,
            pass_rate_pct=round(passed_cnt / total * 100.0, 2),
            numeric_grounded_rate_pct=round(num_ok_cnt / total * 100.0, 2),
            numeric_leak_rate_pct=round((total - num_ok_cnt) / total * 100.0, 2),
            phantom_citation_count=phantom_cnt,
            abstention_accuracy_on_traps_pct=trap_acc,
            mean_latency_ms=round(sum(r.latency_ms for _, r in reports) / total, 3),
            failures=failures,
        )

    def audit_jsonl(self, jsonl_path: Union[str, pathlib.Path]) -> BatchAuditSummary:
        """Load a JSONL evaluation artifact preserving 1-based physical source line numbers."""
        path = pathlib.Path(jsonl_path)
        records: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if line.strip():
                    rec = dict(json.loads(line))
                    rec["_source_line"] = line_no
                    records.append(rec)
        return self.audit_batch(records)
