"""Zero-API deterministic numeric, TableCell, DerivationDAG, GAAP & citation auditor for RAG pipelines."""

from __future__ import annotations

import json
import pathlib
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

from finfaithful.derivation import DerivationDAG
from finfaithful.numeric import (
    _BPS_UNITS,
    _UNIT_DENOM_RE,
    _claims_match,
    detect_query_unit_and_currency,
    extract_numeric_claims,
    find_scale_regions,
    numbers_match_tiered,
    scale_for_offset,
)
from finfaithful.table_index import (
    _CASH_OUTFLOW_QUERY_RE,
    TableCell,
    bind_claim_to_cells,
    extract_table_cells_from_chunks,
)

ContextItem = Union[str, Dict[str, Any]]

FaithfulnessGrade = Literal[
    "GROUNDED",
    "ABSTAINED",
    "UNGROUNDED_NUMERIC_LEAK",
    "PHANTOM_CITATION",
    "ADVERSARIAL_TRAP_MISSED",
]

ClaimVerdict = Literal[
    "GROUNDED",
    "DERIVED_VERIFIED",
    "REFUTED",
    "UNVERIFIED",
]

StrictnessMode = Literal["strict", "relaxed"]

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

_DECLINE_PHRASE_RE = re.compile(
    r"\b(?:declin(?:e|ed|es|ing)?|decreas(?:e|ed|es|ing)?|drop(?:ped|s)?|fell|shrunk|contraction)\b",
    re.IGNORECASE,
)
_QUERY_THRESHOLD_RE = re.compile(
    r"(?:more|greater|higher|less|lower|fewer)\s+than\s+|at\s+(?:least|most)\s+|"
    r"exceed(?:s|ed|ing)?\s+|above\s+|below\s+|over\s+|under\s+",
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
    """Lineage, 4-state verdict, and cell provenance for a single numeric claim."""

    claim: str
    value: float
    unit: str
    grounded: bool
    match_type: MatchType
    source_chunk_id: Optional[str] = None
    source_excerpt: Optional[str] = None
    derivation: Optional[str] = None
    verdict: ClaimVerdict = "UNVERIFIED"
    row_label: Optional[str] = None
    col_header: Optional[str] = None
    table_id: Optional[str] = None
    formula_str: Optional[str] = None
    expected_value: Optional[str] = None
    conflict_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AuditReport:
    """Structured audit report produced with zero LLM calls and rich cell/DAG provenance."""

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
    verdict_counts: Dict[str, int] = field(default_factory=dict)
    strictness: str = "strict"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


AuditResult = AuditReport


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
    if inner_lower in ("insufficient_filing_evidence", "insufficient_evidence"):
        return False
    if "|" in inner_lower or "_" in inner_lower:
        return True
    if re.search(r"\d", inner_lower):
        return True
    return bool(_CITATION_KEYWORD_RE.search(inner_lower))


def _pipe_citation_matches_chunk(inner_lower: str, meta: Dict[str, Any]) -> bool:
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

    head = re.sub(r"^ticker\s*:\s*", "", parts[0]).strip()
    if head and c_ticker and c_ticker != "doc":
        if head != c_ticker and not re.search(rf"\b{re.escape(head)}\b", first_line_low):
            return False
    elif head and c_doc:
        if head != c_doc and head not in first_line_low:
            return False

    for p in parts[1:]:
        m_fy = re.search(r"\b(?:fy|fiscal\s+year)[:\s]*(\d{4}|xbrl)\b", p)
        if m_fy:
            cit_fy = m_fy.group(1)
            if cit_fy != c_fy and cit_fy not in first_line_low:
                return False

    for p in parts[1:]:
        m_sec = re.search(r"\b(?:section\s*:\s*)?(item\s+\d+[a-z]?|p\.\s*\d+)\b", p)
        if m_sec:
            cit_sec = re.sub(r"\s+", " ", m_sec.group(1)).strip()
            if cit_sec != c_sec and cit_sec not in first_line_low:
                return False

    return True


def _audit_generic_citations(answer: str, chunks: Sequence[Dict[str, Any]]) -> tuple[List[str], List[str]]:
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
    Deterministic zero-API numeric grounding, TableCell binding, DerivationDAG,
    4-state verdict & citation auditor for financial RAG outputs.
    """

    def __init__(
        self,
        rel_tol: float = 0.02,
        require_citations: bool = False,
        enable_trap_heuristics: bool = True,
        allow_cross_chunk_deltas: bool = True,
        strictness: StrictnessMode = "strict",
    ) -> None:
        self.rel_tol = rel_tol
        self.require_citations = require_citations
        self.enable_trap_heuristics = enable_trap_heuristics
        self.allow_cross_chunk_deltas = allow_cross_chunk_deltas
        self.strictness: StrictnessMode = strictness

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

    def _trace_claim_provenance(
        self,
        query: str,
        answer: str,
        chunks: Sequence[Dict[str, Any]],
    ) -> List[ClaimAudit]:
        """Single-pass structured TableCell binding -> DerivationDAG -> tiered prose/cross-chunk fallback."""
        ans_claims = extract_numeric_claims(answer or "", min_abs_value=0.0)
        if not ans_claims:
            return []

        q_scale, q_curr = detect_query_unit_and_currency(query)
        cells: List[TableCell] = extract_table_cells_from_chunks(chunks)
        dag: Optional[DerivationDAG] = None
        prose_cache: Optional[List[Tuple[str, str, List[Tuple[int, Optional[float], str]], List[Dict[str, Any]]]]] = None

        def _get_prose_cache() -> List[Tuple[str, str, List[Tuple[int, Optional[float], str]], List[Dict[str, Any]]]]:
            nonlocal prose_cache
            if prose_cache is None:
                prose_cache = []
                for c in chunks:
                    gcid = str(c.get("global_chunk_id") or f"Chunk {c.get('chunk_id', '?')}")
                    txt = str(c.get("text") or "")
                    regions = find_scale_regions(txt)
                    c_claims = extract_numeric_claims(txt, min_abs_value=0.0, track_line_context=True)
                    prose_cache.append((gcid, txt, regions, c_claims))
            return prose_cache

        def _classify_cell_match(ac: Dict[str, Any], cell: TableCell) -> MatchType:
            a_unit = str(ac.get("unit") or "")
            if ac.get("is_rate") and (a_unit in _BPS_UNITS or cell.raw_text.lower().find("bps") >= 0):
                if a_unit in _BPS_UNITS and not cell.raw_text.lower().find("bps") >= 0:
                    return "basis_points"
                if a_unit not in _BPS_UNITS and cell.raw_text.lower().find("bps") >= 0:
                    return "basis_points"
            a_scale = ac.get("scale_factor") or (q_scale if ac.get("is_currency") else None)
            if float(ac["value"]) < 0 and cell.value < 0 and "(" in cell.raw_text:
                return "gaap_negative"
            if a_scale != cell.unit_scale and (a_scale is not None or cell.unit_scale is not None):
                return "scale_equivalent"
            return "exact"

        traces: List[ClaimAudit] = []
        for ac in ans_claims:
            raw = ac["raw"]
            val = float(ac["value"])
            unit = str(ac["unit"])
            a_scale = ac.get("scale_factor") or (q_scale if ac.get("is_currency") else None)
            canon_val = val * float(a_scale) if a_scale is not None else float(ac["canonical_value"])
            a_curr = str(ac.get("currency") or (q_curr if a_scale else ""))
            is_currency = bool(ac.get("is_currency"))
            is_rate = bool(ac.get("is_rate"))
            a_dec = int(ac.get("decimals", 2))

            local_clause = answer[max(0, int(ac.get("start", 0)) - 160) : min(len(answer), int(ac.get("end", len(answer))) + 110)]

            # 0. Question threshold echo (e.g. Q="represent more than 20%..." / A="...represent more than 20%...")
            if _QUERY_THRESHOLD_RE.search(local_clause) and query:
                raw_pat = re.escape(raw.replace(" %", "%")) + r"|" + re.escape(raw)
                m_ans_thr = re.search(rf"(?:more|greater|higher|less|lower|fewer)\s+than\s+(?:{raw_pat})|(?:at\s+(?:least|most)|exceed(?:s|ed|ing)?|above|below|over|under)\s+(?:{raw_pat})", local_clause, re.IGNORECASE)
                if m_ans_thr and re.search(re.escape(m_ans_thr.group(0)), query, re.IGNORECASE):
                    traces.append(
                        ClaimAudit(
                            claim=raw,
                            value=val,
                            unit=unit,
                            grounded=True,
                            match_type="exact",
                            source_chunk_id="Query",
                            derivation=f"Query predicate threshold restatement: '{m_ans_thr.group(0)}'",
                            verdict="GROUNDED",
                        )
                    )
                    continue

            # 1. Bound TableCell Check (handles literal matches AND Period-Swap / Metric-Swap / Sign-Flip REFUTED)
            bound = bind_claim_to_cells(
                ac,
                answer,
                query,
                cells,
                strictness=self.strictness,
                rel_tol_relaxed=self.rel_tol,
                query_implied_scale=q_scale,
                query_implied_currency=q_curr,
            )

            if bound.verdict == "GROUNDED" and bound.cell is not None:
                c_hit = bound.cell
                mtype = _classify_cell_match(ac, c_hit)
                deriv = (
                    f"Bound table cell [{c_hit.row_label} | {c_hit.col_header or c_hit.period_norm}] = {c_hit.raw_text}"
                    if c_hit.row_label
                    else f"Bound table cell {c_hit.raw_text}"
                )
                if mtype == "basis_points":
                    deriv = f"{raw} = {val / 100.0:.2f}% (cell {c_hit.raw_text})"
                elif mtype == "scale_equivalent":
                    deriv = f"Scale normalized cell [{c_hit.row_label} | {c_hit.period_norm or c_hit.col_header}]: {raw} ~= {c_hit.raw_text}"
                traces.append(
                    ClaimAudit(
                        claim=raw,
                        value=val,
                        unit=unit,
                        grounded=True,
                        match_type=mtype,
                        source_chunk_id=c_hit.chunk_id,
                        source_excerpt=c_hit.raw_text,
                        derivation=deriv,
                        verdict="GROUNDED",
                        row_label=c_hit.row_label,
                        col_header=c_hit.col_header or c_hit.period_norm or None,
                        table_id=c_hit.table_id,
                    )
                )
                continue

            if bound.verdict == "REFUTED" and bound.expected_cell is not None:
                exp = bound.expected_cell
                swap_note = (
                    f" swapped with [{bound.cell.row_label} | {bound.cell.period_norm or bound.cell.col_header}]={bound.cell.raw_text}"
                    if bound.cell is not None and bound.cell is not exp
                    else ""
                )
                traces.append(
                    ClaimAudit(
                        claim=raw,
                        value=val,
                        unit=unit,
                        grounded=False,
                        match_type="ungrounded",
                        source_chunk_id=exp.chunk_id,
                        source_excerpt=exp.raw_text,
                        derivation=f"REFUTED ({bound.conflict_reason}): expected [{exp.row_label} | {exp.period_norm or exp.col_header}] = {exp.raw_text}{swap_note}",
                        verdict="REFUTED",
                        row_label=exp.row_label,
                        col_header=exp.col_header or exp.period_norm or None,
                        table_id=exp.table_id,
                        expected_value=exp.raw_text,
                        conflict_reason=bound.conflict_reason,
                    )
                )
                continue

            # 2. Prose literal & bps fallback BEFORE arithmetic derivations
            prose_chunks = _get_prose_cache()
            prose_hit: Optional[ClaimAudit] = None
            opp_sign_hit: Optional[ClaimAudit] = None
            asks_decline = bool(_DECLINE_PHRASE_RE.search(local_clause))
            asks_outflow = bool(_CASH_OUTFLOW_QUERY_RE.search(query) or _CASH_OUTFLOW_QUERY_RE.search(local_clause))
            neg_ac = {**ac, "value": -val, "canonical_value": -float(ac["canonical_value"])}

            for gcid, txt, regions, c_claims in prose_chunks:
                for cc in c_claims:
                    imp_scale, imp_curr = scale_for_offset(regions, int(cc.get("start", 0)))
                    matched_prose = _claims_match(
                        ac,
                        cc,
                        rel_tol=self.rel_tol,
                        ctx_implied_scale=imp_scale,
                        ctx_implied_currency=imp_curr,
                        strictness=self.strictness,
                        query_implied_scale=q_scale,
                        query_implied_currency=q_curr,
                    )
                    if not matched_prose and asks_decline and is_rate and cc.get("is_rate") and float(cc["value"]) < 0 < val:
                        matched_prose = _claims_match(
                            neg_ac,
                            cc,
                            rel_tol=self.rel_tol,
                            ctx_implied_scale=imp_scale,
                            ctx_implied_currency=imp_curr,
                            strictness=self.strictness,
                            query_implied_scale=q_scale,
                            query_implied_currency=q_curr,
                        )
                    if not matched_prose:
                        if (
                            opp_sign_hit is None
                            and not asks_decline
                            and not asks_outflow
                            and abs(val) > 1.0
                            and not (not is_currency and bool(cc.get("currency")))
                            and bool(is_rate) == bool(cc.get("is_rate"))
                            and not cc.get("line_per_share")
                            and ((val > 0 and float(cc["value"]) < 0) or (val < 0 and float(cc["value"]) > 0))
                            and _claims_match(
                                neg_ac,
                                cc,
                                rel_tol=0.002,
                                ctx_implied_scale=imp_scale,
                                ctx_implied_currency=imp_curr,
                                strictness="strict",
                                query_implied_scale=q_scale,
                                query_implied_currency=q_curr,
                            )
                        ):
                            opp_sign_hit = ClaimAudit(
                                claim=raw,
                                value=val,
                                unit=unit,
                                grounded=False,
                                match_type="ungrounded",
                                source_chunk_id=gcid,
                                source_excerpt=self._excerpt_around(txt, cc["raw"].split()[0]),
                                derivation=f"REFUTED (sign_flip): context shows opposite sign {cc['raw']}",
                                verdict="REFUTED",
                                expected_value=cc["raw"],
                                conflict_reason="sign_flip",
                            )
                        continue
                    c_val = float(cc["value"])
                    c_unit = str(cc["unit"])
                    c_eff_scale = cc.get("scale_factor") or (None if cc.get("line_per_share") else imp_scale)

                    if unit in _BPS_UNITS and c_unit not in _BPS_UNITS:
                        mtype: MatchType = "basis_points"
                        deriv = f"{raw} = {val / 100.0:.2f}% (vs {cc['raw']})"
                    elif is_rate and c_unit in _BPS_UNITS and unit not in _BPS_UNITS:
                        mtype = "basis_points"
                        deriv = f"{raw} = {val * 100.0:.0f} bps (vs {cc['raw']})"
                    elif a_scale != c_eff_scale and (a_scale is not None or c_eff_scale is not None):
                        mtype = "scale_equivalent"
                        deriv = f"Scale normalized: {raw} ~= {cc['raw']}"
                    else:
                        raw_tok = cc["raw"].split()[0].lstrip("-+$€£¥₹")
                        collapsed_txt = re.sub(r"[$€£¥₹\s]", "", txt)
                        is_gaap = val < 0 and c_val < 0 and f"({raw_tok}" in collapsed_txt
                        mtype = "gaap_negative" if is_gaap else "exact"
                        deriv = "GAAP parenthetical negative sign conversion" if is_gaap else "Direct literal match"

                    prose_hit = ClaimAudit(
                        claim=raw,
                        value=val,
                        unit=unit,
                        grounded=True,
                        match_type=mtype,
                        source_chunk_id=gcid,
                        source_excerpt=self._excerpt_around(txt, cc["raw"].split()[0]),
                        derivation=deriv,
                        verdict="GROUNDED",
                    )
                    break
                if prose_hit is not None:
                    break

            if prose_hit is not None:
                traces.append(prose_hit)
                continue

            # Guard: do NOT allow DerivationDAG arithmetic to launder an explicit literal opposite-sign conflict
            if opp_sign_hit is not None:
                traces.append(opp_sign_hit)
                continue

            # 3. Lazy DerivationDAG over structured TableCells
            if cells:
                if dag is None:
                    dag = DerivationDAG(cells)
                d_match = dag.find_derivation(
                    ac,
                    query=query,
                    clause_context=local_clause,
                    strictness=self.strictness,
                    rel_tol_relaxed=self.rel_tol,
                    query_implied_scale=q_scale,
                    query_implied_currency=q_curr,
                )
                if d_match is not None:
                    op0 = d_match.operands[0]
                    traces.append(
                        ClaimAudit(
                            claim=raw,
                            value=val,
                            unit=unit,
                            grounded=True,
                            match_type="derived_yoy_or_ratio",
                            source_chunk_id=" + ".join(dict.fromkeys(op.chunk_id for op in d_match.operands)),
                            source_excerpt="; ".join(f"{op.row_label}={op.raw_text}" for op in d_match.operands[:3]),
                            derivation=f"DerivationDAG ({d_match.rule_kind}): {d_match.formula_str}",
                            verdict="DERIVED_VERIFIED",
                            row_label=op0.row_label,
                            col_header=op0.col_header or op0.period_norm or None,
                            table_id=op0.table_id,
                            formula_str=d_match.formula_str,
                        )
                    )
                    continue

            # 4. Semantically gated prose derived math (avoid brute-forcing dense tables when TableCells exist)
            derived_hit: Optional[ClaimAudit] = None
            hint_words = {
                w
                for w in re.findall(r"[a-z]{4,}", f"{query} {local_clause}".lower())
                if w not in {
                    "what", "were", "that", "this", "with", "from", "based", "fiscal", "year",
                    "million", "billion", "income", "assets", "cash", "total", "statement",
                    "expenses", "operating", "current", "margin", "ratio", "percent", "change",
                }
            }
            wants_prose_derived = bool(
                re.search(
                    r"\b(?:yoy|growth|margin|ratio|cagr|outperform|exceed|delta|change|sum|combin|differ|average|avg|plus|minus|percent|share)\b",
                    f"{query} {local_clause}",
                    re.IGNORECASE,
                )
            )
            has_structured_tables = len(cells) >= 6
            prose_anchors: List[Tuple[str, str, float, str, bool]] = []
            for gcid, txt, regions, c_claims in prose_chunks[:6]:
                is_dense = len(c_claims) > 8
                # When structured tables were already parsed, NEVER allow brute-force dense prose arithmetic
                if (has_structured_tables and is_dense) or (is_dense and not wants_prose_derived):
                    continue
                c_rates: List[Tuple[float, str, bool]] = []
                c_curr: List[Tuple[float, str, str, bool]] = []
                c_scal: List[Tuple[float, str, bool]] = []
                for cc in c_claims[:48]:
                    pos_c = int(cc.get("start", 0))
                    ln_lo = max(0, txt.rfind("\n", 0, pos_c))
                    ln_hi = txt.find("\n", pos_c)
                    if ln_hi < 0:
                        ln_hi = min(len(txt), pos_c + 120)
                    ctx_line = txt[max(0, ln_lo - 45) : ln_hi].lower()
                    line_aligned = (not hint_words) or any(w in ctx_line for w in hint_words)

                    v = float(cc["value"])
                    imp_s, imp_c = scale_for_offset(regions, pos_c)
                    if cc.get("is_rate"):
                        pct = v / 100.0 if cc.get("unit") in _BPS_UNITS else v
                        c_rates.append((pct, cc["raw"], line_aligned))
                        prose_anchors.append((gcid, "rate", pct, "", line_aligned))
                    elif cc.get("is_currency"):
                        eff = cc.get("scale_factor") or (None if cc.get("line_per_share") else imp_s)
                        cv = v * float(eff) if eff is not None else v
                        curr_k = str(cc.get("currency") or imp_c or "USD")
                        c_curr.append((cv, curr_k, cc["raw"], line_aligned))
                        prose_anchors.append((gcid, f"curr:{curr_k}", cv, cc["raw"], line_aligned))
                    elif not cc.get("line_per_share"):
                        eff = cc.get("scale_factor") or imp_s
                        cv = v * float(eff) if eff is not None else v
                        c_scal.append((cv, cc["raw"], line_aligned))
                        prose_anchors.append((gcid, "scal", cv, cc["raw"], line_aligned))

                if is_dense and not (hint_words or re.search(r"\b(?:net\s+earnings|sales|operating\s+margin|gross\s+margin)\b", f"{query} {local_clause}", re.IGNORECASE)):
                    continue

                target_v = (val / 100.0 if unit in _BPS_UNITS else val) if is_rate else canon_val
                groups_to_check: List[Tuple[str, List[Tuple[float, str, bool]]]] = []
                if is_rate:
                    if c_rates:
                        groups_to_check.append(("rate", c_rates))
                    if c_curr:
                        groups_to_check.append(("curr", [(y[0], y[2], y[3]) for y in c_curr]))
                    if c_scal:
                        groups_to_check.append(("scal", c_scal))
                else:
                    if c_curr:
                        groups_to_check.append(("curr", [(y[0], y[2], y[3]) for y in c_curr]))
                    if c_scal:
                        groups_to_check.append(("scal", c_scal))

                for gkind, gitems in groups_to_check:
                    for idx_a, (va, l_a, al_a) in enumerate(gitems):
                        for idx_b, (vb, l_b, al_b) in enumerate(gitems):
                            if idx_a == idx_b:
                                continue
                            if is_dense and not (al_a and al_b):
                                continue
                            # In dense prose chunks, never divide unrelated rates or compare raw ratios unless query explicitly asks percentage/margin/ratio
                            cands: List[Tuple[str, float, bool, str]] = []
                            if is_rate and gkind == "rate":
                                if va != vb:
                                    cands.append((f"{l_a} - {l_b}", va - vb, True, "literal"))
                                if abs(vb) > 1e-6 and unit not in _BPS_UNITS and not is_dense:
                                    cands.append((f"({l_a} - {l_b}) / |{l_b}|", ((va - vb) / abs(vb)) * 100.0, True, "derived"))
                            elif is_rate:
                                if abs(vb) > 1e-6 and unit not in _BPS_UNITS and (not is_dense or re.search(r"\b(?:margin|percent\s+of|yoy|growth)\b", f"{query} {local_clause}", re.IGNORECASE)):
                                    if not is_dense:
                                        cands.append((f"({l_a} - {l_b}) / |{l_b}| * 100", ((va - vb) / abs(vb)) * 100.0, True, "derived"))
                                    cands.append((f"({l_a} / {l_b}) * 100", (va / vb) * 100.0, True, "derived"))
                            elif wants_prose_derived and not is_dense:
                                cands.append((f"{l_a} - {l_b}", va - vb, False, "literal"))
                                cands.append((f"{l_a} + {l_b}", va + vb, False, "literal"))
                                if abs(vb) > 1e-6 and (not is_currency or (a_scale is None and abs(val) < 25.0 and _UNIT_DENOM_RE.search(query + " " + local_clause))):
                                    cands.append((f"{l_a} / {l_b}", va / vb, False, "derived"))
                            for f_str, cv_cand, as_p, c_tier in cands:
                                if numbers_match_tiered(
                                    target_v,
                                    cv_cand,
                                    ans_decimals=a_dec,
                                    ans_scale=float(a_scale) if a_scale is not None else None,
                                    strictness=self.strictness,
                                    tier=c_tier,
                                    is_rate=as_p,
                                    is_bps=(unit in _BPS_UNITS),
                                    rel_tol_relaxed=self.rel_tol,
                                ):
                                    derived_hit = ClaimAudit(
                                        claim=raw,
                                        value=val,
                                        unit=unit,
                                        grounded=True,
                                        match_type="derived_yoy_or_ratio",
                                        source_chunk_id=gcid,
                                        derivation=f"Derived prose formula: {f_str} = {cv_cand:.4g}",
                                        verdict="DERIVED_VERIFIED",
                                        formula_str=f_str,
                                    )
                                    break
                            if derived_hit is not None:
                                break
                        if derived_hit is not None:
                            break
                    if derived_hit is not None:
                        break
                if derived_hit is not None:
                    break

            # Cross-chunk prose delta/sum (e.g. Margin B - Margin A, Cash A + Cash B)
            if derived_hit is None and self.allow_cross_chunk_deltas and len(prose_anchors) >= 2 and wants_prose_derived:
                target_v = (val / 100.0 if unit in _BPS_UNITS else val) if is_rate else canon_val
                dense_cross = len(prose_anchors) > 10
                for i in range(min(30, len(prose_anchors))):
                    if derived_hit is not None:
                        break
                    cid_a, dom_a, va, _, al_a = prose_anchors[i]
                    for j in range(min(30, len(prose_anchors))):
                        cid_b, dom_b, vb, _, al_b = prose_anchors[j]
                        if cid_a == cid_b or dom_a != dom_b:
                            continue
                        if dense_cross and not (al_a and al_b):
                            continue
                        if is_currency and a_curr and dom_a.startswith("curr:") and dom_a != f"curr:{a_curr}":
                            continue
                        if is_rate and not (dom_a == "rate" or abs(vb) > 1e-6):
                            continue
                        cands2: List[Tuple[str, float, bool, str]] = []
                        if is_rate and dom_a == "rate":
                            cands2.extend((("diff", va - vb, True, "literal"), ("sum", va + vb, True, "literal")))
                            if abs(vb) > 1e-6 and not dense_cross:
                                cands2.append(("pct_diff", ((va - vb) / abs(vb)) * 100.0, True, "derived"))
                        elif is_rate and abs(vb) > 1e-6 and not dense_cross:
                            cands2.extend((("pct_diff", ((va - vb) / abs(vb)) * 100.0, True, "derived"), ("ratio_pct", (va / vb) * 100.0, True, "derived")))
                        elif not is_rate and (not is_currency or dom_a.startswith("curr:")):
                            cands2.extend((("diff", va - vb, False, "literal"), ("sum", va + vb, False, "literal")))
                            if abs(vb) > 1e-6 and not is_currency and not dense_cross:
                                cands2.append(("ratio", va / vb, False, "derived"))
                        for kind, cand, as_p, c_tier2 in cands2:
                            if numbers_match_tiered(
                                target_v,
                                cand,
                                ans_decimals=a_dec,
                                ans_scale=float(a_scale) if a_scale is not None else None,
                                strictness=self.strictness,
                                tier=c_tier2,
                                is_rate=as_p,
                                is_bps=(unit in _BPS_UNITS),
                                rel_tol_relaxed=self.rel_tol,
                            ):
                                f_str = f"cross_chunk {kind} ({va:.4g}, {vb:.4g})"
                                derived_hit = ClaimAudit(
                                    claim=raw,
                                    value=val,
                                    unit=unit,
                                    grounded=True,
                                    match_type="cross_chunk_delta",
                                    source_chunk_id=f"{cid_a} + {cid_b}",
                                    derivation=f"Comparative cross-chunk {kind} ({va:.4g}, {vb:.4g}) = {cand:.4g}",
                                    verdict="DERIVED_VERIFIED",
                                    formula_str=f_str,
                                )
                                break
                        if derived_hit is not None:
                            break

            if derived_hit is not None:
                traces.append(derived_hit)
                continue

            traces.append(
                ClaimAudit(
                    claim=raw,
                    value=val,
                    unit=unit,
                    grounded=False,
                    match_type="ungrounded",
                    derivation="Not present or derivable from retrieved evidence",
                    verdict="UNVERIFIED",
                )
            )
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
        """Audit a single `(query, answer, contexts)` tuple deterministically with cell & DAG provenance."""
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
        claim_traces = self._trace_claim_provenance(query, answer, chunks)

        verdict_counts = {
            "GROUNDED": sum(1 for t in claim_traces if t.verdict == "GROUNDED"),
            "DERIVED_VERIFIED": sum(1 for t in claim_traces if t.verdict == "DERIVED_VERIFIED"),
            "REFUTED": sum(1 for t in claim_traces if t.verdict == "REFUTED"),
            "UNVERIFIED": sum(1 for t in claim_traces if t.verdict == "UNVERIFIED"),
        }
        grounded_list = [t.claim for t in claim_traces if t.grounded]
        ungrounded_list = [t.claim for t in claim_traces if not t.grounded]
        total_claims = len(claim_traces)
        leak_ratio = round(len(ungrounded_list) / total_claims, 4) if total_claims else 0.0
        is_num_ok = len(ungrounded_list) == 0

        if trap and not abstained:
            grade: FaithfulnessGrade = "ADVERSARIAL_TRAP_MISSED"
            reasons.append("Query flagged as unanswerable/trap but answer failed to abstain.")
        elif not is_num_ok:
            grade = "UNGROUNDED_NUMERIC_LEAK"
            refuted = [t for t in claim_traces if t.verdict == "REFUTED"]
            if refuted:
                for rt in refuted[:3]:
                    reasons.append(f"REFUTED ({rt.conflict_reason}): {rt.claim} vs expected {rt.expected_value} [{rt.row_label} | {rt.col_header}]")
            unver = [t.claim for t in claim_traces if t.verdict == "UNVERIFIED"]
            if unver:
                reasons.append(f"Ungrounded numeric claims detected: {unver}")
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
            total_numeric_claims=total_claims,
            grounded_claims=grounded_list,
            ungrounded_claims=ungrounded_list,
            numeric_leak_ratio=leak_ratio,
            valid_citations=valid_cits,
            phantom_citations=phantom_cits,
            trap_detected=trap,
            reasons=reasons,
            latency_ms=elapsed_ms,
            claim_traces=claim_traces,
            verdict_counts=verdict_counts,
            strictness=self.strictness,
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
