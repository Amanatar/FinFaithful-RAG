"""
FinFaithful-RAG: Deterministic Post-Generation Numeric Grounding Verifier & Calculator.

Mitigates parametric memory leakage (e.g., SEC_BENCH_002 generating stale memorized figures
instead of retrieved chunk numbers), GAAP parenthetical sign-flips, scale/unit swaps
($M vs $B vs $T, bps vs %), and eliminates LLM mental-arithmetic drift on YoY % / ratios.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

_CURRENCY_MAP: Dict[str, str] = {
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
    "₹": "INR",
}

_SCALE_UNITS: Dict[str, float] = {
    "thousand": 1e3,
    "thousands": 1e3,
    "k": 1e3,
    "million": 1e6,
    "millions": 1e6,
    "mn": 1e6,
    "m": 1e6,
    "billion": 1e9,
    "billions": 1e9,
    "bn": 1e9,
    "b": 1e9,
    "trillion": 1e12,
    "trillions": 1e12,
    "tn": 1e12,
    "t": 1e12,
}

_RATE_UNITS = frozenset({"%", "bps", "basis point", "basis points", "percent", "percentage"})
_BPS_UNITS = frozenset({"bps", "basis point", "basis points"})

# Matches currency/percent/decimal/bps numbers like $254,098, $1.2b, $2,018mn, 14.5%, 150 bps, 42.10B
_NUM_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"([+-]?[$€£¥₹]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?:\s*(%|(?i:bps|basis\s+points?|percent|percentage|trillions?|billions?|millions?|thousands?|tn|bn|mn)(?![A-Za-z0-9_]))"
    r"|\s*([TBMKtbmk])(?![A-Za-z0-9_-]))?"
)

# Scrub metadata/reference/date identifiers before numeric auditing
_STRIP_CITATIONS = re.compile(r"\[[^\]]+\]")
_MONTH_DATE_RE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?(?:\s*,\s*(?:19|20)\d{2})?(?!\s*%)\b"
)
_ISO_DATE_RE = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/(?:19|20)?\d{2}\b")
_ITEM_REF = re.compile(
    r"\b(?:Item|Items|Note|Notes|ASC|Topic|FASB|Rule|Section|Exhibit|Schedule|ASU|ARB|FIN)\s+\d+[A-Za-z0-9.-]*\b",
    re.IGNORECASE,
)
_FORM_REF = re.compile(r"\b10-?[KQ]\b|\b8-?K\b|\b20-?F\b|\bFY\s*(?:19|20)?\d{2}\b", re.IGNORECASE)
_COMPANY_3M_RE = re.compile(
    r"(?<![$€£¥₹])\b3M(?=(?:'s)?\s+(?:Company|Corp|Corporation|common|shareholders|business|overall|reported|posted|net|operating|consolidated)\b)"
)

# Parenthetical GAAP negatives like ($1,234), $(1,234), ($ 1,234), (4.2%), (14.2)
_PAREN_NEG_DOLLAR = re.compile(
    r"([$€£¥₹])\(\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(%|bps|basis\s+points?|percent|percentage|trillions?|billions?|millions?|thousands?|tn|bn|mn|T|B|M|K|t|b|m|k)?\s*\)",
    re.IGNORECASE,
)
_PAREN_NEG_INNER = re.compile(
    r"\(\s*([$€£¥₹]?(?:\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?))\s*"
    r"(%|bps|basis\s+points?|percent|percentage|trillions?|billions?|millions?|thousands?|tn|bn|mn|T|B|M|K|t|b|m|k)?\s*\)",
    re.IGNORECASE,
)

_PAREN_EXEMPT_PREFIX_RE = re.compile(
    r"\b(?:note|notes|item|items|asc|topic|fasb|rule|section|subsection|clause|paragraph|"
    r"footnote|exhibit|schedule|part|article|chapter|step|case|fig|figure|table|page|pp?|see)\s*$",
    re.IGNORECASE,
)
_PAREN_LOSS_PREFIX_RE = re.compile(
    r"(?:net\s+loss|operating\s+loss|loss\s+of|deficit\s+of|expense\s+of|charge\s+of)\s*$",
    re.IGNORECASE,
)
_NON_LIST_UNIT_AFTER_RE = re.compile(
    r"^[ \t]+(?:million|millions|billion|billions|thousand|thousands|trillion|trillions|percent|bps|basis|mn|bn|tn)\b",
    re.IGNORECASE,
)
_PREC_RESTATEMENT_RE = re.compile(
    r"(?:^|[^-\w])"
    r"([$€£¥₹]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*(%|(?:bps|basis\s+points?|percent|percentage|trillions?|billions?|millions?|thousands?|tn|bn|mn|T|B|M|K)\b)"
    r"\s*(?:(?:,\s*)?(?:or|approx\.?|approximately|i\.e\.))?\s*$",
    re.IGNORECASE,
)

_CHUNK_SCALE_HDR_RE = re.compile(
    r"\(\s*(?:[$€£¥₹]|dollars?|amounts?|usd|eur|euros?|gbp|pounds?)?\s*in\s+(?:[$€£¥₹]\s*)?(thousands?|millions?|billions?|trillions?)\b[^()]{0,45}\)"
    r"|\(\s*(Thousands|Millions|Billions)\s*(?:,\s*except[^()]*)?\)"
    r"|\(\s*(?:in\s+)?[$€£¥₹]\s*(thousands?|millions?|billions?)\s*\)",
    re.IGNORECASE,
)
_PER_SHARE_LINE_RE = re.compile(r"\b(?:per\s+(?:share|diluted|basic|unit)|eps|par\s+value)\b", re.IGNORECASE)


def detect_chunk_scale_and_currency(text: str) -> Tuple[Optional[float], str]:
    """Detect table-level scale factor (e.g. `($ in millions)` -> 1e6) and currency."""
    implied_scale: Optional[float] = None
    implied_curr = ""
    head = (text or "")[:1200]
    m = _CHUNK_SCALE_HDR_RE.search(head)
    if m:
        unit_tok = (m.group(1) or m.group(2) or m.group(3) or "").lower()
        # Reject lowercase parenthetical `millions` unless preceded by `$`/`in `/`Dollars`/`Amounts` or capitalized
        if m.group(2) and m.group(2)[0].islower():
            pass
        else:
            implied_scale = _SCALE_UNITS.get(unit_tok)
        snippet = m.group(0)
        for sym, code in _CURRENCY_MAP.items():
            if sym in snippet:
                implied_curr = code
                break
        if not implied_curr and re.search(r"\b(?:dollars?|usd)\b", snippet, re.IGNORECASE):
            implied_curr = "USD"
        elif not implied_curr and re.search(r"\beuros?\b", snippet, re.IGNORECASE):
            implied_curr = "EUR"
        elif not implied_curr and re.search(r"\bpounds?\b", snippet, re.IGNORECASE):
            implied_curr = "GBP"
    return implied_scale, implied_curr


def _to_float_variants(raw_num: str, unit: str = "") -> List[float]:
    """Convert raw numeric string + optional unit into base value."""
    cleaned = re.sub(r"[$€£¥₹,\s]", "", raw_num)
    try:
        val = float(cleaned)
    except ValueError:
        return []
    u = re.sub(r"\s+", " ", (unit or "").strip().lower())
    if u in _SCALE_UNITS:
        return [val, val * _SCALE_UNITS[u]]
    return [val]


def _normalize_accounting_negatives(text: str) -> str:
    """
    Convert genuine parenthetical GAAP negatives (`($1,234)`, `$(1,234)`, `($ 1,234)`, `(4.25%)`,
    `(14.2)`) and spaced signs (`- $1,250`, `$\\n1,671`) into signed tokens while preserving prose
    references (`Note (1)`, `Item (3)`, `ASC (606)`), standalone years (`(2014)`, `(2036)`), and
    list enumerations (`(1) usual ...`).
    """
    out = re.sub(r"([$€£¥₹])[ \t\r\n]+(?=\d|\()", r"\1", text or "")
    out = re.sub(r"(?<![A-Za-z0-9_])([+-])[ \t\r\n]+(?=[$€£¥₹]?\d)", r"\1", out)
    out = _PAREN_NEG_DOLLAR.sub(
        lambda m: f"-{m.group(1)}{m.group(2)}{('' if m.group(3) == '%' else ' ' + m.group(3)) if m.group(3) else ''}",
        out,
    )

    def _repl(match: re.Match[str]) -> str:
        inner = match.group(1)
        unit = match.group(2) or ""
        start, end = match.span()
        before = out[:start]
        after = out[end:]

        has_curr = any(sym in inner for sym in _CURRENCY_MAP)
        plain = re.sub(r"[$€£¥₹,\s]", "", inner)

        if not has_curr and _PAREN_EXEMPT_PREFIX_RE.search(before):
            return match.group(0)

        # Preserve parenthetical unit restatements e.g. "$123,301 million ($123.3 billion)" or "1.50% (150 bps)"
        seg = re.split(r"[|;\n]", before)[-1]
        m_prec = _PREC_RESTATEMENT_RE.search(seg)
        if m_prec and unit:
            p_raw = re.sub(r"[$€£¥₹,\s]", "", m_prec.group(1))
            p_unit = re.sub(r"\s+", " ", m_prec.group(2).strip().lower())
            i_unit = re.sub(r"\s+", " ", unit.strip().lower())
            try:
                p_val = float(p_raw)
                i_val = float(plain)
            except ValueError:
                p_val, i_val = 0.0, 0.0
            if p_unit != i_unit and p_val > 0 and i_val > 0:
                if p_unit in _SCALE_UNITS and i_unit in _SCALE_UNITS:
                    p_abs = p_val * _SCALE_UNITS[p_unit]
                    i_abs = i_val * _SCALE_UNITS[i_unit]
                    if abs(p_abs - i_abs) <= 0.05 * max(p_abs, i_abs):
                        return match.group(0)
                elif p_unit in _RATE_UNITS and i_unit in _RATE_UNITS:
                    p_pct = p_val / 100.0 if p_unit in _BPS_UNITS else p_val
                    i_pct = i_val / 100.0 if i_unit in _BPS_UNITS else i_val
                    if abs(p_pct - i_pct) <= 0.05 * max(p_pct, i_pct, 1e-6):
                        return match.group(0)

        if not has_curr and not unit and "." not in inner and "," not in inner and plain.isdigit():
            ival = int(plain)
            if 1950 <= ival <= 2099:
                return match.group(0)
            in_table_cell = bool(re.search(r"\|\s*$", before) and re.match(r"^\s*\|", after))
            if (
                1 <= ival <= 30
                and not in_table_cell
                and re.match(r"^[ \t]+[A-Za-z]", after)
                and not _NON_LIST_UNIT_AFTER_RE.match(after)
                and not _PAREN_LOSS_PREFIX_RE.search(before)
            ):
                return match.group(0)

        suffix = ""
        if unit:
            suffix = "%" if unit == "%" else f" {unit}"
        return f"-{inner}{suffix}"

    return _PAREN_NEG_INNER.sub(_repl, out)


def extract_numeric_claims(
    text: str,
    min_abs_value: float = 0.0,
    track_line_context: bool = False,
) -> List[Dict[str, Any]]:
    """
    Extract numeric claims from text while stripping citations, SEC form/Note/Item refs,
    calendar dates, and bare fiscal calendar years (1950-2099).
    """
    scrubbed = _STRIP_CITATIONS.sub(" ", text or "")
    scrubbed = _MONTH_DATE_RE.sub(" ", scrubbed)
    scrubbed = _ISO_DATE_RE.sub(" ", scrubbed)
    scrubbed = _ITEM_REF.sub(" ", scrubbed)
    scrubbed = _FORM_REF.sub(" ", scrubbed)
    scrubbed = _COMPANY_3M_RE.sub(" ", scrubbed)
    scrubbed = _normalize_accounting_negatives(scrubbed)

    per_share_spans: List[Tuple[int, int]] = []
    if track_line_context:
        offset = 0
        for ln in scrubbed.splitlines(keepends=True):
            if _PER_SHARE_LINE_RE.search(ln):
                per_share_spans.append((offset, offset + len(ln)))
            offset += len(ln)

    claims: List[Dict[str, Any]] = []
    for match in _NUM_PATTERN.finditer(scrubbed):
        raw_num = match.group(1)
        word_unit = match.group(2) or ""
        short_unit = match.group(3) or ""
        unit = word_unit or short_unit

        curr_code = ""
        for sym, code in _CURRENCY_MAP.items():
            if sym in raw_num:
                curr_code = code
                break

        # Gate lowercase single-letter suffix (t/b/m/k) to avoid false matches on bare prose tokens
        if short_unit and short_unit.islower() and not curr_code:
            unit = ""

        cleaned = re.sub(r"[$€£¥₹,]", "", raw_num)
        try:
            base_val = float(cleaned)
        except ValueError:
            continue

        unit_norm = re.sub(r"\s+", " ", unit.strip().lower())
        if not curr_code and not unit_norm and "." not in cleaned and "," not in cleaned:
            if cleaned.lstrip("+-").isdigit() and 1950 <= int(abs(base_val)) <= 2099:
                continue

        # Preserve explicit currency, rate, and tiny decimals ($0.009) even when abs < min_abs_value
        is_tiny_metric = curr_code != "" or unit_norm != "" or ("." in cleaned and abs(base_val) > 0.0)
        if abs(base_val) < min_abs_value and not is_tiny_metric:
            continue

        scale = _SCALE_UNITS.get(unit_norm)
        is_rate = unit_norm in _RATE_UNITS
        is_currency = (curr_code != "") or (unit_norm in _SCALE_UNITS)
        canon_val = base_val * float(scale) if scale is not None else base_val
        pos = match.start()
        line_ps = any(lo <= pos < hi for lo, hi in per_share_spans)

        claims.append(
            {
                "raw": f"{raw_num} {unit}".strip(),
                "value": base_val,
                "canonical_value": canon_val,
                "unit": unit_norm,
                "currency": curr_code,
                "scale_factor": scale,
                "is_currency": is_currency,
                "is_rate": is_rate,
                "line_per_share": line_ps,
                "variants": _to_float_variants(raw_num, unit),
            }
        )
    return claims


def build_context_numeric_pool(
    retrieved_chunks: List[Dict[str, Any]],
    include_pairwise_derived: bool = True,
) -> List[float]:
    """
    Collect canonical numeric magnitudes grounded in retrieved chunks along with
    first-order same-chunk pairwise deltas, sums, ratios, and YoY percentages.
    """
    pool: List[float] = []
    for chunk in retrieved_chunks:
        text = str(chunk.get("text", ""))
        imp_scale, _ = detect_chunk_scale_and_currency(text)
        chunk_claims = extract_numeric_claims(text, min_abs_value=0.0, track_line_context=True)

        rates_pct: List[float] = []
        canon_scalars: List[float] = []
        bare_scalars: List[float] = []
        for c in chunk_claims:
            val = float(c["value"])
            if c.get("is_rate"):
                pct_val = val / 100.0 if c.get("unit") in _BPS_UNITS else val
                pool.append(pct_val)
                rates_pct.append(pct_val)
            else:
                pool.append(val)
                scale = c.get("scale_factor") or (None if c.get("line_per_share") else imp_scale)
                c_val = val * float(scale) if scale is not None else val
                if scale is not None:
                    pool.append(c_val)
                canon_scalars.append(c_val)
                bare_scalars.append(val)

        if include_pairwise_derived:
            for group in (canon_scalars[:25], bare_scalars[:25], rates_pct[:25]):
                for i in range(len(group)):
                    for j in range(len(group)):
                        if i == j:
                            continue
                        a, b = group[i], group[j]
                        pool.append(a - b)
                        pool.append(a + b)
                        if abs(b) > 1e-6:
                            pool.append(((a - b) / abs(b)) * 100.0)
                            pool.append((a / b) * 100.0)
                            pool.append(a / b)
    return pool


def _matches_pool(variants: List[float], pool: List[float], rel_tol: float = 0.015) -> bool:
    """Strict same-sign comparison within tolerance; negative claims NEVER match positive values."""
    for v in variants:
        av = abs(v)
        for p in pool:
            ap = abs(p)
            if av >= 1.0 and ap >= 1.0:
                abs_buf = 0.06
            elif min(av, ap) >= 0.05:
                abs_buf = 0.005
            elif av == 0.0 and ap == 0.0:
                return True
            else:
                abs_buf = 0.02 * min(av, ap) + 1e-9
            tol = max(abs_buf, rel_tol * max(av, ap))
            if abs(v - p) <= tol:
                return True
    return False


def _claims_match(
    ans_claim: Dict[str, Any],
    ctx_claim: Dict[str, Any],
    rel_tol: float = 0.02,
    ctx_implied_scale: Optional[float] = None,
    ctx_implied_currency: str = "",
) -> bool:
    """
    Compare two numeric claims strictly across currency symbol, rate/scalar type,
    canonical scale ($M <-> $B <-> $T, bps <-> %), and sign without false scale aliasing.
    """
    a_val = float(ans_claim["value"])
    c_val = float(ctx_claim["value"])
    a_scale = ans_claim.get("scale_factor")
    c_scale = ctx_claim.get("scale_factor")
    a_rate = bool(ans_claim.get("is_rate"))
    c_rate = bool(ctx_claim.get("is_rate"))
    a_curr = str(ans_claim.get("currency") or "")
    c_curr = str(ctx_claim.get("currency") or ("" if ctx_claim.get("line_per_share") else ctx_implied_currency))

    # Distinct currency symbols (e.g. $100 vs EUR 100) cannot verify each other
    if a_curr and c_curr and a_curr != c_curr:
        return False

    # Percentage/bps rates never match bare counts (e.g. 150% vs 150 engineers)
    if a_rate != c_rate:
        return False

    # Rates compare strictly in canonical percentage space (`150 bps` == `1.50%`, `1.5 bps` != `150 bps`)
    if a_rate and c_rate:
        a_pct = a_val / 100.0 if ans_claim.get("unit") in _BPS_UNITS else a_val
        c_pct = c_val / 100.0 if ctx_claim.get("unit") in _BPS_UNITS else c_val
        return _matches_pool([a_pct], [c_pct], rel_tol=rel_tol)

    c_eff_scale = c_scale if c_scale is not None else (None if ctx_claim.get("line_per_share") else ctx_implied_scale)

    # Answer specifies an explicit scale suffix ($M / $B / $T / $K / $mn)
    if a_scale is not None:
        a_usd = a_val * float(a_scale)
        c_usd = c_val * float(c_eff_scale) if c_eff_scale is not None else c_val
        return _matches_pool([a_usd], [c_usd], rel_tol=rel_tol)

    # Answer is bare while context specifies explicit inline scale ($100 million -> 1e8 USD)
    if c_scale is not None:
        return _matches_pool([a_val], [c_val * float(c_scale)], rel_tol=rel_tol)

    # Both answer and context are bare numbers (may use table-level implied scale e.g. 50 in ($ thousands) -> $50,000)
    c_candidates = [c_val]
    if c_eff_scale is not None:
        c_candidates.append(c_val * float(c_eff_scale))
    return _matches_pool([a_val], c_candidates, rel_tol=rel_tol)


def verify_numeric_grounding(
    answer: str,
    retrieved_chunks: List[Dict[str, Any]],
    rel_tol: float = 0.02,
) -> Dict[str, Any]:
    """
    Audit numeric claims in an answer strictly against retrieved chunk numbers,
    table-header implied scales, currency consistency, and same-domain derived arithmetic.
    """
    text = answer or ""
    claims = extract_numeric_claims(text, min_abs_value=0.0)
    has_abstention = "[INSUFFICIENT_FILING_EVIDENCE]" in text or "[INSUFFICIENT_EVIDENCE]" in text
    if has_abstention and not claims:
        return {
            "audit_status": "ABSTAINED",
            "is_grounded": True,
            "total_claims": 0,
            "grounded_claims": [],
            "ungrounded_claims": [],
            "leak_ratio": 0.0,
        }

    if not claims:
        return {
            "audit_status": "VERIFIED_NO_NUMERIC_CLAIMS",
            "is_grounded": True,
            "total_claims": 0,
            "grounded_claims": [],
            "ungrounded_claims": [],
            "leak_ratio": 0.0,
        }

    chunk_data: List[Tuple[List[Dict[str, Any]], Optional[float], str, List[float], List[float], List[Tuple[float, str]]]] = []
    for ch in retrieved_chunks:
        ch_text = str(ch.get("text", ""))
        imp_scale, imp_curr = detect_chunk_scale_and_currency(ch_text)
        ch_claims = extract_numeric_claims(ch_text, min_abs_value=0.0, track_line_context=True)

        rates_pct: List[float] = []
        scalars_canon: List[float] = []
        curr_items: List[Tuple[float, str]] = []
        for cc in ch_claims:
            v = float(cc["value"])
            if cc.get("is_rate"):
                rates_pct.append(v / 100.0 if cc.get("unit") in _BPS_UNITS else v)
            else:
                eff_scale = cc.get("scale_factor") or (None if cc.get("line_per_share") else imp_scale)
                cv = v * float(eff_scale) if eff_scale is not None else v
                if cc.get("is_currency"):
                    cc_curr = str(cc.get("currency") or imp_curr or "USD")
                    curr_items.append((cv, cc_curr))
                else:
                    scalars_canon.append(cv)

        derived_rates: List[float] = []
        derived_scalars: List[float] = []
        derived_currency: List[Tuple[float, str]] = []

        for grp in (rates_pct[:25],):
            for i in range(len(grp)):
                for j in range(len(grp)):
                    if i == j:
                        continue
                    a, b = grp[i], grp[j]
                    derived_rates.append(a - b)
                    derived_rates.append(a + b)
                    if abs(b) > 1e-6:
                        derived_rates.append(((a - b) / abs(b)) * 100.0)

        same_curr_vals: List[Tuple[float, str]] = curr_items[:25]
        for i in range(len(same_curr_vals)):
            for j in range(len(same_curr_vals)):
                if i == j:
                    continue
                a, ca = same_curr_vals[i]
                b, cb = same_curr_vals[j]
                if ca != cb:
                    continue
                derived_currency.append((a - b, ca))
                derived_currency.append((a + b, ca))
                if abs(b) > 1e-6:
                    derived_rates.append(((a - b) / abs(b)) * 100.0)
                    derived_rates.append((a / b) * 100.0)
                    derived_scalars.append(a / b)

        for grp in (scalars_canon[:25],):
            for i in range(len(grp)):
                for j in range(len(grp)):
                    if i == j:
                        continue
                    a, b = grp[i], grp[j]
                    derived_scalars.append(a - b)
                    derived_scalars.append(a + b)
                    if abs(b) > 1e-6:
                        derived_rates.append(((a - b) / abs(b)) * 100.0)
                        derived_rates.append((a / b) * 100.0)
                        derived_scalars.append(a / b)

        chunk_data.append((ch_claims, imp_scale, imp_curr, derived_rates, derived_scalars, derived_currency))

    grounded: List[str] = []
    ungrounded: List[str] = []

    for claim in claims:
        matched = any(
            _claims_match(
                claim,
                cc,
                rel_tol=rel_tol,
                ctx_implied_scale=imp_scale,
                ctx_implied_currency=imp_curr,
            )
            for ch_list, imp_scale, imp_curr, _, _, _ in chunk_data
            for cc in ch_list
        )
        if not matched:
            if claim.get("is_rate"):
                a_pct = float(claim["value"]) / 100.0 if claim.get("unit") in _BPS_UNITS else float(claim["value"])
                matched = any(_matches_pool([a_pct], d_rates, rel_tol=rel_tol) for _, _, _, d_rates, _, _ in chunk_data)
            elif claim.get("is_currency"):
                a_canon = float(claim["canonical_value"])
                a_curr = str(claim.get("currency") or "")
                matched = any(
                    _matches_pool([a_canon], [dv], rel_tol=rel_tol)
                    for _, _, imp_curr, _, _, d_curr in chunk_data
                    for dv, dc in d_curr
                    if not a_curr or a_curr == dc
                )
            else:
                a_val = float(claim["canonical_value"])
                matched = any(_matches_pool([a_val], d_scal, rel_tol=rel_tol) for _, _, _, _, d_scal, _ in chunk_data)

        if matched:
            grounded.append(claim["raw"])
        else:
            ungrounded.append(claim["raw"])

    total = len(claims)
    leak_ratio = round(len(ungrounded) / total, 4) if total else 0.0
    is_grounded = len(ungrounded) == 0

    return {
        "audit_status": "VERIFIED" if is_grounded else "UNGROUNDED_NUMERIC_LEAK",
        "is_grounded": is_grounded,
        "total_claims": total,
        "grounded_claims": grounded,
        "ungrounded_claims": ungrounded,
        "leak_ratio": leak_ratio,
    }


def compute_verified_yoy(current_value: float, prior_value: float) -> Dict[str, Optional[float]]:
    """Deterministic YoY absolute change and percentage growth calculator."""
    diff = float(current_value) - float(prior_value)
    pct: Optional[float] = None
    if abs(prior_value) > 1e-12:
        pct = round((diff / abs(prior_value)) * 100.0, 2)
    return {
        "current_value": float(current_value),
        "prior_value": float(prior_value),
        "absolute_change": round(diff, 4),
        "yoy_pct": pct,
    }


def compute_verified_ratio(numerator: float, denominator: float, as_pct: bool = True) -> Optional[float]:
    """Deterministic margin, effective tax rate, or ratio helper."""
    if abs(denominator) <= 1e-12:
        return None
    ratio = float(numerator) / float(denominator)
    return round(ratio * (100.0 if as_pct else 1.0), 4)
