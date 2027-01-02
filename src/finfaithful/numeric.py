"""
FinFaithful-RAG: Deterministic Numeric Claim Extractor, Scale Resolver & Tiered Tolerances.

Mitigates parametric memory leakage, GAAP parenthetical sign-flips, scale/unit swaps
($M vs $B vs $T, bps vs %), and enforces tiered precision tolerances (`literal` 0.15% / half-ULP
vs `derived` 1.0% / 0.15pp).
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

_STRIP_CITATIONS = re.compile(r"\[[^\]]+\]")
_MONTH_DATE_RE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"(?:\.?\s+(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?(?:\s*,\s*(?:19|20)\d{2})?(?!\s*%)\b|['’]\d{2}\b)"
)
_ISO_DATE_RE = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/(?:19|20)?\d{2}\b")
_ITEM_REF = re.compile(
    r"\b(?:Item|Items|Note|Notes|ASC|Topic|FASB|Rule|Section|Exhibit|Schedule|ASU|ARB|FIN)\s+\d+[A-Za-z0-9.-]*\b",
    re.IGNORECASE,
)
_FORM_REF = re.compile(r"\b10-?[KQ]\b|\b8-?K\b|\b20-?F\b|\bFY\s*(?:19|20)?\d{2}\b", re.IGNORECASE)
_COMPANY_3M_RE = re.compile(
    r"(?<![$€£¥₹\d.])\b3M(?=(?:'s|\s*(?:Company|Corp|Corporation|common|shareholders|business|overall|reported|posted|net|operating|consolidated|was|is|had|has|in|for|by|name|as|at|segment|uses|cost|product|products|sales|group|brand|revenue|employees|operations|global|manufacturing|industrial)\b)|'s)"
)
# Bullet list coupon rate like "\n-1.500% Notes due 2026" is a markdown list dash, not negative yield
_BULLET_RATE_RE = re.compile(
    r"(?m)^-\s*(?=\d+(?:\.\d+)?\s*(?:%|percent)\s+(?:Notes|Senior|Bonds|Debentures|Subordinated|Convertible|equity|stake|share|interest|ownership|due\b))"
)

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
    r"footnote|exhibit|schedule|part|article|chapter|step|case|fig|figure|table|page|pp?|see|approx\.?|roughly)\s*$",
    re.IGNORECASE,
)
_PAREN_LOSS_PREFIX_RE = re.compile(
    r"(?:net\s+loss|operating\s+loss|loss\s+of|deficit\s+of|expense\s+of|charge\s+of|outflow\s+of)\s*$",
    re.IGNORECASE,
)
_ENUM_LIST_MARKER_RE = re.compile(r"(?m)^[ \t]*-?\d+[.)](?=[ \t]+[A-Za-z])")
_INLINE_PAREN_ENUM_RE = re.compile(
    r"\([1-9]\)(?=[ \t]+(?!(?:million|millions|billion|billions|thousand|thousands|trillion|trillions|percent|bps|basis|mn|bn|tn)\b)[A-Za-z]{2,})",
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
    r"\(\s*(?:[$€£¥₹]|dollars?|amounts?|usd|eur|euros?|gbp|pounds?)?\s*(?:\band\s+shares\s+)?(?:in\s*)?(?:[$€£¥₹]\s*)?(thousands?|millions?|billions?|trillions?)\b[^()]{0,55}\)"
    r"|\(\s*(Thousands|Millions|Billions)\s*(?:,\s*except[^()]*)?\)"
    r"|\(\s*(?:in\s*)?[$€£¥₹]\s*(thousands?|millions?|billions?)\s*\)"
    r"|^[ \t]*(?:[$€£¥₹]|dollars?|amounts?|usd|eur|euros?|gbp|pounds?)?[ \t]*in[ \t]+(?:[$€£¥₹][ \t]*)?(thousands?|millions?|billions?|trillions?)\b[^\n]{0,55}$",
    re.IGNORECASE | re.MULTILINE,
)
_QUERY_UNIT_RE = re.compile(
    r"\b(?:in|answer\s+in|expressed\s+in)\s+(?:US\s+dollars|USD|\$)\s*(thousands?|millions?|billions?|trillions?)\b",
    re.IGNORECASE,
)
_UNIT_DENOM_RE = re.compile(r"\b(?:per|to\s+generate|for\s+every)\s+\$1(?=\s+(?:of|in)\b)", re.IGNORECASE)
_DURATION_PHRASE_RE = re.compile(r"\b(?:the\s+)?(?:3|6|9|12)[- ]months?\s+(?:ended|period)\b", re.IGNORECASE)
_PER_SHARE_LINE_RE = re.compile(r"\b(?:per\s+(?:share|diluted|basic|unit)|eps|par\s+value|cents\))\b", re.IGNORECASE)


def find_scale_regions(text: str) -> List[Tuple[int, Optional[float], str]]:
    """Scan an entire chunk/filing page for `(char_offset, unit_scale, currency)` table preambles."""
    regions: List[Tuple[int, Optional[float], str]] = []
    if not text:
        return regions
    low_all = text.lower()
    if "thousand" not in low_all and "million" not in low_all and "billion" not in low_all and "trillion" not in low_all:
        return regions
    for m in _CHUNK_SCALE_HDR_RE.finditer(text):
        unit_tok = (m.group(1) or m.group(2) or m.group(3) or m.group(4) or "").lower()
        if m.group(2) and m.group(2)[0].islower():
            continue
        scale = _SCALE_UNITS.get(unit_tok)
        snippet = m.group(0)
        curr = ""
        for sym, code in _CURRENCY_MAP.items():
            if sym in snippet:
                curr = code
                break
        if not curr and re.search(r"\b(?:dollars?|usd)\b", snippet, re.IGNORECASE):
            curr = "USD"
        elif not curr and re.search(r"\beuros?\b", snippet, re.IGNORECASE):
            curr = "EUR"
        elif not curr and re.search(r"\bpounds?\b", snippet, re.IGNORECASE):
            curr = "GBP"
        if scale is not None:
            regions.append((m.start(), scale, curr))
    return regions


def detect_chunk_scale_and_currency(text: str) -> Tuple[Optional[float], str]:
    """Detect primary table-level scale factor (e.g. `($ in millions)` -> 1e6) anywhere in text."""
    regions = find_scale_regions(text)
    if regions:
        return regions[0][1], regions[0][2]
    return None, ""


def scale_for_offset(regions: List[Tuple[int, Optional[float], str]], offset: int) -> Tuple[Optional[float], str]:
    """Return active `(unit_scale, currency)` for a character offset within a document/chunk."""
    if not regions:
        return None, ""
    chosen = regions[0]
    for reg in regions:
        if reg[0] <= offset:
            chosen = reg
        else:
            break
    return chosen[1], chosen[2]


def detect_query_unit_and_currency(query: str) -> Tuple[Optional[float], str]:
    """Detect explicit answer unit instructions like `(in USD millions)` or `Answer in USD billions`."""
    m = _QUERY_UNIT_RE.search(query or "")
    if not m:
        return None, ""
    scale = _SCALE_UNITS.get(m.group(1).lower())
    return scale, ("USD" if scale is not None else "")


def _to_float_variants(raw_num: str, unit: str = "") -> List[float]:
    cleaned = re.sub(r"[$€£¥₹,\s]", "", raw_num)
    try:
        val = float(cleaned)
    except ValueError:
        return []
    u = re.sub(r"\s+", " ", (unit or "").strip().lower())
    if u in _SCALE_UNITS:
        return [val, val * _SCALE_UNITS[u]]
    return [val]


def _replace_preserving_len(pattern: re.Pattern[str], text: str) -> str:
    return pattern.sub(lambda m: " " * len(m.group(0)), text)


def _normalize_accounting_negatives(text: str) -> str:
    """
    Convert parenthetical GAAP negatives (`($1,234)`, `$(1,234)`, `($ 1,234)`, `(4.25%)`, `(14.2)`)
    into signed tokens while preserving prose references (`Note (1)`, `Item (3)`, `(2014)`),
    list enumerations (`(1) usual`), appositive restatements (`$123.3B`), and prose commentary
    amounts (`in FY 2023 ($1.8 bn)`).
    """
    if not text:
        return ""
    out = _BULLET_RATE_RE.sub("", text) if "-" in text else text
    if "$" in out or "€" in out or "£" in out or "¥" in out or "₹" in out:
        out = re.sub(r"([$€£¥₹])[ \t\r\n]+(?=\d|\()", r"\1", out)
    if "+" in out or "-" in out:
        out = re.sub(r"(?<![A-Za-z0-9_])([+-])[ \t\r\n]+(?=[$€£¥₹]?\d)", r"\1", out)
    if "(" not in out:
        return out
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

        # Prose appositive inside normal English sentences e.g. "... in FY 2023 ($1.8 bn)."
        in_table_cell = bool(re.search(r"\|\s*$", before) and re.match(r"^\s*\|", after))
        if has_curr and unit.lower() in _SCALE_UNITS and not in_table_cell and not _PAREN_LOSS_PREFIX_RE.search(before):
            recent_clause = before.rsplit("\n", 1)[-1].lower()
            if not re.search(r"\b(?:loss|deficit|negative|charge|expense|used\s+for|outflow)\b", recent_clause):
                return f"{inner}{' ' + unit if unit else ''}"

        if not has_curr and not unit and "." not in inner and "," not in inner and plain.isdigit():
            ival = int(plain)
            if 1950 <= ival <= 2099:
                return match.group(0)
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
    Extract numeric claims while preserving source character spans `(start, end)`,
    decimal precision (`decimals`), and normalized canonical values.
    """
    if not text or not any(ch.isdigit() for ch in text):
        return []
    scrubbed = text
    if "[" in scrubbed:
        scrubbed = _replace_preserving_len(_STRIP_CITATIONS, scrubbed)
    scrubbed = _replace_preserving_len(_ENUM_LIST_MARKER_RE, scrubbed)
    if "(1)" in scrubbed and "(2)" in scrubbed:
        scrubbed = _replace_preserving_len(_INLINE_PAREN_ENUM_RE, scrubbed)
    scrubbed = _replace_preserving_len(_MONTH_DATE_RE, scrubbed)
    if "-" in scrubbed or "/" in scrubbed:
        scrubbed = _replace_preserving_len(_ISO_DATE_RE, scrubbed)
    low_sc = scrubbed.lower()
    if "month" in low_sc:
        scrubbed = _replace_preserving_len(_DURATION_PHRASE_RE, scrubbed)
    if "$1" in scrubbed:
        scrubbed = _replace_preserving_len(_UNIT_DENOM_RE, scrubbed)
    scrubbed = _replace_preserving_len(_ITEM_REF, scrubbed)
    scrubbed = _replace_preserving_len(_FORM_REF, scrubbed)
    if "3M" in scrubbed:
        scrubbed = _replace_preserving_len(_COMPANY_3M_RE, scrubbed)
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

        if short_unit and short_unit.islower() and not curr_code:
            unit = ""

        cleaned = re.sub(r"[$€£¥₹,]", "", raw_num)
        try:
            base_val = float(cleaned)
        except ValueError:
            continue

        unit_norm = re.sub(r"\s+", " ", unit.strip().lower())
        # Keep comma-separated integers like `2,018`, only skip bare 4-digit years `2018`
        if not curr_code and not unit_norm and "." not in raw_num and "," not in raw_num:
            if cleaned.lstrip("+-").isdigit() and 1950 <= int(abs(base_val)) <= 2099:
                continue

        is_tiny_metric = curr_code != "" or unit_norm != "" or ("." in cleaned and abs(base_val) > 0.0)
        if abs(base_val) < min_abs_value and not is_tiny_metric:
            continue

        decimals = len(cleaned.split(".", 1)[1]) if "." in cleaned else 0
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
                "decimals": decimals,
                "start": pos,
                "end": match.end(),
                "variants": _to_float_variants(raw_num, unit),
            }
        )
    return claims


def numbers_match_tiered(
    ans_val: float,
    ctx_val: float,
    *,
    ans_decimals: int = 2,
    ans_scale: Optional[float] = None,
    strictness: str = "strict",
    tier: str = "literal",
    is_rate: bool = False,
    is_bps: bool = False,
    rel_tol_relaxed: float = 0.02,
) -> bool:
    """
    Precision-tiered numeric matcher with strict same-sign enforcement:
      - strict + literal: half-ULP at reported decimal precision (max 0.15% relative error)
      - strict + derived: 1.0% relative error (or 0.15 percentage points for rounded rates/margins)
      - relaxed: backwards-compatible configurable rel_tol
    """
    # Strict sign equality (treat +-0.0 as equal)
    if abs(ans_val) > 1e-12 and abs(ctx_val) > 1e-12 and (ans_val < 0) != (ctx_val < 0):
        return False

    diff = abs(ans_val - ctx_val)
    max_abs = max(abs(ans_val), abs(ctx_val))
    min_abs = min(abs(ans_val), abs(ctx_val))

    if max_abs == 0.0:
        return True

    if strictness == "relaxed":
        if abs(ans_val) >= 1.0 and abs(ctx_val) >= 1.0:
            abs_buf = 0.06
        elif min_abs >= 0.05:
            abs_buf = 0.005
        else:
            abs_buf = 0.02 * min_abs + 1e-9
        return diff <= max(abs_buf, rel_tol_relaxed * max_abs)

    # Half-ULP buffer scaled into canonical units
    scale_mult = float(ans_scale) if ans_scale is not None else 1.0
    half_ulp = 0.5 * (10.0 ** (-max(0, int(ans_decimals)))) * scale_mult
    if is_rate and half_ulp < 0.005 and ans_decimals <= 2:
        half_ulp = max(half_ulp, 0.005)

    if tier == "literal":
        # Literal values allow exact half-ULP rounding only (capped at 0.15% relative error;
        # half-ULP alone applies when max_abs is close to printed precision, but cap wide integer
        # rounding so $3.264T != $3.200T even for integer claims).
        pct_tol = 0.0015 * max_abs
        tol = min(max(half_ulp, pct_tol), max(pct_tol, 0.005 * max_abs if ans_decimals <= 1 else pct_tol))
        if ans_decimals >= 2:
            tol = max(half_ulp, pct_tol)
        # Never allow >1% error in literal tier regardless of decimal formatting
        tol = min(tol, 0.01 * max_abs if ans_decimals <= 1 else max(half_ulp, pct_tol))
        return diff <= max(tol, 1e-9)

    # tier == "derived"
    rel_cap = 0.01 * max_abs
    if is_rate:
        if is_bps:
            return diff <= max(0.005, rel_cap)
        rate_floor = 0.10 if (ans_decimals <= 1 and max_abs > 2.05) else 0.02
        return diff <= max(rate_floor, half_ulp, rel_cap)
    return diff <= max(half_ulp, rel_cap, 1e-9)


def build_context_numeric_pool(
    retrieved_chunks: List[Dict[str, Any]],
    include_pairwise_derived: bool = True,
) -> List[float]:
    """Legacy compatible helper returning scalar pool from chunks."""
    pool: List[float] = []
    for chunk in retrieved_chunks:
        text = str(chunk.get("text", ""))
        regions = find_scale_regions(text)
        chunk_claims = extract_numeric_claims(text, min_abs_value=0.0, track_line_context=True)

        rates_pct: List[float] = []
        canon_scalars: List[float] = []
        bare_scalars: List[float] = []
        for c in chunk_claims:
            val = float(c["value"])
            imp_scale, _ = scale_for_offset(regions, int(c.get("start", 0)))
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
            for group in (canon_scalars[:20], bare_scalars[:20], rates_pct[:20]):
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
    for v in variants:
        for p in pool:
            if numbers_match_tiered(v, p, strictness="relaxed", rel_tol_relaxed=rel_tol):
                return True
    return False


def _claims_match(
    ans_claim: Dict[str, Any],
    ctx_claim: Dict[str, Any],
    rel_tol: float = 0.02,
    ctx_implied_scale: Optional[float] = None,
    ctx_implied_currency: str = "",
    strictness: str = "strict",
    query_implied_scale: Optional[float] = None,
    query_implied_currency: str = "",
) -> bool:
    """
    Compare two numeric claims strictly across currency symbol, rate/scalar type,
    canonical scale ($M <-> $B <-> $T, bps <-> %), and sign under tiered tolerance.
    """
    a_val = float(ans_claim["value"])
    c_val = float(ctx_claim["value"])
    a_scale = ans_claim.get("scale_factor") or (query_implied_scale if ans_claim.get("is_currency") else None)
    c_scale = ctx_claim.get("scale_factor")
    a_rate = bool(ans_claim.get("is_rate"))
    c_rate = bool(ctx_claim.get("is_rate"))
    a_curr = str(ans_claim.get("currency") or (query_implied_currency if a_scale else ""))
    c_curr = str(ctx_claim.get("currency") or ("" if ctx_claim.get("line_per_share") else ctx_implied_currency))
    a_dec = int(ans_claim.get("decimals", 2))

    if a_curr and c_curr and a_curr != c_curr:
        return False
    if a_rate != c_rate:
        return False

    if a_rate and c_rate:
        a_pct = a_val / 100.0 if ans_claim.get("unit") in _BPS_UNITS else a_val
        c_pct = c_val / 100.0 if ctx_claim.get("unit") in _BPS_UNITS else c_val
        has_bps = ans_claim.get("unit") in _BPS_UNITS or ctx_claim.get("unit") in _BPS_UNITS
        tier = "derived" if has_bps else "literal"
        return numbers_match_tiered(
            a_pct,
            c_pct,
            ans_decimals=a_dec,
            strictness=strictness,
            tier=tier,
            is_rate=True,
            is_bps=has_bps,
            rel_tol_relaxed=rel_tol,
        )

    c_eff_scale = c_scale if c_scale is not None else (None if ctx_claim.get("line_per_share") else ctx_implied_scale)

    # Unit-converted answers (e.g., $M <-> $B) with rounded billions permit 1% rounding only across scale boundaries
    tier = "literal"
    if a_scale is not None and c_eff_scale is not None and float(a_scale) != float(c_eff_scale) and a_dec <= 2:
        tier = "derived" if query_implied_scale is not None else "literal"

    if a_scale is not None:
        a_usd = a_val * float(a_scale)
        c_usd = c_val * float(c_eff_scale) if c_eff_scale is not None else c_val
        return numbers_match_tiered(
            a_usd,
            c_usd,
            ans_decimals=a_dec,
            ans_scale=float(a_scale),
            strictness=strictness,
            tier=tier,
            rel_tol_relaxed=rel_tol,
        )

    if c_scale is not None:
        return numbers_match_tiered(
            a_val,
            c_val * float(c_scale),
            ans_decimals=a_dec,
            strictness=strictness,
            tier="literal",
            rel_tol_relaxed=rel_tol,
        )

    c_candidates = [c_val]
    if c_eff_scale is not None:
        c_candidates.append(c_val * float(c_eff_scale))
    return any(
        numbers_match_tiered(
            a_val,
            cand,
            ans_decimals=a_dec,
            strictness=strictness,
            tier="literal",
            rel_tol_relaxed=rel_tol,
        )
        for cand in c_candidates
    )


def verify_numeric_grounding(
    answer: str,
    retrieved_chunks: List[Dict[str, Any]],
    rel_tol: float = 0.02,
    strictness: str = "strict",
    query: str = "",
) -> Dict[str, Any]:
    """
    Standalone numeric verifier delegating cleanly to `AuditEngine` when table-cell binding
    and `DerivationDAG` are needed, or directly when invoked via the legacy helper API.
    """
    from finfaithful.auditor import AuditEngine

    engine = AuditEngine(rel_tol=rel_tol, require_citations=False, enable_trap_heuristics=False, strictness=strictness)
    rep = engine.audit(query=query, answer=answer, contexts=retrieved_chunks, is_unanswerable=False)
    if rep.abstained and rep.total_numeric_claims == 0:
        status = "ABSTAINED"
    elif rep.total_numeric_claims == 0:
        status = "VERIFIED_NO_NUMERIC_CLAIMS"
    elif rep.is_numeric_grounded:
        status = "VERIFIED"
    else:
        status = "UNGROUNDED_NUMERIC_LEAK"

    return {
        "audit_status": status,
        "is_grounded": rep.is_numeric_grounded,
        "total_claims": rep.total_numeric_claims,
        "grounded_claims": rep.grounded_claims,
        "ungrounded_claims": rep.ungrounded_claims,
        "leak_ratio": rep.numeric_leak_ratio,
        "verdict_counts": rep.verdict_counts,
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
