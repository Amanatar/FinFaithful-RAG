"""
FinFaithful-RAG: Deterministic Post-Generation Numeric Grounding Verifier & Calculator

Mitigates parametric memory leakage (e.g. SEC_BENCH_002 generating stale memorized figures
instead of retrieved chunk numbers) and eliminates LLM mental-arithmetic drift on YoY % / ratios.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


# Matches currency/percent/decimal/bps numbers like $254,098, 123.3, 14.5%, 150 bps, $3.2T
_NUM_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"([+-]?\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?:\s*(%|(?i:bps|basis\s+points?|percent|percentage|trillion|billion|million|thousand)\b)|([TBMK])(?![A-Za-z0-9_-]))?"
)

# Ignore citation metadata tokens and year identifiers before numeric auditing
_STRIP_CITATIONS = re.compile(r"\[[^\]]+\]")
_ITEM_REF = re.compile(r"\bItem\s+\d+[A-Za-z]?\b", re.IGNORECASE)
_FORM_REF = re.compile(r"\b10-[KQ]\b|\bFY\s*20\d{2}\b", re.IGNORECASE)


def _to_float_variants(raw_num: str, unit: str = "") -> List[float]:
    """Converts a raw token + optional scale suffix into plausible normalized magnitudes."""
    cleaned = re.sub(r"[\$,\s]", "", raw_num)
    try:
        val = float(cleaned)
    except ValueError:
        return []

    u = re.sub(r"\s+", " ", (unit or "").strip().lower())
    variants = [val]
    if u in ("trillion", "t"):
        variants.append(val * 1000.0)   # trillion -> billion
        variants.append(val * 1e6)      # trillion -> million
        variants.append(val * 1e12)
    elif u in ("billion", "b"):
        variants.append(val * 1000.0)   # billion -> million scale commonly used in 10-K tables
        variants.append(val * 1e9)
    elif u in ("million", "m"):
        variants.append(val / 1000.0)   # million -> billion display equivalent
        variants.append(val * 1e6)
    elif u in ("thousand", "k"):
        variants.append(val / 1000.0)
        variants.append(val * 1e3)
    elif u in ("bps", "basis point", "basis points"):
        variants.append(val / 100.0)    # 150 bps -> 1.50% (rate-only)
    return variants


# Converts GAAP parenthetical accounting negatives like ($1,234), $(1,234), (4.2%)
_PAREN_NEG_DOLLAR = re.compile(
    r"\$\(\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(%|bps|basis\s+points?|percent|percentage|trillion|billion|million|thousand|T|B|M|K)?\s*\)",
    re.IGNORECASE,
)
_PAREN_NEG_INNER = re.compile(
    r"\(\s*(\$?\d{1,3}(?:,\d{3})*(?:\.\d+)?|\$?\d+(?:\.\d+)?)\s*"
    r"(%|bps|basis\s+points?|percent|percentage|trillion|billion|million|thousand|T|B|M|K)?\s*\)",
    re.IGNORECASE,
)


def _normalize_accounting_negatives(text: str) -> str:
    """Convert parenthetical GAAP negatives e.g. ($1,234), $(1,234), (4.5%) into signed tokens while ignoring standalone years."""
    out = _PAREN_NEG_DOLLAR.sub(lambda m: f"-${m.group(1)}{' ' + m.group(2) if m.group(2) else ''}", text)

    def _repl(match: re.Match) -> str:
        inner = match.group(1)
        unit = match.group(2) or ""
        plain = inner.replace("$", "").replace(",", "")
        if "$" not in inner and not unit and plain.isdigit() and 2015 <= int(plain) <= 2035:
            return match.group(0)
        return f"-{inner}{' ' + unit if unit else ''}"

    return _PAREN_NEG_INNER.sub(_repl, out)


def extract_numeric_claims(text: str, min_abs_value: float = 0.0) -> List[Dict[str, Any]]:
    """
    Extracts numeric mentions from answer text while stripping bracketed citations,
    Form 10-K/FY identifiers, and plain fiscal calendar years (2018-2035).
    """
    scrubbed = _STRIP_CITATIONS.sub(" ", text or "")
    scrubbed = _ITEM_REF.sub(" ", scrubbed)
    scrubbed = _FORM_REF.sub(" ", scrubbed)
    scrubbed = _normalize_accounting_negatives(scrubbed)

    claims: List[Dict[str, Any]] = []
    for match in _NUM_PATTERN.finditer(scrubbed):
        raw_num = match.group(1)
        unit = match.group(2) or match.group(3) or ""
        cleaned = re.sub(r"[\$,]", "", raw_num)
        try:
            base_val = float(cleaned)
        except ValueError:
            continue

        # Skip standalone calendar years like 2024, 2025, 2026 unless marked with $ or %
        if (
            "$" not in raw_num
            and unit in ("", None)
            and cleaned.isdigit()
            and 2015 <= int(cleaned) <= 2035
        ):
            continue

        if abs(base_val) < min_abs_value:
            continue

        claims.append(
            {
                "raw": f"{raw_num} {unit}".strip(),
                "value": base_val,
                "unit": unit.lower(),
                "is_currency": ("$" in raw_num) or unit.lower() in ("trillion", "billion", "million", "thousand", "t", "b", "m", "k"),
                "is_rate": unit.lower() in ("%", "bps", "basis point", "basis points", "percent", "percentage"),
                "variants": _to_float_variants(raw_num, unit),
            }
        )
    return claims


def build_context_numeric_pool(retrieved_chunks: List[Dict[str, Any]], include_pairwise_derived: bool = True) -> List[float]:
    """
    Collects numeric magnitudes grounded in retrieved chunks, including million<->billion
    display conversions (e.g. 254,098 in $ millions <-> 254.1 in $ billions) and
    unit-compatible first-order pairwise differences / YoY % deltas within individual chunks.
    """
    pool: List[float] = []
    for chunk in retrieved_chunks:
        text = str(chunk.get("text", ""))
        chunk_claims = extract_numeric_claims(text, min_abs_value=0.0)
        rate_vals: List[float] = []
        scalar_vals: List[float] = []
        for c in chunk_claims:
            pool.extend(c["variants"])
            if abs(c["value"]) >= 100.0 and not c.get("is_rate"):
                pool.append(c["value"] / 1000.0)
            if c.get("is_rate"):
                rate_vals.append(float(c["value"]))
            else:
                scalar_vals.append(float(c["value"]))

        if include_pairwise_derived:
            for group in (scalar_vals[:25], rate_vals[:25]):
                for i in range(len(group)):
                    for j in range(len(group)):
                        if i == j:
                            continue
                        a, b = group[i], group[j]
                        pool.append(a - b)
                        if abs(b) > 1e-6:
                            pool.append(((a - b) / abs(b)) * 100.0)
                            pool.append((a / b) * 100.0)
    return pool


def _matches_pool(variants: List[float], pool: List[float], rel_tol: float = 0.015) -> bool:
    for v in variants:
        av = abs(v)
        for p in pool:
            ap = abs(p)
            # Small absolute rounding buffer applies on human-scale figures without absorbing sub-0.05 floats
            if av >= 1.0 and ap >= 1.0:
                abs_buf = 0.06
            elif min(av, ap) >= 0.05:
                abs_buf = 0.005
            else:
                abs_buf = 0.02 * min(av, ap) + 1e-9
            tol = max(abs_buf, rel_tol * max(av, ap))
            if abs(v - p) <= tol:
                return True
            if v < 0 and abs(av - ap) <= tol:
                return True
    return False


def verify_numeric_grounding(
    answer: str,
    retrieved_chunks: List[Dict[str, Any]],
    rel_tol: float = 0.02,
) -> Dict[str, Any]:
    """
    Audits numeric claims in the LLM answer strictly against retrieved chunk numbers
    and deterministic single-chunk derived quantities (YoY deltas / ratios).
    """
    text = answer or ""
    if "[INSUFFICIENT_FILING_EVIDENCE]" in text:
        return {
            "audit_status": "ABSTAINED",
            "is_grounded": True,
            "total_claims": 0,
            "grounded_claims": [],
            "ungrounded_claims": [],
            "leak_ratio": 0.0,
        }

    claims = extract_numeric_claims(text, min_abs_value=0.01)
    if not claims:
        return {
            "audit_status": "VERIFIED_NO_NUMERIC_CLAIMS",
            "is_grounded": True,
            "total_claims": 0,
            "grounded_claims": [],
            "ungrounded_claims": [],
            "leak_ratio": 0.0,
        }

    literal_and_diff_pool = build_context_numeric_pool(retrieved_chunks, include_pairwise_derived=False)
    full_pool = build_context_numeric_pool(retrieved_chunks, include_pairwise_derived=True)
    grounded: List[str] = []
    ungrounded: List[str] = []

    for claim in claims:
        # Dollar/currency amounts must match literal/scaled figures (or scalar differences),
        # never coincidental percentage ratios `(a - b) / b * 100`.
        target_pool = literal_and_diff_pool if claim.get("is_currency") else full_pool
        if _matches_pool(claim["variants"], target_pool, rel_tol=rel_tol):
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
