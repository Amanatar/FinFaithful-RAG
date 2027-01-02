"""
Structured Table-Cell Index (`TableCell`) and Claim-to-Cell Binding (`bind_claim_to_cells`).

Parses Markdown pipe tables, HTML tables, and SEC EDGAR ASCII/line-wrapped tables into typed
`TableCell` records with canonical periods (`FY2023`, `Q3 2024`, `9M 2023`), inherited table
scales (`in millions`, `in thousands`), currency tracking, and period-swap / metric-swap conflict
detection (`REFUTED` verdicts).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from html.parser import HTMLParser
import re
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from finfaithful.numeric import (
    _CURRENCY_MAP,
    _PER_SHARE_LINE_RE,
    _SCALE_UNITS,
    find_scale_regions,
    numbers_match_tiered,
    scale_for_offset,
)

# Canonical line-item synonym groups bridging natural questions/answers to 10-K GAAP row labels
GAAP_METRIC_GROUPS: Dict[str, Set[str]] = {
    "revenue": {
        "revenue", "revenues", "net sales", "total net sales", "total revenue", "total revenues",
        "operating revenues", "sales", "top line", "topline", "consolidated revenues",
    },
    "cost_of_sales": {
        "cost of sales", "cost of revenue", "cost of goods sold", "cost of products", "cogs", "cost of services",
    },
    "gross_profit": {"gross profit", "gross margin"},
    "operating_income": {
        "operating income", "operating profit", "income from operations", "loss from operations",
        "operating earnings", "operating loss", "ebit", "unadjusted operating income",
    },
    "net_income": {
        "net income", "net earnings", "net loss", "earnings attributable",
        "net income attributable", "net profit",
    },
    "ebitda": {"ebitda", "adjusted ebitda", "adj ebitda", "unadjusted ebitda"},
    "capex": {
        "capex", "capital expenditure", "capital expenditures", "capital spending",
        "purchases of property", "purchases of land", "purchases of equipment",
        "additions to property", "additions to land", "additions to equipment",
    },
    "ppne_net": {"ppne", "net ppne", "property plant and equipment net", "property and equipment net", "fixed asset", "fixed assets"},
    "ocf": {
        "operating cash flow", "cash flow from operations", "cash from operations",
        "net cash provided by operating activities", "operating activities", "cash flows from operating",
    },
    "fcf": {"free cash flow", "fcf", "adjusted free cash flow"},
    "r_and_d": {"research and development", "r d", "rd", "research development"},
    "sga": {"selling general and administrative", "sg a", "sga", "general and administrative"},
    "da": {"depreciation and amortization", "depreciation", "amortization"},
    "cash": {"cash and cash equivalents", "cash equivalents", "unrestricted cash", "cash"},
    "st_investments": {"short term investments", "marketable securities"},
    "debt": {"long term debt", "total debt", "borrowings", "short term borrowings", "short term debt", "debt maturing within one year", "current portion of long term debt", "notes due"},
    "current_assets": {"total current assets", "current assets"},
    "current_liabilities": {"total current liabilities", "current liabilities"},
    "total_assets": {"total assets", "consolidated assets"},
    "accounts_payable": {"accounts payable", "trade payables"},
    "accounts_receivable": {"accounts receivable", "trade receivables", "trade accounts receivable"},
    "inventories": {"inventories", "total inventories", "inventory"},
    "dividends": {"dividends paid", "cash dividends", "dividends"},
    "tax": {"income tax", "provision for income taxes", "income taxes", "tax expense"},
    "ebt": {"income before income taxes", "loss before income taxes", "income before tax", "earnings before income taxes", "pre tax income", "ebt"},
    "restructuring": {"restructuring charges", "restructuring costs", "restructuring"},
}

_ALIAS_TOKEN_TO_GROUP: Dict[str, str] = {}
for _grp, _phrases in GAAP_METRIC_GROUPS.items():
    for _ph in _phrases:
        _ALIAS_TOKEN_TO_GROUP[_ph] = _grp
_ALIAS_COMPILED: Tuple[Tuple[re.Pattern[str], str, str], ...] = tuple(
    (re.compile(rf"\b{re.escape(ph)}\b"), ph.replace(" ", "") if " " in ph else "", grp)
    for ph, grp in _ALIAS_TOKEN_TO_GROUP.items()
)

_CASH_OUTFLOW_ROW_RE = re.compile(
    r"\b(?:purchases?\s+of\s+property|purchases?\s+of\s+land|purchases?\s+of\s+equipment|"
    r"capital\s+spending|capital\s*expenditures?|dividends?\s+paid|"
    r"repurchases?\s+of\s+(?:common|treasury)\s+stock|repayment\s+of\s+debt|additions?\s+to\s+property)\b"
    r"|^(?!.*(?:per\s+share|net\s+of\s+dividend|declared\s+per))(?:\s*cash\s+)?dividends?$",
    re.IGNORECASE,
)
_CASH_OUTFLOW_QUERY_RE = re.compile(
    r"\b(?:capital\s+expenditure|capex|capital\s+spending|cash\s+dividends?\s+pay|pay\s+out\s+in\s+cash\s+dividends?|"
    r"dividends?\s+paid|stock\s+repurchas|buyback)\b",
    re.IGNORECASE,
)
_DECLINE_DIRECTION_RE = re.compile(
    r"\b(?:declin(?:e|ed|es|ing)?|decreas(?:e|ed|es|ing)?|drop(?:ped|s)?|fell|shrunk|contraction)\b",
    re.IGNORECASE,
)
_QUERY_BOILERPLATE_RE = re.compile(
    r"\b(?:relying\s+on\s+(?:the\s+)?details\s+(?:shown|stated|outlined)\s+in\s+(?:the\s+)?|using\s+(?:the\s+)?|according\s+to\s+(?:the\s+)?|based\s+on\s+(?:the\s+)?)"
    r"(?:consolidated\s+)?(?:cash\s+flow\s+statements?|income\s+statements?|balance\s+sheets?|statements?\s+of\s+financial\s+position|statements?\s+of\s+operations|10-?k)\b"
    r"|\b(?:assuming\s+the\s+perspective\s+of|respond\s+to\s+the\s+question|give\s+a\s+response\s+to\s+the\s+question|to\s+the\s+best\s+of\s+your\s+abilities)\b[^.?!\n]*",
    re.IGNORECASE,
)

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "were", "was", "are", "has", "have",
        "had", "its", "their", "company", "total", "net", "year", "years", "ended", "million",
        "millions", "billion", "billions", "thousand", "thousands", "usd", "dollars", "percent",
        "bps", "approximately", "about", "around", "reported", "posted", "generated", "recorded",
        "totaled", "reached", "amount", "amounted", "figure", "item", "chunk", "statement", "fiscal",
    }
)

_DERIVED_SIGNAL_RE = re.compile(
    r"\b(?:yoy|year-over-year|growth|change|delta|margin|ratio|average|avg|cagr|fcf|free\s+cash\s+flow|"
    r"ebitda|working\s+capital|quick\s+ratio|effective\s+tax|return\s+on|roa|roe|capital\s+intensity|"
    r"combined|sum|plus|minus|difference|outperformed|surpassed\s+by|per\s+\$1)\b|[+\*/=]",
    re.IGNORECASE,
)
_DERIVED_LITERAL_EXEMPT_RE = re.compile(
    r"\b(?:yoy|year-over-year|growth|change|delta|margin|ratio|average|avg|cagr|fcf|free\s+cash\s+flow|"
    r"ebitda|working\s+capital|quick|return\s+on|roa|roe|per\s+\$1|for\s+every\s+\$1|assets?\s+to\s+generate|"
    r"capital\s+intens|payout|retention|combin|sum|total\s+of|differen|"
    r"declin|decreas|increas|drop|shrunk|vs\.?|versus|outperform|convers|defined\s+as|ccc|dso|dio|dpo)\b"
    r"|\bfrom\b[^.!?\n]{1,60}\bto\b",
    re.IGNORECASE,
)

_PERIOD_FULL_RE = re.compile(
    r"\b(?:"
    r"(?:Nine|Six|Three|Twelve)\s+Months\s+Ended\s+[A-Za-z]+\.?\s+\d{1,2},?\s+(?:19|20)\d{2}"
    r"|Q[1-4]\s*(?:of\s+)?(?:FY\s*)?(?:19|20)?\d{2}"
    r"|FY\s*(?:19|20)?\d{2}"
    r"|Fiscal\s+(?:Year\s+)?(?:19|20)\d{2}"
    r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2},?\s+(?:19|20)\d{2}"
    r"|(?:19|20)\d{2}"
    r")\b",
    re.IGNORECASE,
)

_MD_DIV_RE = re.compile(r"^\s*\|[\s:\-\|]+\|\s*$")
_NUM_CELL_ONLY_RE = re.compile(
    r"^(?:[+-]?[$€£¥₹]?\s*\(?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*\)?\s*%?|[—–\-]+)$"
)
_INLINE_DATE_MONTH = {
    "jan": "Q1", "feb": "Q1", "mar": "Q1",
    "apr": "Q2", "may": "Q2", "jun": "Q2",
    "jul": "Q3", "aug": "Q3", "sep": "Q3",
    "oct": "Q4", "nov": "Q4", "dec": "Q4",
}


@dataclass
class TableCell:
    """Strongly typed representation of a single financial table cell."""

    table_id: str
    chunk_id: str
    row_idx: int
    col_idx: int
    row_label: str
    col_header: str
    period_norm: str
    unit_scale: Optional[float]
    currency: str
    value: float
    canonical_value: float
    raw_text: str
    is_rate: bool = False
    is_per_share: bool = False
    col_confident: bool = True
    is_cash_outflow_row: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BoundCellMatch:
    """Result of binding a generated numeric claim to structured `TableCell` evidence."""

    verdict: str  # "GROUNDED" | "REFUTED" | "UNBOUND"
    cell: Optional[TableCell] = None
    expected_cell: Optional[TableCell] = None
    conflict_reason: Optional[str] = None
    score: float = 0.0
    metric_overlap: float = 0.0
    period_match: bool = False


@lru_cache(maxsize=4096)
def _normalize_period_cached(s: str) -> str:
    low = s.lower()
    m_dur = re.search(
        r"\b(three|six|nine|twelve)\s+months?\s+ended\s+([a-z]+)\.?\s+\d{1,2},?\s+((?:19|20)\d{2})\b",
        low,
    )
    if m_dur:
        dur, mon, yr = m_dur.group(1), m_dur.group(2)[:3], m_dur.group(3)
        if dur == "three":
            qtr = _INLINE_DATE_MONTH.get(mon, "Q")
            return f"{qtr} {yr}"
        if dur == "six":
            return f"6M {yr}"
        if dur == "nine":
            return f"9M {yr}"
        if dur == "twelve":
            return f"FY{yr}"

    m_q = re.search(r"\b(q[1-4])\s*(?:of\s+)?(?:fy\s*)?(\d{2,4})\b", low)
    if m_q:
        qtr = m_q.group(1).upper()
        yr = m_q.group(2)
        if len(yr) == 2:
            yr = f"20{yr}"
        return f"{qtr} {yr}"

    m_fy = re.search(r"\bfy\s*(\d{2,4})\b|\bfiscal\s+(?:year\s+)?(\d{4})\b", low)
    if m_fy:
        yr = m_fy.group(1) or m_fy.group(2)
        if len(yr) == 2:
            yr = f"20{yr}"
        return f"FY{yr}"

    m_yr = re.search(r"\b((?:19|20)\d{2})\b", low)
    if m_yr:
        yr = m_yr.group(1)
        if "twelve" in low or "year" in low or "fiscal" in low or "dec" in low:
            return f"FY{yr}"
        if re.search(r"\bjun(?:e)?\b", low):
            return f"Jun {yr}"
        if re.search(r"\bsep(?:t(?:ember)?)?\b", low):
            return f"Sep {yr}"
        if re.search(r"\bmar(?:ch)?\b", low):
            return f"Mar {yr}"
        return yr

    return ""


def normalize_period(text: str) -> str:
    """Deterministically canonicalize period strings (`FY2023`, `Q3 2024`, `9M 2023`, `2023`)."""
    s = re.sub(r"\s+", " ", (text or "").strip())
    if not s:
        return ""
    return _normalize_period_cached(s)


def periods_compatible(p1: str, p2: str) -> bool:
    """Return True when two canonical period keys refer to the same period (`FY2023` == `2023`)."""
    if not p1 or not p2:
        return True
    if p1 == p2:
        return True
    y1 = p1[-4:] if len(p1) >= 4 and p1[-4:].isdigit() else ""
    y2 = p2[-4:] if len(p2) >= 4 and p2[-4:].isdigit() else ""
    if y1 and y2 and y1 != y2:
        return False
    is_annual_1 = p1.startswith("FY") or p1 == y1
    is_annual_2 = p2.startswith("FY") or p2 == y2
    if is_annual_1 and is_annual_2 and y1 and y2:
        return True
    _pt_compat = {
        "Mar": {"Mar", "Q1"},
        "Jun": {"Jun", "Q2", "6M"},
        "Sep": {"Sep", "Q3", "9M"},
    }
    tag1, tag2 = p1.split()[0], p2.split()[0]
    if tag1 in _pt_compat and (tag2 in _pt_compat[tag1] or is_annual_2):
        return True
    if tag2 in _pt_compat and (tag1 in _pt_compat[tag2] or is_annual_1):
        return True
    return False


@lru_cache(maxsize=4096)
def _clean_metric_tokens_cached(text: str) -> FrozenSet[str]:
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower()).replace("defence", "defense")
    return frozenset(w for w in clean.split() if len(w) >= 2 and w not in _STOPWORDS and not w.isdigit())


def _clean_metric_tokens(text: str) -> Set[str]:
    if not text:
        return set()
    return set(_clean_metric_tokens_cached(text))


@lru_cache(maxsize=4096)
def _expand_metric_groups_cached(text: str) -> FrozenSet[str]:
    low = text.lower()
    low = re.sub(r"(?<!\S)non[- ]current\b", "noncurrent", low)
    low = re.sub(r"\((?:loss|benefit|income|gain|expense)\)", " ", low)
    clean = re.sub(r"[^a-z0-9\s]", " ", low)
    clean = re.sub(r"\s+", " ", clean).strip()
    compact = clean.replace(" ", "")
    groups: Set[str] = set()
    for pat, p_comp, grp in _ALIAS_COMPILED:
        if grp in groups:
            continue
        if pat.search(clean) or (len(p_comp) >= 9 and p_comp in compact):
            groups.add(grp)
    # Disambiguate compound accounting labels (`cost of sales` != `revenue`, `deferred revenue` != `revenue`)
    if "noncurrent" in compact or "non current" in clean:
        groups.discard("current_assets")
        groups.discard("current_liabilities")
    if "revenue" in groups and (
        "cost of sales" in clean
        or "costofsales" in compact
        or "cost of products" in clean
        or "sales and marketing" in clean
        or "sales marketing" in clean
        or "deferred revenue" in clean
        or "deferredrevenue" in compact
        or "proceeds from" in clean
    ):
        groups.discard("revenue")
    if "net_income" in groups and (
        "before income tax" in clean
        or "beforeincometax" in compact
        or "comprehensive income" in clean
        or "gross profit" in clean
    ):
        groups.discard("net_income")
    if "ebitda" in groups and "adjusted" in clean and "non" in clean:
        pass
    if "inventories" in compact or "inventory" in compact:
        groups.add("inventories")
    if "totalnetrevenue" in compact or "netrevenue" in compact or "totalrevenue" in compact or "netsales" in compact or "revenues" == compact or "revenue" == compact:
        groups.add("revenue")
    return frozenset(groups)


def _expand_metric_groups(text: str) -> Set[str]:
    if not text:
        return set()
    return set(_expand_metric_groups_cached(text))


_FAST_CELL_RE = re.compile(
    r"^\s*([+-]?[$€£¥₹]?\s*\(?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*\)?)"
    r"(?:\s*(%|bps|basis\s+points?|percent|percentage|trillions?|billions?|millions?|thousands?|tn|bn|mn)|([TBMKtbmk]))?\s*$",
    re.IGNORECASE,
)
_INLINE_FAST_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?[$€£¥₹]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?:\s*(%|(?i:bps|trillions?|billions?|millions?|thousands?|tn|bn|mn)(?![A-Za-z0-9_]))|\s*([TBMKtbmk])(?![A-Za-z0-9_-]))?"
)


def _parse_single_cell_value(
    cell_text: str,
    default_scale: Optional[float],
    default_curr: str,
    is_per_share: bool = False,
) -> Optional[Tuple[float, float, Optional[float], str, bool]]:
    """Fast O(1) regex cell parser returning `(val, canon_val, scale, curr, is_rate)`."""
    s = (cell_text or "").strip()
    if not s or re.fullmatch(r"[—–\-]+", s):
        return None
    m = _FAST_CELL_RE.match(s)
    if not m:
        return None

    num_raw = m.group(1)
    if ("(" in num_raw) != (")" in num_raw):
        return None
    unit = (m.group(2) or m.group(3) or "").strip()
    is_neg = "(" in num_raw and ")" in num_raw
    curr = ""
    for sym, code in _CURRENCY_MAP.items():
        if sym in num_raw:
            curr = code
            break
    if m.group(3) and m.group(3).islower() and not curr:
        unit = ""

    cleaned = re.sub(r"[$€£¥₹(),\s]", "", num_raw)
    try:
        val = float(cleaned)
    except ValueError:
        return None
    if is_neg and val > 0:
        val = -val

    unit_norm = re.sub(r"\s+", " ", unit.lower())
    is_rate = unit_norm in ("%", "bps", "basis point", "basis points", "percent", "percentage")
    if is_rate:
        canon = val / 100.0 if unit_norm.startswith("bps") or "basis" in unit_norm else val
        return val, canon, None, "", True

    if not curr and not unit_norm and "." not in num_raw and "," not in num_raw:
        if 1950 <= int(abs(val)) <= 2099:
            return None

    scale = _SCALE_UNITS.get(unit_norm) if unit_norm else (None if is_per_share else default_scale)
    eff_curr = curr or ("" if is_per_share else default_curr)
    canon = val * float(scale) if scale is not None else val
    return val, canon, scale, eff_curr, False


def _header_scale_currency(header: str, base_scale: Optional[float], base_curr: str) -> Tuple[Optional[float], str, bool]:
    low = (header or "").lower()
    scale = base_scale
    curr = base_curr
    is_rate_col = "%" in header or "percent" in low or "margin" in low or "change" in low or "bps" in low
    if "million" in low or "($m)" in low:
        scale = 1e6
        curr = curr or "USD"
    elif "billion" in low or "($b)" in low:
        scale = 1e9
        curr = curr or "USD"
    elif "thousand" in low or "($k)" in low:
        scale = 1e3
        curr = curr or "USD"
    return scale, curr, is_rate_col


def _parse_markdown_tables(
    lines: List[str],
    chunk_id: str,
    scale_regions: List[Tuple[int, Optional[float], str]],
    line_offsets: List[int],
    tbl_counter_start: int,
) -> Tuple[List[TableCell], int]:
    """Parse Markdown pipe tables inside chunk lines into `TableCell` objects."""
    cells: List[TableCell] = []
    tbl_num = tbl_counter_start
    i = 0
    n = len(lines)
    while i < n:
        s = lines[i].strip()
        if s.startswith("|") and i + 1 < n and _MD_DIV_RE.match(lines[i + 1].strip()) and "---" in lines[i + 1]:
            tbl_num += 1
            table_id = f"{chunk_id}_md_{tbl_num}"
            def_scale, def_curr = scale_for_offset(scale_regions, line_offsets[i])
            if def_scale is None and i > 0:
                def_scale, def_curr, _ = _header_scale_currency(lines[i - 1], None, "")

            hdr_parts = [p.strip() for p in s.strip("|").split("|")]
            col_meta: List[Tuple[str, str, Optional[float], str, bool]] = []
            for hp in hdr_parts[1:]:
                p_norm = normalize_period(hp)
                cs, cc, cr = _header_scale_currency(hp, def_scale, def_curr)
                col_meta.append((hp, p_norm, cs, cc, cr))

            j = i + 2
            row_idx = 0
            while j < n and lines[j].strip().startswith("|"):
                raw_row = lines[j].strip()
                if _MD_DIV_RE.match(raw_row):
                    j += 1
                    continue
                parts = [p.strip() for p in raw_row.strip("|").split("|")]
                row_label = parts[0] if parts else ""
                row_ps = bool(_PER_SHARE_LINE_RE.search(row_label))
                row_outflow = bool(_CASH_OUTFLOW_ROW_RE.search(row_label))
                non_empty_vals = [p for p in parts[1 : 1 + len(col_meta)] if p and not re.fullmatch(r"[—–\-]+", p)]
                col_confident = len(col_meta) >= 2 and len(non_empty_vals) == len(col_meta)

                for c_idx, cell_raw in enumerate(parts[1 : 1 + len(col_meta)]):
                    hp, p_norm, cs, cc, cr = col_meta[c_idx]
                    parsed = _parse_single_cell_value(cell_raw, None if cr else cs, "" if cr else cc, is_per_share=row_ps)
                    if parsed is None:
                        continue
                    val, canon, eff_s, eff_c, cell_rate = parsed
                    if cr and not cell_rate:
                        cell_rate = True
                        canon = val
                        eff_s = None
                        eff_c = ""
                    cells.append(
                        TableCell(
                            table_id=table_id,
                            chunk_id=chunk_id,
                            row_idx=row_idx,
                            col_idx=c_idx,
                            row_label=row_label,
                            col_header=hp,
                            period_norm=p_norm,
                            unit_scale=eff_s,
                            currency=eff_c,
                            value=val,
                            canonical_value=canon,
                            raw_text=cell_raw,
                            is_rate=cell_rate,
                            is_per_share=row_ps,
                            col_confident=col_confident or bool(len(col_meta) == 1),
                            is_cash_outflow_row=row_outflow,
                        )
                    )
                row_idx += 1
                j += 1
            i = j
            continue
        i += 1
    return cells, tbl_num


def _is_period_header_line(s: str) -> Optional[str]:
    clean = re.sub(r"\s+", " ", s.strip())
    if not clean or len(clean) > 65:
        return None
    if re.fullmatch(r"(?:FY\s*)?(?:19|20)\d{2}", clean, re.IGNORECASE):
        return normalize_period(clean)
    if re.fullmatch(
        r"(?:As\s+of\s+|At\s+|Years?\s+Ended\s+|Twelve\s+Months\s+Ended\s+|Three\s+Months\s+Ended\s+|Nine\s+Months\s+Ended\s+|Six\s+Months\s+Ended\s+)?(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2},?\s+(?:19|20)\d{2}",
        clean,
        re.IGNORECASE,
    ):
        return normalize_period(clean)
    if re.fullmatch(r"Q[1-4]\s*(?:19|20)\d{2}", clean, re.IGNORECASE):
        return normalize_period(clean)
    return None


_MULTI_DATE_HEADER_TOKEN_RE = re.compile(
    r"(?:As\s+of\s+|At\s+|Years?\s+Ended\s+|Twelve\s+Months\s+Ended\s+|Three\s+Months\s+Ended\s+|Nine\s+Months\s+Ended\s+|Six\s+Months\s+Ended\s+)?"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2},?\s+(?:19|20)\d{2}",
    re.IGNORECASE,
)


def _parse_sec_ascii_tables(
    text: str,
    chunk_id: str,
    scale_regions: List[Tuple[int, Optional[float], str]],
    tbl_counter_start: int,
) -> Tuple[List[TableCell], int]:
    """
    Parse SEC EDGAR PDF-extracted vertical/ASCII multi-column statements cleanly into `TableCell`s.
    Detects sequential column period headers (`2022 / 2021 / 2020`, `December 31, 2018 / 2017`)
    and binds strictly aligned row value vectors (`len(vals) == len(periods)`).
    """
    # Normalize orphan currency symbol splits across lines (`$\n5,363` and `5,363 $\n4,869`)
    raw_lines = text.splitlines()
    norm_tokens: List[Tuple[str, int]] = []
    carry_curr = ""
    char_pos = 0

    for ln in raw_lines:
        s = ln.strip()
        cur_pos = char_pos
        char_pos += len(ln) + 1
        if not s or ln.lstrip().startswith("|"):
            continue

        if s in _CURRENCY_MAP:
            carry_curr = s
            continue

        # Handle trailing "$" belonging to the NEXT column in SEC PDF dumps (`34,229 $` or `Cash....... $`)
        m_trail_curr = re.match(r"^(.*?)\s+([$€£¥₹])$", s)
        if m_trail_curr and len(m_trail_curr.group(1).strip()) >= 2:
            s = re.sub(r"[\s.·…]+$", "", m_trail_curr.group(1)).strip()
            next_carry = m_trail_curr.group(2)
        else:
            next_carry = ""
            if ".." in s:
                s = re.sub(r"[\s.·…]+$", "", s).strip()

        if carry_curr and (_FAST_CELL_RE.match(s) or re.match(r"^(?:\d|\()", s)):
            s = f"{carry_curr}{s}"
            carry_curr = ""
        elif carry_curr and s and not s[0].isdigit():
            carry_curr = ""
        if next_carry:
            carry_curr = next_carry

        # Split single-line multi-date SEC headers (`December 28, 2019 December 29, 2018 December 30, 2017`)
        if _is_period_header_line(s) is None:
            m_dates = list(_MULTI_DATE_HEADER_TOKEN_RE.finditer(s))
            if len(m_dates) >= 2 and not re.search(r"[A-Za-z0-9]{2,}", _MULTI_DATE_HEADER_TOKEN_RE.sub("", s)):
                for md in m_dates:
                    norm_tokens.append((md.group(0).strip(), cur_pos))
                continue

        # Split multi-space horizontal columns (`$55,893   $51,386`) cleanly without full claim extractor overhead
        if "  " in s and _is_period_header_line(s) is None:
            parts = [p.strip() for p in re.split(r"\s{2,}", s) if p.strip()]
            if len(parts) >= 2 and all(_FAST_CELL_RE.match(p) or len(p) <= 40 for p in parts[1:]):
                for p in parts:
                    norm_tokens.append((p, cur_pos))
                continue

        # Also split multiple standalone space-separated numbers on one line (`5,363 $ 4,869`),
        # while NEVER splitting 3-letter month date headers like `May 31, 2020`.
        if " " in s and any(ch.isdigit() for ch in s) and _is_period_header_line(s) is None:
            matches_fast = list(_INLINE_FAST_NUM_RE.finditer(s))
            if len(matches_fast) >= 2 and not re.search(r"[A-Za-z]{4,}", re.sub(r"\b(?:million|billion|thousand|mn|bn)\b", "", s, flags=re.IGNORECASE)):
                last_end = 0
                for mf in matches_fast:
                    prefix = s[last_end : mf.start()].strip()
                    if prefix and norm_tokens and not any(ch.isdigit() for ch in prefix):
                        norm_tokens.append((prefix, cur_pos))
                    norm_tokens.append((mf.group(0).strip(), cur_pos))
                    last_end = mf.end()
                continue

        # Rejoin split SEC two-line column date headers (`December 2,` + `2022` -> `December 2, 2022`)
        if (
            norm_tokens
            and re.fullmatch(r"(?:19|20)\d{2}", s)
            and re.fullmatch(
                r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2},?",
                norm_tokens[-1][0],
                re.IGNORECASE,
            )
        ):
            prev_tok, prev_pos = norm_tokens.pop()
            norm_tokens.append((f"{prev_tok} {s}", prev_pos))
            continue

        norm_tokens.append((s, cur_pos))

    cells: List[TableCell] = []
    tbl_num = tbl_counter_start
    n = len(norm_tokens)
    i = 0

    active_periods: List[Tuple[str, str]] = []
    sec_rate_cols: Set[int] = set()
    table_id = ""
    table_scale: Optional[float] = None
    table_curr = ""
    row_idx = 0
    sec_hdr = ""
    sec_sub_cols: List[float] = []

    while i < n:
        tok, pos = norm_tokens[i]
        p_norm = _is_period_header_line(tok)

        # Look ahead for sequential period column headers (2..6 columns)
        if p_norm is not None:
            seq: List[Tuple[str, str]] = [(tok, p_norm)]
            k = i + 1
            while k < n and len(seq) < 6:
                pn = _is_period_header_line(norm_tokens[k][0])
                if pn is not None:
                    seq.append((norm_tokens[k][0], pn))
                    k += 1
                else:
                    break
            if len(seq) >= 2:
                # Avoid treating two identical years as columns unless distinct or ordered
                active_periods = seq
                sec_rate_cols = set()
                tbl_num += 1
                table_id = f"{chunk_id}_sec_{tbl_num}"
                table_scale, table_curr = scale_for_offset(scale_regions, pos)
                row_idx = 0
                sec_hdr = ""
                sec_sub_cols = []
                i = k
                continue

        if active_periods:
            # Handle unlabeled exact-sum subtotal rows under SEC section headers (`Revenues` -> sub-rows -> `5,162,082`)
            k_cols = len(active_periods)
            if _NUM_CELL_ONLY_RE.match(tok) and sec_hdr and len(sec_sub_cols) >= 2:
                unlab_seq: List[str] = [tok]
                ju = i + 1
                while ju < n and len(unlab_seq) < k_cols:
                    nxt_u = norm_tokens[ju][0]
                    if not _NUM_CELL_ONLY_RE.match(nxt_u) or _is_period_header_line(nxt_u) is not None or ("(" in nxt_u) != (")" in nxt_u):
                        break
                    unlab_seq.append(nxt_u)
                    ju += 1
                if len(unlab_seq) == k_cols:
                    p0 = _parse_single_cell_value(unlab_seq[0], table_scale, table_curr)
                    exp_sum = sum(sec_sub_cols)
                    if p0 is not None and abs(exp_sum) > 1e-6 and abs(p0[1] - exp_sum) <= 0.005 * abs(exp_sum):
                        sub_lbl = f"Total {sec_hdr}"
                        for c_idx, vtok in enumerate(unlab_seq):
                            parsed = _parse_single_cell_value(vtok, table_scale, table_curr)
                            if parsed is None:
                                continue
                            col_hdr, col_p = active_periods[c_idx]
                            val, canon, eff_s, eff_c, is_rate = parsed
                            cells.append(
                                TableCell(
                                    table_id=table_id,
                                    chunk_id=chunk_id,
                                    row_idx=row_idx,
                                    col_idx=c_idx,
                                    row_label=sub_lbl,
                                    col_header=col_hdr,
                                    period_norm=col_p,
                                    unit_scale=eff_s,
                                    currency=eff_c,
                                    value=val,
                                    canonical_value=canon,
                                    raw_text=vtok,
                                    is_rate=is_rate,
                                    is_per_share=False,
                                    col_confident=True,
                                    is_cash_outflow_row=False,
                                )
                            )
                        row_idx += 1
                        sec_hdr = ""
                        sec_sub_cols = []
                        i = ju
                        continue

            # Consume text label followed by numeric tokens
            if not _NUM_CELL_ONLY_RE.match(tok):
                # Check if token mixes label + numeric values on the same line (`Cost of sales 19,232`)
                val_seq: List[str] = []
                m_mix = re.match(r"^(.*?[A-Za-z\)])[\s:]+([$€£¥₹]?\(?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\)?%?)$", tok)
                if (
                    m_mix
                    and not _PER_SHARE_LINE_RE.search(tok)
                    and not re.search(r"\bNotes?\s+\d", tok, re.IGNORECASE)
                    and ("(" in m_mix.group(2)) == (")" in m_mix.group(2))
                ):
                    label = re.sub(r"[\s.·…]+$", "", m_mix.group(1)).strip()
                    val_seq.append(m_mix.group(2).strip())
                else:
                    label = re.sub(r"[\s.·…]+$", "", tok).strip()

                j = i + 1
                while j < n and len(val_seq) < k_cols:
                    nxt_tok = norm_tokens[j][0]
                    if not _NUM_CELL_ONLY_RE.match(nxt_tok) or _is_period_header_line(nxt_tok) is not None:
                        break
                    if ("(" in nxt_tok) != (")" in nxt_tok):
                        break
                    val_seq.append(nxt_tok)
                    j += 1

                if not val_seq and label.lower() in {"revenues", "revenue", "operating expenses", "cost of sales"}:
                    sec_hdr = label
                    sec_sub_cols = []
                elif val_seq and sec_hdr:
                    p_first = _parse_single_cell_value(val_seq[0], table_scale, table_curr)
                    if p_first is not None:
                        sec_sub_cols.append(p_first[1])

                if (
                    val_seq
                    and len(label) >= 3
                    and not label.lower().startswith(("the accompanying notes", "refer to notes", "see accompanying notes", "see notes to"))
                ):
                    row_ps = bool(_PER_SHARE_LINE_RE.search(label))
                    row_outflow = bool(_CASH_OUTFLOW_ROW_RE.search(label))
                    num_vals = [v for v in val_seq if not re.fullmatch(r"[—–\-]+", v)]
                    col_confident = len(val_seq) == k_cols and len(num_vals) > 0

                    if len(val_seq) <= k_cols:
                        for c_idx, vtok in enumerate(val_seq):
                            if re.fullmatch(r"[—–\-]+", vtok):
                                continue
                            col_hdr, col_p = active_periods[c_idx] if c_idx < k_cols else ("", "")
                            parsed = _parse_single_cell_value(vtok, table_scale, table_curr, is_per_share=row_ps)
                            if parsed is None:
                                continue
                            val, canon, eff_s, eff_c, is_rate = parsed
                            if is_rate:
                                sec_rate_cols.add(c_idx)
                            elif any(sym in vtok for sym in _CURRENCY_MAP):
                                sec_rate_cols.discard(c_idx)
                            elif c_idx in sec_rate_cols and not row_ps and abs(val) <= 250.0:
                                is_rate = True
                                canon = val
                                eff_s = None
                                eff_c = ""
                            cells.append(
                                TableCell(
                                    table_id=table_id,
                                    chunk_id=chunk_id,
                                    row_idx=row_idx,
                                    col_idx=c_idx,
                                    row_label=label,
                                    col_header=col_hdr,
                                    period_norm=col_p,
                                    unit_scale=eff_s,
                                    currency=eff_c,
                                    value=val,
                                    canonical_value=canon,
                                    raw_text=vtok,
                                    is_rate=is_rate,
                                    is_per_share=row_ps,
                                    col_confident=col_confident,
                                    is_cash_outflow_row=row_outflow,
                                )
                            )
                        row_idx += 1
                    i = j
                    continue

        i += 1
    return cells, tbl_num


def _parse_html_tables(
    text: str,
    chunk_id: str,
    scale_regions: List[Tuple[int, Optional[float], str]],
    tbl_counter_start: int,
) -> Tuple[List[TableCell], int]:
    """Parse HTML `<table>` blocks directly using stdlib `HTMLParser` into `TableCell` objects."""

    class _TblParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.tables: List[List[List[str]]] = []
            self._in_tbl = False
            self._in_row = False
            self._in_cell = False
            self._curr_tbl: List[List[str]] = []
            self._curr_row: List[str] = []
            self._curr_cell: List[str] = []

        def handle_starttag(self, tag: str, attrs: Any) -> None:
            t = tag.lower()
            if t == "table":
                self._in_tbl = True
                self._curr_tbl = []
            elif t == "tr" and self._in_tbl:
                self._in_row = True
                self._curr_row = []
            elif t in ("th", "td") and self._in_row:
                self._in_cell = True
                self._curr_cell = []

        def handle_data(self, data: str) -> None:
            if self._in_cell:
                self._curr_cell.append(data)

        def handle_endtag(self, tag: str) -> None:
            t = tag.lower()
            if t in ("th", "td") and self._in_cell:
                self._curr_row.append(re.sub(r"\s+", " ", "".join(self._curr_cell)).strip())
                self._in_cell = False
            elif t == "tr" and self._in_row:
                if any(self._curr_row):
                    self._curr_tbl.append(self._curr_row)
                self._in_row = False
            elif t == "table" and self._in_tbl:
                if len(self._curr_tbl) >= 2:
                    self.tables.append(self._curr_tbl)
                self._in_tbl = False

    parser = _TblParser()
    parser.feed(text)
    cells: List[TableCell] = []
    tbl_num = tbl_counter_start
    def_scale, def_curr = scale_for_offset(scale_regions, 0)

    for tbl in parser.tables:
        tbl_num += 1
        table_id = f"{chunk_id}_html_{tbl_num}"
        hdrs = tbl[0]
        col_meta = []
        for hp in hdrs[1:]:
            p_norm = normalize_period(hp)
            cs, cc, cr = _header_scale_currency(hp, def_scale, def_curr)
            col_meta.append((hp, p_norm, cs, cc, cr))

        for r_idx, row in enumerate(tbl[1:]):
            row_label = row[0] if row else ""
            row_ps = bool(_PER_SHARE_LINE_RE.search(row_label))
            row_outflow = bool(_CASH_OUTFLOW_ROW_RE.search(row_label))
            non_empty = [c for c in row[1 : 1 + len(col_meta)] if c and not re.fullmatch(r"[—–\-]+", c)]
            col_confident = len(col_meta) >= 2 and len(non_empty) == len(col_meta)
            for c_idx, cell_raw in enumerate(row[1 : 1 + len(col_meta)]):
                hp, p_norm, cs, cc, cr = col_meta[c_idx]
                parsed = _parse_single_cell_value(cell_raw, None if cr else cs, "" if cr else cc, is_per_share=row_ps)
                if parsed is None:
                    continue
                val, canon, eff_s, eff_c, cell_rate = parsed
                if cr and not cell_rate:
                    cell_rate = True
                    canon = val
                    eff_s = None
                    eff_c = ""
                cells.append(
                    TableCell(
                        table_id=table_id,
                        chunk_id=chunk_id,
                        row_idx=r_idx,
                        col_idx=c_idx,
                        row_label=row_label,
                        col_header=hp,
                        period_norm=p_norm,
                        unit_scale=eff_s,
                        currency=eff_c,
                        value=val,
                        canonical_value=canon,
                        raw_text=cell_raw,
                        is_rate=cell_rate,
                        is_per_share=row_ps,
                        col_confident=col_confident or len(col_meta) == 1,
                        is_cash_outflow_row=row_outflow,
                    )
                )
    return cells, tbl_num


def extract_table_cells_from_chunks(chunks: Sequence[Any]) -> List[TableCell]:
    """Parse Markdown and SEC ASCII financial tables across all retrieved chunks into `TableCell`s."""
    all_cells: List[TableCell] = []
    tbl_counter = 0
    for idx, ch in enumerate(chunks, 1):
        if isinstance(ch, str):
            chunk_id = f"Chunk {idx}"
            text = ch
        else:
            chunk_id = str(ch.get("global_chunk_id") or f"Chunk {ch.get('chunk_id', idx)}")
            text = str(ch.get("text") or "")
        if not text:
            continue

        scale_regions = find_scale_regions(text)
        lines = text.splitlines()
        line_offsets: List[int] = []
        pos = 0
        for ln in lines:
            line_offsets.append(pos)
            pos += len(ln) + 1

        if "|" in text and "---" in text:
            md_cells, tbl_counter = _parse_markdown_tables(lines, chunk_id, scale_regions, line_offsets, tbl_counter)
            all_cells.extend(md_cells)

        if "<table" in text.lower():
            html_cells, tbl_counter = _parse_html_tables(text, chunk_id, scale_regions, tbl_counter)
            all_cells.extend(html_cells)

        # Fast guard: only run multi-column SEC statement parser when 2+ 4-digit years exist in chunk
        if len(re.findall(r"\b(?:19|20)\d{2}\b", text)) >= 2:
            ascii_cells, tbl_counter = _parse_sec_ascii_tables(text, chunk_id, scale_regions, tbl_counter)
            all_cells.extend(ascii_cells)

    return all_cells


def _local_clause_around(text: str, start: int, end: int) -> str:
    """Extract tight local sentence/clause surrounding a numeric claim without bleeding neighboring clauses."""
    left_bound = max(0, start - 140)
    right_bound = min(len(text), end + 80)
    window = text[left_bound:right_bound]
    rel_pos = start - left_bound

    # Split on sentence breaks (ignoring decimal dots inside numbers like `$2.77` or `5.1%`)
    sent_breaks = [m.end() for m in re.finditer(r"(?<!\d)[.!?\n]+(?!\d)", window)]
    s_lo = max([b for b in sent_breaks if b <= rel_pos], default=0)
    s_hi = min([b for b in sent_breaks if b > rel_pos], default=len(window))
    sentence = window[s_lo:s_hi]

    # Narrow to clause if multiple comma/with/while sub-clauses exist (ignoring thousands commas like `1,250`)
    rel_in_sent = rel_pos - s_lo
    clause_breaks = [m.end() for m in re.finditer(r"[;]|(?<!\d),(?!\d)|\b(?:while|whereas|and\s+with)\b", sentence, re.IGNORECASE)]
    c_lo = max([b for b in clause_breaks if b <= rel_in_sent], default=0)
    c_hi = min([b for b in clause_breaks if b > rel_in_sent + (end - start)], default=len(sentence))
    clause = sentence[c_lo:c_hi].strip()
    return clause if len(clause) >= 12 else sentence.strip()


def _markdown_answer_cell_meta(answer_text: str, char_pos: int) -> Optional[Tuple[str, str]]:
    """
    If claim sits inside an answer Markdown table row, return `(col_period, row_label)`.
    Prevents multi-row Markdown tables (`r11`) from bleeding query or neighboring row labels.
    """
    lines = answer_text.splitlines(keepends=True)
    off = 0
    for idx, ln in enumerate(lines):
        if off <= char_pos < off + len(ln):
            s = ln.strip()
            if not s.startswith("|"):
                return None
            rel = char_pos - off
            col_i = max(0, ln[:rel].count("|") - 1)
            row_parts = [p.strip() for p in s.strip("|").split("|")]
            ans_row_label = row_parts[0] if row_parts else ""
            for b in range(idx - 1, -1, -1):
                bs = lines[b].strip()
                if not bs.startswith("|"):
                    break
                if _MD_DIV_RE.match(bs) and b > 0:
                    headers = [h.strip() for h in lines[b - 1].strip().strip("|").split("|")]
                    if 0 <= col_i < len(headers):
                        return normalize_period(headers[col_i]), ans_row_label
                    break
            return "", ans_row_label
        off += len(ln)
    return None


def bind_claim_to_cells(
    claim: Dict[str, Any],
    answer_text: str,
    query_text: str,
    cells: Sequence[TableCell],
    *,
    strictness: str = "strict",
    rel_tol_relaxed: float = 0.02,
    query_implied_scale: Optional[float] = None,
    query_implied_currency: str = "",
) -> BoundCellMatch:
    """
    Bind a generated numeric claim to structured `TableCell` rows/columns, detecting exact matches
    as well as Period-Swaps (`FY t-1` claimed for `FY t`), Metric-Swaps (`Row B` value for `Row A`),
    and Sign-Flips against the bound `(row, period)` cell (`REFUTED`).
    """
    if not cells:
        return BoundCellMatch(verdict="UNBOUND")

    c_start = int(claim.get("start", 0))
    c_end = int(claim.get("end", len(answer_text)))
    ans_tbl_meta = _markdown_answer_cell_meta(answer_text, c_start)
    if ans_tbl_meta is not None:
        claimed_period, ans_row_label = ans_tbl_meta
        clause = ans_row_label
        sentence_wide = ans_row_label
        clause_tokens = _clean_metric_tokens(ans_row_label)
        wide_tokens = clause_tokens
        clause_groups = _expand_metric_groups(ans_row_label)
        wide_groups = clause_groups
    else:
        clean_query = _QUERY_BOILERPLATE_RE.sub(" ", query_text or "")
        clause = _local_clause_around(answer_text, c_start, c_end)
        sentence_wide = answer_text[max(0, c_start - 120) : min(len(answer_text), c_end + 80)]

        clause_tokens = _clean_metric_tokens(clause)
        wide_tokens = _clean_metric_tokens(sentence_wide) | _clean_metric_tokens(clean_query)
        clause_groups = _expand_metric_groups(clause)
        wide_groups = _expand_metric_groups(sentence_wide) | _expand_metric_groups(clean_query)

        clause_no_cites = re.sub(r"\[[^\[\]\n]+\]", " ", clause)
        clause_for_period = re.sub(r"\([^()]*\b(?:includes|notes?|excluding|except|respectively)\b[^()]*\)", " ", clause_no_cites, flags=re.IGNORECASE)
        clause_periods = [normalize_period(m.group(0)) for m in _PERIOD_FULL_RE.finditer(clause_for_period)]
        clause_periods = [p for p in clause_periods if p]
        if clause_periods:
            claimed_period = clause_periods[0] if len(clause_periods) == 1 else ""
        else:
            nums_in_clause = len(_INLINE_FAST_NUM_RE.findall(clause_no_cites))
            if nums_in_clause <= 1:
                q_periods = [normalize_period(m.group(0)) for m in _PERIOD_FULL_RE.finditer(query_text)]
                q_periods = [p for p in q_periods if p]
                claimed_period = q_periods[0] if len(q_periods) == 1 else ""
            else:
                claimed_period = ""

    a_val = float(claim["value"])
    a_scale = claim.get("scale_factor") or (query_implied_scale if claim.get("is_currency") else None)
    a_canon = a_val * float(a_scale) if a_scale is not None else float(claim["canonical_value"])
    a_curr = str(claim.get("currency") or (query_implied_currency if a_scale else ""))
    a_rate = bool(claim.get("is_rate"))
    a_dec = int(claim.get("decimals", 2))
    is_derived_phrase = bool(_DERIVED_SIGNAL_RE.search(clause) or _DERIVED_SIGNAL_RE.search(query_text))
    asks_outflow_magnitude = bool(_CASH_OUTFLOW_QUERY_RE.search(clause) or _CASH_OUTFLOW_QUERY_RE.search(query_text))
    asks_decline = bool(_DECLINE_DIRECTION_RE.search(clause))

    row_meta_cache: Dict[str, Tuple[Set[str], Set[str], str]] = {}

    def _get_row_meta(label: str) -> Tuple[Set[str], Set[str], str]:
        cached = row_meta_cache.get(label)
        if cached is None:
            compact = re.sub(r"[^a-z0-9]", "", (label or "").lower())
            cached = (_clean_metric_tokens(label), _expand_metric_groups(label), compact)
            row_meta_cache[label] = cached
        return cached

    # Pre-score every cell by metric alignment & period alignment
    def _cell_metric_score(cell: TableCell) -> Tuple[float, bool]:
        r_tokens, r_groups, r_compact = _get_row_meta(cell.row_label)
        if not r_tokens:
            return 0.0, False
        grp_hit = bool((clause_groups & r_groups) or (not clause_groups and (wide_groups & r_groups)))
        group_conflict = bool(clause_groups and r_groups and not (clause_groups & r_groups))

        active_toks = clause_tokens if (clause_tokens & r_tokens) else wide_tokens
        sub_hits = {t for t in active_toks if len(t) >= 5 and t in r_compact and t not in r_tokens}
        eff_tokens = r_tokens | sub_hits
        overlap_cnt = len(active_toks & eff_tokens)
        overlap_frac = overlap_cnt / max(1, min(len(eff_tokens), 4))
        score = (3.0 if grp_hit else 0.0) + (2.0 * overlap_frac) + (0.6 * overlap_cnt)
        if group_conflict:
            score -= 2.0
        strong = (not group_conflict) and (grp_hit or overlap_cnt >= 2 or (overlap_frac >= 0.65 and len(eff_tokens) <= 2))
        return score, strong

    def _values_match(
        cell: TableCell,
        ignore_sign_for_outflow: bool = False,
        allow_unscaled_cell_match: bool = False,
    ) -> Tuple[bool, bool]:
        if a_rate != cell.is_rate:
            return False, False
        if a_curr and cell.currency and a_curr != cell.currency:
            return False, False

        flip_outflow = bool(ignore_sign_for_outflow and cell.is_cash_outflow_row and cell.value < 0 < a_val)
        flip_decline = bool(asks_decline and cell.is_rate and cell.value < 0 < a_val)
        negate_cell = flip_outflow or flip_decline
        target = -cell.canonical_value if negate_cell else cell.canonical_value
        tier = "literal"
        if a_scale is not None and cell.unit_scale is not None and float(a_scale) != float(cell.unit_scale) and a_dec <= 2:
            tier = "derived"
        ok = numbers_match_tiered(
            a_canon if not a_rate else (a_val / 100.0 if claim.get("unit") in ("bps", "basis point", "basis points") else a_val),
            target,
            ans_decimals=a_dec,
            ans_scale=float(a_scale) if a_scale is not None else None,
            strictness=strictness,
            tier=tier,
            is_rate=a_rate,
            is_bps=claim.get("unit") in ("bps", "basis point", "basis points"),
            rel_tol_relaxed=rel_tol_relaxed,
        )
        # Bare answer matching scaled cell when unit suffix was omitted
        if not ok and a_scale is None and not a_rate and cell.unit_scale is not None:
            ok = numbers_match_tiered(
                a_val,
                -cell.value if negate_cell else cell.value,
                ans_decimals=a_dec,
                strictness=strictness,
                tier="literal",
                rel_tol_relaxed=rel_tol_relaxed,
            )
        # Scaled answer ($411M/$411K) matching strongly bound table cell whose chunk omitted table header unit
        if not ok and allow_unscaled_cell_match and cell.unit_scale is None and not a_rate and a_scale in (1e3, 1e6):
            ok = numbers_match_tiered(
                a_val,
                -cell.value if negate_cell else cell.value,
                ans_decimals=a_dec,
                strictness=strictness,
                tier="literal",
                rel_tol_relaxed=rel_tol_relaxed,
            )
        return ok, (tier == "derived")

    best_exact: Optional[Tuple[float, float, bool, TableCell]] = None
    best_bound_target: Optional[Tuple[float, float, TableCell]] = None
    swapped_period_cell: Optional[Tuple[float, TableCell]] = None
    swapped_metric_cell: Optional[Tuple[float, TableCell]] = None
    sign_conflict_cell: Optional[Tuple[float, TableCell]] = None

    for cell in cells:
        m_score, strong_metric = _cell_metric_score(cell)
        p_ok = periods_compatible(claimed_period, cell.period_norm) if (claimed_period and cell.period_norm) else True
        exact_period = bool(claimed_period and cell.period_norm and cell.col_confident and periods_compatible(claimed_period, cell.period_norm))

        val_ok, _ = _values_match(
            cell,
            ignore_sign_for_outflow=asks_outflow_magnitude,
            allow_unscaled_cell_match=bool(strong_metric and p_ok),
        )

        if strong_metric and p_ok and m_score >= 2.0:
            rank = m_score + (2.0 if exact_period else 0.0)
            if best_bound_target is None or rank > best_bound_target[0]:
                best_bound_target = (rank, m_score, cell)

        if val_ok:
            if p_ok:
                rank = m_score + (3.0 if strong_metric else 0.0) + (2.0 if exact_period else 0.0)
                if best_exact is None or rank > best_exact[0]:
                    best_exact = (rank, m_score, strong_metric, cell)
                # Also record as swapped-metric candidate in case another row was strongly targeted by name
                if cell.col_confident:
                    sm_rank = m_score + (1.0 if exact_period else 0.0)
                    if swapped_metric_cell is None or sm_rank > swapped_metric_cell[0]:
                        swapped_metric_cell = (sm_rank, cell)
            elif claimed_period and cell.col_confident and cell.period_norm:
                sp_rank = m_score
                if swapped_period_cell is None or sp_rank > swapped_period_cell[0]:
                    swapped_period_cell = (sp_rank, cell)
        else:
            # Check exact sign-flip on bound cell (`+|v|` claimed for `-|v|` cell)
            if (
                strong_metric
                and p_ok
                and abs(a_canon) > 1e-9
                and abs(cell.canonical_value) > 1e-9
                and (a_canon < 0) != (cell.canonical_value < 0)
            ):
                same_mag = numbers_match_tiered(abs(a_canon), abs(cell.canonical_value), strictness="strict", rel_tol_relaxed=0.002)
                if not same_mag and a_scale is None and not a_rate and cell.unit_scale is not None:
                    same_mag = numbers_match_tiered(abs(a_val), abs(cell.value), strictness="strict", rel_tol_relaxed=0.002)
                if same_mag:
                    sc_rank = m_score + (2.0 if exact_period else 0.0)
                    if sign_conflict_cell is None or sc_rank > sign_conflict_cell[0]:
                        sign_conflict_cell = (sc_rank, cell)

            # Check un-negated value match across mismatched periods (no sign flip)
            if _values_match(cell, ignore_sign_for_outflow=False)[0]:
                if not p_ok and claimed_period and cell.col_confident and cell.period_norm:
                    sp_rank = m_score
                    if swapped_period_cell is None or sp_rank > swapped_period_cell[0]:
                        swapped_period_cell = (sp_rank, cell)

    # 1. Sign-flip takes precedence over an unrelated coincidental row match
    if sign_conflict_cell is not None:
        sc_m, sc_cell = sign_conflict_cell
        if best_exact is None or (best_exact[3].row_label != sc_cell.row_label and sc_m > best_exact[1] + 0.5):
            return BoundCellMatch(
                verdict="REFUTED",
                cell=sc_cell,
                expected_cell=sc_cell,
                conflict_reason="sign_flip",
                score=sc_m,
                period_match=True,
            )

    # 2. If bound `(row, period)` cell itself matches the claim value (same row or >= score - 0.5) -> GROUNDED
    if best_exact is not None and (
        best_bound_target is None
        or best_exact[3].row_label == best_bound_target[2].row_label
        or best_exact[1] >= best_bound_target[1] - 0.5
    ):
        chosen = best_exact[3]
        return BoundCellMatch(
            verdict="GROUNDED",
            cell=chosen,
            score=best_exact[0],
            metric_overlap=best_exact[1],
            period_match=True,
        )

    # 3. Period-Swap & Metric-Swap conflict detection when bound `(row, period)` holds a different value
    if best_bound_target is not None and not is_derived_phrase:
        target_score, exp_m, exp_cell = best_bound_target
        if exp_m >= 2.0 and exp_cell.col_confident and claimed_period and periods_compatible(claimed_period, exp_cell.period_norm):
            if swapped_period_cell is not None and swapped_period_cell[1].row_label == exp_cell.row_label:
                return BoundCellMatch(
                    verdict="REFUTED",
                    cell=swapped_period_cell[1],
                    expected_cell=exp_cell,
                    conflict_reason="period_swap",
                    score=target_score,
                    period_match=False,
                )
            if swapped_metric_cell is not None and swapped_metric_cell[1].row_label != exp_cell.row_label and periods_compatible(claimed_period, swapped_metric_cell[1].period_norm):
                return BoundCellMatch(
                    verdict="REFUTED",
                    cell=swapped_metric_cell[1],
                    expected_cell=exp_cell,
                    conflict_reason="metric_swap",
                    score=target_score,
                    period_match=True,
                )
            # 4. Direct bound literal value conflict (e.g. +7%/-12%/+23% fabrication when non-derived cell exists)
            has_multi_segment_tables = bool(re.search(r"\bsegments?\b", query_text or "", re.IGNORECASE))
            if (
                best_exact is None
                and sign_conflict_cell is None
                and exp_m >= 3.0
                and not has_multi_segment_tables
                and a_rate == exp_cell.is_rate
                and not ("per share" in (query_text or "").lower() and not exp_cell.is_per_share)
                and (not a_curr or not exp_cell.currency or a_curr == exp_cell.currency)
                and not is_derived_phrase
                and not _DERIVED_LITERAL_EXEMPT_RE.search(f"{query_text} {clause}")
            ):
                return BoundCellMatch(
                    verdict="REFUTED",
                    cell=exp_cell,
                    expected_cell=exp_cell,
                    conflict_reason="value_mismatch",
                    score=target_score,
                    period_match=True,
                )

    if best_exact is not None:
        return BoundCellMatch(
            verdict="GROUNDED",
            cell=best_exact[3],
            score=best_exact[0],
            metric_overlap=best_exact[1],
            period_match=True,
        )

    return BoundCellMatch(verdict="UNBOUND", expected_cell=best_bound_target[2] if best_bound_target else None)
