"""
Cell-Scoped Financial Computation Graph (`DerivationDAG`).

Replaces brute-force O(N^2) page-wide pairwise loops with fast horizontal (same-row across
periods) and vertical (same-period across rows) deterministic derivations:
  - Horizontal: YoY delta (`a - b`), YoY % change, 2-period average, n-year CAGR
  - Vertical: Ratios/Margins (`a / b`, auto `%` <-> decimal), cross-period margin/ratio deltas,
    2-to-3 line sums & differences (`FCF = OCF - CapEx`, `EBITDA = OpInc + D&A`,
    `Quick Ratio = (CA - Inv) / CL`, `ROA = NI / avg(Assets)`), returning full formula lineage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from finfaithful.numeric import _BPS_UNITS, numbers_match_tiered
from finfaithful.table_index import (
    _PERIOD_FULL_RE,
    _QUERY_BOILERPLATE_RE,
    TableCell,
    _clean_metric_tokens,
    _expand_metric_groups,
    normalize_period,
    periods_compatible,
)

_UNIT_ANCHOR_RE = re.compile(r"\b(?:per|to\s+generate|for\s+every)\s+\$1\b", re.IGNORECASE)
_GENERIC_ACCT_WORDS = frozenset(
    {
        "income", "assets", "asset", "liabilities", "liability", "current", "total", "other",
        "operating", "financial", "position", "statement", "statements", "expense", "expenses",
        "revenue", "revenues", "sales", "cash", "flows", "flow", "company", "consolidated",
        "balance", "sheet", "annual", "report", "results", "percent", "million", "millions",
        "billion", "billions", "thousand", "thousands", "dollars", "ratio", "margin", "profile",
        "useful", "metric", "business", "overall", "management", "details", "information", "shown",
        "assuming", "perspective", "analyst", "banker", "answer", "question", "round", "decimal",
        "places", "using", "only", "based", "data", "following", "resource", "resources", "close",
    }
)
_RATIO_HINTS = re.compile(
    r"\b(?:margin|ratio|tax\s+rate|effective\s+tax|return\s+on|roa|roe|quick|working\s+capital|"
    r"intensity|ebitda|fcf|free\s+cash\s+flow|growth|yoy|cagr|average|avg|per\s+\$1|conversion|"
    r"payout|retention|turnover|fixed\s+asset|"
    r"change|shrunk|declin|segment|comprises|share|percent\s+of)\b",
    re.IGNORECASE,
)
_COMPOUND_RATIO_HINTS = re.compile(
    r"\b(?:margin|ratio|tax\s+rate|effective\s+tax|return\s+on|roa|roe|quick|working\s+capital|"
    r"intensity|ebitda|fcf|free\s+cash\s+flow|conversion|retention|payout|per\s+\$1)\b",
    re.IGNORECASE,
)
_THREE_OP_GROUPS = frozenset(
    {
        "ocf", "capex", "net_income", "revenue", "cost_of_sales", "current_assets",
        "inventories", "current_liabilities", "cash", "st_investments",
        "accounts_receivable", "operating_income", "da", "dividends",
    }
)


_CORE_STMT_GROUPS = frozenset(
    {
        "revenue", "cost_of_sales", "gross_profit", "operating_income", "net_income",
        "ocf", "capex", "current_assets", "current_liabilities", "total_assets",
        "inventories", "dividends", "ppne_net", "accounts_receivable", "accounts_payable",
    }
)


@dataclass
class DerivationMatch:
    """Lineage proof for a derived financial figure verified by `DerivationDAG`."""

    rule_kind: str
    formula_str: str
    operands: List[TableCell]
    computed_value: float
    as_pct: bool = False


def _period_year(period_norm: str) -> Optional[int]:
    m = re.search(r"(19|20)\d{2}", period_norm or "")
    return int(m.group(0)) if m else None


def _short_op(cell: TableCell) -> str:
    p = f" {cell.period_norm}" if cell.period_norm else ""
    return f"{cell.row_label}{p}={cell.raw_text}"


class DerivationDAG:
    """
    Bounded cell-scoped semantic computation engine built ONCE per audit over structured `TableCell`s.
    Requires canonical GAAP identity or semantic alignment with `(query, clause)` so random cross-row
    combinations never launder fabricated numbers.
    """

    def __init__(self, cells: Sequence[TableCell], max_rows_per_period: int = 38) -> None:
        self.cells: List[TableCell] = list(cells)
        self.max_rows_per_period = max_rows_per_period

        self.by_row: Dict[Tuple[str, int], List[TableCell]] = {}
        self.by_period: Dict[Tuple[str, str], List[TableCell]] = {}
        self.by_global_period: Dict[str, List[TableCell]] = {}
        self._label_meta: Dict[str, Tuple[set[str], set[str], str]] = {}

        for c in self.cells:
            if c.is_per_share:
                continue
            self.by_row.setdefault((c.table_id, c.row_idx), []).append(c)
            p_key = c.period_norm or f"col_{c.col_idx}"
            if not c.is_rate:
                self.by_period.setdefault((c.table_id, p_key), []).append(c)
                if c.period_norm:
                    norm_yr = c.period_norm[-4:] if len(c.period_norm) >= 4 and c.period_norm[-4:].isdigit() else c.period_norm
                    self.by_global_period.setdefault(norm_yr, []).append(c)

    def _get_meta(self, label: str) -> Tuple[set[str], set[str], str]:
        cached = self._label_meta.get(label)
        if cached is None:
            compact = re.sub(r"[^a-z0-9]", "", (label or "").lower())
            cached = (_clean_metric_tokens(label), _expand_metric_groups(label), compact)
            self._label_meta[label] = cached
        return cached

    def _prioritize_period_cells(self, cells: Sequence[TableCell], query_hint: str) -> List[TableCell]:
        if len(cells) <= self.max_rows_per_period:
            return list(cells)
        q_words = {w for w in re.findall(r"[a-z]{3,}", query_hint.lower())}
        h_groups = _expand_metric_groups(query_hint)
        scored: List[Tuple[int, int, TableCell]] = []
        for idx, c in enumerate(cells):
            lbl = c.row_label.lower()
            _, grp, _ = self._get_meta(c.row_label)
            s = sum(3 for w in q_words if w in lbl)
            if h_groups and (grp & h_groups):
                s += 14
            elif grp & _CORE_STMT_GROUPS:
                s += 8
            elif grp:
                s += 3
            if any(k in lbl for k in ("total", "revenue", "sales", "income", "profit", "asset", "liabilit", "cash", "debt", "depreciation", "capital", "invent", "tax", "payable", "receivable", "operating", "purchas", "property", "equipment", "gross", "cost", "dividend")):
                s += 2
            scored.append((s, -idx, c))
        scored.sort(reverse=True)
        return [x[2] for x in scored[: self.max_rows_per_period]]

    def find_derivation(
        self,
        claim: Dict[str, Any],
        *,
        query: str = "",
        clause_context: str = "",
        strictness: str = "strict",
        rel_tol_relaxed: float = 0.02,
        query_implied_scale: Optional[float] = None,
        query_implied_currency: str = "",
    ) -> Optional[DerivationMatch]:
        """Search semantically gated horizontal and vertical `DerivationDAG` edges."""
        if not self.cells:
            return None

        val = float(claim["value"])
        unit = str(claim.get("unit") or "")
        is_rate = bool(claim.get("is_rate"))
        is_curr = bool(claim.get("is_currency"))
        a_dec = int(claim.get("decimals", 2))
        a_scale = claim.get("scale_factor") or (query_implied_scale if is_curr else None)
        a_curr = str(claim.get("currency") or (query_implied_currency if a_scale else ""))
        target_canon = (val / 100.0 if unit in _BPS_UNITS else val) if is_rate else (
            val * float(a_scale) if a_scale is not None else float(claim["canonical_value"])
        )
        ans_scale = float(a_scale) if a_scale is not None else None
        combined_hint = _QUERY_BOILERPLATE_RE.sub(" ", f"{query} {clause_context}").strip()
        low_h = combined_hint.lower()
        hint_tokens = _clean_metric_tokens(combined_hint)
        long_hint_tokens = {t for t in hint_tokens if len(t) >= 4 and t not in _GENERIC_ACCT_WORDS}
        hint_groups = _expand_metric_groups(combined_hint)
        target_periods = [p for p in dict.fromkeys(normalize_period(m.group(0)) for m in _PERIOD_FULL_RE.finditer(combined_hint)) if p]
        clause_periods = [p for p in dict.fromkeys(normalize_period(m.group(0)) for m in _PERIOD_FULL_RE.finditer(clause_context or "")) if p]
        active_single_period = clause_periods[0] if len(clause_periods) == 1 else (target_periods[0] if len(target_periods) == 1 else "")

        def _row_aligned(cell: TableCell) -> bool:
            r_tok, r_grp, r_cmp = self._get_meta(cell.row_label)
            if r_grp & hint_groups:
                return True
            if any(t in r_tok or (len(t) >= 5 and t in r_cmp) for t in long_hint_tokens):
                return True
            return False

        def _row_grps(cell: TableCell) -> set[str]:
            return self._get_meta(cell.row_label)[1]

        def _period_ok(c_a: TableCell, c_b: Optional[TableCell] = None) -> bool:
            if c_b is not None and c_a.period_norm and c_b.period_norm and not periods_compatible(c_a.period_norm, c_b.period_norm):
                return False
            if not active_single_period:
                return True
            if c_b is None:
                return not c_a.period_norm or periods_compatible(c_a.period_norm, active_single_period)
            if c_a.period_norm and c_b.period_norm:
                return periods_compatible(c_a.period_norm, active_single_period) and periods_compatible(c_b.period_norm, active_single_period)
            return True

        wants_fcf = bool(re.search(r"\b(?:fcf|free\s+cash\s+flow)\b", low_h))
        wants_ebitda = bool(re.search(r"\bebitda\b", low_h))
        wants_wc = bool(re.search(r"\bworking\s+capital\b", low_h))
        wants_gm = bool(re.search(r"\bgross\s+(?:margins?|profit)\b", low_h))
        wants_om = bool(re.search(r"\boperating\s+margins?\b", low_h))
        wants_nm = bool(re.search(r"\b(?:net\s+(?:margins?|profit\s+margins?)|profit\s+margins?|earnings\s+as\s+(?:a\s+)?percent|net\s+earnings)\b", low_h))
        wants_tax = bool(re.search(r"\b(?:effective\s+tax|tax\s+rate)\b", low_h))
        wants_roa = bool(re.search(r"\b(?:return\s+on\s+assets?|roa)\b", low_h))
        wants_roe = bool(re.search(r"\b(?:return\s+on\s+equity|roe)\b", low_h))
        wants_quick = bool(re.search(r"\bquick\s+ratio\b", low_h))
        wants_curr_r = bool(re.search(r"\b(?:current\s+ratio|working\s+capital\s+ratio)\b", low_h))
        wants_ocf_r = bool(re.search(r"\boperating\s+cash\s+flow\s+ratio\b", low_h))
        wants_cap_int = bool(re.search(r"\b(?:capital\s+intens|assets?\s+to\s+generate)\b", low_h))
        wants_inv_t = bool(re.search(r"\binventor(?:y|ies)\s+turnover\b", low_h))
        wants_fixed_t = bool(re.search(r"\b(?:fixed\s+asset|pp&?e)\s+turnover\b", low_h))
        wants_payout = bool(re.search(r"\b(?:payout|dividend\s+payout)\b", low_h))
        wants_retention = bool(re.search(r"\bretention\s+ratio\b", low_h))
        wants_dso = bool(re.search(r"\b(?:dso|days\s+sales\s+outstanding)\b", low_h))
        wants_dpo = bool(re.search(r"\b(?:dpo|days\s+payable\s+outstanding)\b", low_h))
        wants_dio = bool(re.search(r"\b(?:dio|days\s+inventory\s+outstanding)\b", low_h))
        wants_avg = bool(re.search(r"\b(?:average|avg|return\s+on|roa|roe|turnover|dso|dio|dpo)\b", low_h))
        wants_sum_diff = bool(re.search(r"\b(?:sum|total\s+of|combin|together|plus|minus|difference|delta|net\s+of|add|subtract|increas|decreas|chang|drop|expand)\b", low_h))
        wants_yoy = bool(re.search(r"\b(?:yoy|year-over-year|growth|cagr|multi-year|chang|increas|decreas|declin|improv|delta|from\b.*\bto\b)\b", low_h))

        def _hit(cand: float, *, cand_is_pct: bool = False, exact_linear: bool = False) -> bool:
            return numbers_match_tiered(
                target_canon,
                cand,
                ans_decimals=a_dec,
                ans_scale=ans_scale,
                strictness=strictness,
                tier="literal" if exact_linear else "derived",
                is_rate=is_rate or cand_is_pct,
                is_bps=(unit in _BPS_UNITS),
                rel_tol_relaxed=0.002 if exact_linear and strictness == "strict" else rel_tol_relaxed,
            )

        def _valid_additive_pair(ca: TableCell, cb: TableCell) -> bool:
            ga, gb = _row_grps(ca), _row_grps(cb)
            if wants_ebitda and ("operating_income" in ga and "da" in gb):
                return True
            if wants_fcf and ("ocf" in ga and "capex" in gb):
                return True
            if wants_wc and ("current_assets" in ga and "current_liabilities" in gb):
                return True
            if wants_gm and ("revenue" in ga and "cost_of_sales" in gb):
                return True
            if wants_sum_diff and _row_aligned(ca) and _row_aligned(cb):
                return True
            return False

        def _valid_ratio_pair(ca: TableCell, cb: TableCell) -> bool:
            ga, gb = _row_grps(ca), _row_grps(cb)
            if wants_om and "operating_income" in ga and "revenue" in gb:
                return True
            if wants_gm and "gross_profit" in ga and "revenue" in gb:
                return True
            if wants_nm and "net_income" in ga and "revenue" in gb:
                return True
            if wants_tax and "tax" in ga and "ebt" in gb:
                return True
            if wants_roa and "net_income" in ga and "total_assets" in gb:
                return True
            if wants_roe and "net_income" in ga and ("equity" in cb.row_label.lower()):
                return True
            if wants_curr_r and "current_assets" in ga and "current_liabilities" in gb:
                return True
            if wants_ocf_r and "ocf" in ga and "current_liabilities" in gb:
                return True
            if wants_cap_int and "total_assets" in ga and "revenue" in gb:
                return True
            if wants_fcf and ("fcf" in ga or "ocf" in ga) and ("revenue" in gb or "net_income" in gb):
                return True
            if wants_inv_t and "cost_of_sales" in ga and "inventories" in gb:
                return True
            if wants_payout and "dividends" in ga and "net_income" in gb:
                return True
            if (wants_cap_int or wants_fixed_t) and ("total_assets" in ga or "ppne_net" in ga) and "revenue" in gb:
                return True
            if wants_ebitda and "ebitda" in ga and ("revenue" in gb or "debt" in gb):
                return True
            if ("fixed asset" in low_h or "ppne" in low_h) and "ppne_net" in ga and "total_assets" in gb:
                return True
            if ("capex" in hint_groups or "capex" in low_h or "capital expenditure" in low_h) and "capex" in ga and "revenue" in gb:
                return True
            if not (wants_om or wants_gm or wants_nm) and re.search(
                r"%\s+of\b|as\s+a\s+%|\b(?:margins?|percent(?:age)?\s+of|comprises|share\s+of)\b",
                low_h,
            ):
                cogs_ok = ("cost_of_sales" not in gb) or bool({"cost", "cogs"} & long_hint_tokens)
                if cogs_ok and ("revenue" in gb or "total_assets" in gb or _row_aligned(cb)) and _row_aligned(ca):
                    return True
            # Explicit custom ratios (e.g. "defined as X divided by Y"): skip generic fallback when a specific textbook ratio is requested
            has_named_ratio = wants_quick or wants_curr_r or wants_roa or wants_roe or wants_inv_t or wants_fixed_t or wants_payout or wants_retention or wants_fcf or wants_ebitda
            if re.search(r"\b(?:divided\s+by|defined\s+as|for\s+every\s+\$1|per\s+\$1)\b", low_h) or (
                not has_named_ratio and re.search(r"\bratio\b", low_h)
            ):
                ta, _, cmp_a = self._get_meta(ca.row_label)
                tb, _, cmp_b = self._get_meta(cb.row_label)
                if any(t in ta or t in cmp_a for t in long_hint_tokens) and any(t in tb or t in cmp_b for t in long_hint_tokens):
                    return True
            return False

        # 1. Horizontal derivations (Same Row Across Periods: semantically gated!)
        any_horiz_aligned = any(len(rc) >= 2 and _row_aligned(rc[0]) for rc in self.by_row.values())
        any_horiz_grp = bool(hint_groups) and any(len(rc) >= 2 and bool(_row_grps(rc[0]) & hint_groups) for rc in self.by_row.values())
        for (_, _), r_cells in self.by_row.items():
            if len(r_cells) < 2:
                continue
            c0 = r_cells[0]
            if any_horiz_grp and not (_row_grps(c0) & hint_groups):
                # Allow exact token match too if same phrase
                r_tok0, _, _ = self._get_meta(c0.row_label)
                if not any(t in r_tok0 for t in long_hint_tokens):
                    continue
            elif any_horiz_aligned and not _row_aligned(c0):
                continue
            elif (long_hint_tokens or hint_groups) and not _row_aligned(c0):
                continue

            for i in range(len(r_cells)):
                for j in range(len(r_cells)):
                    if i == j:
                        continue
                    ca, cb = r_cells[i], r_cells[j]
                    if ca.currency and cb.currency and ca.currency != cb.currency:
                        continue
                    if len(target_periods) >= 2:
                        if not any(periods_compatible(ca.period_norm, tp) for tp in target_periods):
                            continue
                        if not any(periods_compatible(cb.period_norm, tp) for tp in target_periods):
                            continue
                    elif active_single_period:
                        if not (periods_compatible(ca.period_norm, active_single_period) or periods_compatible(cb.period_norm, active_single_period)):
                            continue

                    if is_rate and ca.is_rate and cb.is_rate and wants_yoy:
                        d_pp = ca.value - cb.value
                        if _hit(d_pp, cand_is_pct=True, exact_linear=True):
                            return DerivationMatch("yoy_rate_delta", f"({_short_op(ca)}) - ({_short_op(cb)})", [ca, cb], d_pp, as_pct=True)
                    if not ca.is_rate and not cb.is_rate:
                        if (is_curr or not is_rate) and (not a_curr or not ca.currency or a_curr == ca.currency):
                            if wants_sum_diff or wants_yoy:
                                diff = ca.canonical_value - cb.canonical_value
                                if _hit(diff, exact_linear=True):
                                    return DerivationMatch("yoy_delta", f"({_short_op(ca)}) - ({_short_op(cb)})", [ca, cb], diff)
                            if wants_avg:
                                avg2 = 0.5 * (ca.canonical_value + cb.canonical_value)
                                if _hit(avg2, exact_linear=True):
                                    return DerivationMatch("period_avg", f"0.5 * (({_short_op(ca)}) + ({_short_op(cb)}))", [ca, cb], avg2)
                        if is_rate and wants_yoy and abs(cb.canonical_value) > 1e-6:
                            yoy_pct = ((ca.canonical_value - cb.canonical_value) / abs(cb.canonical_value)) * 100.0
                            if _hit(yoy_pct, cand_is_pct=True):
                                return DerivationMatch("yoy_pct", f"(({_short_op(ca)}) - ({_short_op(cb)})) / |{_short_op(cb)}|", [ca, cb], yoy_pct, as_pct=True)
                            ya, yb = _period_year(ca.period_norm), _period_year(cb.period_norm)
                            if ya and yb and ya - yb >= 2 and ca.canonical_value > 0 and cb.canonical_value > 0 and "cagr" in low_h:
                                n_yrs = ya - yb
                                cagr = (((ca.canonical_value / cb.canonical_value) ** (1.0 / n_yrs)) - 1.0) * 100.0
                                if _hit(cagr, cand_is_pct=True):
                                    return DerivationMatch("cagr", f"({ca.raw_text}/{cb.raw_text})^(1/{n_yrs}) - 1", [ca, cb], cagr, as_pct=True)

        # 2. Vertical derivations (Same Period Across Rows — per-table and cross-table same FY)
        period_buckets: List[List[TableCell]] = list(self.by_period.values())
        if len(self.by_global_period) >= 1:
            for g_cells in self.by_global_period.values():
                if len({c.table_id for c in g_cells}) >= 2:
                    period_buckets.append(g_cells)

        ratios_by_period: Dict[str, List[Tuple[str, float, TableCell, TableCell]]] = {}
        require_multi_avg = bool(wants_avg and is_rate and re.search(r"\b(?:\d+|two|three|four|five)[-\s]*years?\s+(?:avg|average)\b", low_h))
        wants_margin_delta = bool(wants_yoy or wants_sum_diff or re.search(r"\b(?:vs\.?|versus|from\b.*\bto\b|differ\w*|chang\w*|improv\w*|declin\w*|increas\w*|decreas\w*|fluctuat\w*)\b", low_h))
        cache_ratios = bool(is_rate and abs(val) <= 100.0 and (wants_margin_delta or wants_avg))

        def _eff_num(cell: TableCell) -> float:
            if cell.value < 0 and target_canon > 0:
                grps = _row_grps(cell)
                if (cell.is_cash_outflow_row or "capex" in grps or "dividends" in grps) and (
                    "capex" in grps or "dividends" in grps
                ):
                    return abs(cell.canonical_value)
                if "cost_of_sales" in grps and (wants_inv_t or wants_dpo or wants_dio or "turnover" in low_h):
                    return abs(cell.canonical_value)
            return cell.canonical_value

        want_add_sec2 = bool(is_curr or not is_rate) and (wants_ebitda or wants_fcf or wants_wc or wants_gm or wants_sum_diff)
        want_ratio_sec2 = (not require_multi_avg) and (is_rate or (not is_curr) or (a_scale is None and abs(val) < 25.0 and bool(_UNIT_ANCHOR_RE.search(combined_hint))))

        for raw_bucket in period_buckets:
            prioritized = self._prioritize_period_cells(raw_bucket, combined_hint)
            canon_bucket = [c for c in prioritized if _row_grps(c) or _row_aligned(c)]
            if len(canon_bucket) < 2:
                canon_bucket = prioritized[:18]
            m = len(canon_bucket)
            b_meta = [(c, _row_grps(c), _row_aligned(c), _eff_num(c)) for c in canon_bucket]
            for i in range(m):
                ca, ga, aa, eff_a = b_meta[i]
                if a_curr and ca.currency and a_curr != ca.currency and not is_rate and is_curr:
                    continue
                for j in range(m):
                    if i == j:
                        continue
                    cb, gb, ab, _ = b_meta[j]
                    if ca.currency and cb.currency and ca.currency != cb.currency:
                        continue

                    ratio_ok: Optional[bool] = None
                    # Cache valid semantic ratio pairs across ALL periods for cross-period margin delta & multi-year avg rate
                    if cache_ratios and len(ca.row_label) <= 55 and len(cb.row_label) <= 55:
                        if (ga or aa) and (gb or ab) and abs(cb.canonical_value) > 1e-6 and ca.period_norm and abs(eff_a) <= abs(cb.canonical_value) * 1.5:
                            ratio_ok = _valid_ratio_pair(ca, cb)
                            if ratio_ok:
                                p_key = f"{ca.row_label.lower()}|{cb.row_label.lower()}"
                                ratios_by_period.setdefault(p_key, []).append((ca.period_norm, (eff_a / cb.canonical_value) * 100.0, ca, cb))

                    if not _period_ok(ca, cb):
                        continue

                    if want_add_sec2 and (not a_curr or not ca.currency or a_curr == ca.currency):
                        if _valid_additive_pair(ca, cb):
                            s_ab = ca.canonical_value + cb.canonical_value
                            if _hit(s_ab, exact_linear=True):
                                return DerivationMatch("line_sum", f"({_short_op(ca)}) + ({_short_op(cb)})", [ca, cb], s_ab)
                            d_ab = ca.canonical_value - cb.canonical_value
                            if _hit(d_ab, exact_linear=True):
                                return DerivationMatch("line_diff", f"({_short_op(ca)}) - ({_short_op(cb)})", [ca, cb], d_ab)

                    # Semantically gated Ratios & Margins (skip single-year match when query asks multi-year average)
                    if want_ratio_sec2 and abs(cb.canonical_value) > 1e-6:
                        if ratio_ok is None:
                            ratio_ok = _valid_ratio_pair(ca, cb)
                        if ratio_ok:
                            ratio = eff_a / cb.canonical_value
                            if not is_rate and not is_curr and _hit(ratio):
                                return DerivationMatch("line_ratio", f"({_short_op(ca)}) / ({_short_op(cb)})", [ca, cb], ratio)
                            if not is_rate and is_curr and a_scale is None and abs(val) < 25.0 and _UNIT_ANCHOR_RE.search(combined_hint) and _hit(ratio):
                                return DerivationMatch("line_ratio", f"({_short_op(ca)}) / ({_short_op(cb)})", [ca, cb], ratio)
                            pct_ratio = ratio * 100.0
                            if is_rate and _hit(pct_ratio, cand_is_pct=True):
                                return DerivationMatch("margin_or_rate", f"(({_short_op(ca)}) / ({_short_op(cb)})) * 100", [ca, cb], pct_ratio, as_pct=True)

        # 3. Targeted 3-Operand Ratios / Margin Deltas (never for bps unit)
        if unit not in _BPS_UNITS and (_RATIO_HINTS.search(combined_hint) or is_rate or (not is_curr and abs(val) < 20.0)):
            # 3A. Cross-period margin change OR multi-year average rate between identical row pairs & unit scales
            for items in ratios_by_period.values():
                if len(items) < 2:
                    continue
                if wants_avg and is_rate:
                    by_p: Dict[str, Tuple[str, float, TableCell, TableCell]] = {}
                    for it in items:
                        if it[2].unit_scale == items[0][2].unit_scale and it[3].unit_scale == items[0][3].unit_scale:
                            by_p.setdefault(it[0], it)
                    if 2 <= len(by_p) <= 5:
                        uniq = list(by_p.values())
                        avg_pct = sum(u[1] for u in uniq) / len(uniq)
                        if _hit(avg_pct, cand_is_pct=True):
                            ops_avg = [x for u in uniq for x in (u[2], u[3])]
                            return DerivationMatch(
                                "multi_period_avg_rate",
                                f"avg({', '.join(f'{u[2].raw_text}/{u[3].raw_text}' for u in uniq)})",
                                ops_avg[:4],
                                avg_pct,
                                as_pct=True,
                            )
                if wants_margin_delta:
                    for i in range(len(items)):
                        if len(target_periods) >= 2 and not any(periods_compatible(items[i][0], tp) for tp in target_periods):
                            continue
                        for j in range(len(items)):
                            if i == j or periods_compatible(items[i][0], items[j][0]):
                                continue
                            if len(target_periods) >= 2 and not any(periods_compatible(items[j][0], tp) for tp in target_periods):
                                continue
                            if items[i][2].unit_scale != items[j][2].unit_scale or items[i][3].unit_scale != items[j][3].unit_scale:
                                continue
                            m_delta = items[i][1] - items[j][1]
                            if _hit(m_delta, cand_is_pct=True):
                                return DerivationMatch(
                                    "margin_period_delta",
                                    f"({items[i][2].raw_text}/{items[i][3].raw_text}) - ({items[j][2].raw_text}/{items[j][3].raw_text})",
                                    [items[i][2], items[i][3], items[j][2], items[j][3]],
                                    m_delta,
                                    as_pct=True,
                                )

            # 3B. Semantically gated Average-Denominator Ratios (ROA / ROE / Inventory or Asset Turnover)
            if wants_avg and not require_multi_avg:
                _core_num = {"net_income", "cost_of_sales", "revenue", "operating_income", "ocf", "ebitda"}
                ni_rows = [
                    c for c in self.cells
                    if not c.is_per_share and not c.is_rate and (_row_aligned(c) or bool(_row_grps(c) & _core_num))
                ]
                avg_assets_candidates: List[Tuple[float, TableCell, TableCell]] = []
                for (_, _), r_cells in self.by_row.items():
                    if len(r_cells) >= 2 and (
                        bool(_row_grps(r_cells[0]) & {"total_assets", "accounts_receivable", "accounts_payable", "inventories", "ppne_net"})
                        or any(k in r_cells[0].row_label.lower() for k in ("asset", "equity", "receivable", "inventory", "capital", "property", "equipment"))
                    ):
                        for idx_a in range(len(r_cells)):
                            for idx_b in range(idx_a + 1, len(r_cells)):
                                c1, c2 = r_cells[idx_a], r_cells[idx_b]
                                if c1.period_norm and c2.period_norm and periods_compatible(c1.period_norm, c2.period_norm):
                                    continue
                                if abs(c1.canonical_value + c2.canonical_value) > 1e-6:
                                    avg_assets_candidates.append((0.5 * (c1.canonical_value + c2.canonical_value), c1, c2))
                for num_cell in ni_rows[:45]:
                    if num_cell.period_norm and active_single_period and not periods_compatible(num_cell.period_norm, active_single_period):
                        continue
                    g_num = _row_grps(num_cell)
                    for avg_v, c1, c2 in avg_assets_candidates[:40]:
                        if num_cell.currency and c1.currency and num_cell.currency != c1.currency:
                            continue
                        if num_cell.period_norm and not (periods_compatible(num_cell.period_norm, c1.period_norm) or periods_compatible(num_cell.period_norm, c2.period_norm)):
                            continue
                        g_den = _row_grps(c1)
                        sem_ok = (
                            (wants_roa and "net_income" in g_num and "total_assets" in g_den)
                            or (wants_roe and "net_income" in g_num and "equity" in c1.row_label.lower())
                            or (wants_inv_t and "cost_of_sales" in g_num and "inventories" in g_den)
                            or (wants_fixed_t and "revenue" in g_num and "ppne_net" in g_den)
                        )
                        if not sem_ok:
                            continue
                        r_dec = abs(num_cell.canonical_value) / avg_v if (wants_inv_t and "cost_of_sales" in g_num and num_cell.canonical_value < 0) else (num_cell.canonical_value / avg_v)
                        if not is_rate and _hit(r_dec):
                            return DerivationMatch(
                                "avg_denominator_ratio",
                                f"{_short_op(num_cell)} / avg({_short_op(c1)}, {_short_op(c2)})",
                                [num_cell, c1, c2],
                                r_dec,
                            )
                        if is_rate and _hit(r_dec * 100.0, cand_is_pct=True):
                            return DerivationMatch(
                                "avg_denominator_pct",
                                f"({_short_op(num_cell)} / avg({_short_op(c1)}, {_short_op(c2)})) * 100",
                                [num_cell, c1, c2],
                                r_dec * 100.0,
                                as_pct=True,
                            )

                # Textbook 365-day working-capital efficiency ratios (DSO / DPO / DIO)
                if not is_rate and not is_curr and (wants_dso or wants_dpo or wants_dio):
                    ar_avgs = [x for x in avg_assets_candidates if "accounts_receivable" in _row_grps(x[1]) or "receivable" in x[1].row_label.lower()]
                    ap_avgs = [x for x in avg_assets_candidates if "accounts_payable" in _row_grps(x[1]) or "payable" in x[1].row_label.lower()]
                    inv_avgs = [x for x in avg_assets_candidates if "inventories" in _row_grps(x[1]) or "inventor" in x[1].row_label.lower()]
                    rev_cells = [c for c in ni_rows if "revenue" in _row_grps(c)]
                    cogs_cells = [c for c in ni_rows if "cost_of_sales" in _row_grps(c)]
                    if wants_dso:
                        for avg_ar, c1, c2 in ar_avgs[:10]:
                            for rc in rev_cells[:10]:
                                if abs(rc.canonical_value) > 1e-6 and (not rc.period_norm or periods_compatible(rc.period_norm, c1.period_norm) or periods_compatible(rc.period_norm, c2.period_norm)):
                                    dso_v = 365.0 * (avg_ar / rc.canonical_value)
                                    if _hit(dso_v):
                                        return DerivationMatch("working_capital_days", f"365 * avg({_short_op(c1)}, {_short_op(c2)}) / ({_short_op(rc)})", [c1, c2, rc], dso_v)
                    if wants_dio:
                        for avg_inv, c1, c2 in inv_avgs[:10]:
                            for cc in cogs_cells[:10]:
                                if abs(cc.canonical_value) > 1e-6 and (not cc.period_norm or periods_compatible(cc.period_norm, c1.period_norm) or periods_compatible(cc.period_norm, c2.period_norm)):
                                    dio_v = 365.0 * (avg_inv / abs(cc.canonical_value))
                                    if _hit(dio_v):
                                        return DerivationMatch("working_capital_days", f"365 * avg({_short_op(c1)}, {_short_op(c2)}) / ({_short_op(cc)})", [c1, c2, cc], dio_v)
                    if wants_dpo:
                        for avg_ap, c1, c2 in ap_avgs[:10]:
                            for cc in cogs_cells[:10]:
                                if abs(cc.canonical_value) <= 1e-6:
                                    continue
                                denoms_dpo = [(abs(cc.canonical_value), f"{_short_op(cc)}")]
                                for _, ic1, ic2 in inv_avgs[:6]:
                                    if periods_compatible(cc.period_norm, ic1.period_norm):
                                        denoms_dpo.append((abs(cc.canonical_value) + (ic1.canonical_value - ic2.canonical_value), f"{_short_op(cc)} + ({ic1.raw_text} - {ic2.raw_text})"))
                                    elif periods_compatible(cc.period_norm, ic2.period_norm):
                                        denoms_dpo.append((abs(cc.canonical_value) + (ic2.canonical_value - ic1.canonical_value), f"{_short_op(cc)} + ({ic2.raw_text} - {ic1.raw_text})"))
                                for dv, dstr in denoms_dpo:
                                    if abs(dv) > 1e-6:
                                        dpo_v = 365.0 * (avg_ap / dv)
                                        if _hit(dpo_v):
                                            return DerivationMatch("working_capital_days", f"365 * avg({_short_op(c1)}, {_short_op(c2)}) / ({dstr})", [c1, c2, cc], dpo_v)

            # 3C. Canonical-only 3-operand `(a +- b) / c` with exact sign semantics (run ONLY when formula keyword matches)
            need_3op_groups: set[str] = set()
            if wants_fcf:
                need_3op_groups |= {"ocf", "capex", "net_income", "revenue"}
            if wants_quick:
                need_3op_groups |= {"current_assets", "inventories", "current_liabilities", "cash", "st_investments", "accounts_receivable"}
            if wants_retention:
                need_3op_groups |= {"net_income", "dividends"}
            if wants_gm or "gross margin" in low_h:
                need_3op_groups |= {"revenue", "cost_of_sales"}
            if wants_ebitda:
                need_3op_groups |= {"operating_income", "da", "revenue", "debt"}

            if need_3op_groups and _COMPOUND_RATIO_HINTS.search(combined_hint):
                fcf_conv_by_p: List[Tuple[str, float, TableCell, TableCell, TableCell]] = []
                for raw_bucket in period_buckets[:12]:
                    raw_3op = [c for c in raw_bucket if _row_grps(c) & need_3op_groups]
                    if len(raw_3op) < 3:
                        continue
                    bucket = self._prioritize_period_cells(raw_3op, combined_hint)[:16]
                    m = len(bucket)
                    for k in range(m):
                        denom = bucket[k]
                        if abs(denom.canonical_value) <= 1e-6:
                            continue
                        if active_single_period and denom.period_norm and not periods_compatible(denom.period_norm, active_single_period):
                            continue
                        g_den = _row_grps(denom)
                        for i in range(m):
                            ca = bucket[i]
                            if denom.period_norm and ca.period_norm and not periods_compatible(denom.period_norm, ca.period_norm):
                                continue
                            ga = _row_grps(ca)
                            for j in range(i + 1, m):
                                if j == k:
                                    continue
                                cb = bucket[j]
                                if denom.period_norm and cb.period_norm and not periods_compatible(denom.period_norm, cb.period_norm):
                                    continue
                                gb = _row_grps(cb)
                                op_exprs: List[Tuple[str, float]] = []
                                if wants_fcf and ("net_income" in g_den or "revenue" in g_den):
                                    if "ocf" in ga and "capex" in gb:
                                        op_exprs.append((f"{_short_op(ca)} - |{_short_op(cb)}|", ca.canonical_value - abs(cb.canonical_value)))
                                    elif "ocf" in gb and "capex" in ga:
                                        op_exprs.append((f"{_short_op(cb)} - |{_short_op(ca)}|", cb.canonical_value - abs(ca.canonical_value)))
                                if wants_quick and "current_liabilities" in g_den:
                                    if "current_assets" in ga and "inventories" in gb:
                                        op_exprs.append((f"{_short_op(ca)} - {_short_op(cb)}", ca.canonical_value - abs(cb.canonical_value)))
                                    elif "current_assets" in gb and "inventories" in ga:
                                        op_exprs.append((f"{_short_op(cb)} - {_short_op(ca)}", cb.canonical_value - abs(ca.canonical_value)))
                                    elif ("cash" in ga and "accounts_receivable" in gb) or ("cash" in gb and "accounts_receivable" in ga):
                                        op_exprs.append((f"{_short_op(ca)} + {_short_op(cb)}", ca.canonical_value + cb.canonical_value))
                                        # Include short-term investments/marketable securities in liquid quick assets when present (`Cash + ST Inv + AR`)
                                        for st_c in bucket:
                                            if "st_investments" in _row_grps(st_c) and (not denom.period_norm or not st_c.period_norm or periods_compatible(denom.period_norm, st_c.period_norm)):
                                                op_exprs.append((f"{_short_op(ca)} + {_short_op(st_c)} + {_short_op(cb)}", ca.canonical_value + cb.canonical_value + st_c.canonical_value))
                                                break
                                if wants_retention and "net_income" in g_den:
                                    if "net_income" in ga and "dividends" in gb:
                                        op_exprs.append((f"{_short_op(ca)} - |{_short_op(cb)}|", ca.canonical_value - abs(cb.canonical_value)))
                                    elif "net_income" in gb and "dividends" in ga:
                                        op_exprs.append((f"{_short_op(cb)} - |{_short_op(ca)}|", cb.canonical_value - abs(ca.canonical_value)))
                                if (wants_gm or "gross margin" in low_h) and "revenue" in g_den:
                                    if "revenue" in ga and "cost_of_sales" in gb:
                                        op_exprs.append((f"{_short_op(ca)} - |{_short_op(cb)}|", ca.canonical_value - abs(cb.canonical_value)))
                                    elif "revenue" in gb and "cost_of_sales" in ga:
                                        op_exprs.append((f"{_short_op(cb)} - |{_short_op(ca)}|", cb.canonical_value - abs(ca.canonical_value)))
                                if wants_ebitda and ("revenue" in g_den or "debt" in g_den):
                                    if ("operating_income" in ga and "da" in gb) or ("operating_income" in gb and "da" in ga):
                                        o_val = ca.canonical_value if "operating_income" in ga else cb.canonical_value
                                        da_val = abs(cb.canonical_value if "da" in gb else ca.canonical_value)
                                        lbl_o = _short_op(ca) if "operating_income" in ga else _short_op(cb)
                                        lbl_da = _short_op(cb) if "da" in gb else _short_op(ca)
                                        op_exprs.append((f"{lbl_o} + |{lbl_da}|", o_val + da_val))

                                for lbl_left, num_v in op_exprs:
                                    ratio3 = num_v / denom.canonical_value
                                    if wants_fcf and ("ocf" in ga or "ocf" in gb) and ("capex" in ga or "capex" in gb) and denom.period_norm:
                                        fcf_conv_by_p.append((denom.period_norm, ratio3 * 100.0, ca, cb, denom))
                                    if not is_rate and _hit(ratio3):
                                        return DerivationMatch(
                                            "three_op_ratio",
                                            f"({lbl_left}) / ({_short_op(denom)})",
                                            [ca, cb, denom],
                                            ratio3,
                                        )
                                    if is_rate and _hit(ratio3 * 100.0, cand_is_pct=True):
                                        return DerivationMatch(
                                            "three_op_pct",
                                            f"(({lbl_left}) / ({_short_op(denom)})) * 100",
                                            [ca, cb, denom],
                                            ratio3 * 100.0,
                                            as_pct=True,
                                        )

                # Cross-period FCF conversion / margin delta (`156% - 143% = 13%`)
                if wants_fcf and is_rate and len(fcf_conv_by_p) >= 2:
                    for pi in range(len(fcf_conv_by_p)):
                        for pj in range(len(fcf_conv_by_p)):
                            if pi == pj or periods_compatible(fcf_conv_by_p[pi][0], fcf_conv_by_p[pj][0]):
                                continue
                            delta_pct = fcf_conv_by_p[pi][1] - fcf_conv_by_p[pj][1]
                            if _hit(delta_pct, cand_is_pct=True):
                                return DerivationMatch(
                                    "three_op_delta_pct",
                                    f"FCF({fcf_conv_by_p[pi][0]}) - FCF({fcf_conv_by_p[pj][0]})",
                                    [fcf_conv_by_p[pi][4], fcf_conv_by_p[pj][4]],
                                    delta_pct,
                                    as_pct=True,
                                )

        return None
