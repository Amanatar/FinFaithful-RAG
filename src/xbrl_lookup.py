"""Deterministic SEC EDGAR CompanyFacts XBRL Lookup & Offline Cache.

Fetches audited US-GAAP annual Form 10-K structured financial facts from
data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json for the 5 benchmark issuers
(AAPL, MSFT, NVDA, JPM, GOOGL) and caches them deterministically to
data/eval/xbrl_facts_5tickers.json so evaluation and CI remain 100% offline
reproducible after snapshot capture.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
XBRL_CACHE_PATH = REPO_ROOT / "data" / "eval" / "xbrl_facts_5tickers.json"
HEADERS = {"User-Agent": os.getenv("SEC_USER_AGENT", "AmanAtarResearch ataraman9@gmail.com")}

TICKER_CIKS = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "NVDA": "0001045810",
    "JPM": "0000019617",
    "GOOGL": "0001652044",
}

# Canonical XBRL tags mapped to readable labels and query trigger keywords
XBRL_CONCEPTS: List[tuple[str, str, tuple[str, ...]]] = [
    ("Revenues", "Total Revenue", ("revenue", "revenues", "sales", "net sales", "top-line")),
    ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenue (ASC 606)", ("revenue", "revenues", "sales", "net sales")),
    ("GrossProfit", "Gross Profit", ("gross profit", "gross margin", "margin")),
    ("OperatingIncomeLoss", "Operating Income", ("operating income", "operating profit", "operating margin", "ebit")),
    ("NetIncomeLoss", "Net Income", ("net income", "profit", "earnings")),
    ("ResearchAndDevelopmentExpense", "R&D Expense", ("r&d", "research and development")),
    ("IncomeTaxExpenseBenefit", "Income Tax Expense", ("tax", "income tax", "effective tax")),
    ("EarningsPerShareDiluted", "Diluted EPS", ("eps", "earnings per share", "diluted")),
    ("Assets", "Total Assets", ("assets", "total assets", "balance sheet")),
    ("LongTermDebt", "Long-Term Debt", ("debt", "long-term debt", "borrowings")),
    ("LongTermDebtNoncurrent", "Long-Term Debt (Noncurrent)", ("debt", "long-term debt", "borrowings")),
    ("CashAndCashEquivalentsAtCarryingValue", "Cash & Cash Equivalents", ("cash", "cash and cash equivalents", "liquidity")),
    ("NetCashProvidedByUsedInOperatingActivities", "Operating Cash Flow", ("operating cash flow", "cash flow", "operating activities")),
    ("PaymentsToAcquirePropertyPlantAndEquipment", "Capital Expenditures (CapEx)", ("capex", "capital expenditures", "property")),
]


def _extract_annual_facts(raw_json: Dict[str, Any], min_fy: int = 2023) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Extracts deduplicated FY 10-K annual numeric facts per XBRL tag."""
    us_gaap = raw_json.get("facts", {}).get("us-gaap", {})
    extracted: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for tag, label, _ in XBRL_CONCEPTS:
        concept = us_gaap.get(tag)
        if not concept:
            continue
        units = concept.get("units", {})
        # Prefer USD or USD/shares depending on metric
        unit_key = None
        for cand in ("USD", "USD/shares", "shares"):
            if cand in units:
                unit_key = cand
                break
        if not unit_key:
            continue

        by_fy: Dict[str, Dict[str, Any]] = {}
        for row in units[unit_key]:
            form = str(row.get("form", ""))
            if not form.startswith("10-K"):
                continue
            fy = row.get("fy")
            if fy is None or int(fy) < min_fy:
                continue
            fp = str(row.get("fp", ""))
            if fp not in ("FY", ""):
                continue
            start = row.get("start")
            end = row.get("end")
            # For duration flow metrics, require >= 330 days so quarterly fragments aren't picked
            if start and end:
                try:
                    import datetime as _dt
                    d0 = _dt.date.fromisoformat(start[:10])
                    d1 = _dt.date.fromisoformat(end[:10])
                    if (d1 - d0).days < 330:
                        continue
                except Exception:
                    pass

            fy_str = str(int(fy))
            filed = str(row.get("filed", ""))
            val = row.get("val")
            if val is None:
                continue
            prev = by_fy.get(fy_str)
            # Keep the most recently filed annual value for that fiscal year
            if prev is None or filed >= prev["filed"]:
                by_fy[fy_str] = {
                    "val": float(val),
                    "unit": unit_key,
                    "end": end or "",
                    "filed": filed,
                    "form": form,
                    "label": label,
                }
        if by_fy:
            extracted[tag] = dict(sorted(by_fy.items()))
    return extracted


def build_xbrl_facts_cache(cache_path: Path = XBRL_CACHE_PATH, min_fy: int = 2023) -> Dict[str, Any]:
    """Downloads SEC EDGAR CompanyFacts JSON for the 5 issuers and writes compact cache."""
    out: Dict[str, Any] = {}
    for ticker, cik in TICKER_CIKS.items():
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        out[ticker] = {
            "cik": cik,
            "entity_name": payload.get("entityName", ticker),
            "facts": _extract_annual_facts(payload, min_fy=min_fy),
        }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def load_xbrl_cache(cache_path: Path = XBRL_CACHE_PATH) -> Dict[str, Any]:
    if not cache_path.exists():
        return {}
    return json.loads(cache_path.read_text(encoding="utf-8"))


def query_xbrl_facts(
    query: str,
    tickers: Optional[List[str]] = None,
    cache_path: Path = XBRL_CACHE_PATH,
) -> Optional[Dict[str, Any]]:
    """
    Matches SEC XBRL CompanyFacts lines against a financial query for mentioned tickers.
    Returns a grounded pseudo-chunk dict usable alongside retrieved narrative chunks, or None.
    """
    cache = load_xbrl_cache(cache_path)
    if not cache or not tickers:
        return None

    q_lower = query.lower()
    matched_tags = []
    for tag, label, kws in XBRL_CONCEPTS:
        if any(re.search(r"\b" + re.escape(kw) + r"\b", q_lower) for kw in kws):
            matched_tags.append((tag, label))

    if not matched_tags:
        return None

    want_old_years = any(y in q_lower for y in ("2023", "2024"))
    lines = []
    fact_rows = []
    seen_labels = set()
    for t in tickers:
        t_up = t.upper()
        if t_up not in cache:
            continue
        t_data = cache[t_up]
        t_facts = t_data.get("facts", {})
        t_rev_emitted = False
        t_debt_emitted = False
        for tag, label in matched_tags:
            if tag not in t_facts:
                continue
            if tag in ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"):
                if t_rev_emitted:
                    continue
                t_rev_emitted = True
            if tag in ("LongTermDebt", "LongTermDebtNoncurrent"):
                if t_debt_emitted:
                    continue
                t_debt_emitted = True
            fy_dict = t_facts[tag]
            fys_sorted = sorted(fy_dict.keys())
            if not want_old_years and len(fys_sorted) > 2:
                fys_sorted = fys_sorted[-2:]
            parts = []
            for fy in fys_sorted:
                rec = fy_dict[fy]
                val = rec["val"]
                unit = rec["unit"]
                if unit == "USD" and abs(val) >= 1e6:
                    parts.append(f"FY{fy}: ${val / 1e6:,.0f}M (${val / 1e9:,.2f}B)")
                else:
                    parts.append(f"FY{fy}: {val:,.2f} {unit}")
                fact_rows.append({"ticker": t_up, "tag": tag, "fy": fy, **rec})
            if parts:
                lines.append(f"- {t_up} | us-gaap:{tag} ({label}): " + "; ".join(parts))

    if not lines:
        return None

    primary_t = tickers[0].upper()
    return {
        "ticker": primary_t,
        "fiscal_year": "XBRL",
        "item_section": "SEC CompanyFacts",
        "chunk_id": "XBRL",
        "global_chunk_id": f"{primary_t}_XBRL_FACTS",
        "text": (
            f"[{primary_t} | FY XBRL | SEC CompanyFacts | Chunk XBRL]\n"
            "Official Audited SEC EDGAR CompanyFacts XBRL Structured Ledger:\n"
            + "\n".join(lines)
        ),
        "fact_count": len(fact_rows),
        "facts": fact_rows,
    }


if __name__ == "__main__":
    cached = build_xbrl_facts_cache()
    for t, d in cached.items():
        print(f"Cached {t} ({d['entity_name']}): {len(d['facts'])} annual US-GAAP concepts")
