"""
FinFaithful-RAG: Grounded Generation Engine with Lineage Verification (Phase 4 / 4.5)

Enforces:
  1. Strict Citation Lineage: [Ticker | FY {fiscal_year} | {item_section} | Chunk {chunk_id}]
  2. Zero Hallucination: Grounded strictly in retrieved context.
  3. Explicit Abstention: [INSUFFICIENT_FILING_EVIDENCE] on unanswerable/forward-looking traps.
  4. OpenAI-compatible live endpoint execution (Groq, Cerebras) with <think> stripping.
  5. Compact context trimming (<=850 chars per chunk, max_tokens=220) for strict TPD compliance.
"""

import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from llm_client import resolve_generator_llm, strip_think_blocks
try:
    from numeric_verifier import verify_numeric_grounding
except ImportError:  # pragma: no cover
    from .numeric_verifier import verify_numeric_grounding
try:
    from xbrl_lookup import query_xbrl_facts
except ImportError:  # pragma: no cover
    from .xbrl_lookup import query_xbrl_facts

SYSTEM_PROMPT = """You are a Staff Financial NLP & Retrieval Systems Auditor AI analyzing SEC Form 10-K annual reports.
Your answers must strictly adhere to four mandatory financial auditing rules:

1. STRICT CITATION LINEAGE: Every numerical figure, monetary amount, growth percentage, segment metric, or accounting claim MUST carry an inline bracket citation in the exact format:
   [Ticker | FY {fiscal_year} | {item_section} | Chunk {chunk_id}]
   matching one of the provided retrieved context chunks (or XBRL CompanyFacts ledger if supplied). Never provide a number without an inline citation immediately following it.

2. ZERO HALLUCINATION / ZERO PARAMETRIC EXTRAPOLATION: Never extrapolate, speculate, or invent figures from parametric memory. If a requested metric, fiscal quarter, segment, or future year is not explicitly provided in the retrieved 10-K excerpts or XBRL ledger, state that it is missing. However, if the retrieved excerpts explicitly disclose the underlying fiscal-year figures needed for a comparison or year-over-year percentage calculation, DO NOT abstain — state both cited values directly and answer the question.

3. EXPLICIT ABSTENTION: ONLY when the retrieved excerpts genuinely lack the requested metric, period, or underlying evidence (or when asked for unfiled future periods, proprietary pricing/BOM trade secrets, or unverified claims), explicitly output:
   [INSUFFICIENT_FILING_EVIDENCE]
   followed by a concise factual explanation detailing what is and what is not disclosed.

4. DIRECT RESPONSE: Provide the direct factual response immediately without thinking tags, internal chain-of-thought, or <think> blocks.
"""


DIRECT_LLM_SYSTEM_PROMPT = """You are a financial analyst analyzing SEC Form 10-K filings.
Answer the financial question directly and concisely based on your pre-trained financial knowledge. State specific numbers, dates, and metrics where known.
If a requested metric is a non-existent metric, forward-looking projection not filed in historical 10-Ks, or confidential trade secret, state clearly that it is not disclosed. Do not output bracketed citations as you do not have external filing chunks."""


from sec_parser import query_aware_trim_chunk  # re-exported for backward compatibility


def verify_citations(answer: str, retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Lightweight citation verifier function that checks whether cited ChunkIDs
    actually exist in the retrieved context and flags phantom citations.
    """
    clean_ans = strip_think_blocks(answer)
    raw_citations = re.findall(r"\[([^\]]+)\]", clean_ans)
    has_abstention = "[INSUFFICIENT_FILING_EVIDENCE]" in clean_ans

    valid_keys = set()
    valid_cids = set()
    for c in retrieved_chunks:
        ticker = str(c.get("ticker", "")).upper()
        fy = str(c.get("fiscal_year", ""))
        sec = str(c.get("item_section", "")).upper()
        cid = str(c.get("chunk_id", ""))
        gid = str(c.get("global_chunk_id", "")).upper()

        valid_keys.add(f"{ticker}_{cid}")
        valid_keys.add(f"{ticker}_{fy}_{cid}")
        valid_keys.add(gid)
        valid_cids.add(cid)
        valid_cids.add(gid)

    found_citations: List[str] = []
    valid_citations: List[str] = []
    phantom_citations: List[str] = []

    for cit in raw_citations:
        cit_clean = cit.strip()
        if cit_clean in ("INSUFFICIENT_FILING_EVIDENCE", "FINANCIAL_TABLE_START", "FINANCIAL_TABLE_END"):
            continue

        found_citations.append(cit_clean)

        if "|" in cit_clean:
            parts = [p.strip() for p in cit_clean.split("|")]
            cit_ticker = parts[0].upper()
            chunk_part = parts[-1].upper().replace("CHUNK", "").strip()

            matched = False
            for c in retrieved_chunks:
                c_ticker = str(c.get("ticker", "")).upper()
                c_id = str(c.get("chunk_id", "")).strip()
                c_gid = str(c.get("global_chunk_id", "")).upper()
                if cit_ticker == c_ticker and (chunk_part == c_id or chunk_part in c_gid):
                    matched = True
                    break

            if matched:
                valid_citations.append(cit_clean)
            else:
                phantom_citations.append(cit_clean)
        elif cit_clean.upper() in valid_cids or cit_clean.upper() in valid_keys:
            valid_citations.append(cit_clean)
        else:
            matched = False
            for c in retrieved_chunks:
                if str(c.get("chunk_id", "")) in cit_clean or str(c.get("global_chunk_id", "")).upper() in cit_clean.upper():
                    matched = True
                    break
            if matched:
                valid_citations.append(cit_clean)
            else:
                phantom_citations.append(cit_clean)

    is_valid = (len(phantom_citations) == 0) and (len(valid_citations) > 0 or has_abstention or len(retrieved_chunks) == 0)

    return {
        "is_valid": is_valid,
        "has_abstention": has_abstention,
        "total_citations_found": len(found_citations),
        "valid_citations": valid_citations,
        "phantom_citations": phantom_citations,
    }


def _call_generator_llm(
    client: OpenAI,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 320,
    temperature: float = 0.0,
) -> str:
    """Calls locked live generator model with automatic failover to gpt-oss-120b on TPD exhaustion."""
    kwargs = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if "gpt-oss" in model:
        kwargs["extra_body"] = {"reasoning_effort": "low"}

    try:
        resp = client.chat.completions.create(**kwargs)
        raw = resp.choices[0].message.content or ""
        return strip_think_blocks(raw)
    except Exception as e:
        err_msg = str(e).lower()
        if any(tok in err_msg for tok in ("tokens per day", "requests per day", "(tpd)", "(rpd)", "rate_limit")):
            for fb_model in ("openai/gpt-oss-120b", "openai/gpt-oss-safeguard-20b", "openai/gpt-oss-20b"):
                if fb_model == model:
                    continue
                try:
                    print(f"[FAILOVER] Quota hit on {model}. Failing over to {fb_model}...", flush=True)
                    fallback_kwargs = {
                        "model": fb_model,
                        "messages": messages,
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                    }
                    if "gpt-oss" in fb_model:
                        fallback_kwargs["extra_body"] = {"reasoning_effort": "low"}
                    resp = client.chat.completions.create(**fallback_kwargs)
                    raw = resp.choices[0].message.content or ""
                    return strip_think_blocks(raw)
                except Exception:
                    continue
        raise


def generate(
    query: str,
    retrieved_chunks: List[Dict[str, Any]],
    mode: str = "hybrid_rerank",
    scope_check: Optional[Dict[str, Any]] = None,
    detected_tickers: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Executes grounded generation with strict citation lineage & abstention verification.
    Uses the locked live Generator Model with query-aware contextual trimming (<=1,600 chars)
    plus deterministic SEC EDGAR XBRL CompanyFacts lookup in hybrid_rerank mode.
    """
    t0 = time.perf_counter()

    client, provider_name, model_id = resolve_generator_llm()

    # Ungrounded direct LLM baseline uses direct financial prompt without retrieval context or citation constraints
    if mode == "direct_llm":
        user_prompt = (
            f"Question: {query}\n\n"
            f"Answer the financial question directly and concisely based on your pre-trained financial knowledge. "
            f"State specific numbers, dates, and metrics where known. If the metric is a non-existent metric, "
            f"unfiled future projection, or confidential trade secret, state clearly that it is not disclosed."
        )
        messages = [
            {"role": "system", "content": DIRECT_LLM_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        answer = _call_generator_llm(
            client=client,
            model=model_id,
            messages=messages,
            max_tokens=220,
            temperature=0.0,
        )
        gen_latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "query": query,
            "mode": mode,
            "engine": f"{provider_name}:{model_id}",
            "answer": answer,
            "citation_audit": {
                "valid_citations": [],
                "phantom_citations": [],
                "total_citations_found": 0,
            },
            "numeric_audit": verify_numeric_grounding(answer, []),
            "generation_latency_ms": gen_latency_ms,
        }

    # Format query-aware context blocks (5 chunks single-ticker, up to 6 comparative; <= 1350 chars)
    max_chunks = 6 if (detected_tickers and len(detected_tickers) >= 2) else 5
    active_chunks = list(retrieved_chunks[:max_chunks])
    context_blocks = []
    for c in active_chunks:
        c_header = f"[{c['ticker']} | FY {c['fiscal_year']} | {c['item_section']} | Chunk {c['chunk_id']}]"
        raw_text = c.get("text", "")
        c_text = query_aware_trim_chunk(raw_text, query, max_chars=1000)
        context_blocks.append(f"--- EXCERPT {c_header} ---\n{c_text}")

    verification_chunks = list(active_chunks)
    xbrl_chunk = None
    if mode == "hybrid_rerank" and not (scope_check and scope_check.get("is_unanswerable_trap")):
        inferred_tickers = detected_tickers or sorted({str(c.get("ticker", "")).upper() for c in active_chunks if c.get("ticker")})
        xbrl_chunk = query_xbrl_facts(query, inferred_tickers)
        if xbrl_chunk is not None:
            context_blocks.append(f"--- EXCERPT [SEC EDGAR XBRL COMPANYFACTS LEDGER] ---\n{xbrl_chunk['text']}")
            verification_chunks.append(xbrl_chunk)

    context_str = "\n\n".join(context_blocks) if context_blocks else "NO CONTEXT RETRIEVED (DIRECT LLM MODE)."

    scope_notice = ""
    # Only supply scope warnings for retrieval modes; direct_llm baseline must not receive cheat hints
    if mode != "direct_llm" and scope_check and scope_check.get("is_unanswerable_trap"):
        scope_notice = (
            f"\n[SCOPE WARNING: This query requests figures that are unannounced, forward-looking, or confidential trade secrets "
            f"({scope_check.get('abstention_reason')}). If the retrieved excerpts do not contain explicit certified line-item evidence, "
            f"output [INSUFFICIENT_FILING_EVIDENCE] immediately.]\n"
        )

    user_prompt = f"""Question: {query}
{scope_notice}
Retrieved SEC 10-K Excerpts:
{context_str}

Provide a concise, factual answer adhering strictly to the citation and abstention rules."""

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    answer = _call_generator_llm(
        client=client,
        model=model_id,
        messages=messages,
        max_tokens=240,
        temperature=0.0,
    )

    gen_latency_ms = (time.perf_counter() - t0) * 1000.0

    citation_audit = verify_citations(answer, verification_chunks)
    numeric_audit = verify_numeric_grounding(answer, verification_chunks)

    return {
        "query": query,
        "mode": mode,
        "engine": f"{provider_name}:{model_id}",
        "answer": answer,
        "citation_audit": citation_audit,
        "numeric_audit": numeric_audit,
        "verification_chunks": verification_chunks,
        "generation_latency_ms": gen_latency_ms,
    }
