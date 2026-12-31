"""FinFaithful — Deterministic Financial RAG Guardrail SDK, Chunker, CLI & Benchmark Suite."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from finfaithful.auditor import AuditEngine, AuditReport, BatchAuditSummary, ClaimAudit
from finfaithful.chunker import DocumentChunk, TableAwareChunker
from finfaithful.numeric import compute_verified_ratio, compute_verified_yoy, extract_numeric_claims
from finfaithful.reporters import render_html_report, summary_to_markdown, summary_to_sarif
from finfaithful.stress import run_stress_suite

if TYPE_CHECKING:
    from finfaithful.rag import HybridRAGEngine, RAGResponse

__version__ = "2.4.0"

__all__ = [
    "AuditEngine",
    "AuditReport",
    "BatchAuditSummary",
    "ClaimAudit",
    "DocumentChunk",
    "HybridRAGEngine",
    "RAGResponse",
    "TableAwareChunker",
    "__version__",
    "compute_verified_ratio",
    "compute_verified_yoy",
    "extract_numeric_claims",
    "render_html_report",
    "run_stress_suite",
    "summary_to_markdown",
    "summary_to_sarif",
]


def __getattr__(name: str) -> Any:
    if name in ("HybridRAGEngine", "RAGResponse"):
        from finfaithful import rag

        return getattr(rag, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
