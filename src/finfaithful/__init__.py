"""FinFaithful — Deterministic Financial RAG Guardrail SDK, Chunker, CLI & Benchmark Suite."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from finfaithful.auditor import AuditEngine, AuditReport, AuditResult, BatchAuditSummary, ClaimAudit
from finfaithful.chunker import DocumentChunk, TableAwareChunker
from finfaithful.derivation import DerivationDAG, DerivationMatch
from finfaithful.numeric import compute_verified_ratio, compute_verified_yoy, extract_numeric_claims
from finfaithful.reporters import render_html_report, summary_to_markdown, summary_to_sarif
from finfaithful.stress import run_stress_suite
from finfaithful.table_index import (
    BoundCellMatch,
    TableCell,
    bind_claim_to_cells,
    extract_table_cells_from_chunks,
    normalize_period,
)

if TYPE_CHECKING:
    from finfaithful.rag import HybridRAGEngine, RAGResponse

__version__ = "2.5.0"

__all__ = [
    "AuditEngine",
    "AuditReport",
    "AuditResult",
    "BatchAuditSummary",
    "BoundCellMatch",
    "ClaimAudit",
    "DerivationDAG",
    "DerivationMatch",
    "DocumentChunk",
    "HybridRAGEngine",
    "RAGResponse",
    "TableAwareChunker",
    "TableCell",
    "__version__",
    "bind_claim_to_cells",
    "compute_verified_ratio",
    "compute_verified_yoy",
    "extract_numeric_claims",
    "extract_table_cells_from_chunks",
    "normalize_period",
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
