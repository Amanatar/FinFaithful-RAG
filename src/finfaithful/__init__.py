"""FinFaithful — Deterministic Financial RAG Grounding SDK, Chunker, CLI & Benchmark Suite."""

from finfaithful.auditor import AuditEngine, AuditReport, BatchAuditSummary, ClaimAudit
from finfaithful.chunker import DocumentChunk, TableAwareChunker
from finfaithful.rag import HybridRAGEngine, RAGResponse
from finfaithful.reporters import render_html_report, summary_to_markdown, summary_to_sarif
from finfaithful.stress import run_stress_suite
from numeric_verifier import compute_verified_ratio, compute_verified_yoy

__version__ = "2.3.0"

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
    "render_html_report",
    "run_stress_suite",
    "summary_to_markdown",
    "summary_to_sarif",
]
