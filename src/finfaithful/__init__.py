"""FinFaithful — Deterministic Financial RAG Grounding SDK, Chunker, CLI & Benchmark Suite."""

from finfaithful.auditor import AuditEngine, AuditReport, BatchAuditSummary
from finfaithful.chunker import DocumentChunk, TableAwareChunker
from finfaithful.rag import HybridRAGEngine, RAGResponse
from numeric_verifier import compute_verified_ratio, compute_verified_yoy

__version__ = "2.2.0"

__all__ = [
    "AuditEngine",
    "AuditReport",
    "BatchAuditSummary",
    "DocumentChunk",
    "HybridRAGEngine",
    "RAGResponse",
    "TableAwareChunker",
    "__version__",
    "compute_verified_ratio",
    "compute_verified_yoy",
]
