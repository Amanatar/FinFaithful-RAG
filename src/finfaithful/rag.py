"""Zero-download BM25 + TF-IDF Reciprocal Rank Fusion RAG engine with deterministic audit guardrails."""

from __future__ import annotations

import os
import pathlib
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from finfaithful.auditor import AuditEngine, AuditReport
from finfaithful.chunker import DocumentChunk, TableAwareChunker

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


def _tokenize(text: str) -> List[str]:
    tokens = _TOKEN_RE.findall((text or "").lower())
    return tokens if tokens else ["__empty__"]


def _safe_source_id(name: str, idx: int) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", name or "").strip("_")
    return cleaned[:24] if cleaned else f"DOC{idx}"


@dataclass
class RAGResponse:
    """Complete retrieval, generated answer, and deterministic faithfulness audit result."""

    query: str
    answer: str
    contexts: List[DocumentChunk]
    audit_report: AuditReport
    retrieval_latency_ms: float
    engine_backend: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "contexts": [asdict(c) for c in self.contexts],
            "audit_report": self.audit_report.to_dict(),
            "retrieval_latency_ms": self.retrieval_latency_ms,
            "engine_backend": self.engine_backend,
        }


class HybridRAGEngine:
    """Pure-CPU Hybrid BM25 + TF-IDF Reciprocal Rank Fusion engine wired with AuditEngine."""

    def __init__(
        self,
        chunks: Sequence[DocumentChunk],
        auditor: Optional[AuditEngine] = None,
        llm_fn: Optional[Callable[[str, Sequence[DocumentChunk]], str]] = None,
        rrf_k: int = 60,
    ) -> None:
        self.chunks: List[DocumentChunk] = list(chunks)
        self.auditor: AuditEngine = auditor or AuditEngine(require_citations=True)
        self.llm_fn = llm_fn
        self.rrf_k = max(1, int(rrf_k))

        self._bm25: Optional[BM25Okapi] = None
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None

        if self.chunks:
            tokenized_corpus = [_tokenize(c.text) for c in self.chunks]
            self._bm25 = BM25Okapi(tokenized_corpus)
            try:
                self._vectorizer = TfidfVectorizer(
                    ngram_range=(1, 2),
                    lowercase=True,
                    token_pattern=r"(?u)\b[a-zA-Z0-9$%.,_-]+\b",
                )
                self._tfidf_matrix = self._vectorizer.fit_transform([c.text for c in self.chunks])
            except ValueError:
                self._vectorizer = None
                self._tfidf_matrix = None

    @classmethod
    def from_documents(
        cls,
        docs: Union[Dict[str, str], Sequence[str]],
        chunker: Optional[TableAwareChunker] = None,
        doc_format: str = "auto",
        auditor: Optional[AuditEngine] = None,
        llm_fn: Optional[Callable[[str, Sequence[DocumentChunk]], str]] = None,
        rrf_k: int = 60,
    ) -> "HybridRAGEngine":
        """Build an indexed HybridRAGEngine directly from a dict `{title: text}` or list of texts."""
        active_chunker = chunker or TableAwareChunker()
        all_chunks: List[DocumentChunk] = []

        if isinstance(docs, dict):
            items = list(docs.items())
        else:
            items = [(f"Document {idx}", text) for idx, text in enumerate(docs, 1)]

        for idx, (title, content) in enumerate(items, 1):
            src_id = _safe_source_id(title, idx)
            doc_chunks = active_chunker.chunk_document(
                content=content,
                doc_title=str(title),
                doc_format=doc_format,
                source_id=src_id,
            )
            all_chunks.extend(doc_chunks)

        return cls(chunks=all_chunks, auditor=auditor, llm_fn=llm_fn, rrf_k=rrf_k)

    @classmethod
    def from_directory(
        cls,
        directory: Union[str, pathlib.Path],
        extensions: Tuple[str, ...] = (".md", ".txt", ".html", ".htm", ".csv"),
        chunker: Optional[TableAwareChunker] = None,
        **kwargs: Any,
    ) -> "HybridRAGEngine":
        """Load and index all supported documents inside a local folder."""
        root = pathlib.Path(directory)
        docs: Dict[str, str] = {}
        ext_set = {e.lower() for e in extensions}
        if root.is_file():
            docs[root.name] = root.read_text(encoding="utf-8", errors="replace")
        elif root.is_dir():
            for file_path in sorted(root.rglob("*")):
                if file_path.is_file() and file_path.suffix.lower() in ext_set:
                    rel = file_path.relative_to(root).as_posix()
                    docs[rel] = file_path.read_text(encoding="utf-8", errors="replace")
        return cls.from_documents(docs, chunker=chunker, **kwargs)

    def retrieve(self, query: str, top_k: int = 5) -> Tuple[List[DocumentChunk], float]:
        """Fuse sparse BM25 + dense-like n-gram TF-IDF cosine similarity with Reciprocal Rank Fusion."""
        t0 = time.perf_counter()
        if not self.chunks or top_k <= 0:
            return [], 0.0

        n = len(self.chunks)
        k = min(int(top_k), n)
        q_tokens = _tokenize(query)

        bm25_scores = (
            np.asarray(self._bm25.get_scores(q_tokens), dtype=float)
            if self._bm25 is not None
            else np.zeros(n, dtype=float)
        )
        bm25_order = np.argsort(-bm25_scores, kind="mergesort")

        if self._vectorizer is not None and self._tfidf_matrix is not None:
            q_vec = self._vectorizer.transform([query])
            tfidf_scores = cosine_similarity(q_vec, self._tfidf_matrix).ravel()
        else:
            tfidf_scores = np.zeros(n, dtype=float)
        tfidf_order = np.argsort(-tfidf_scores, kind="mergesort")

        rrf_scores = np.zeros(n, dtype=float)
        for rank, idx in enumerate(bm25_order, 1):
            rrf_scores[idx] += 1.0 / (self.rrf_k + rank)
        for rank, idx in enumerate(tfidf_order, 1):
            rrf_scores[idx] += 1.0 / (self.rrf_k + rank)

        fused_order = np.argsort(-rrf_scores, kind="mergesort")[:k]
        selected = [self.chunks[int(i)] for i in fused_order]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return selected, elapsed_ms

    @staticmethod
    def _synthesize_extractive(query: str, contexts: Sequence[DocumentChunk]) -> str:
        """Produce a strictly verbatim, cited summary from retrieved lines without external API calls."""
        if not contexts:
            return "[INSUFFICIENT_FILING_EVIDENCE] No indexed chunks were available to answer the query."

        q_terms = {t for t in _tokenize(query) if t not in _STOPWORDS and len(t) > 1}
        scored_lines: List[Tuple[int, int, str, DocumentChunk]] = []

        for chunk_rank, chunk in enumerate(contexts[:4]):
            lines = [ln.strip() for ln in chunk.text.splitlines() if ln.strip()]
            for line_idx, line in enumerate(lines):
                # Skip markdown divider rows (`| :--- | :--- |`), header rows right before dividers, and bracket tags
                if re.fullmatch(r"[\|\s:\-]+", line):
                    continue
                if line_idx + 1 < len(lines) and re.fullmatch(r"[\|\s:\-]+", lines[line_idx + 1]) and "---" in lines[line_idx + 1]:
                    continue
                if line.startswith("[") and line.endswith("]"):
                    continue
                line_terms = set(_tokenize(line))
                overlap = len(q_terms & line_terms)
                has_digit = 1 if re.search(r"\d", line) else 0
                scored_lines.append((overlap * 3 + has_digit, -chunk_rank, line, chunk))

        scored_lines.sort(key=lambda x: (x[0], x[1]), reverse=True)
        picked: List[str] = []
        seen_lines: set[str] = set()
        for _, _, line, chunk in scored_lines:
            if line in seen_lines:
                continue
            seen_lines.add(line)
            picked.append(f"- {line} [{chunk.global_chunk_id}]")
            if len(picked) >= 3:
                break

        if not picked:
            top = contexts[0]
            trimmed = TableAwareChunker.trim_for_context(top.text, query=query, max_chars=480)
            return f"{trimmed} [{top.global_chunk_id}]"

        return "Grounded findings from retrieved context:\n" + "\n".join(picked)

    @staticmethod
    def _call_openai_compatible(
        query: str,
        contexts: Sequence[DocumentChunk],
        api_key: str,
        base_url: Optional[str],
        model: str,
    ) -> str:
        from openai import OpenAI

        context_block = "\n\n".join(
            f"### Context [{c.global_chunk_id}]\n{TableAwareChunker.trim_for_context(c.text, query)}"
            for c in contexts
        )
        client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=model,
            temperature=0.0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a financial analyst. Answer strictly from the provided contexts. "
                        "Preserve exact numbers and cite every claim inline using its bracket tag (e.g. [DOC_Chunk_1]). "
                        "If evidence is missing, reply starting with [INSUFFICIENT_FILING_EVIDENCE]."
                    ),
                },
                {"role": "user", "content": f"Question: {query}\n\n{context_block}"},
            ],
        )
        return (resp.choices[0].message.content or "").strip()

    def answer(
        self,
        query: str,
        top_k: int = 5,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        is_unanswerable: Optional[bool] = None,
    ) -> RAGResponse:
        """Retrieve relevant table/narrative chunks, synthesize a cited answer, and audit grounding."""
        retrieved, ret_ms = self.retrieve(query, top_k=top_k)

        trap = (
            bool(is_unanswerable)
            if is_unanswerable is not None
            else (self.auditor.enable_trap_heuristics and self.auditor.detect_unanswerable_trap(query))
        )

        if trap:
            ans = "[INSUFFICIENT_FILING_EVIDENCE] Query requests undisclosed or out-of-scope future/confidential data."
            backend = "trap_guard"
        elif not retrieved:
            ans = "[INSUFFICIENT_FILING_EVIDENCE] No matching document evidence is present in the index."
            backend = "empty_index"
        elif self.llm_fn is not None:
            ans = self.llm_fn(query, retrieved)
            backend = "custom_llm_fn"
        else:
            resolved_key = api_key or os.getenv("OPENAI_API_KEY")
            if resolved_key:
                use_model = model or os.getenv("FINFAITHFUL_MODEL") or "gpt-4o-mini"
                use_base = base_url or os.getenv("OPENAI_BASE_URL") or None
                ans = self._call_openai_compatible(query, retrieved, resolved_key, use_base, use_model)
                backend = f"openai:{use_model}"
            else:
                ans = self._synthesize_extractive(query, retrieved)
                backend = "offline_extractive"

        chunk_dicts = [c.to_dict() for c in retrieved]
        report = self.auditor.audit(
            query=query,
            answer=ans,
            contexts=chunk_dicts,
            is_unanswerable=is_unanswerable,
        )

        return RAGResponse(
            query=query,
            answer=ans,
            contexts=retrieved,
            audit_report=report,
            retrieval_latency_ms=ret_ms,
            engine_backend=backend,
        )
