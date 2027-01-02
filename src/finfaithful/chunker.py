"""Domain-agnostic Table-Header-Replicating Chunker for Markdown, HTML, CSV, and financial prose."""

from __future__ import annotations

import csv
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

from bs4 import BeautifulSoup

from finfaithful.sec_parser import (
    chunk_narrative_text,
    html_table_to_markdown,
    query_aware_trim_chunk,
    split_table_chunks,
)


@dataclass
class DocumentChunk:
    """Context-enriched document fragment produced by TableAwareChunker."""

    chunk_id: str
    global_chunk_id: str
    doc_title: str
    chunk_type: str
    text: str
    row_labels: List[str] = field(default_factory=list)
    periods: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _split_markdown_blocks(markdown_text: str) -> List[tuple[str, str, str]]:
    """Separate Markdown document into typed `(kind, title, block_text)` segments (`table` vs `prose`)."""
    lines = markdown_text.splitlines()
    blocks: List[tuple[str, str, str]] = []
    curr_prose: List[str] = []
    curr_table: List[str] = []
    last_heading = "Financial Schedule"

    def flush_prose() -> None:
        nonlocal curr_prose
        txt = "\n".join(curr_prose).strip()
        if txt:
            blocks.append(("prose", last_heading, txt))
        curr_prose = []

    def flush_table() -> None:
        nonlocal curr_table
        if len(curr_table) >= 2:
            blocks.append(("table", last_heading, "\n".join(curr_table)))
        elif curr_table:
            curr_prose.extend(curr_table)
        curr_table = []

    for raw in lines:
        s = raw.strip()
        if s.startswith("#"):
            flush_table()
            flush_prose()
            last_heading = re.sub(r"^#+\s*", "", s).strip() or last_heading
            curr_prose.append(raw)
            continue

        is_pipe_row = s.startswith("|") and s.count("|") >= 2
        if is_pipe_row:
            if not curr_table:
                flush_prose()
            curr_table.append(s)
        else:
            if curr_table:
                flush_table()
            curr_prose.append(raw)

    flush_table()
    flush_prose()
    return blocks


def _csv_to_markdown(csv_text: str) -> str:
    """Convert raw CSV text into a pipe-delimited Markdown table."""
    lines_in = [ln for ln in csv_text.strip().splitlines() if ln.strip()]
    reader = list(csv.reader(lines_in))
    if not reader:
        return ""
    header = [c.strip().replace("|", "/") for c in reader[0]]
    max_cols = len(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join([":---"] * max_cols) + " |",
    ]
    for row in reader[1:]:
        padded = [c.strip().replace("|", "/") for c in row[:max_cols]]
        padded += [""] * max(0, max_cols - len(padded))
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def _looks_like_csv(content: str) -> bool:
    """Detect 2+ column CSV payloads safely without triggering on prose with incidental commas."""
    if not content or "|" in content:
        return False
    non_empty = [ln.strip() for ln in content.splitlines() if ln.strip()]
    if len(non_empty) < 2 or non_empty[0].startswith("#"):
        return False
    sample = non_empty[: min(5, len(non_empty))]
    if "," not in sample[0] or len(sample[0]) > 140:
        return False
    try:
        rows = list(csv.reader(sample))
    except csv.Error:
        return False
    if not rows:
        return False
    cols = len(rows[0])
    if cols < 2 or not all(len(r) == cols for r in rows):
        return False
    if cols == 2 and any(cell.strip().endswith(".") or len(cell.split()) > 6 for cell in rows[0]):
        return False
    return True


class TableAwareChunker:
    """Splits HTML, Markdown, CSV, or plain text while replicating table headers across every split chunk."""

    def __init__(
        self,
        max_table_rows: int = 12,
        max_prose_chars: int = 1200,
        prose_overlap_chars: int = 150,
    ) -> None:
        self.max_table_rows = max_table_rows
        self.max_prose_chars = max_prose_chars
        self.prose_overlap_chars = prose_overlap_chars

    @staticmethod
    def trim_for_context(chunk_text: str, query: str, max_chars: int = 1200) -> str:
        """Sentence- & table-preserving contextual trimmer avoiding header-only wipes."""
        return query_aware_trim_chunk(chunk_text=chunk_text, query=query, max_chars=max_chars)

    @staticmethod
    def extract_table_cells(chunks: List["DocumentChunk"]) -> List[Any]:
        """Parse typed `TableCell` objects from a list of `DocumentChunk` records."""
        from finfaithful.table_index import extract_table_cells_from_chunks

        return extract_table_cells_from_chunks([c.to_dict() for c in chunks])

    def chunk_document(
        self,
        content: str,
        doc_title: str = "Financial Document",
        doc_format: str = "auto",
        source_id: str = "DOC",
    ) -> List[DocumentChunk]:
        """Parse and chunk Markdown, HTML, CSV, or plain prose with header & context replication."""
        fmt = doc_format.lower().strip()
        if fmt == "auto":
            low_head = (content or "")[:800].lower()
            if "<table" in low_head or "<html" in low_head or "<tr" in low_head:
                fmt = "html"
            elif "|" in content and "---" in content:
                fmt = "markdown"
            elif _looks_like_csv(content):
                fmt = "csv"
            else:
                fmt = "markdown"

        if fmt == "csv":
            md = _csv_to_markdown(content)
            return self._chunk_markdown(md, doc_title=doc_title, source_id=source_id)
        if fmt == "html":
            return self._chunk_html(content, doc_title=doc_title, source_id=source_id)
        return self._chunk_markdown(content, doc_title=doc_title, source_id=source_id)

    def _make_table_chunks(
        self,
        table_md: str,
        title: str,
        doc_title: str,
        source_id: str,
        start_idx: int,
    ) -> List[DocumentChunk]:
        periods = sorted(set(re.findall(r"\b(20\d{2}|FY\d{2,4}|Q[1-4])\b", table_md)))
        sub_tables = split_table_chunks(table_md, max_rows=self.max_table_rows)
        out: List[DocumentChunk] = []
        for offset, (sub_md, labels) in enumerate(sub_tables):
            cid = str(start_idx + offset)
            gcid = f"{source_id}_Chunk_{cid}"
            label_summary = ", ".join(labels[:8]) if labels else title
            period_str = ", ".join(periods) if periods else "Reported Periods"
            preamble = f"[{doc_title} | {title} covering {label_summary} for {period_str} | Chunk {cid}]"
            out.append(
                DocumentChunk(
                    chunk_id=cid,
                    global_chunk_id=gcid,
                    doc_title=doc_title,
                    chunk_type="table",
                    text=f"{preamble}\n{sub_md}",
                    row_labels=labels,
                    periods=periods,
                )
            )
        return out

    def _chunk_markdown(self, md_text: str, doc_title: str, source_id: str) -> List[DocumentChunk]:
        chunks: List[DocumentChunk] = []
        next_id = 1
        for kind, title, block in _split_markdown_blocks(md_text):
            if kind == "table":
                t_chunks = self._make_table_chunks(block, title, doc_title, source_id, next_id)
                chunks.extend(t_chunks)
                next_id += len(t_chunks)
            else:
                prose_parts = chunk_narrative_text(
                    block,
                    max_chunk_size=self.max_prose_chars,
                    overlap=self.prose_overlap_chars,
                )
                for p in prose_parts:
                    cid = str(next_id)
                    next_id += 1
                    periods = sorted(set(re.findall(r"\b(20\d{2}|FY\d{2,4}|Q[1-4])\b", p)))
                    header = f"[{doc_title} | {title} | Chunk {cid}]"
                    chunks.append(
                        DocumentChunk(
                            chunk_id=cid,
                            global_chunk_id=f"{source_id}_Chunk_{cid}",
                            doc_title=doc_title,
                            chunk_type="prose",
                            text=f"{header}\n{p}",
                            periods=periods,
                        )
                    )
        return chunks

    def _chunk_html(self, html_text: str, doc_title: str, source_id: str) -> List[DocumentChunk]:
        soup = BeautifulSoup(html_text, "lxml")
        chunks: List[DocumentChunk] = []
        next_id = 1

        for tbl in soup.find_all("table"):
            md, title, _, _ = html_table_to_markdown(tbl)
            if md:
                t_chunks = self._make_table_chunks(md, title or "Schedule", doc_title, source_id, next_id)
                chunks.extend(t_chunks)
                next_id += len(t_chunks)
            tbl.decompose()

        rem_text = soup.get_text(separator="\n", strip=True)
        for p in chunk_narrative_text(
            rem_text,
            max_chunk_size=self.max_prose_chars,
            overlap=self.prose_overlap_chars,
        ):
            cid = str(next_id)
            next_id += 1
            header = f"[{doc_title} | Narrative | Chunk {cid}]"
            chunks.append(
                DocumentChunk(
                    chunk_id=cid,
                    global_chunk_id=f"{source_id}_Chunk_{cid}",
                    doc_title=doc_title,
                    chunk_type="prose",
                    text=f"{header}\n{p}",
                )
            )
        return chunks
