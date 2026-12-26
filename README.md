# FinFaithful-RAG

**Zero-API Financial RAG Guardrail SDK, Table-Preserving Chunker, Hybrid RRF Engine & 480-Run SEC 10-K Benchmark**

<div align="center">

[![CI Verified](https://github.com/Amanatar/FinFaithful-RAG/actions/workflows/ci-verify.yml/badge.svg)](https://github.com/Amanatar/FinFaithful-RAG/actions)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/Amanatar/FinFaithful-RAG)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

</div>

Generic RAG evaluators miss financial failure modes: accounting parentheses like `$(1,250)` million, scale conversions (`$1.25 billion` vs. `$1,250 million`), derived YoY math, phantom inline citations (`[Chunk 99]`), and Markdown/HTML tables stripped of column headers mid-split.

**FinFaithful-RAG** gives engineers both a **lightweight, zero-API-key Python SDK & CLI (`finfaithful`)** to chunk, retrieve, and gate financial LLM outputs in CI/CD in sub-millisecond time, and a **fully audited 480-run empirical benchmark** across real SEC Form 10-K filings (`AAPL`, `MSFT`, `NVDA`, `JPM`, `GOOGL`).

---

## ⚡ 30-Second SDK Quickstart (Zero API Keys Required)

### 1. Install the Lightweight SDK & CLI

```bash
# Lightweight zero-API SDK & CLI (core dependencies only — no torch, faiss, or LLM clients)
pip install finfaithful

# Optional extras for SEC EDGAR LLM / FAISS benchmark runners
pip install "finfaithful[llm,benchmark]"

# Or install editable from source
git clone https://github.com/Amanatar/FinFaithful-RAG.git
cd FinFaithful-RAG
python -m pip install -e .
```

### 2. Catch Hallucinated Numbers & Phantom Citations in `< 1 ms`

```python
from finfaithful import AuditEngine, compute_verified_yoy

auditor = AuditEngine(rel_tol=0.02, require_citations=True)
contexts = [
    {
        "chunk_id": "1",
        "text": "Operating revenue was $48.20B in FY24 vs $42.10B in FY23. Restructuring: $(1,250)M.",
    }
]

yoy = compute_verified_yoy(48.20, 42.10)["yoy_pct"]  # -> 14.49
ok = auditor.audit(
    query="What were revenue and restructuring charges in FY24?",
    answer=f"Revenue reached $48.20B (+{yoy}% YoY) with -$1,250M restructuring [Chunk 1].",
    contexts=contexts,
)
assert ok.passed and ok.grade == "GROUNDED"

bad = auditor.audit(
    query="What was FY24 revenue?",
    answer="Revenue was $214.9B [Chunk 99].",
    contexts=contexts,
)
assert not bad.passed  # grade == "UNGROUNDED_NUMERIC_LEAK", phantom_citations == ["[Chunk 99]"]
```

### 3. Self-Healing Hybrid RRF Q&A + Table Preservation

```python
from finfaithful import HybridRAGEngine, TableAwareChunker

chunker = TableAwareChunker(max_table_rows=6)
engine = HybridRAGEngine.from_documents(
    {"Q4_Supplement.md": open("path/to/financial_supplement.md", encoding="utf-8").read()},
    chunker=chunker,
)

# Financial alias expansion (`capex`, `r&d`, `ebit`, `fcf`), offline BM25+TF-IDF RRF,
# and optional self-healing loop (`auto_repair=True`) that repairs leaks/phantom citations.
res = engine.answer("What were capex and Net Income in FY2024?", auto_repair=True)
print(res.audit_report.grade, res.repaired, res.audit_report.valid_citations)
for trace in res.audit_report.claim_traces:
    print(trace.claim, trace.match_type, trace.source_chunk_id, trace.derivation)
```

### 4. Gate LLM Pipelines in CI/CD (SARIF v2.1.0, PR Markdown, HTML & Stress Suite)

```bash
# Run the built-in 12-case deterministic adversarial financial stress suite (<35 ms offline)
finfaithful stress-test

# Audit a JSONL eval log -> emit GitHub Code Scanning SARIF v2.1.0 or PR Markdown + HTML trace
finfaithful audit-jsonl eval_outputs.jsonl --require-citations --format sarif --html-out trace.html --strict
finfaithful audit-jsonl eval_outputs.jsonl --require-citations --format markdown

# Audit a single output offline with claim-by-claim provenance trace
finfaithful audit --query "Net margin?" --answer "Margin expanded 150 bps [Chunk 1]." --context "Net interest margin improved 1.50%."

# Chunk HTML, Markdown, or CSV schedules while replicating headers across every table fragment
finfaithful chunk path/to/income_statement.md --max-rows 8 --json

# Ask questions directly against any local folder of filings/notes (with auto-repair)
finfaithful ask ./my_filings --query "Compare Operating Income in FY2024 vs FY2023" --auto-repair

# Print the 480-run SEC Form 10-K benchmark scorecard
finfaithful benchmark
```

Run all three self-contained zero-API examples locally anytime:

```bash
python examples/01_zero_api_hallucination_guard.py
python examples/02_byod_table_chunking_and_hybrid_rag.py
python examples/03_self_healing_rag_and_sarif_ci.py
```

### 5. Drop-In GitHub Code Scanning Workflow (`SARIF v2.1.0`)

Save this snippet to `.github/workflows/finfaithful-sarif.yml` to block ungrounded financial numbers and surface line-level alerts in GitHub's **Security -> Code scanning** tab:

```yaml
name: FinFaithful SARIF Guardrail
on: [push, pull_request]

permissions:
  contents: read
  security-events: write

jobs:
  financial-rag-audit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install finfaithful
      - name: Audit JSONL outputs to SARIF v2.1.0
        id: audit
        continue-on-error: true
        run: |
          finfaithful audit-jsonl results/eval_outputs.jsonl \
            --require-citations \
            --format sarif \
            --strict > finfaithful-results.sarif
      - name: Upload SARIF to GitHub Code Scanning
        if: always()
        uses: github/codeql-action/upload-sarif@v3
        with:
          sarif_file: finfaithful-results.sarif
      - name: Fail CI on ungrounded financial claims
        if: steps.audit.outcome != 'success'
        run: exit 1
```

---

## 🏆 Audited 480-Run SEC Form 10-K Benchmark

Across **120 audited questions** (30 Table Numeric, 30 YoY Footnote Synthesis, 30 Cross-Company Comparative, 30 Adversarial Traps) evaluated across 4 pipeline architectures (`480` live runs):

```text
Retrieval HitRate@5 Progression (Categories A–C, 90 Questions):
  ├── Dense FAISS (all-MiniLM-L6-v2) : 44.44% | MRR@10: 0.1839
  ├── Sparse BM25 (BM25Okapi)         : 54.44% | MRR@10: 0.3307
  └── Hybrid RRF + Cross-Encoder     : 72.22% | MRR@10: 0.3744
```

| Pipeline Mode | Faithfulness (1-5) | Relevance (1-5) | HitRate@5 | MRR@10 | Numeric Fact Coverage % | Citation Validity % | False Abstention % | Trap Abstention Acc % | Retrieval P50 (ms) | Total Latency P50 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Direct LLM (Ungrounded)** | 2.66 | 2.17 | 0.0000 | 0.0000 | 0.0% | 0.0% | 82.2% | 73.3% | 0.0 ms | 1.018 s |
| **Dense FAISS (all-MiniLM)** | 3.85 | 3.42 | 0.4444 | 0.1839 | 33.7% | 70.0% | 60.0% | 100.0% | 62.2 ms | 5.949 s |
| **Sparse BM25 (Lexical)** | 4.05 | 3.78 | 0.5444 | 0.3307 | 47.0% | 88.1% | 41.1% | 100.0% | 33.4 ms | 10.063 s |
| **Hybrid RRF + Cross-Encoder + XBRL** | **4.43** | **4.70** | **0.7222** | **0.3744** | **77.8%** | **93.9%** | **2.2%** | **100.0%** | 37.1 ms | 15.195 s |

> *Full unrounded JSON metrics, failure-mode breakdowns, and deterministic parity verification against `results/runs_*.jsonl` are documented in [RESULTS.md](RESULTS.md) and checked continuously by [`scripts/verify_ground_truth.py`](scripts/verify_ground_truth.py).*

### Zero-API FinanceBench 150 Adversarial Audit (`benchmarks/run_financebench.py`)

Evaluated across all **150 `OPEN_SOURCE` [PatronusAI/financebench](https://huggingface.co/datasets/PatronusAI/financebench)** filings (`50 metrics-generated`, `50 domain-relevant`, `50 novel-generated`) with **`0` LLM API calls** (`python benchmarks/run_financebench.py`, saved to [`results/financebench_summary.json`](results/financebench_summary.json)):

| Adversarial / Conversion Benchmark (150 SEC Filings) | Verified Result | Notes |
| :--- | :---: | :--- |
| **LLM API Calls Used** | **0** | Pure deterministic CPU execution (`2.58 s` total wall time) |
| **GAAP Negative Recognition (`$(x) -> -$x`)** | **100.0%** (`150/150`) | Accounting parentheses verified against filing contexts |
| **GAAP Sign-Flip Trap Catch (`+$x` on `$(x)`)** | **100.0%** (`150/150`) | Strict sign-precedence blocks `+gain` hallucinations on reported losses |
| **Scale Equivalence (`$M <-> $B <-> $T`)** | **100.0%** (`150/150`) | Cross-unit normalization verified in canonical USD |
| **Scale-Mismatch Trap Catch (`1000x`, `$M` vs `$B`)** | **100.0%** (`150/150`) | Same-mantissa magnitude errors rejected as `UNGROUNDED_NUMERIC_LEAK` |
| **Basis-Point Equivalence (`bps <-> %`)** | **100.0%** (`150/150`) | Bidirectionally verifies e.g. `1.50% <-> 150 bps` |
| **Basis-Point Slip Catch (`10x` conversion error)** | **100.0%** (`150/150`) | Rejects e.g. `15.0 bps` hallucinated for `1.50%` |
| **Reference Answer Literal Numeric Match** (`116` numeric rows) | **78.45%** | Remaining answers involve multi-page synthetic arithmetic outside 1-hop snippets |
| **CPU Latency per Filing (`TableAwareChunker` + `AuditEngine`)** | **14.74 ms** median | **32.45 ms** P95 across `3.02` mean chunks/filing |

---

## 🏛️ Architecture Overview

```text
  src/finfaithful/                (Installable Zero-API SDK + CLI)
   ├── auditor.py     ──► AuditEngine + ClaimAudit lineage: GAAP negatives, bps/scales, cross-chunk deltas (<1 ms)
   ├── chunker.py     ──► TableAwareChunker: Markdown/HTML/CSV header-replicated table splitting
   ├── rag.py         ──► HybridRAGEngine: financial alias RRF retrieval + self-healing auto-repair loop
   ├── reporters.py   ──► SARIF v2.1.0, GitHub PR Markdown & standalone HTML lineage trace reports
   ├── stress.py      ──► Deterministic 12-case adversarial GAAP, scale, bps & repair benchmark suite
   └── cli.py         ──► `finfaithful` CLI (`audit`, `audit-jsonl`, `chunk`, `ask`, `benchmark`, `stress-test`)

  Full 480-Run SEC 10-K Benchmark Pipeline (AAPL, MSFT, NVDA, JPM, GOOGL):
   SEC EDGAR Filings ─► sec_parser ─► FAISS + BM25 ─► RRF (k=60) + Ticker Quota ─► Cross-Encoder
                                                                                       │
                     Independent Judge (gpt-oss-20b) ◄── XBRL CompanyFacts + Generator (qwen3.8-27b)
```

### Key Research & Engineering Contributions

1. **Table-Aware Header Replication (`sec_parser.py` / `TableAwareChunker`):** Converts complex HTML/Markdown/CSV schedules into clean pipe-delimited Markdown, repeating the statement title, period column headers, and row preambles across every split chunk slice.
2. **Multi-Ticker Balanced Quota Partitioning (`retriever.py`):** Prevents entity starvation on cross-company questions (*"Compare Cloud revenue growth between Microsoft and Alphabet"*) via `quota = ceil(K / M)` per ticker before Cross-Encoder reranking.
3. **GAAP & Scale-Aware Numeric Verifier (`numeric_verifier.py`):** Recognizes accounting parentheses (`$(1,250)` ↔ `-1250`), unit conversions (`$48.20B` ↔ `$48,200M`), and pairwise YoY deltas (`compute_verified_yoy`), rejecting fabricated claims before they reach end users.
4. **SEC EDGAR XBRL CompanyFacts Router (`xbrl_lookup.py`) & Sentence-Preserving Trimmer (`query_aware_trim_chunk`):** Eliminated single-paragraph chunk truncation bugs (`35/38` prior false abstentions) and cut false abstentions from **`42.2% -> 2.2%`**.
5. **Decoupled Generator & Judge (`llm_client.py`, `evaluate.py`):** Runs `qwen/qwen3.8-27b` for cited generation and an independent judge (`openai/gpt-oss-20b`) for rubric grading without self-preference bias.

---

## 📊 Full SEC 10-K Benchmark & Streamlit Workbench

To reproduce the heavyweight dense FAISS + Cross-Encoder benchmark or launch the interactive 3-tab Streamlit UI (hosted live on [Hugging Face Spaces](https://huggingface.co/spaces/Amanatar/FinFaithful-RAG)):

```bash
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps --no-build-isolation

# Launch interactive 3-tab workbench
streamlit run src/app.py

# Validate 120-question dataset schema & verify 480-run ground-truth parity
python src/benchmark_builder.py --validate-only
python scripts/verify_ground_truth.py
```

For full live LLM runs across all 480 evaluations, place a `GROQ_API_KEY` inside a gitignored `.env` file and run:

```bash
python src/experiment_runner.py --dataset data/eval/sec_10k_benchmark_120.jsonl --all-modes
```

Containerized deployment:

```bash
docker build -t finfaithful-rag .
docker run -p 7860:7860 --env-file .env finfaithful-rag
```

---

## 🤝 Contributing & Verification

See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup and pre-PR gates (`ruff check`, `verify_ground_truth.py`, runnable examples, and `pytest -v`).

## 📄 License & Attribution

Distributed under the **MIT License**. Created by [Aman Atar](https://github.com/Amanatar) · [Portfolio](https://amanatar.github.io/).
