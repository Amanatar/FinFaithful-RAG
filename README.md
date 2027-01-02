# FinFaithful-RAG

**Zero-API Financial RAG Guardrail SDK, Table-Preserving Chunker, Hybrid RRF Engine & 480-Run SEC 10-K Benchmark**

<div align="center">

[![PyPI version](https://img.shields.io/pypi/v/finfaithful.svg)](https://pypi.org/project/finfaithful/)
[![CI Verified](https://github.com/Amanatar/FinFaithful-RAG/actions/workflows/ci-verify.yml/badge.svg)](https://github.com/Amanatar/FinFaithful-RAG/actions)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/Amanatar/FinFaithful-RAG)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

</div>

Generic RAG evaluators miss financial failure modes: accounting parentheses like `$(1,250)` million, scale conversions (`$1.25 billion` vs. `$1,250 million`), basis-point slips (`1.5 bps` vs. `150 bps`), derived YoY math, phantom inline citations (`[Chunk 99]`), and Markdown/HTML tables stripped of column headers mid-split.

**FinFaithful-RAG** gives engineers both a **lightweight, zero-API-key Python SDK & CLI (`finfaithful`)** to chunk, retrieve, and gate financial LLM outputs in CI/CD in sub-millisecond time, and a **fully audited 480-run empirical benchmark** across real SEC Form 10-K filings (`AAPL`, `MSFT`, `NVDA`, `JPM`, `GOOGL`).

---

## ⚡ 30-Second SDK Quickstart (Zero API Keys Required)

### 1. Install the Lightweight SDK & CLI

```bash
# Lightweight zero-API SDK & CLI (v2.5.0 — zero torch, faiss, pandas, or LLM imports for AuditEngine)
pip install finfaithful

# Optional extras for OpenAI/Groq generation or full SEC EDGAR FAISS benchmark runners
pip install "finfaithful[llm]"
pip install "finfaithful[llm,benchmark]"

# Or install editable from source
git clone https://github.com/Amanatar/FinFaithful-RAG.git
cd FinFaithful-RAG
python -m pip install -e .
```

### 2. Catch Hallucinated Numbers, Period/Metric Swaps & Phantom Citations

`AuditEngine` defaults to `strictness="strict"` (half-ULP rounding bounds on literals, `<= 1.0%` on derived ratios, exact GAAP/unit matching) and annotates every claim with a 4-state verdict (`GROUNDED`, `DERIVED_VERIFIED`, `REFUTED`, or `UNVERIFIED`) plus cell/formula provenance:

```python
from finfaithful import AuditEngine, compute_verified_yoy

auditor = AuditEngine(strictness="strict", require_citations=True)
contexts = [
    {
        "chunk_id": "1",
        "text": (
            "Consolidated Income ($ in millions)\n"
            "| Metric | FY2024 | FY2023 |\n"
            "| :--- | ---: | ---: |\n"
            "| Operating Revenue | $48,200 | $42,100 |\n"
            "| Restructuring Charges | $(1,250) | $(900) |\n"
        ),
    }
]

yoy = compute_verified_yoy(48.20, 42.10)["yoy_pct"]  # -> 14.49
ok = auditor.audit(
    query="What were revenue and restructuring charges in FY24?",
    answer=f"Revenue reached $48.20B (+{yoy}% YoY) with -$1,250M restructuring [Chunk 1].",
    contexts=contexts,
)
assert ok.passed and ok.verdict_counts["DERIVED_VERIFIED"] == 1
# trace.row_label, trace.col_header, trace.table_id, trace.formula_str carry structured lineage

swap = auditor.audit(
    query="What was Operating Revenue in FY2024?",
    answer="In FY2024, Operating Revenue was $42,100M [Chunk 1].",
    contexts=contexts,
)
assert not swap.passed
assert swap.claim_traces[0].verdict == "REFUTED"
assert swap.claim_traces[0].conflict_reason == "period_swap"
assert swap.claim_traces[0].expected_value == "$48,200"

bad = auditor.audit(
    query="What was FY24 revenue?",
    answer="Revenue was $214.9B [Chunk 99].",
    contexts=contexts,
)
assert not bad.passed  # grade == "UNGROUNDED_NUMERIC_LEAK", phantom_citations == ["[Chunk 99]"]
```

Pass `strictness="relaxed"` (or `--strictness relaxed` on the CLI) when wider `--rel-tol` matching is desired.

### 3. Self-Healing Hybrid RRF Q&A + Table Preservation

```python
from finfaithful import HybridRAGEngine, TableAwareChunker

chunker = TableAwareChunker(max_table_rows=6)
engine = HybridRAGEngine.from_documents(
    {"Q4_Supplement.md": open("path/to/financial_supplement.md", encoding="utf-8").read()},
    chunker=chunker,
)

# Financial alias expansion (`capex`, `r&d`, `ebit`, `fcf`), offline BM25+TF-IDF RRF,
# and optional self-healing loop (`auto_repair=True`) preserving table column headers.
res = engine.answer("What were capex and Net Income in FY2024?", auto_repair=True)
print(res.audit_report.grade, res.repaired, res.audit_report.valid_citations)
for trace in res.audit_report.claim_traces:
    print(trace.claim, trace.match_type, trace.source_chunk_id, trace.derivation)
```

### 4. Gate LLM Pipelines in CI/CD (`verify`, `sarif`, `audit-jsonl` & `stress-test`)

```bash
# Run the built-in 12-case deterministic adversarial financial stress suite offline
finfaithful stress-test

# Quick verification (single output, optional --query)
finfaithful verify --answer "Cash was $50M." --context "Ending cash totaled $50 million." --strict

# Audit a single output with 4-state verdict trace, cell provenance & precision strictness
finfaithful audit --query "Net margin?" --answer "Margin expanded 150 bps [Chunk 1]." --context "Net interest margin improved 1.50%." --strictness strict --require-citations --strict

# Audit a JSONL eval log directly -> GitHub Code Scanning SARIF v2.1.0 (tracks 1-based physical line numbers + claim_provenance)
finfaithful sarif eval_outputs.jsonl --strictness strict --require-citations --strict --out finfaithful-results.sarif
finfaithful audit-jsonl eval_outputs.jsonl --strictness strict --require-citations --format markdown --html-out trace.html --strict

# Chunk HTML, Markdown, or CSV schedules while replicating headers across every table fragment
finfaithful chunk path/to/income_statement.md --max-rows 8 --json

# Ask questions directly against any local folder of filings/notes (with auto-repair)
finfaithful ask ./my_filings --query "Compare Operating Income in FY2024 vs FY2023" --auto-repair

# Print the bundled 480-run SEC Form 10-K benchmark scorecard (works standalone from installed wheel)
finfaithful benchmark
```

Run all three self-contained zero-API examples locally anytime:

```bash
python examples/01_zero_api_hallucination_guard.py
python examples/02_byod_table_chunking_and_hybrid_rag.py
python examples/03_self_healing_rag_and_sarif_ci.py
```

### 5. Drop-In GitHub Code Scanning Workflow (`SARIF v2.1.0`)

Save this snippet to `.github/workflows/finfaithful-sarif.yml` to block ungrounded financial numbers and surface exact JSONL line-level alerts in GitHub's **Security -> Code scanning** tab:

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
      - name: Install finfaithful
        run: pip install finfaithful
      - name: Audit JSONL outputs to SARIF v2.1.0
        id: audit
        continue-on-error: true
        run: |
          finfaithful sarif results/eval_outputs.jsonl \
            --require-citations \
            --strict \
            --out finfaithful-results.sarif
      - name: Upload SARIF to GitHub Code Scanning
        if: always()
        uses: github/codeql-action/upload-sarif@v4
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

| Pipeline Mode | Faithfulness (1-5) | Relevance (1-5) | HitRate@5 | MRR@10 | Numeric Fact Coverage % | Citation Validity % | Phantom Citations | False Abstention % | Trap Abstention Acc % | Retrieval P50 (ms) | Total Latency P50 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Direct LLM (Ungrounded)** | 2.66 | 2.17 | 0.0000 | 0.0000 | 0.0% | 0.0% | 0 | 82.2% | 73.3% | 0.0 ms | 1.018 s |
| **Dense FAISS (all-MiniLM)** | 3.85 | 3.42 | 0.4444 | 0.1839 | 33.7% | 70.0% | 0 | 60.0% | 100.0% | 62.2 ms | 5.949 s |
| **Sparse BM25 (Lexical)** | 4.05 | 3.78 | 0.5444 | 0.3307 | 47.0% | 88.1% | 1 | 41.1% | 100.0% | 33.4 ms | 10.063 s |
| **Hybrid RRF + Cross-Encoder + XBRL** | **4.43** | **4.70** | **0.7222** | **0.3744** | **77.8%** | **93.9%** | 17 | **2.2%** | **100.0%** | 37.1 ms | 15.195 s |

> *Full unrounded JSON metrics, model-mix & calibration disclosures, failure-mode breakdowns, and deterministic parity verification against `results/benchmark_runs_120.jsonl` are documented in [RESULTS.md](RESULTS.md) and checked continuously by [`scripts/verify_ground_truth.py`](scripts/verify_ground_truth.py).*

### Zero-API FinanceBench 150 Unmodified Real-Context Audit (`benchmarks/run_financebench.py`)

Evaluated across all **150 `OPEN_SOURCE` [PatronusAI/financebench](https://huggingface.co/datasets/PatronusAI/financebench)** filings (`50 metrics-generated`, `50 domain-relevant`, `50 novel-generated`) under default `strictness="strict"` with **`0` LLM API calls**, **zero synthetic 1-sentence stubs**, and **zero fallback constants**, run directly against unmodified SEC evidence pages (`python benchmarks/run_financebench.py`, saved to [`results/financebench_150_report.json`](results/financebench_150_report.json)):

| Adversarial / Conversion Benchmark (Real SEC Evidence Pages) | Verified Result | Eligible / Skipped | Notes |
| :--- | :---: | :---: | :--- |
| **LLM API Calls Used** | **0** | `150` filings (`0` remote calls) | Pure deterministic CPU execution (`24.44 s` total wall time) |
| **Gold Answer Grounding (`GROUNDED` + `DERIVED_VERIFIED`)** | **85.71%** | `96/112` (`38` skipped) | `45` literal + `51` `DerivationDAG`/derived; `37` non-numeric (`financebench_id_01077`, `00601`, `00606` excluded as qualitative) + `1` `gold = $0` |
| **Subtle Fabrication (`+7% / -12% / +23%`) Catch** | **95.03%** | `306/322` (`4.97%` false-accept) | Magnitude perturbations on gold answers (`+7%`: `100/107`, `-12%`: `104/107`, `+23%`: `102/108`) |
| **GAAP Negative Recognition (`$(x) -> -$x`)** | **100.00%** | `108/108` (`42` skipped) | Tested strictly on filings containing natural accounting negatives |
| **GAAP Sign-Flip Trap Catch (`+$x` on `$(x)`)** | **100.00%** | `108/108` (`42` skipped) | Reverse-sign claims rejected against bound table cells & context sign checks |
| **Scale Equivalence (`$M <-> $B <-> $T`)** | **100.00%** | `109/109` (`41` skipped) | Cross-unit normalization verified in canonical USD |
| **Scale-Mismatch Trap Catch (`1000x`, `$M` vs `$B`/`$T`)** | **100.00%** | `109/109` (`41` skipped) | Same-mantissa magnitude errors rejected against full evidence pages |
| **Basis-Point Equivalence (`bps <-> %`)** | **100.00%** | `41/41` (`109` skipped) | Bidirectionally verifies real `%` table rows against `bps` |
| **Basis-Point Slip Catch (`10x` conversion error)** | **100.00%** | `41/41` (`109` skipped) | `10x` basis-point conversion errors rejected |
| **Period-Swap Attack Catch (`FY t-1` claimed as `FY t`)** | **95.00%** | `95/100` (Paraphrased: **89.53%**, `77/86`) | Detects wrong-period table values under verbatim & GAAP/period synonym paraphrases |
| **Metric-Swap Attack Catch (`Row B` claimed as `Row A`)** | **97.00%** | `97/100` (Paraphrased: **83.75%**, `67/80`) | Detects cross-row metric swaps under verbatim & GAAP line-item synonym paraphrases |
| **Single-Filing CPU Latency (`TableAwareChunker` + `AuditEngine.audit(gold)`)** | **9.46 ms** P50 | **84.74 ms** P95 | Single-pass per filing (`N = 150`, `3.02` mean chunks/filing) |

---

## 🏛️ Architecture Overview

```text
  src/finfaithful/                (Installable Zero-API SDK + CLI — isolated from repo test/artifact bloat)
   ├── numeric.py     ──► Canonical USD/EUR/GBP verifier, precision-tiered matching, GAAP negatives & YoY math
   ├── table_index.py ──► Structured TableCell parser (Markdown, HTML, SEC ASCII) & Period/Metric-Swap cell binder
   ├── derivation.py  ──► Semantically gated DerivationDAG (horizontal, vertical, WC days & 3-op formulas)
   ├── sec_parser.py  ──► HTML/Markdown table parser, header replicator & query-aware trimmer
   ├── auditor.py     ──► AuditEngine, ClaimAudit (4-state verdicts + provenance), strict pipe citations
   ├── chunker.py     ──► TableAwareChunker: Markdown/HTML/CSV (2+ cols) header-replicated table splitting
   ├── rag.py         ──► HybridRAGEngine: financial alias RRF retrieval + self-healing table-preserving repair
   ├── reporters.py   ──► SARIF v2.1.0 (with claim_provenance), GitHub PR Markdown & standalone HTML traces
   ├── stress.py      ──► Deterministic adversarial GAAP, scale, bps & repair benchmark suite
   ├── data/          ──► Bundled `summary_metrics.json` served via `importlib.resources`
   └── cli.py         ──► `finfaithful` CLI (`verify`, `sarif`, `audit`, `audit-jsonl`, `chunk`, `ask`, `benchmark`, `stress-test`)

  Full 480-Run SEC 10-K Benchmark Pipeline (AAPL, MSFT, NVDA, JPM, GOOGL):
   SEC EDGAR Filings ─► sec_parser ─► FAISS + BM25 ─► RRF (k=60) + Ticker Quota ─► Cross-Encoder
                                                                                       │
                     Independent Judge (gpt-oss-20b) ◄── XBRL CompanyFacts + Generator (qwen3.8-27b)
```

### Key Research & Engineering Contributions

1. **Table-Aware Header Replication (`src/finfaithful/sec_parser.py` / `TableAwareChunker`):** Converts complex HTML/Markdown/CSV schedules into clean pipe-delimited Markdown, repeating the statement title, period column headers, and row preambles across every split chunk slice.
2. **Multi-Ticker Balanced Quota Partitioning (`src/retriever.py`):** Prevents entity starvation on cross-company questions (*"Compare Cloud revenue growth between Microsoft and Alphabet"*) via `quota = ceil(K / M)` per ticker before Cross-Encoder reranking.
3. **GAAP & Scale-Aware Numeric Verifier (`src/finfaithful/numeric.py`):** Recognizes accounting parentheses (`$(1,250)` ↔ `-1250`), unit conversions (`$48.20B` ↔ `$48,200M`), chunk scale headers (`(in thousands)` / `($ in millions)`), and currency boundaries (`$` vs `€`/`£`), rejecting reverse sign-flips and 1000x magnitude errors.
4. **SEC EDGAR XBRL CompanyFacts Router (`src/xbrl_lookup.py`) & Sentence-Preserving Trimmer (`query_aware_trim_chunk`):** Eliminated single-paragraph chunk truncation bugs and cut false abstentions from **`42.2% -> 2.2%`**.
5. **Decoupled Generator & Judge (`src/llm_client.py`, `src/evaluate.py`):** Runs independent generator (`qwen/qwen3.8-27b`) and judge (`openai/gpt-oss-20b`) models without self-preference bias.

---

## 📊 Full SEC 10-K Benchmark & Local Streamlit Workbench

The hosted [Hugging Face Space](https://huggingface.co/spaces/Amanatar/FinFaithful-RAG) serves the interactive static benchmark explorer (`space/index.html`). To run the live 3-tab Streamlit workbench or validate the committed SEC 10-K index bundle (`artifacts/sec_index/`, excluded from PyPI wheel/sdist via `MANIFEST.in`):

```bash
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps --no-build-isolation

# Launch interactive 3-tab Streamlit workbench locally
streamlit run src/app.py

# Validate 120-question dataset schema & verify 480-run ground-truth parity
python src/benchmark_builder.py --validate-only
python scripts/verify_ground_truth.py
```

For full live LLM runs across all 480 evaluations, place a `GROQ_API_KEY` inside a gitignored `.env` file (see `.env.example`) and run:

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

See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup and pre-PR gates (`ruff check .`, `verify_ground_truth.py`, runnable examples, `pytest -v`, and isolated wheel verification).

## 📄 License & Attribution

Distributed under the **MIT License**. Created by [Aman Atar](https://github.com/Amanatar) · [Portfolio](https://amanatar.github.io/).
