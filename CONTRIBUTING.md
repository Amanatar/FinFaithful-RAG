# Contributing to FinFaithful-RAG

Thank you for helping improve trustworthy financial RAG evaluation and grounding guardrails.

## Local Development Setup

```bash
git clone https://github.com/Amanatar/FinFaithful-RAG.git
cd FinFaithful-RAG

# Install the lightweight SDK & CLI + dev tools (no heavyweight GPU stack needed)
python -m pip install -e ".[dev]"
```

For full SEC Form 10-K dense FAISS + Cross-Encoder benchmark reproduction (uses the committed index bundle under `artifacts/sec_index/`, which is excluded from PyPI wheel/sdist builds):

```bash
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps --no-build-isolation
```

## Verification Gates (Required Before Any PR)

All PRs must pass repository-wide lint, benchmark parity verification, runnable examples, the full `pytest` suite, and an isolated clean-wheel check locally:

```bash
# 1. Code style and lint checks across the entire repository
python -m ruff check .

# 2. Verify 480-run JSONL ground truth matches RESULTS.md and README.md
python scripts/verify_ground_truth.py

# 3. Smoke-test zero-API examples, real-context FinanceBench 150 eval & deterministic stress suite
python examples/01_zero_api_hallucination_guard.py
python examples/02_byod_table_chunking_and_hybrid_rag.py
python examples/03_self_healing_rag_and_sarif_ci.py
python benchmarks/run_financebench.py
finfaithful stress-test

# 4. Run full unit & execution test suite
python -m pytest -v

# 5. Build and validate distribution artifacts
python -m build
python -m twine check dist/*
```

## Design Principles

1. **Zero Hidden Secrets:** Never commit API keys or `.env` files. Offline core paths (`AuditEngine`, `TableAwareChunker`, `HybridRAGEngine` extractive mode) must work cleanly with no network access and zero heavyweight optional imports.
2. **Do Not Silently Mutate Benchmark Claims:** All numbers cited in `README.md` and `RESULTS.md` are cross-checked against `results/benchmark_runs_120.jsonl` and `results/summary_metrics.json` by `scripts/verify_ground_truth.py`.
3. **Deterministic Guardrails First:** Any parsing or numeric tolerance improvement should come with an adversarial regression test in `tests/`.
