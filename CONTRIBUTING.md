# Contributing to FinFaithful-RAG

Thank you for helping improve trustworthy financial RAG evaluation and grounding guardrails.

## Local Development Setup

```bash
git clone https://github.com/Amanatar/FinFaithful-RAG.git
cd FinFaithful-RAG

# Install the lightweight SDK & CLI + dev tools (no heavyweight GPU stack needed)
python -m pip install -e ".[dev]"
```

For full SEC Form 10-K dense FAISS + Cross-Encoder benchmark reproduction:

```bash
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps --no-build-isolation
```

## Verification Gates (Required Before Any PR)

All PRs must pass lint, benchmark parity verification, runnable examples, and the `pytest` suite locally:

```bash
# 1. Code style and lint checks
ruff check src/finfaithful src/numeric_verifier.py src/xbrl_lookup.py scripts/verify_ground_truth.py examples tests/test_adversarial_parsing_invariants.py tests/test_sdk_and_cli.py tests/test_v3_intelligence_and_repair.py

# 2. Verify 480-run JSONL ground truth matches RESULTS.md and README.md
python scripts/verify_ground_truth.py

# 3. Smoke-test zero-API examples & deterministic stress suite
python examples/01_zero_api_hallucination_guard.py
python examples/02_byod_table_chunking_and_hybrid_rag.py
python examples/03_self_healing_rag_and_sarif_ci.py
finfaithful stress-test

# 4. Run full unit & execution test suite
python -m pytest -v
```

## Design Principles

1. **Zero Hidden Secrets:** Never commit API keys or `.env` files. Offline core paths (`AuditEngine`, `TableAwareChunker`, `HybridRAGEngine` extractive mode) must work cleanly with no network access.
2. **Do Not Silently Mutate Benchmark Claims:** All numbers cited in `README.md` and `RESULTS.md` are automatically cross-checked against `results/runs_*.jsonl` by `scripts/verify_ground_truth.py`.
3. **Deterministic Guardrails First:** Any parsing or numeric tolerance improvement should come with an adversarial regression test in `tests/`.
