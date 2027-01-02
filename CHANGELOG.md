# Changelog

All notable changes to `finfaithful` are documented in this file.

## [2.5.0]

### Added
- **Structured `TableCell` Index & Claim-to-Cell Binding (`finfaithful.table_index`):** Parses Markdown pipe tables, HTML `<table>` schedules (via stdlib `HTMLParser`), and SEC EDGAR ASCII multi-column statements (including multi-date headers, stacked dates, dot-leader currency carryovers, and exact column-sum unlabeled subtotals) into typed `TableCell` records with canonical periods (`normalize_period`) and `bind_claim_to_cells`.
- **Period-Swap, Metric-Swap & Magnitude Conflict Detection:** Detects wrong-period claims (`period_swap`), wrong-line-item claims (`metric_swap`), literal magnitude conflicts (`value_mismatch`), and sign flips (`sign_flip`) against bound `(row, period)` cells with structured provenance (`row_label`, `col_header`, `table_id`, `expected_value`, `conflict_reason`).
- **Semantically Gated `DerivationDAG` (`finfaithful.derivation`):** Computes horizontal (`yoy_delta`, `yoy_pct`, `yoy_rate_delta`, `period_avg`, `cagr`), vertical (`line_sum`, `line_diff`, `line_ratio`, `margin_or_rate`), multi-period (`margin_period_delta`, `multi_period_avg_rate`), working-capital/average-denominator (`avg_denominator_ratio`, `working_capital_days`), and canonical 3-operand (`three_op_ratio`, `three_op_pct`, `three_op_delta_pct`) derivations with formula lineage (`formula_str`, `operands`).
- **4-State Verdicts & Precision Strictness Tiers:** Added `verdict` (`GROUNDED`, `DERIVED_VERIFIED`, `REFUTED`, `UNVERIFIED`) and `verdict_counts` on `AuditReport`/`ClaimAudit`, `strictness` mode (`"strict"` default vs `"relaxed"` backwards-compatible tolerance mode) across `AuditEngine` and CLI (`--strictness`), plus `claim_provenance` metadata in SARIF v2.1.0 outputs.
- **Expanded Zero-API FinanceBench 150 Suite (`benchmarks/run_financebench.py`):** Added `+7% / -12% / +23%` Subtle Magnitude Fabrication stress tests, Paraphrased Period-Swap & Metric-Swap sub-checks, derived formula lineage logging, and single-filing P50/P95 CPU latency reporting.

### Changed
- Tightened literal vs. derived rounding tolerances (`numbers_match_tiered`), blocked multi-year average claims from being satisfied by single-year ratios, gated prose arithmetic when structured tables are parsed, and precompiled alias patterns with `@lru_cache` (`9.46 ms` median / `84.74 ms` P95 CPU latency per FinanceBench filing).

## [2.4.0]

### Added
- Standalone installable `finfaithful` PyPI wheel and CLI (`verify`, `sarif`, `audit`, `audit-jsonl`, `chunk`, `ask`, `benchmark`, `stress-test`) with lazy `HybridRAGEngine` imports so `AuditEngine` has zero heavy ML dependencies.
- Reproducible zero-API 150-filing FinanceBench harness (`benchmarks/run_financebench.py`), bundled `summary_metrics.json` resource loading, and PyPI Trusted Publishing (OIDC) workflow.
