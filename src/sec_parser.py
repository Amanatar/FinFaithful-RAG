"""Backwards-compatible repository shim re-exporting `finfaithful.sec_parser`."""

from finfaithful.sec_parser import (  # noqa: F401
    COMPANY_NAME_MAP,
    CURRENCY_SYMBOLS,
    HIGH_SIGNAL_SECTIONS,
    STATEMENT_PATTERNS,
    TARGET_FOCUS_SECTIONS,
    chunk_narrative_text,
    chunk_section,
    clean_table_cells,
    extract_fiscal_year,
    find_table_title,
    html_table_to_markdown,
    parse_10k_html,
    parse_and_save_filing,
    query_aware_trim_chunk,
    split_table_chunks,
)
