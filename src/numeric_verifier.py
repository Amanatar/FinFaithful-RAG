"""Backwards-compatible repository shim re-exporting `finfaithful.numeric`."""

from finfaithful.numeric import (  # noqa: F401
    _BPS_UNITS,
    _CURRENCY_MAP,
    _FORM_REF,
    _ITEM_REF,
    _NUM_PATTERN,
    _PAREN_NEG_DOLLAR,
    _PAREN_NEG_INNER,
    _RATE_UNITS,
    _SCALE_UNITS,
    _STRIP_CITATIONS,
    _claims_match,
    _matches_pool,
    _normalize_accounting_negatives,
    _to_float_variants,
    build_context_numeric_pool,
    compute_verified_ratio,
    compute_verified_yoy,
    detect_chunk_scale_and_currency,
    extract_numeric_claims,
    verify_numeric_grounding,
)
