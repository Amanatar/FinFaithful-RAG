"""Modular SEC 10-K Benchmark Package (Data + Zero-ML-Import Validator)."""

from .benchmark_data_120 import BENCHMARK_120_DATA, DEFAULT_COMPANIES, QUESTION_TEMPLATES
from .validator import (
    BENCHMARK_DIR,
    DATA_DIR,
    OUTPUT_DIR,
    REPO_ROOT,
    SEC_INDEX_DIR,
    build_sec_10k_benchmark_120,
    validate_sec_10k_benchmark_120,
)

__all__ = [
    "BENCHMARK_120_DATA",
    "BENCHMARK_DIR",
    "DATA_DIR",
    "DEFAULT_COMPANIES",
    "OUTPUT_DIR",
    "QUESTION_TEMPLATES",
    "REPO_ROOT",
    "SEC_INDEX_DIR",
    "build_sec_10k_benchmark_120",
    "validate_sec_10k_benchmark_120",
]
