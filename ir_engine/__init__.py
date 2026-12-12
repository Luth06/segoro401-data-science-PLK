"""Paket Information Retrieval untuk pencarian dan pemeringkatan menu Warkop Segoro 401."""

from .evaluator import (
    DEFAULT_BENCHMARK_QUERIES,
    evaluate_ir_systems,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from .menu_metadata import MENU_ENRICHMENT, SYNONYM_MAP, build_enriched_menu_corpus
from .search_engine import MenuSearchEngine, SearchResult

__all__ = [
    "DEFAULT_BENCHMARK_QUERIES",
    "MENU_ENRICHMENT",
    "SYNONYM_MAP",
    "MenuSearchEngine",
    "SearchResult",
    "build_enriched_menu_corpus",
    "evaluate_ir_systems",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
]
