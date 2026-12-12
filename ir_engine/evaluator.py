"""Evaluasi Kuantitatif Sistem Information Retrieval (Precision@K, Recall@K, MRR, NDCG@K).

Menyediakan benchmark suite kueri Warkop Segoro 401 beserta graded relevance
judgments (qrels skala 1..3) yang terukur untuk membandingkan:
1. Baseline A: Substring + Urutan Abjad (A-Z)
2. Baseline B: BM25F Teks Murni (alpha=1.0, tanpa popularitas)
3. Model C   : Hybrid TF-IDF + Popularitas (alpha=0.65, beta=0.35)
4. Model D   : Hybrid BM25F + Popularitas (alpha=0.65, beta=0.35) [Usulan]
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .search_engine import MenuSearchEngine, SearchResult


# Benchmark 18 kueri uji dengan graded relevance (3=terbaik/paling dicari, 2=sangat relevan, 1=relevan pendukung)
# Referensi popularitas mengacu pada master menu simulasi Warkop Segoro 401 (181 hari).
DEFAULT_BENCHMARK_QUERIES: list[dict[str, Any]] = [
    {
        "query": "susu",
        "category_test": "Ranking Popularitas",
        "description": "Banyak menu mengandung 'susu'; terlaris adalah Hemaviton Susu (2.777).",
        "qrels": {
            "MNU-021": 3,  # Hemaviton Susu (2777)
            "MNU-020": 3,  # Kuku Bima Susu (2631)
            "MNU-015": 2,  # Susu Es (2545)
            "MNU-004": 2,  # Tora Susu (1523)
            "MNU-007": 2,  # ABC Susu (1515)
            "MNU-009": 2,  # Susu Jahe (1461)
            "MNU-023": 1,  # Aneka Uyu
            "MNU-017": 1,  # Hilo
            "MNU-016": 1,  # Milo
            "MNU-019": 1,  # Josua
            "MNU-008": 1,  # Energen
        },
    },
    {
        "query": "mi",
        "category_test": "Ranking Popularitas",
        "description": "Dua menu mi; Mi Kuah Telur (2.908) lebih laris daripada Mi Goreng Telur (2.427).",
        "qrels": {
            "MNU-029": 3,  # Mi Kuah Telur (2908)
            "MNU-028": 2,  # Mi Goreng Telur (2427)
        },
    },
    {
        "query": "aneka",
        "category_test": "Ranking Popularitas",
        "description": "5 menu 'Aneka ...'; Aneka Uyu (2.858) terlaris, diikuti Nutrisari & Pop Ice.",
        "qrels": {
            "MNU-023": 3,  # Aneka Uyu (2858)
            "MNU-024": 3,  # Aneka Nutrisari (2743)
            "MNU-022": 2,  # Aneka Pop Ice (2721)
            "MNU-014": 2,  # Aneka Cokolatos (2661)
            "MNU-011": 1,  # Aneka Good Day (1509)
        },
    },
    {
        "query": "kuku bima",
        "category_test": "Ranking Popularitas",
        "description": "Dua varian Kuku Bima; Kuku Bima (2.699) sedikit lebih laris dari Kuku Bima Susu (2.631).",
        "qrels": {
            "MNU-027": 3,  # Kuku Bima (2699)
            "MNU-020": 2,  # Kuku Bima Susu (2631)
        },
    },
    {
        "query": "kopi",
        "category_test": "Ranking Popularitas",
        "description": "Pencarian kata 'kopi' meranking White Kopi (1.582) dan kopi terlaris lainnya.",
        "qrels": {
            "MNU-001": 3,  # White Kopi (1582)
            "MNU-005": 2,  # Luak Hitam (1550)
            "MNU-003": 2,  # Tora Moka (1541)
            "MNU-004": 2,  # Tora Susu (1523)
            "MNU-007": 2,  # ABC Susu (1515)
            "MNU-011": 2,  # Aneka Good Day (1509)
            "MNU-002": 2,  # Kapal Api (1496)
            "MNU-010": 1,  # Nescafe (1480)
            "MNU-006": 1,  # ABC Moka (1460)
            "MNU-012": 1,  # Americano (1445)
        },
    },
    {
        "query": "kopi hitam",
        "category_test": "Semantik + Popularitas",
        "description": "Kopi hitam terlaris adalah Luak Hitam (1.550), diikuti Kapal Api (1.496).",
        "qrels": {
            "MNU-005": 3,  # Luak Hitam (1550)
            "MNU-002": 3,  # Kapal Api (1496)
            "MNU-010": 2,  # Nescafe (1480)
            "MNU-012": 2,  # Americano (1445)
        },
    },
    {
        "query": "kopi susu",
        "category_test": "Semantik + Popularitas",
        "description": "Tora Susu (1.523) dan ABC Susu (1.515) merupakan menu kopi susu utama.",
        "qrels": {
            "MNU-004": 3,  # Tora Susu (1523)
            "MNU-007": 3,  # ABC Susu (1515)
            "MNU-001": 1,  # White Kopi
        },
    },
    {
        "query": "cokelat",
        "category_test": "Semantik + Popularitas",
        "description": "Menu cokelat terlaris: Milo (2.735) dan Aneka Cokolatos (2.661).",
        "qrels": {
            "MNU-016": 3,  # Milo (2735)
            "MNU-014": 3,  # Aneka Cokolatos (2661)
            "MNU-013": 2,  # Drink Beng-Beng (1495)
            "MNU-003": 1,  # Tora Moka
            "MNU-006": 1,  # ABC Moka
        },
    },
    {
        "query": "energi",
        "category_test": "Semantik + Popularitas",
        "description": "Minuman energi terlaris: Hemaviton Susu (2.777), Josua (2.714), Kuku Bima (2.699).",
        "qrels": {
            "MNU-021": 3,  # Hemaviton Susu (2777)
            "MNU-019": 3,  # Josua (2714)
            "MNU-027": 2,  # Kuku Bima (2699)
            "MNU-020": 2,  # Kuku Bima Susu (2631)
        },
    },
    {
        "query": "makanan",
        "category_test": "Semantik + Popularitas",
        "description": "3 menu makanan; Mi Kuah Telur (2.908) terlaris, lalu Nasi Lodeh (2.705) & Mi Goreng (2.427).",
        "qrels": {
            "MNU-029": 3,  # Mi Kuah Telur (2908)
            "MNU-030": 3,  # Nasi Lodeh Telur Tempe (2705)
            "MNU-028": 2,  # Mi Goreng Telur (2427)
        },
    },
    {
        "query": "nasi",
        "category_test": "Pencarian Spesifik",
        "description": "Satu-satunya menu nasi di Segoro 401: Nasi Lodeh Telur Tempe.",
        "qrels": {
            "MNU-030": 3,  # Nasi Lodeh Telur Tempe
        },
    },
    {
        "query": "dingin",
        "category_test": "Kategori + Popularitas",
        "description": "Minuman dingin terlaris: Aneka Uyu (2.858), Hemaviton Susu (2.777), Adem Sari (2.767).",
        "qrels": {
            "MNU-023": 3,  # Aneka Uyu (2858)
            "MNU-021": 3,  # Hemaviton Susu (2777)
            "MNU-026": 3,  # Adem Sari (2767)
            "MNU-024": 2,  # Aneka Nutrisari (2743)
            "MNU-017": 2,  # Hilo (2741)
            "MNU-025": 2,  # Segar Dingin (2736)
            "MNU-016": 2,  # Milo (2735)
            "MNU-022": 2,  # Aneka Pop Ice (2721)
            "MNU-019": 2,  # Josua (2714)
            "MNU-027": 2,  # Kuku Bima (2699)
            "MNU-014": 1,  # Aneka Cokolatos
            "MNU-020": 1,  # Kuku Bima Susu
            "MNU-018": 1,  # Minuman Dingin Botol
            "MNU-015": 1,  # Susu Es
            "MNU-011": 1,  # Aneka Good Day
            "MNU-013": 1,  # Drink Beng-Beng
            "MNU-012": 1,  # Americano
        },
    },
    {
        "query": "mi goreng",
        "category_test": "Presisi Multi-Kata",
        "description": "Kueri spesifik harus menaruh Mi Goreng Telur #1 meski Mi Kuah lebih laris.",
        "qrels": {
            "MNU-028": 3,  # Mi Goreng Telur
            "MNU-029": 1,  # Mi Kuah Telur
        },
    },
    {
        "query": "susu jahe",
        "category_test": "Presisi Multi-Kata",
        "description": "Kueri spesifik harus menaruh Susu Jahe #1 meski Hemaviton Susu lebih laris.",
        "qrels": {
            "MNU-009": 3,  # Susu Jahe
            "MNU-021": 1,  # Hemaviton Susu
            "MNU-015": 1,  # Susu Es
        },
    },
    {
        "query": "mie",
        "category_test": "Sinonim & Normalisasi",
        "description": "Variasi ejaan 'mie' harus menormalisasi ke 'mi' dengan Mi Kuah Telur #1.",
        "qrels": {
            "MNU-029": 3,  # Mi Kuah Telur
            "MNU-028": 2,  # Mi Goreng Telur
        },
    },
    {
        "query": "chocolatos",
        "category_test": "Sinonim & Normalisasi",
        "description": "Ejaan merek 'chocolatos' harus memetakan ke Aneka Cokolatos.",
        "qrels": {
            "MNU-014": 3,  # Aneka Cokolatos
        },
    },
    {
        "query": "neskafe",
        "category_test": "Toleransi Typo (Fuzzy)",
        "description": "Salah ketik 'neskafe' tetap harus menemukan Nescafe di peringkat #1.",
        "qrels": {
            "MNU-010": 3,  # Nescafe
        },
    },
    {
        "query": "hemafiton",
        "category_test": "Toleransi Typo (Fuzzy)",
        "description": "Salah ketik 'hemafiton' tetap harus menemukan Hemaviton Susu di peringkat #1.",
        "qrels": {
            "MNU-021": 3,  # Hemaviton Susu
        },
    },
]


def precision_at_k(ranked_ids: list[str], qrels: dict[str, int], k: int = 5) -> float:
    """Hitung Precision@K (proporsi item relevan pada Top-K, dinormalisasi terhadap min(K, total relevan))."""
    if k <= 0:
        return 0.0
    top_k = ranked_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for mid in top_k if qrels.get(mid, 0) > 0)
    denom = min(k, max(len([v for v in qrels.values() if v > 0]), 1))
    return hits / denom


def recall_at_k(ranked_ids: list[str], qrels: dict[str, int], k: int = 5) -> float:
    """Hitung Recall@K."""
    total_rel = sum(1 for v in qrels.values() if v > 0)
    if total_rel == 0:
        return 0.0
    hits = sum(1 for mid in ranked_ids[:k] if qrels.get(mid, 0) > 0)
    return hits / total_rel


def reciprocal_rank(ranked_ids: list[str], qrels: dict[str, int]) -> float:
    """Hitung Reciprocal Rank terhadap item relevansi tertinggi (best-grade target)."""
    if not qrels:
        return 0.0
    max_grade = max(qrels.values())
    for idx, mid in enumerate(ranked_ids, start=1):
        if qrels.get(mid, 0) >= max_grade:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(ranked_ids: list[str], qrels: dict[str, int], k: int = 5) -> float:
    """Hitung Normalized Discounted Cumulative Gain @K (NDCG@K) standar IR."""
    if k <= 0 or not qrels:
        return 0.0

    def _dcg(rels: list[int]) -> float:
        return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels))

    actual_rels = [qrels.get(mid, 0) for mid in ranked_ids[:k]]
    ideal_rels = sorted(qrels.values(), reverse=True)[:k]
    idcg = _dcg(ideal_rels)
    if idcg <= 0.0:
        return 0.0
    return _dcg(actual_rels) / idcg


def _run_method(
    engine: MenuSearchEngine,
    method_key: str,
    query: str,
    k: int,
    alpha: float,
) -> list[SearchResult]:
    if method_key == "baseline_substring":
        return engine.search_baseline_substring(query, top_k=k)
    if method_key == "bm25_only":
        return engine.search(query, top_k=k, alpha=1.0, model="bm25", use_synonyms=True, use_fuzzy=True)
    if method_key == "hybrid_tfidf":
        return engine.search(query, top_k=k, alpha=alpha, model="tfidf", use_synonyms=True, use_fuzzy=True)
    return engine.search(query, top_k=k, alpha=alpha, model="bm25", use_synonyms=True, use_fuzzy=True)


def evaluate_ir_systems(
    engine: MenuSearchEngine,
    benchmark_queries: list[dict[str, Any]] | None = None,
    k: int = 5,
    alpha: float = 0.65,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluasi 4 sistem pencarian pada benchmark query suite.

    Returns
    -------
    summary_df : pd.DataFrame
        Ringkasan rata-rata metrik IR per sistem (Precision@K, Recall@K, MRR, NDCG@K, Zero-Result Rate).
    detail_df : pd.DataFrame
        Rincian hasil Top-1, NDCG@K, dan RR per kueri untuk perbandingan transparan.
    """
    queries = benchmark_queries if benchmark_queries is not None else DEFAULT_BENCHMARK_QUERIES
    methods = [
        ("baseline_substring", "Baseline: Substring (Abjad A-Z)"),
        ("bm25_only", "BM25F Teks Murni (alpha=1,00)"),
        ("hybrid_tfidf", f"Hybrid TF-IDF + Popularitas (alpha={alpha:.2f})"),
        ("hybrid_bm25", f"Hybrid BM25F + Popularitas (alpha={alpha:.2f})"),
    ]

    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []

    for method_key, method_label in methods:
        p_list, r_list, rr_list, ndcg_list, zero_list = [], [], [], [], []

        for item in queries:
            q = item["query"]
            qrels = item["qrels"]
            res = _run_method(engine, method_key, q, k=k, alpha=alpha)
            ranked_ids = [r.menu_id for r in res]

            p_val = precision_at_k(ranked_ids, qrels, k=k)
            r_val = recall_at_k(ranked_ids, qrels, k=k)
            rr_val = reciprocal_rank(ranked_ids, qrels)
            n_val = ndcg_at_k(ranked_ids, qrels, k=k)
            z_val = 1.0 if len(ranked_ids) == 0 else 0.0

            p_list.append(p_val)
            r_list.append(r_val)
            rr_list.append(rr_val)
            ndcg_list.append(n_val)
            zero_list.append(z_val)

            detail_rows.append(
                {
                    "Sistem": method_label,
                    "method_key": method_key,
                    "Kueri": q,
                    "Tipe Uji": item["category_test"],
                    "Top-1 Hasil": res[0].menu_name if res else "(Tidak ditemukan)",
                    "Top-3 Ringkas": ", ".join(r.menu_name for r in res[:3]) if res else "-",
                    f"Precision@{k}": round(p_val, 4),
                    f"Recall@{k}": round(r_val, 4),
                    "RR": round(rr_val, 4),
                    f"NDCG@{k}": round(n_val, 4),
                }
            )

        summary_rows.append(
            {
                "method_key": method_key,
                "Sistem": method_label,
                f"Precision@{k}": round(float(np.mean(p_list)), 4),
                f"Recall@{k}": round(float(np.mean(r_list)), 4),
                "MRR": round(float(np.mean(rr_list)), 4),
                f"NDCG@{k}": round(float(np.mean(ndcg_list)), 4),
                "Zero-Result (%)": round(float(np.mean(zero_list)) * 100.0, 1),
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(detail_rows)
