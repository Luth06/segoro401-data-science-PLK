"""Unit test komprehensif untuk modul Information Retrieval Warkop Segoro 401."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ir_engine import (
    MenuSearchEngine,
    build_enriched_menu_corpus,
    evaluate_ir_systems,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


class TestMenuSearchEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        master_path = ROOT / "data" / "simulasi_master_menu_warkop_segoro401.csv"
        daily_path = ROOT / "data" / "simulasi_agregasi_harian_ae_warkop_segoro401.csv"
        cls.df_menu = pd.read_csv(master_path)
        cls.df_daily = pd.read_csv(daily_path)
        cls.corpus = build_enriched_menu_corpus(
            cls.df_menu, df_trx=None, df_daily=cls.df_daily, popularity_mode="all_time"
        )
        cls.engine = MenuSearchEngine(cls.corpus)

    def test_corpus_has_30_menus(self) -> None:
        self.assertEqual(self.engine.n_docs, 30)
        self.assertGreater(len(self.engine.inverted_index), 50)

    def test_popularity_ranking_susu(self) -> None:
        # Di antara 6 menu 'Susu', Hemaviton Susu (2777) & Kuku Bima Susu (2631) harus di puncak
        res = self.engine.suggest("susu", top_k=5, alpha=0.65)
        self.assertGreaterEqual(len(res), 5)
        self.assertEqual(res[0].menu_name, "Hemaviton Susu")
        self.assertEqual(res[1].menu_name, "Kuku Bima Susu")

    def test_popularity_ranking_mi(self) -> None:
        # Mi Kuah Telur (2908) lebih sering dibeli daripada Mi Goreng Telur (2427)
        res = self.engine.suggest("mi", top_k=3, alpha=0.65)
        self.assertEqual(res[0].menu_name, "Mi Kuah Telur")
        self.assertEqual(res[1].menu_name, "Mi Goreng Telur")

    def test_popularity_ranking_aneka(self) -> None:
        # Aneka Uyu (2858) paling laris di antara 5 menu 'Aneka ...'
        res = self.engine.suggest("aneka", top_k=5, alpha=0.65)
        self.assertEqual(res[0].menu_name, "Aneka Uyu")

    def test_specific_multi_word_query_preserves_precision(self) -> None:
        # Kueri spesifik harus tetap menempatkan menu spesifik di #1 meski kalah populer
        res_mg = self.engine.search("mi goreng", top_k=3, alpha=0.65)
        self.assertEqual(res_mg[0].menu_name, "Mi Goreng Telur")

        res_sj = self.engine.search("susu jahe", top_k=3, alpha=0.65)
        self.assertEqual(res_sj[0].menu_name, "Susu Jahe")

        res_ks = self.engine.search("kopi susu", top_k=3, alpha=0.65)
        self.assertIn(res_ks[0].menu_name, {"Tora Susu", "ABC Susu"})

    def test_synonym_normalization(self) -> None:
        res_mie = self.engine.search("mie", top_k=3, alpha=0.65, use_synonyms=True)
        self.assertEqual(res_mie[0].menu_name, "Mi Kuah Telur")

        res_choco = self.engine.search("chocolatos", top_k=3, alpha=0.65, use_synonyms=True)
        self.assertEqual(res_choco[0].menu_name, "Aneka Cokolatos")

    def test_fuzzy_typo_tolerance(self) -> None:
        res_nes = self.engine.search("neskafe", top_k=3, alpha=0.65, use_fuzzy=True)
        self.assertEqual(res_nes[0].menu_name, "Nescafe")
        self.assertEqual(res_nes[0].match_type, "fuzzy_typo")

        res_hem = self.engine.search("hemafiton", top_k=3, alpha=0.65, use_fuzzy=True)
        self.assertEqual(res_hem[0].menu_name, "Hemaviton Susu")

    def test_zero_query_returns_top_popular(self) -> None:
        res = self.engine.suggest("", top_k=5)
        self.assertEqual(len(res), 5)
        self.assertEqual(res[0].menu_name, "Mi Kuah Telur")  # terlaris global 2908 porsi

    def test_inverted_index_inspection(self) -> None:
        df_idx = self.engine.inspect_inverted_index("susu jahe")
        self.assertFalse(df_idx.empty)
        self.assertIn("susu", df_idx["Term (Kanonik)"].tolist())
        self.assertIn("jahe", df_idx["Term (Kanonik)"].tolist())

    def test_ir_evaluation_hybrid_beats_baseline(self) -> None:
        summary_df, detail_df = evaluate_ir_systems(self.engine, k=5, alpha=0.65)
        self.assertEqual(len(summary_df), 4)
        self.assertFalse(detail_df.empty)

        base = summary_df[summary_df["method_key"] == "baseline_substring"].iloc[0]
        bm25_only = summary_df[summary_df["method_key"] == "bm25_only"].iloc[0]
        hybrid = summary_df[summary_df["method_key"] == "hybrid_bm25"].iloc[0]

        self.assertGreater(hybrid["NDCG@5"], base["NDCG@5"])
        self.assertGreater(hybrid["MRR"], base["MRR"])
        self.assertGreater(hybrid["NDCG@5"], bm25_only["NDCG@5"])
        self.assertGreater(hybrid["MRR"], bm25_only["MRR"])
        self.assertEqual(hybrid["Zero-Result (%)"], 0.0)

    def test_ir_metrics_math(self) -> None:
        qrels = {"A": 3, "B": 2, "C": 1}
        self.assertAlmostEqual(ndcg_at_k(["A", "B", "C"], qrels, k=3), 1.0, places=6)
        self.assertAlmostEqual(reciprocal_rank(["B", "A", "C"], qrels), 0.5, places=6)
        self.assertAlmostEqual(precision_at_k(["A", "X", "B"], qrels, k=3), 2 / 3, places=6)
        self.assertAlmostEqual(recall_at_k(["A", "X", "B"], qrels, k=3), 2 / 3, places=6)


if __name__ == "__main__":
    unittest.main()
