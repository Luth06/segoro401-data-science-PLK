"""Skrip CLI Evaluasi Information Retrieval — Warkop Segoro 401.

Menjalankan benchmark 18 kueri uji untuk membandingkan Baseline Substring A-Z,
BM25F Murni, Hybrid TF-IDF + Popularitas, dan Hybrid BM25F + Popularitas.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ir_engine import MenuSearchEngine, build_enriched_menu_corpus, evaluate_ir_systems


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi Information Retrieval Warkop Segoro 401")
    parser.add_argument("--k", type=int, default=5, help="Cutoff evaluasi @K (default: 5)")
    parser.add_argument("--alpha", type=float, default=0.65, help="Bobot relevansi teks alpha (default: 0.65)")
    args = parser.parse_args()

    master_path = ROOT / "data" / "simulasi_master_menu_warkop_segoro401.csv"
    daily_path = ROOT / "data" / "simulasi_agregasi_harian_ae_warkop_segoro401.csv"

    df_menu = pd.read_csv(master_path)
    df_daily = pd.read_csv(daily_path) if daily_path.exists() else None
    corpus = build_enriched_menu_corpus(df_menu, df_trx=None, df_daily=df_daily, popularity_mode="all_time")
    engine = MenuSearchEngine(corpus)

    summary_df, detail_df = evaluate_ir_systems(engine, k=args.k, alpha=args.alpha)

    print("=" * 88)
    print(f"EVALUASI INFORMATION RETRIEVAL — WARKOP SEGORO 401 (K={args.k}, alpha={args.alpha:.2f})")
    print("=" * 88)
    print(summary_df.drop(columns=["method_key"]).to_string(index=False))
    print("\n--- Sampel Perbandingan Top-1 per Kueri (Baseline vs Hybrid BM25F) ---")
    piv = detail_df.pivot(index=["Kueri", "Tipe Uji"], columns="method_key", values="Top-1 Hasil").reset_index()
    cols = ["Kueri", "Tipe Uji", "baseline_substring", "bm25_only", "hybrid_bm25"]
    print(piv[cols].to_string(index=False))


if __name__ == "__main__":
    main()
