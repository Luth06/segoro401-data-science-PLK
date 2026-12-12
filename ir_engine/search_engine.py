"""Mesin Information Retrieval (IR) untuk Pencarian & Ranked Suggestion Menu.

Mengimplementasikan pipeline IR lengkap:
1. Text Preprocessing (case folding, pembersihan tanda baca, ekspansi frasa, sinonim).
2. Multi-Field Inverted Index (menu_name, category, keywords) dengan statistik DF & IDF.
3. Model Relevansi Teks:
   - Okapi BM25F (field-weighted BM25, k1=1.5, b=0.75)
   - TF-IDF + Cosine Similarity (pembanding)
4. Prefix Matching (autocomplete) & Damerau-Levenshtein Fuzzy Matching (toleransi typo).
5. Popularity Prior berbasis jumlah pembelian riil/simulasi (log-normalized).
6. Hybrid Scoring:
       FinalScore(q, d) = alpha * TextRelevance(q, d) + (1 - alpha) * Popularity(d)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np
import pandas as pd

from .menu_metadata import PHRASE_REPLACEMENTS, SYNONYM_MAP

TOKEN_RE = re.compile(r"[a-z0-9]+")

# Bobot kepentingan field pada korpus dokumen menu
FIELD_WEIGHTS: dict[str, float] = {
    "name": 3.0,
    "category": 1.4,
    "keywords": 1.0,
}


def damerau_levenshtein_distance(a: str, b: str) -> int:
    """Hitung jarak Damerau-Levenshtein (mendukung substitusi, sisipan, hapus, transposisi)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if abs(la - lb) > 3:
        return abs(la - lb)

    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j

    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(
                d[i - 1][j] + 1,      # deletion
                d[i][j - 1] + 1,      # insertion
                d[i - 1][j - 1] + cost,  # substitution
            )
            if (
                i > 1
                and j > 1
                and a[i - 1] == b[j - 2]
                and a[i - 2] == b[j - 1]
            ):
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + cost)  # transposition
    return d[la][lb]


def normalize_text(text: str, use_synonyms: bool = True) -> list[str]:
    """Case folding, normalisasi frasa, tokenisasi, dan pemetaan sinonim."""
    s = str(text or "").lower().strip()
    if not s:
        return []
    if use_synonyms:
        for phrase, repl in PHRASE_REPLACEMENTS.items():
            if phrase in s:
                s = s.replace(phrase, repl)
    tokens = TOKEN_RE.findall(s)
    if not use_synonyms:
        return tokens
    return [SYNONYM_MAP.get(tok, tok) for tok in tokens]


@dataclass
class SearchResult:
    """Satu item hasil pencarian berperingkat beserta breakdown skor IR."""

    rank: int
    menu_id: str
    menu_name: str
    category: str
    unit: str
    unit_price: int
    description: str
    pop_qty: int
    active_trx: int
    active_omzet: int
    recent_14d_qty: int
    popularity_rank: int
    final_score: float
    text_relevance: float
    popularity_score: float
    bm25_raw: float
    tfidf_cosine: float
    prefix_score: float
    fuzzy_score: float
    coverage_ratio: float
    matched_terms: list[str]
    match_type: str
    match_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "menu_id": self.menu_id,
            "menu_name": self.menu_name,
            "category": self.category,
            "unit": self.unit,
            "unit_price": self.unit_price,
            "description": self.description,
            "pop_qty": self.pop_qty,
            "active_trx": self.active_trx,
            "active_omzet": self.active_omzet,
            "recent_14d_qty": self.recent_14d_qty,
            "popularity_rank": self.popularity_rank,
            "final_score": self.final_score,
            "text_relevance": self.text_relevance,
            "popularity_score": self.popularity_score,
            "bm25_raw": self.bm25_raw,
            "tfidf_cosine": self.tfidf_cosine,
            "prefix_score": self.prefix_score,
            "fuzzy_score": self.fuzzy_score,
            "coverage_ratio": self.coverage_ratio,
            "matched_terms": ", ".join(self.matched_terms),
            "match_type": self.match_type,
            "match_reason": self.match_reason,
        }


class MenuSearchEngine:
    """Mesin Information Retrieval berbasis Inverted Index, BM25F/TF-IDF, dan Popularity Ranking."""

    def __init__(
        self,
        corpus_df: pd.DataFrame,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.corpus_df = corpus_df.reset_index(drop=True).copy()
        self.k1 = float(k1)
        self.b = float(b)
        self.n_docs = len(self.corpus_df)

        # Struktur dokumen & indeks
        self.docs: list[dict[str, Any]] = []
        self.inverted_index: dict[str, dict[int, dict[str, int]]] = {}
        self.df_map: dict[str, int] = {}
        self.idf_bm25: dict[str, float] = {}
        self.idf_tfidf: dict[str, float] = {}
        self.avg_dl: float = 1.0
        self.tfidf_vectors: list[dict[str, float]] = []
        self.tfidf_norms: list[float] = []
        self.vocab: set[str] = set()

        self._build_index()

    def _build_index(self) -> None:
        """Bangun Multi-Field Inverted Index, bobot IDF, vektor TF-IDF, dan skor popularitas."""
        pop_qtys = pd.to_numeric(self.corpus_df.get("pop_qty", 0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
        # Normalisasi popularitas berbasis log1p agar rentang tetap halus [0, 1]
        log_pop = np.log1p(np.maximum(pop_qtys, 0.0))
        lo, hi = float(np.min(log_pop)) if len(log_pop) else 0.0, float(np.max(log_pop)) if len(log_pop) else 1.0
        if hi > lo:
            norm_pop = (log_pop - lo) / (hi - lo)
        else:
            norm_pop = np.ones_like(log_pop) * 0.5

        weighted_lengths: list[float] = []

        for idx, row in self.corpus_df.iterrows():
            name_raw = str(row.get("menu_name", ""))
            cat_raw = str(row.get("category", ""))
            kw_raw = str(row.get("keywords", ""))
            desc_raw = str(row.get("description", ""))

            name_tokens = normalize_text(name_raw, use_synonyms=True)
            name_tokens_raw = normalize_text(name_raw, use_synonyms=False)
            cat_tokens = normalize_text(cat_raw, use_synonyms=True)
            kw_tokens = normalize_text(kw_raw, use_synonyms=True)

            field_tf: dict[str, dict[str, int]] = {"name": {}, "category": {}, "keywords": {}}
            for tok in name_tokens:
                field_tf["name"][tok] = field_tf["name"].get(tok, 0) + 1
            for tok in cat_tokens:
                field_tf["category"][tok] = field_tf["category"].get(tok, 0) + 1
            for tok in kw_tokens:
                field_tf["keywords"][tok] = field_tf["keywords"].get(tok, 0) + 1

            # Term gabungan berbobot untuk BM25F & TF-IDF
            combined_tf: dict[str, float] = {}
            all_terms = set(field_tf["name"]) | set(field_tf["category"]) | set(field_tf["keywords"])
            for term in all_terms:
                w_tf = (
                    FIELD_WEIGHTS["name"] * field_tf["name"].get(term, 0)
                    + FIELD_WEIGHTS["category"] * field_tf["category"].get(term, 0)
                    + FIELD_WEIGHTS["keywords"] * field_tf["keywords"].get(term, 0)
                )
                combined_tf[term] = w_tf
                postings = self.inverted_index.setdefault(term, {})
                postings[idx] = {
                    "name": field_tf["name"].get(term, 0),
                    "category": field_tf["category"].get(term, 0),
                    "keywords": field_tf["keywords"].get(term, 0),
                }

            w_dl = sum(combined_tf.values()) or 1.0
            weighted_lengths.append(w_dl)

            self.docs.append(
                {
                    "doc_id": idx,
                    "menu_id": str(row.get("menu_id", "")),
                    "menu_name": name_raw,
                    "menu_name_lower": name_raw.lower(),
                    "category": cat_raw,
                    "unit": str(row.get("unit", "porsi")),
                    "unit_price": int(round(float(row.get("unit_price", 0)))),
                    "description": desc_raw,
                    "pop_qty": int(round(float(row.get("pop_qty", 0)))),
                    "active_trx": int(round(float(row.get("active_trx", 0)))),
                    "active_omzet": int(round(float(row.get("active_omzet", 0)))),
                    "recent_14d_qty": int(round(float(row.get("recent_14d_qty", 0)))),
                    "popularity_rank": int(row.get("popularity_rank", idx + 1)),
                    "popularity_score": float(norm_pop[idx]),
                    "name_tokens": name_tokens,
                    "name_tokens_raw": name_tokens_raw,
                    "cat_tokens": cat_tokens,
                    "kw_tokens": kw_tokens,
                    "field_tf": field_tf,
                    "combined_tf": combined_tf,
                    "weighted_dl": w_dl,
                }
            )

        self.avg_dl = float(np.mean(weighted_lengths)) if weighted_lengths else 1.0
        self.vocab = set(self.inverted_index.keys())

        # Hitung DF & IDF (BM25+ smoothing & TF-IDF smoothed)
        for term, postings in self.inverted_index.items():
            df = len(postings)
            self.df_map[term] = df
            self.idf_bm25[term] = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            self.idf_tfidf[term] = math.log((self.n_docs + 1.0) / (df + 1.0)) + 1.0

        # Bangun vektor TF-IDF per dokumen (sublinear TF * IDF)
        for doc in self.docs:
            vec: dict[str, float] = {}
            for term, w_tf in doc["combined_tf"].items():
                vec[term] = (1.0 + math.log(w_tf)) * self.idf_tfidf.get(term, 1.0)
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.tfidf_vectors.append(vec)
            self.tfidf_norms.append(norm)

    def _expand_fuzzy_term(self, q_tok: str) -> list[tuple[str, float]]:
        """Cari term kosakata yang mirip jika token kueri mengandung typo."""
        if len(q_tok) < 4:
            return []
        max_dist = 1 if len(q_tok) <= 6 else 2
        matches: list[tuple[str, float]] = []
        for vocab_term in self.vocab:
            if abs(len(vocab_term) - len(q_tok)) > max_dist:
                continue
            dist = damerau_levenshtein_distance(q_tok, vocab_term)
            if 1 <= dist <= max_dist:
                sim = 1.0 - (dist / max(len(q_tok), len(vocab_term)))
                matches.append((vocab_term, sim))
        matches.sort(key=lambda x: x[1], reverse=True)
        return matches[:3]

    def inspect_inverted_index(self, query: str, use_synonyms: bool = True) -> pd.DataFrame:
        """Kembalikan cuplikan Inverted Index (posting list + DF + IDF) untuk term pada kueri."""
        q_tokens = normalize_text(query, use_synonyms=use_synonyms)
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for tok in q_tokens:
            if tok in seen:
                continue
            seen.add(tok)
            postings = self.inverted_index.get(tok, {})
            if postings:
                doc_names = [
                    f"{self.docs[did]['menu_name']} (N:{f['name']}, K:{f['category']}, T:{f['keywords']})"
                    for did, f in list(postings.items())[:8]
                ]
                if len(postings) > 8:
                    doc_names.append(f"... (+{len(postings) - 8} menu lain)")
                rows.append(
                    {
                        "Term (Kanonik)": tok,
                        "DF (Jml Menu)": self.df_map.get(tok, 0),
                        "IDF (BM25)": round(self.idf_bm25.get(tok, 0.0), 4),
                        "IDF (TF-IDF)": round(self.idf_tfidf.get(tok, 0.0), 4),
                        "Status": "Exact Index Hit",
                        "Posting List (N=Nama, K=Kategori, T=Tag)": "; ".join(doc_names),
                    }
                )
            else:
                # Cek prefix & fuzzy
                pref_hits = [t for t in sorted(self.vocab) if t.startswith(tok)][:4]
                fuzz_hits = [f"{t} ({s:.2f})" for t, s in self._expand_fuzzy_term(tok)]
                rows.append(
                    {
                        "Term (Kanonik)": tok,
                        "DF (Jml Menu)": 0,
                        "IDF (BM25)": 0.0,
                        "IDF (TF-IDF)": 0.0,
                        "Status": "Prefix/Fuzzy Fallback" if (pref_hits or fuzz_hits) else "OOV (Tidak ada di indeks)",
                        "Posting List (N=Nama, K=Kategori, T=Tag)": (
                            f"Prefix: {', '.join(pref_hits)}" if pref_hits
                            else (f"Fuzzy: {', '.join(fuzz_hits)}" if fuzz_hits else "-")
                        ),
                    }
                )
        return pd.DataFrame(rows)

    def search(
        self,
        query: str,
        top_k: int = 10,
        alpha: float = 0.65,
        model: str = "bm25",
        use_synonyms: bool = True,
        use_fuzzy: bool = True,
        category_filter: str | None = None,
    ) -> list[SearchResult]:
        """Jalankan pencarian berperingkat Hybrid (Text Relevance + Popularity Prior).

        Parameters
        ----------
        query : str
            Kueri teks dari pengguna. Jika kosong, mengembalikan menu terlaris (zero-query suggestion).
        top_k : int
            Maksimum jumlah hasil yang dikembalikan.
        alpha : float
            Bobot relevansi teks dalam [0.0, 1.0]. Bobot popularitas = (1 - alpha).
        model : str
            "bm25" (Okapi BM25F) atau "tfidf" (TF-IDF Cosine).
        use_synonyms : bool
            Aktifkan normalisasi sinonim/alias kueri.
        use_fuzzy : bool
            Aktifkan toleransi typo berbasis Damerau-Levenshtein.
        category_filter : str | None
            Filter kategori opsional (None atau "Semua kategori" berarti tanpa filter).
        """
        alpha = float(np.clip(alpha, 0.0, 1.0))
        beta = 1.0 - alpha

        q_clean = str(query or "").strip()
        q_lower = q_clean.lower()

        # Zero-query mode: kembalikan rekomendasi menu terpopuler
        if not q_clean:
            candidates = [
                d for d in self.docs
                if not category_filter or category_filter == "Semua kategori" or d["category"] == category_filter
            ]
            candidates.sort(key=lambda d: (-d["pop_qty"], d["menu_name"]))
            results: list[SearchResult] = []
            for rank, doc in enumerate(candidates[:top_k], start=1):
                results.append(
                    SearchResult(
                        rank=rank,
                        menu_id=doc["menu_id"],
                        menu_name=doc["menu_name"],
                        category=doc["category"],
                        unit=doc["unit"],
                        unit_price=doc["unit_price"],
                        description=doc["description"],
                        pop_qty=doc["pop_qty"],
                        active_trx=doc["active_trx"],
                        active_omzet=doc["active_omzet"],
                        recent_14d_qty=doc["recent_14d_qty"],
                        popularity_rank=doc["popularity_rank"],
                        final_score=round(doc["popularity_score"], 4),
                        text_relevance=0.0,
                        popularity_score=round(doc["popularity_score"], 4),
                        bm25_raw=0.0,
                        tfidf_cosine=0.0,
                        prefix_score=0.0,
                        fuzzy_score=0.0,
                        coverage_ratio=0.0,
                        matched_terms=[],
                        match_type="popular_default",
                        match_reason=f"Menu populer #{doc['popularity_rank']} ({doc['pop_qty']:,} porsi)".replace(",", "."),
                    )
                )
            return results

        q_tokens_raw = normalize_text(q_clean, use_synonyms=False)
        q_tokens = normalize_text(q_clean, use_synonyms=use_synonyms)
        if not q_tokens:
            return []

        # Deduplikasi token sambil menjaga urutan
        unique_q_tokens = list(dict.fromkeys(q_tokens))
        n_q = len(unique_q_tokens)

        # Vektor kueri untuk TF-IDF Cosine
        q_tf: dict[str, int] = {}
        for t in q_tokens:
            q_tf[t] = q_tf.get(t, 0) + 1
        q_vec: dict[str, float] = {
            t: (1.0 + math.log(tf)) * self.idf_tfidf.get(t, 1.0)
            for t, tf in q_tf.items()
            if t in self.inverted_index
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        # Precompute fuzzy expansion per query token jika diaktifkan
        fuzzy_map: dict[str, list[tuple[str, float]]] = {}
        if use_fuzzy:
            for tok in unique_q_tokens:
                if tok not in self.inverted_index:
                    fuzzy_map[tok] = self._expand_fuzzy_term(tok)

        raw_scored: list[dict[str, Any]] = []
        max_bm25 = 0.0
        max_tfidf = 0.0

        for doc in self.docs:
            if category_filter and category_filter != "Semua kategori" and doc["category"] != category_filter:
                continue

            doc_id = doc["doc_id"]
            bm25_score = 0.0
            tfidf_dot = 0.0
            prefix_hits = 0.0
            fuzzy_hits = 0.0
            name_exact_hits = 0
            any_token_matched = 0
            matched_terms: list[str] = []
            used_fuzzy = False
            used_synonym = q_tokens != q_tokens_raw

            name_tokens = doc["name_tokens"]
            cat_tokens = doc["cat_tokens"]
            kw_tokens = doc["kw_tokens"]
            all_doc_tokens = set(name_tokens) | set(cat_tokens) | set(kw_tokens)

            for tok in unique_q_tokens:
                matched_this_tok = False
                # 1. Exact token match (BM25F & TF-IDF)
                if tok in doc["combined_tf"]:
                    matched_this_tok = True
                    matched_terms.append(tok)
                    w_tf = doc["combined_tf"][tok]
                    idf = self.idf_bm25.get(tok, 0.0)
                    denom = w_tf + self.k1 * (1.0 - self.b + self.b * (doc["weighted_dl"] / self.avg_dl))
                    bm25_score += idf * ((w_tf * (self.k1 + 1.0)) / denom)
                    if tok in q_vec:
                        tfidf_dot += q_vec[tok] * self.tfidf_vectors[doc_id].get(tok, 0.0)
                    if tok in name_tokens:
                        name_exact_hits += 1
                        prefix_hits += 1.0
                    elif tok in cat_tokens:
                        prefix_hits += 0.65
                    else:
                        prefix_hits += 0.45

                # 2. Prefix match (penting saat user baru mengetik sebagian kata, mis. "nas", "su", "kop")
                if not matched_this_tok:
                    if any(nt.startswith(tok) for nt in name_tokens):
                        matched_this_tok = True
                        matched_terms.append(f"{tok}*")
                        pref_terms = [nt for nt in name_tokens if nt.startswith(tok)]
                        best_pt = min(pref_terms, key=len)
                        pref_ratio = len(tok) / max(len(best_pt), 1)
                        # Prefix parsial selalu di bawah exact token match (1.0)
                        prefix_hits += 0.50 + 0.25 * pref_ratio
                        w_tf = doc["combined_tf"].get(best_pt, 1.0)
                        idf = self.idf_bm25.get(best_pt, 0.5)
                        denom = w_tf + self.k1 * (1.0 - self.b + self.b * (doc["weighted_dl"] / self.avg_dl))
                        bm25_score += (0.45 + 0.20 * pref_ratio) * idf * ((w_tf * (self.k1 + 1.0)) / denom)
                    elif any(ct.startswith(tok) for ct in cat_tokens):
                        matched_this_tok = True
                        matched_terms.append(f"{tok}*")
                        prefix_hits += 0.45
                        bm25_score += 0.35
                    elif len(tok) >= 3 and any(kt.startswith(tok) for kt in kw_tokens):
                        matched_this_tok = True
                        matched_terms.append(f"{tok}*")
                        prefix_hits += 0.35
                        bm25_score += 0.25

                # 3. Fuzzy typo match (hanya bila exact & prefix tidak kena)
                if not matched_this_tok and use_fuzzy and tok in fuzzy_map:
                    for cand_term, sim in fuzzy_map[tok]:
                        if cand_term in all_doc_tokens:
                            matched_this_tok = True
                            used_fuzzy = True
                            matched_terms.append(f"{tok}~{cand_term}")
                            field_mult = 1.0 if cand_term in name_tokens else 0.7
                            fuzzy_hits += sim * field_mult
                            w_tf = doc["combined_tf"].get(cand_term, 1.0)
                            idf = self.idf_bm25.get(cand_term, 0.5)
                            denom = w_tf + self.k1 * (1.0 - self.b + self.b * (doc["weighted_dl"] / self.avg_dl))
                            bm25_score += 0.70 * sim * idf * ((w_tf * (self.k1 + 1.0)) / denom)
                            break

                if matched_this_tok:
                    any_token_matched += 1

            # Bonus sangat kecil untuk exact phrase di nama menu (membedakan "susu jahe" vs sekadar "susu")
            phrase_bonus = 0.0
            if q_lower == doc["menu_name_lower"]:
                phrase_bonus = 0.15
            elif len(q_lower) >= 3 and q_lower in doc["menu_name_lower"] and n_q >= 2:
                phrase_bonus = 0.10

            if any_token_matched == 0:
                continue

            tfidf_cos = tfidf_dot / (q_norm * self.tfidf_norms[doc_id]) if tfidf_dot > 0 else 0.0
            coverage_ratio = any_token_matched / n_q
            name_coverage = name_exact_hits / n_q
            prefix_norm = min(1.0, prefix_hits / n_q)
            fuzzy_norm = min(1.0, fuzzy_hits / n_q)

            if bm25_score > max_bm25:
                max_bm25 = bm25_score
            if tfidf_cos > max_tfidf:
                max_tfidf = tfidf_cos

            # Tentukan tipe kecocokan yang mudah dibaca manusia
            if q_lower == doc["menu_name_lower"]:
                match_type = "exact_name"
            elif used_fuzzy:
                match_type = "fuzzy_typo"
            elif name_exact_hits == n_q:
                match_type = "name_match"
            elif any(t.endswith("*") for t in matched_terms):
                match_type = "prefix_match"
            elif used_synonym and any_token_matched > 0:
                match_type = "synonym_match"
            else:
                match_type = "semantic_tag"

            raw_scored.append(
                {
                    "doc": doc,
                    "bm25_raw": bm25_score,
                    "tfidf_cosine": tfidf_cos,
                    "prefix_score": prefix_norm,
                    "fuzzy_score": fuzzy_norm,
                    "coverage_ratio": coverage_ratio,
                    "name_coverage": name_coverage,
                    "phrase_bonus": phrase_bonus,
                    "matched_terms": matched_terms,
                    "match_type": match_type,
                }
            )

        if not raw_scored:
            return []

        results = []
        for item in raw_scored:
            doc = item["doc"]
            bm25_norm = (item["bm25_raw"] / max_bm25) if max_bm25 > 0 else 0.0
            tfidf_norm = (item["tfidf_cosine"] / max_tfidf) if max_tfidf > 0 else 0.0

            ir_model_norm = tfidf_norm if model == "tfidf" else bm25_norm

            # Relevansi teks gabungan:
            # - 45% skor model IR (BM25F atau TF-IDF Cosine ternormalisasi)
            # - 30% kecocokan token di nama/prefix/fuzzy (menjaga kesetaraan kandidat nama yang sama-sama exact)
            # - 25% coverage ratio (kueri multi-kata yang cocok semua token menang atas yang cocok sebagian)
            # + bonus exact phrase (untuk kueri spesifik seperti "susu jahe" / "mi goreng")
            signal_match = max(item["prefix_score"], item["fuzzy_score"] * 0.85)
            cov = item["coverage_ratio"]
            text_rel = (
                0.45 * ir_model_norm
                + 0.30 * signal_match
                + 0.25 * cov
                + item["phrase_bonus"]
            )
            # Penalti proporsional jika tidak semua kata pada kueri multi-kata terpenuhi
            if n_q > 1 and cov < 1.0:
                text_rel *= (0.55 + 0.45 * cov)
            text_rel = float(np.clip(text_rel, 0.0, 1.0))

            pop_score = float(doc["popularity_score"])
            # Popularitas hanya berpengaruh penuh saat seluruh term kueri cocok (coverage-gated prior)
            effective_pop = pop_score * (cov ** 1.5)
            final_score = alpha * text_rel + beta * effective_pop

            # Alasan ringkas untuk ditampilkan di saran pencarian (UI)
            label_match = {
                "exact_name": "Cocok persis nama menu",
                "name_match": "Cocok nama menu",
                "prefix_match": "Cocok awalan kata",
                "synonym_match": "Cocok sinonim/kategori",
                "fuzzy_typo": "Koreksi typo otomatis",
                "semantic_tag": "Cocok kategori/atribut",
            }.get(item["match_type"], "Relevan")
            qty_txt = f"{doc['pop_qty']:,}".replace(",", ".")
            reason = f"{label_match} · Terjual {qty_txt} {doc['unit']} (#{doc['popularity_rank']} terlaris)"

            results.append(
                SearchResult(
                    rank=0,
                    menu_id=doc["menu_id"],
                    menu_name=doc["menu_name"],
                    category=doc["category"],
                    unit=doc["unit"],
                    unit_price=doc["unit_price"],
                    description=doc["description"],
                    pop_qty=doc["pop_qty"],
                    active_trx=doc["active_trx"],
                    active_omzet=doc["active_omzet"],
                    recent_14d_qty=doc["recent_14d_qty"],
                    popularity_rank=doc["popularity_rank"],
                    final_score=round(final_score, 4),
                    text_relevance=round(text_rel, 4),
                    popularity_score=round(pop_score, 4),
                    bm25_raw=round(item["bm25_raw"], 4),
                    tfidf_cosine=round(item["tfidf_cosine"], 4),
                    prefix_score=round(item["prefix_score"], 4),
                    fuzzy_score=round(item["fuzzy_score"], 4),
                    coverage_ratio=round(item["coverage_ratio"], 4),
                    matched_terms=item["matched_terms"],
                    match_type=item["match_type"],
                    match_reason=reason,
                )
            )

        # Urutkan berdasarkan final_score tertinggi, lalu popularitas, lalu abjad
        results.sort(key=lambda r: (-r.final_score, -r.pop_qty, r.menu_name))
        final_list = results[:top_k]
        for idx, res in enumerate(final_list, start=1):
            res.rank = idx
        return final_list

    def suggest(
        self,
        prefix: str,
        top_k: int = 5,
        alpha: float = 0.65,
        model: str = "bm25",
        use_synonyms: bool = True,
        use_fuzzy: bool = True,
        category_filter: str | None = None,
    ) -> list[SearchResult]:
        """Kembalikan Top-K Query Auto-Completion / Ranked Search Suggestions."""
        return self.search(
            query=prefix,
            top_k=top_k,
            alpha=alpha,
            model=model,
            use_synonyms=use_synonyms,
            use_fuzzy=use_fuzzy,
            category_filter=category_filter,
        )

    def search_baseline_substring(
        self,
        query: str,
        top_k: int = 10,
        category_filter: str | None = None,
    ) -> list[SearchResult]:
        """Baseline pencarian sederhana (substring nama menu + urut abjad A-Z, tanpa ranking IR)."""
        q_lower = str(query or "").strip().lower()
        if not q_lower:
            cands = [
                d for d in self.docs
                if not category_filter or category_filter == "Semua kategori" or d["category"] == category_filter
            ]
        else:
            cands = [
                d for d in self.docs
                if (not category_filter or category_filter == "Semua kategori" or d["category"] == category_filter)
                and (q_lower in d["menu_name_lower"] or q_lower in d["category"].lower())
            ]
        cands.sort(key=lambda d: d["menu_name_lower"])
        out: list[SearchResult] = []
        for idx, doc in enumerate(cands[:top_k], start=1):
            out.append(
                SearchResult(
                    rank=idx,
                    menu_id=doc["menu_id"],
                    menu_name=doc["menu_name"],
                    category=doc["category"],
                    unit=doc["unit"],
                    unit_price=doc["unit_price"],
                    description=doc["description"],
                    pop_qty=doc["pop_qty"],
                    active_trx=doc["active_trx"],
                    active_omzet=doc["active_omzet"],
                    recent_14d_qty=doc["recent_14d_qty"],
                    popularity_rank=doc["popularity_rank"],
                    final_score=1.0,
                    text_relevance=1.0,
                    popularity_score=round(doc["popularity_score"], 4),
                    bm25_raw=0.0,
                    tfidf_cosine=0.0,
                    prefix_score=1.0,
                    fuzzy_score=0.0,
                    coverage_ratio=1.0,
                    matched_terms=[q_lower] if q_lower else [],
                    match_type="baseline_substring",
                    match_reason="Cocok substring (urutan abjad A-Z)",
                )
            )
        return out
