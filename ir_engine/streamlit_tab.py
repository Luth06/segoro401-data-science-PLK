"""Komponen antarmuka Streamlit untuk Tab Information Retrieval (Pencarian & Ranking Menu).

Menyediakan:
1. Search Box + Live Ranked Search Suggestions (Query Auto-Completion)
2. Kontrol Eksperimen IR (BM25F vs TF-IDF, slider alpha/beta, sinonim, fuzzy, sumber popularitas)
3. Perbandingan Side-by-Side (Baseline Substring A-Z vs Hybrid IR Ranking)
4. Explainable Ranking (Grafik kontribusi skor, tabel breakdown, & inspeksi Inverted Index)
5. Panel Evaluasi Kuantitatif IR (Precision@5, Recall@5, MRR, NDCG@5 pada 18 kueri uji)
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from .evaluator import DEFAULT_BENCHMARK_QUERIES, evaluate_ir_systems
from .menu_metadata import build_enriched_menu_corpus
from .search_engine import MenuSearchEngine, SearchResult

WARNA_AKSEN = "#E65100"
WARNA_BIRU = "#1E88E5"
WARNA_HIJAU = "#2E7D32"
WARNA_NETRAL = "#B0BEC5"
WARNA_GRID = "rgba(120,144,156,0.18)"

CONTOH_KUERI = [
    ("susu", "susu"),
    ("mi", "mi"),
    ("aneka", "aneka"),
    ("kopi", "kopi"),
    ("kopi susu", "kopi susu"),
    ("makanan", "makanan"),
    ("nasi", "nasi"),
    ("mi goreng", "mi goreng"),
    ("neskafe (typo)", "neskafe"),
    ("hemafiton (typo)", "hemafiton"),
]


def _fmt_bulat(val: float) -> str:
    return f"{int(round(val)):,}".replace(",", ".")


def _fmt_rp(val: float) -> str:
    return "Rp" + _fmt_bulat(val)


def _fmt_desimal(val: float, digit: int = 2) -> str:
    teks = f"{val:,.{digit}f}"
    return teks.replace(",", "X").replace(".", ",").replace("X", ".")


def _badge_match_html(match_type: str) -> str:
    mapping = {
        "exact_name": ("#E8F5E9", "#1B5E20", "Exact Nama"),
        "name_match": ("#E3F2FD", "#0D47A1", "Cocok Nama"),
        "prefix_match": ("#FFF3E0", "#E65100", "Prefix / Autocomplete"),
        "synonym_match": ("#F3E5F5", "#4A148C", "Sinonim"),
        "fuzzy_typo": ("#FCE4EC", "#880E4F", "Koreksi Typo"),
        "semantic_tag": ("#ECEFF1", "#37474F", "Kategori / Tag"),
        "popular_default": ("#FFF8E1", "#F57F17", "Populer Teratas"),
    }
    bg, fg, label = mapping.get(match_type, ("#ECEFF1", "#37474F", match_type))
    return (
        f"<span style='background:{bg};color:{fg};padding:2px 8px;border-radius:999px;"
        f"font-size:11px;font-weight:600;white-space:nowrap;'>{label}</span>"
    )


def _render_suggestion_card(res: SearchResult, is_top1: bool = False) -> str:
    border = f"2px solid {WARNA_AKSEN}" if is_top1 else "1px solid #CFD8DC"
    bg = "#FFF8F3" if is_top1 else "#FFFFFF"
    rank_bg = WARNA_AKSEN if is_top1 else "#546E7A"
    star = "★ " if is_top1 else ""
    return (
        f"<div style='border:{border};background:{bg};border-radius:10px;padding:10px 14px;margin-bottom:8px;'>"
        f"  <div style='display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;'>"
        f"    <div style='display:flex;align-items:center;gap:8px;flex-wrap:wrap;'>"
        f"      <span style='background:{rank_bg};color:#fff;font-weight:700;font-size:12px;"
        f"      padding:2px 8px;border-radius:6px;'>#{res.rank}</span>"
        f"      <span style='font-weight:700;font-size:15px;color:#263238;'>{star}{res.menu_name}</span>"
        f"      <span style='font-size:12px;color:#607D8B;'>({res.category})</span>"
        f"      {_badge_match_html(res.match_type)}"
        f"    </div>"
        f"    <div style='font-weight:700;font-size:13px;color:#263238;'>"
        f"      {_fmt_rp(res.unit_price)} · Skor: {_fmt_desimal(res.final_score, 3)}"
        f"    </div>"
        f"  </div>"
        f"  <div style='margin-top:4px;font-size:12px;color:#455A64;'>"
        f"    {res.match_reason} · {res.description}"
        f"  </div>"
        f"</div>"
    )


def render_ir_tab(
    df_menu: pd.DataFrame,
    df_trx_filtered: pd.DataFrame,
    df_daily_all: pd.DataFrame,
    selected_cat: str = "Semua kategori",
) -> None:
    """Render tab lengkap Information Retrieval: Pencarian, Ranked Suggestion, & Evaluasi."""
    st.subheader("Pencarian Menu & Sistem Ranking (Information Retrieval)")
    st.caption(
        "Menerapkan **Ranked Retrieval** dan **Ranked Query Suggestion**: setiap kueri dicocokkan "
        "melalui *Multi-Field Inverted Index* (**BM25F / TF-IDF + Prefix + Toleransi Typo**) lalu "
        "diperingkatkan dengan sinyal popularitas pembelian sehingga menu yang paling sering dibeli "
        "muncul di urutan pertama."
    )

    # Inisialisasi session state untuk kueri & menu terpilih
    if "ir_query_input" not in st.session_state:
        st.session_state["ir_query_input"] = "susu"
    if "ir_selected_menu_id" not in st.session_state:
        st.session_state["ir_selected_menu_id"] = None

    # ------------------------------------------------------------------
    # 1. PANEL KONFIGURASI EKSPERIMEN IR (Bisa digeser saat demo ke dospem)
    # ------------------------------------------------------------------
    with st.expander("Pengaturan Model & Bobot Ranking IR (untuk Eksperimen / Demo)", expanded=True):
        c1, c2, c3, c4 = st.columns([1.3, 1.5, 1.4, 1.1])
        with c1:
            ir_model_label = st.selectbox(
                "Model Relevansi Teks",
                options=["Okapi BM25F (Recommended)", "TF-IDF Cosine"],
                index=0,
                key="ir_model_select",
                help="BM25F memberi bobot berbeda per field (Nama=3,0; Kategori=1,4; Kata kunci=1,0).",
            )
            ir_model = "tfidf" if "TF-IDF" in ir_model_label else "bm25"
        with c2:
            alpha = st.slider(
                "Bobot Relevansi Teks (α) vs Popularitas (1 - α)",
                min_value=0.0,
                max_value=1.0,
                value=0.65,
                step=0.05,
                key="ir_alpha_slider",
                help="α = 1,00 berarti murni relevansi teks; α = 0,65 menyeimbangkan relevansi (65%) + popularitas (35%).",
            )
            beta = round(1.0 - alpha, 2)
            st.caption(f"Komposisi skor: **Relevansi {int(round(alpha * 100))}%** · **Popularitas {int(round(beta * 100))}%**")
        with c3:
            pop_mode_label = st.selectbox(
                "Sumber Sinyal Popularitas",
                options=[
                    "Keseluruhan 181 Hari (Master)",
                    "Sesuai Filter Tanggal Aktif",
                    "Tren 14 Hari Terakhir",
                ],
                index=0,
                key="ir_pop_mode",
            )
            pop_mode = {
                "Keseluruhan 181 Hari (Master)": "all_time",
                "Sesuai Filter Tanggal Aktif": "active_filter",
                "Tren 14 Hari Terakhir": "recent_14d",
            }[pop_mode_label]
        with c4:
            use_synonyms = st.checkbox("Sinonim & Normalisasi", value=True, key="ir_use_syn")
            use_fuzzy = st.checkbox("Toleransi Typo (Fuzzy)", value=True, key="ir_use_fuzzy")

    # Bangun korpus terenkripsi metadata + mesin IR
    corpus_df = build_enriched_menu_corpus(
        df_menu=df_menu,
        df_trx=df_trx_filtered,
        df_daily=df_daily_all,
        popularity_mode=pop_mode,
    )
    engine = MenuSearchEngine(corpus_df)

    # ------------------------------------------------------------------
    # 2. SEARCH BOX + CONTOH KUERI CEPAT + LIVE RANKED SUGGESTION
    # ------------------------------------------------------------------
    st.markdown("#### Cari Menu (Autocomplete & Ranked Suggestion)")
    st.caption("Klik salah satu contoh kueri di bawah atau ketik kata kunci sendiri:")

    # Bagi tombol contoh kueri ke 2 baris (6 kolom) agar teks tidak terpotong di layar laptop
    all_chips = list(CONTOH_KUERI) + [("Kosongkan", "")]
    for row_start in range(0, len(all_chips), 6):
        row_items = all_chips[row_start : row_start + 6]
        chip_cols = st.columns(6)
        for j, (lbl, q_val) in enumerate(row_items):
            idx_global = row_start + j
            with chip_cols[j]:
                if st.button(lbl, key=f"ir_chip_{idx_global}", width="stretch"):
                    st.session_state["ir_query_input"] = q_val
                    st.session_state["ir_selected_menu_id"] = None
                    st.rerun()

    col_q, col_cat, col_k = st.columns([3.0, 1.3, 0.9])
    with col_q:
        query_text = st.text_input(
            "Kata kunci pencarian menu",
            key="ir_query_input",
            placeholder="Misal: susu, mi, kopi, aneka, nasi, cokelat, atau typo seperti neskafe...",
            label_visibility="collapsed",
        )
    with col_cat:
        cat_opts = ["Semua kategori"] + sorted(df_menu["category"].dropna().unique().tolist())
        default_cat_idx = cat_opts.index(selected_cat) if selected_cat in cat_opts else 0
        ir_cat = st.selectbox(
            "Filter kategori IR",
            options=cat_opts,
            index=default_cat_idx,
            label_visibility="collapsed",
            key="ir_cat_filter",
        )
    with col_k:
        top_k = st.selectbox(
            "Jumlah hasil",
            options=[5, 8, 10, 15],
            index=1,
            format_func=lambda v: f"Top-{v}",
            label_visibility="collapsed",
            key="ir_top_k",
        )

    cat_arg = None if ir_cat == "Semua kategori" else ir_cat
    suggestions = engine.suggest(
        prefix=query_text,
        top_k=5,
        alpha=alpha,
        model=ir_model,
        use_synonyms=use_synonyms,
        use_fuzzy=use_fuzzy,
        category_filter=cat_arg,
    )
    results = engine.search(
        query=query_text,
        top_k=top_k,
        alpha=alpha,
        model=ir_model,
        use_synonyms=use_synonyms,
        use_fuzzy=use_fuzzy,
        category_filter=cat_arg,
    )
    baseline_results = engine.search_baseline_substring(
        query=query_text,
        top_k=top_k,
        category_filter=cat_arg,
    )

    # Panel Live Ranked Suggestions (Top-5 Autocomplete)
    if not query_text.strip():
        st.info(
            "**Zero-Query Suggestions:** Karena kolom pencarian masih kosong, sistem otomatis "
            "menyarankan **5 menu paling sering dibeli** sebagai rekomendasi cepat."
        )
    elif not suggestions:
        st.warning(
            f"Tidak ditemukan menu untuk kueri **`{query_text}`**. Coba aktifkan opsi "
            "**Sinonim & Normalisasi** atau **Toleransi Typo (Fuzzy)**, atau gunakan kata kunci lain."
        )

    if suggestions:
        sugg_title = (
            "Saran Pencarian Teratas (Zero-Query · Paling Laris)"
            if not query_text.strip()
            else f"Saran Pencarian Teratas untuk `{query_text}` (Top-{len(suggestions)} Berperingkat)"
        )
        with st.container(border=True):
            st.markdown(f"**{sugg_title}**")
            st.caption("Klik salah satu saran di bawah untuk melihat detail menu & tren penjualan 30 hari terakhir:")
            for idx, s_item in enumerate(suggestions):
                star_txt = "★ " if idx == 0 else ""
                btn_label = (
                    f"#{s_item.rank} {star_txt}{s_item.menu_name}  ·  {s_item.category}  ·  "
                    f"{_fmt_bulat(s_item.pop_qty)} {s_item.unit} terjual  ·  "
                    f"{_fmt_rp(s_item.unit_price)}  (Skor {_fmt_desimal(s_item.final_score, 3)})"
                )
                if st.button(
                    btn_label,
                    key=f"ir_sugg_btn_{s_item.menu_id}_{idx}",
                    width="stretch",
                    type="primary" if idx == 0 else "secondary",
                ):
                    st.session_state["ir_selected_menu_id"] = s_item.menu_id

        # Tampilkan kartu detail bila pengguna mengklik salah satu saran
        sel_mid = st.session_state.get("ir_selected_menu_id")
        if sel_mid:
            matched_sel = [r for r in results if r.menu_id == sel_mid]
            if matched_sel:
                item = matched_sel[0]
                with st.container(border=True):
                    d1, d2 = st.columns([1.4, 1.6])
                    with d1:
                        st.markdown(f"#### {item.menu_name} (`{item.menu_id}`)")
                        st.write(item.description)
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Harga", _fmt_rp(item.unit_price))
                        m2.metric("Terjual", f"{_fmt_bulat(item.pop_qty)} {item.unit}")
                        m3.metric("Peringkat Laris", f"#{item.popularity_rank} / {len(df_menu)}")
                        st.caption(
                            f"Omzet periode aktif: **{_fmt_rp(item.active_omzet)}** · "
                            f"Tren 14 hari: **{_fmt_bulat(item.recent_14d_qty)} {item.unit}** · "
                            f"Skor Akhir IR: **{_fmt_desimal(item.final_score, 4)}**"
                        )
                    with d2:
                        df_item_daily = df_daily_all[df_daily_all["menu_id"] == item.menu_id].copy()
                        if not df_item_daily.empty and "qty_sold" in df_item_daily.columns:
                            date_col = "date_dt" if "date_dt" in df_item_daily.columns else "date"
                            df_item_daily = df_item_daily.sort_values(date_col).tail(30)
                            fig_mini = px.area(
                                df_item_daily,
                                x=date_col,
                                y="qty_sold",
                                title=f"Tren Penjualan 30 Hari Terakhir — {item.menu_name}",
                                labels={date_col: "Tanggal", "qty_sold": "Porsi"},
                            )
                            fig_mini.update_traces(line_color=WARNA_AKSEN, fillcolor="rgba(230,81,0,0.14)")
                            fig_mini.update_layout(
                                template="plotly_white",
                                height=220,
                                margin=dict(l=10, r=10, t=38, b=10),
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)",
                            )
                            st.plotly_chart(fig_mini, width="stretch")

    st.divider()

    # ------------------------------------------------------------------
    # 3. PERBANDINGAN SIDE-BY-SIDE: BASELINE VS HYBRID IR RANKING
    # ------------------------------------------------------------------
    if query_text.strip():
        st.markdown(f"#### Perbandingan Hasil: Pencarian Biasa vs Hybrid IR Ranking (`{query_text}`)")
        col_base, col_hyb = st.columns(2)

        with col_base:
            st.markdown("##### Pencarian Biasa (Substring · Urut Abjad A–Z)")
            st.caption("Hanya mencocokkan potongan teks persis, tanpa sinonim, typo, maupun ranking popularitas.")
            if not baseline_results:
                st.warning("Tidak ada hasil (0 ditemukan).")
            else:
                for b_item in baseline_results[:5]:
                    st.markdown(
                        f"<div style='border:1px solid #CFD8DC;background:#FAFAFA;border-radius:10px;"
                        f"padding:10px 14px;margin-bottom:8px;'>"
                        f"  <div style='display:flex;justify-content:space-between;align-items:center;'>"
                        f"    <div><strong>#{b_item.rank} {b_item.menu_name}</strong> "
                        f"    <span style='font-size:12px;color:#607D8B;'>({b_item.category})</span></div>"
                        f"    <div style='font-size:12px;color:#455A64;'>{_fmt_bulat(b_item.pop_qty)} {b_item.unit}</div>"
                        f"  </div>"
                        f"  <div style='font-size:12px;color:#78909C;margin-top:3px;'>"
                        f"    Urutan abjad · Peringkat laris global #{b_item.popularity_rank}"
                        f"  </div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

        with col_hyb:
            st.markdown(f"##### Hybrid IR Ranking ({ir_model.upper()} + Popularitas)")
            st.caption(
                f"Menggabungkan relevansi teks ({int(round(alpha * 100))}%) dan popularitas pembelian "
                f"({int(round(beta * 100))}%) dengan *coverage gating*."
            )
            if not results:
                st.warning("Tidak ada hasil.")
            else:
                for h_item in results[:5]:
                    st.markdown(
                        _render_suggestion_card(h_item, is_top1=(h_item.rank == 1)),
                        unsafe_allow_html=True,
                    )

        # ------------------------------------------------------------------
        # 4. EXPLAINABLE RANKING: GRAFIK KONTRIBUSI SKOR & INVERTED INDEX
        # ------------------------------------------------------------------
        if results:
            st.markdown("#### Transparansi Skor Ranking (Explainable IR)")
            res_df = pd.DataFrame([r.to_dict() for r in results])
            res_df["contrib_rel"] = (alpha * res_df["text_relevance"]).round(4)
            res_df["contrib_pop"] = (
                beta * res_df["popularity_score"] * (res_df["coverage_ratio"] ** 1.5)
            ).round(4)

            fig_stack = go.Figure()
            plot_df = res_df.iloc[::-1]  # agar #1 berada di paling atas
            fig_stack.add_trace(
                go.Bar(
                    y=plot_df["menu_name"],
                    x=plot_df["contrib_rel"],
                    name=f"Kontribusi Relevansi Teks (α={alpha:.2f})",
                    orientation="h",
                    marker_color=WARNA_BIRU,
                    text=plot_df["contrib_rel"].map(lambda v: f"{v:.2f}" if v >= 0.05 else ""),
                    textposition="inside",
                )
            )
            fig_stack.add_trace(
                go.Bar(
                    y=plot_df["menu_name"],
                    x=plot_df["contrib_pop"],
                    name=f"Kontribusi Popularitas Pembelian (β={beta:.2f})",
                    orientation="h",
                    marker_color=WARNA_AKSEN,
                    text=plot_df["contrib_pop"].map(lambda v: f"{v:.2f}" if v >= 0.05 else ""),
                    textposition="inside",
                )
            )
            fig_stack.update_layout(
                barmode="stack",
                template="plotly_white",
                title=f"Komposisi Skor Akhir untuk Kueri \"{query_text}\" (Total = Relevansi + Popularitas)",
                xaxis_title="Skor Akhir (0,00 – 1,00)",
                yaxis_title="",
                height=max(260, 42 * len(plot_df) + 90),
                margin=dict(l=16, r=30, t=72, b=16),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            fig_stack.update_xaxes(range=[0, 1.05], showgrid=True, gridcolor=WARNA_GRID)
            st.plotly_chart(fig_stack, width="stretch")

            with st.expander("Tabel Rincian Skor IR per Menu & Inspeksi Inverted Index", expanded=False):
                tabel_tampil = res_df[
                    [
                        "rank", "menu_id", "menu_name", "category", "match_type",
                        "matched_terms", "bm25_raw", "tfidf_cosine", "text_relevance",
                        "pop_qty", "popularity_score", "final_score",
                    ]
                ].rename(
                    columns={
                        "rank": "Rank",
                        "menu_id": "Kode",
                        "menu_name": "Nama Menu",
                        "category": "Kategori",
                        "match_type": "Tipe Cocok",
                        "matched_terms": "Term Cocok",
                        "bm25_raw": "BM25F",
                        "tfidf_cosine": "TF-IDF Cos",
                        "text_relevance": "Relevansi (0-1)",
                        "pop_qty": "Terjual",
                        "popularity_score": "Popularitas (0-1)",
                        "final_score": "Skor Akhir",
                    }
                )
                st.dataframe(tabel_tampil, width="stretch", hide_index=True)

                st.markdown("**Cuplikan Multi-Field Inverted Index & Bobot IDF untuk Kueri Ini:**")
                idx_df = engine.inspect_inverted_index(query_text, use_synonyms=use_synonyms)
                if not idx_df.empty:
                    st.dataframe(idx_df, width="stretch", hide_index=True)
                st.caption(
                    f"Statistik korpus: **{engine.n_docs} dokumen menu** · "
                    f"**{len(engine.vocab)} term unik** di Inverted Index · "
                    f"Rata-rata panjang dokumen berbobot (`avg_dl`) = **{_fmt_desimal(engine.avg_dl, 2)}**."
                )

    st.divider()

    # ------------------------------------------------------------------
    # 5. PANEL EVALUASI KUANTITATIF INFORMATION RETRIEVAL (18 KUERI UJI)
    # ------------------------------------------------------------------
    st.markdown("#### Evaluasi Kuantitatif Sistem Information Retrieval (18 Kueri Uji)")
    st.caption(
        "Mengukur kualitas ranking secara objektif memakai metrik standar Information Retrieval "
        "(**Precision@5**, **Recall@5**, **MRR**, **NDCG@5**, dan **Zero-Result Rate**) pada "
        f"{len(DEFAULT_BENCHMARK_QUERIES)} kueri uji (ranking popularitas, semantik, presisi multi-kata, "
        "sinonim, dan typo)."
    )

    # Evaluasi selalu memakai master popularity (all_time) agar sejalan dengan qrels benchmark 181 hari
    eval_corpus = build_enriched_menu_corpus(
        df_menu=df_menu,
        df_trx=None,
        df_daily=df_daily_all,
        popularity_mode="all_time",
    )
    eval_engine = MenuSearchEngine(eval_corpus)
    eval_alpha = alpha if 0.05 <= alpha <= 0.95 else 0.65
    summary_df, detail_df = evaluate_ir_systems(eval_engine, k=5, alpha=eval_alpha)

    row_base = summary_df[summary_df["method_key"] == "baseline_substring"].iloc[0]
    row_hyb = summary_df[summary_df["method_key"] == "hybrid_bm25"].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "NDCG@5 (Kualitas Ranking)",
        f"{row_hyb['NDCG@5']:.4f}",
        delta=f"+{(row_hyb['NDCG@5'] - row_base['NDCG@5']):.4f} vs Baseline",
    )
    k2.metric(
        "MRR (Ketepatan Rank #1)",
        f"{row_hyb['MRR']:.4f}",
        delta=f"+{(row_hyb['MRR'] - row_base['MRR']):.4f} vs Baseline",
    )
    k3.metric(
        "Precision@5",
        f"{row_hyb['Precision@5']:.4f}",
        delta=f"+{(row_hyb['Precision@5'] - row_base['Precision@5']):.4f} vs Baseline",
    )
    k4.metric(
        "Zero-Result Rate",
        f"{row_hyb['Zero-Result (%)']:.1f}%",
        delta=f"{(row_hyb['Zero-Result (%)'] - row_base['Zero-Result (%)']):.1f}% vs Baseline",
        delta_color="inverse",
    )

    # Grafik perbandingan 4 sistem IR
    melt_df = summary_df.melt(
        id_vars=["Sistem", "method_key"],
        value_vars=["Precision@5", "Recall@5", "MRR", "NDCG@5"],
        var_name="Metrik",
        value_name="Skor",
    )
    fig_eval = px.bar(
        melt_df,
        x="Metrik",
        y="Skor",
        color="Sistem",
        barmode="group",
        text=melt_df["Skor"].map(lambda v: f"{v:.2f}"),
        title=f"Perbandingan 4 Metode Pencarian pada 18 Kueri Uji (α = {eval_alpha:.2f})",
        color_discrete_sequence=[WARNA_NETRAL, "#78909C", WARNA_BIRU, WARNA_AKSEN],
    )
    fig_eval.update_traces(textposition="outside", textfont_size=11)
    fig_eval.update_layout(
        template="plotly_white",
        yaxis=dict(range=[0, 1.12], showgrid=True, gridcolor=WARNA_GRID, title="Skor (0 – 1)"),
        xaxis_title="",
        height=390,
        margin=dict(l=16, r=16, t=80, b=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, title=""),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_eval, width="stretch")

    with st.expander("Lihat Tabel Ringkasan & Rincian Evaluasi 18 Kueri Uji", expanded=False):
        st.markdown("**Ringkasan Macro-Average 4 Sistem:**")
        st.dataframe(summary_df.drop(columns=["method_key"]), width="stretch", hide_index=True)

        st.markdown("**Perbandingan Top-1 Hasil per Kueri (Baseline vs BM25F Murni vs Hybrid BM25F + Popularitas):**")
        tipe_opts = ["Semua tipe uji"] + sorted(detail_df["Tipe Uji"].unique().tolist())
        sel_tipe = st.selectbox("Filter tipe kueri uji", options=tipe_opts, key="ir_eval_filter")
        det_sub = detail_df if sel_tipe == "Semua tipe uji" else detail_df[detail_df["Tipe Uji"] == sel_tipe]
        piv_top1 = det_sub.pivot(
            index=["Kueri", "Tipe Uji"], columns="method_key", values="Top-1 Hasil"
        ).reset_index()
        piv_top1 = piv_top1.rename(
            columns={
                "baseline_substring": "Baseline (Substring A-Z)",
                "bm25_only": "BM25F Murni (Tanpa Pop.)",
                "hybrid_tfidf": "Hybrid TF-IDF + Pop.",
                "hybrid_bm25": "Hybrid BM25F + Pop. (Usulan)",
            }
        )
        st.dataframe(piv_top1, width="stretch", hide_index=True)
