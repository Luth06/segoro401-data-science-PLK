"""Komponen antarmuka Streamlit untuk Tab Pencarian & Ranking Menu (Information Retrieval)."""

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
    ("neskafe", "neskafe"),
    ("hemafiton", "hemafiton"),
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
        "exact_name": ("#E8F5E9", "#1B5E20", "Nama persis"),
        "name_match": ("#E3F2FD", "#0D47A1", "Cocok nama"),
        "prefix_match": ("#FFF3E0", "#E65100", "Awalan kata"),
        "synonym_match": ("#F3E5F5", "#4A148C", "Sinonim"),
        "fuzzy_typo": ("#FCE4EC", "#880E4F", "Koreksi ejaan"),
        "semantic_tag": ("#ECEFF1", "#37474F", "Kategori"),
        "popular_default": ("#FFF8E1", "#F57F17", "Populer"),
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
    return (
        f"<div style='border:{border};background:{bg};border-radius:10px;padding:10px 14px;margin-bottom:8px;'>"
        f"  <div style='display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;'>"
        f"    <div style='display:flex;align-items:center;gap:8px;flex-wrap:wrap;'>"
        f"      <span style='background:{rank_bg};color:#fff;font-weight:700;font-size:12px;"
        f"      padding:2px 8px;border-radius:6px;'>#{res.rank}</span>"
        f"      <span style='font-weight:700;font-size:15px;color:#263238;'>{res.menu_name}</span>"
        f"      <span style='font-size:12px;color:#607D8B;'>({res.category})</span>"
        f"      {_badge_match_html(res.match_type)}"
        f"    </div>"
        f"    <div style='font-weight:700;font-size:13px;color:#263238;'>"
        f"      {_fmt_rp(res.unit_price)} | Skor {_fmt_desimal(res.final_score, 3)}"
        f"    </div>"
        f"  </div>"
        f"  <div style='margin-top:4px;font-size:12px;color:#455A64;'>"
        f"    {res.description} | {res.match_reason}"
        f"  </div>"
        f"</div>"
    )


def _pilih_kueri_cepat(query_val: str) -> None:
    """Callback tombol pencarian cepat agar ir_query_input diubah sebelum widget dibuat."""
    st.session_state["ir_query_input"] = query_val
    st.session_state["ir_selected_menu_id"] = None


def render_ir_tab(
    df_menu: pd.DataFrame,
    df_trx_filtered: pd.DataFrame,
    df_daily_all: pd.DataFrame,
    selected_cat: str = "Semua kategori",
) -> None:
    """Render tab pencarian menu, saran berperingkat, dan evaluasi IR."""
    st.subheader("Pencarian Menu & Ranking")
    st.caption(
        "Pencarian menu memakai indeks kata (BM25F / TF-IDF) yang digabung dengan jumlah penjualan, "
        "sehingga menu yang lebih sering dibeli muncul di urutan atas."
    )

    if "ir_query_input" not in st.session_state:
        st.session_state["ir_query_input"] = "susu"
    if "ir_selected_menu_id" not in st.session_state:
        st.session_state["ir_selected_menu_id"] = None

    # Pengaturan ranking ditaruh dalam expander tertutup secara default agar tampilan utama bersih
    with st.expander("Pengaturan Ranking (Model & Bobot)", expanded=False):
        c1, c2, c3, c4 = st.columns([1.2, 1.6, 1.4, 1.1])
        with c1:
            ir_model_label = st.selectbox(
                "Model Pembobotan Teks",
                options=["BM25F", "TF-IDF Cosine"],
                index=0,
                key="ir_model_select",
                help="BM25F memberi bobot lebih besar untuk kecocokan di nama menu dibanding kategori atau kata kunci.",
            )
            ir_model = "tfidf" if "TF-IDF" in ir_model_label else "bm25"
        with c2:
            alpha = st.slider(
                "Bobot Relevansi Teks (alpha)",
                min_value=0.0,
                max_value=1.0,
                value=0.65,
                step=0.05,
                key="ir_alpha_slider",
                help="alpha = 1,00 berarti hanya pakai kecocokan teks; sisanya (1 - alpha) untuk popularitas penjualan.",
            )
            beta = round(1.0 - alpha, 2)
            st.caption(
                f"Relevansi teks {int(round(alpha * 100))}% dan popularitas {int(round(beta * 100))}%"
            )
        with c3:
            pop_mode_label = st.selectbox(
                "Data Popularitas",
                options=[
                    "Semua data (181 hari)",
                    "Sesuai filter tanggal",
                    "14 hari terakhir",
                ],
                index=0,
                key="ir_pop_mode",
            )
            pop_mode = {
                "Semua data (181 hari)": "all_time",
                "Sesuai filter tanggal": "active_filter",
                "14 hari terakhir": "recent_14d",
            }[pop_mode_label]
        with c4:
            use_synonyms = st.checkbox("Normalisasi sinonim", value=True, key="ir_use_syn")
            use_fuzzy = st.checkbox("Toleransi salah ketik", value=True, key="ir_use_fuzzy")

    corpus_df = build_enriched_menu_corpus(
        df_menu=df_menu,
        df_trx=df_trx_filtered,
        df_daily=df_daily_all,
        popularity_mode=pop_mode,
    )
    engine = MenuSearchEngine(corpus_df)

    # ------------------------------------------------------------------
    # 1. KOLOM PENCARIAN & SARAN TERATAS
    # ------------------------------------------------------------------
    col_q, col_cat, col_k = st.columns([3.0, 1.3, 0.9])
    with col_q:
        query_text = st.text_input(
            "Cari menu",
            key="ir_query_input",
            placeholder="Ketik nama menu atau kata kunci (mis. susu, mi, kopi, nasi, neskafe)...",
            label_visibility="collapsed",
        )
    with col_cat:
        cat_opts = ["Semua kategori"] + sorted(df_menu["category"].dropna().unique().tolist())
        target_sidebar_cat = selected_cat if selected_cat in cat_opts else "Semua kategori"
        prev_sidebar_cat = st.session_state.get("_ir_prev_sidebar_cat")
        if (
            "ir_cat_filter" not in st.session_state
            or prev_sidebar_cat != target_sidebar_cat
            or st.session_state["ir_cat_filter"] not in cat_opts
        ):
            st.session_state["ir_cat_filter"] = target_sidebar_cat
            st.session_state["_ir_prev_sidebar_cat"] = target_sidebar_cat
        ir_cat = st.selectbox(
            "Kategori",
            options=cat_opts,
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

    st.caption("Pencarian cepat:")
    all_chips = list(CONTOH_KUERI) + [("Reset", "")]
    for row_start in range(0, len(all_chips), 6):
        row_items = all_chips[row_start : row_start + 6]
        chip_cols = st.columns(6)
        for j, (lbl, q_val) in enumerate(row_items):
            idx_global = row_start + j
            with chip_cols[j]:
                st.button(
                    lbl,
                    key=f"ir_chip_{idx_global}",
                    width="stretch",
                    on_click=_pilih_kueri_cepat,
                    args=(q_val,),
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

    if not query_text.strip():
        st.info("Kolom pencarian masih kosong. Daftar di bawah menampilkan 5 menu paling sering dibeli.")
    elif not suggestions:
        st.warning(
            f"Menu dengan kata kunci '{query_text}' tidak ditemukan. "
            "Coba periksa ejaan atau aktifkan opsi normalisasi sinonim dan toleransi salah ketik."
        )

    if suggestions:
        sugg_title = (
            "Menu Paling Sering Dibeli"
            if not query_text.strip()
            else f"Saran Pencarian untuk '{query_text}'"
        )
        with st.container(border=True):
            st.markdown(f"**{sugg_title}**")
            st.caption("Klik salah satu menu untuk melihat rincian penjualan 30 hari terakhir.")
            for idx, s_item in enumerate(suggestions):
                btn_label = (
                    f"#{s_item.rank} {s_item.menu_name} ({s_item.category}) - "
                    f"{_fmt_bulat(s_item.pop_qty)} {s_item.unit} terjual, {_fmt_rp(s_item.unit_price)}"
                )
                if st.button(
                    btn_label,
                    key=f"ir_sugg_btn_{s_item.menu_id}_{idx}",
                    width="stretch",
                    type="primary" if idx == 0 else "secondary",
                ):
                    st.session_state["ir_selected_menu_id"] = s_item.menu_id

        sel_mid = st.session_state.get("ir_selected_menu_id")
        if sel_mid:
            matched_sel = [r for r in results if r.menu_id == sel_mid]
            if matched_sel:
                item = matched_sel[0]
                with st.container(border=True):
                    d1, d2 = st.columns([1.35, 1.65])
                    with d1:
                        st.markdown(f"#### {item.menu_name} (`{item.menu_id}`)")
                        st.write(item.description)
                        st.markdown(
                            "<div style='display:grid;grid-template-columns:repeat(3,minmax(0,1fr));"
                            "gap:8px;margin:10px 0 12px 0;'>"
                            "  <div style='border:1px solid #CFD8DC;border-radius:8px;padding:8px 10px;background:#FAFAFA;'>"
                            "    <div style='font-size:11px;color:#607D8B;'>Harga</div>"
                            f"    <div style='font-size:18px;font-weight:700;color:#263238;margin-top:2px;white-space:nowrap;'>{_fmt_rp(item.unit_price)}</div>"
                            "  </div>"
                            "  <div style='border:1px solid #CFD8DC;border-radius:8px;padding:8px 10px;background:#FAFAFA;'>"
                            "    <div style='font-size:11px;color:#607D8B;'>Terjual</div>"
                            f"    <div style='font-size:18px;font-weight:700;color:#263238;margin-top:2px;white-space:nowrap;'>{_fmt_bulat(item.pop_qty)} <span style='font-size:12px;font-weight:500;color:#546E7A;'>{item.unit}</span></div>"
                            "  </div>"
                            "  <div style='border:1px solid #CFD8DC;border-radius:8px;padding:8px 10px;background:#FAFAFA;'>"
                            "    <div style='font-size:11px;color:#607D8B;'>Urutan Laris</div>"
                            f"    <div style='font-size:18px;font-weight:700;color:#263238;margin-top:2px;white-space:nowrap;'>#{item.popularity_rank} <span style='font-size:12px;font-weight:500;color:#546E7A;'>/ {len(df_menu)}</span></div>"
                            "  </div>"
                            "</div>",
                            unsafe_allow_html=True,
                        )
                        st.caption(
                            f"Omzet periode aktif: {_fmt_rp(item.active_omzet)} | "
                            f"14 hari terakhir: {_fmt_bulat(item.recent_14d_qty)} {item.unit} | "
                            f"Skor ranking: {_fmt_desimal(item.final_score, 4)}"
                        )
                    with d2:
                        df_item_daily = df_daily_all[df_daily_all["menu_id"] == item.menu_id].copy()
                        qty_col = "daily_qty" if "daily_qty" in df_item_daily.columns else (
                            "qty_sold" if "qty_sold" in df_item_daily.columns else None
                        )
                        if not df_item_daily.empty and qty_col is not None:
                            date_col = "date_dt" if "date_dt" in df_item_daily.columns else "date"
                            df_item_daily = df_item_daily.sort_values(date_col).tail(30)
                            fig_mini = px.area(
                                df_item_daily,
                                x=date_col,
                                y=qty_col,
                                title=f"Penjualan 30 Hari Terakhir ({item.menu_name})",
                                labels={date_col: "Tanggal", qty_col: item.unit.capitalize()},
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
    # 2. PERBANDINGAN URUTAN: SUBSTRING ABJAD VS RANKING IR
    # ------------------------------------------------------------------
    if query_text.strip():
        st.markdown(f"#### Perbandingan Urutan Pencarian ('{query_text}')")
        col_base, col_hyb = st.columns(2)

        with col_base:
            st.markdown("##### Pencarian Biasa (Urut Abjad A-Z)")
            st.caption("Hanya mencocokkan potongan kata dan mengurutkan sesuai abjad.")
            if not baseline_results:
                st.warning("Tidak ada hasil.")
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
                        f"    Urut abjad, peringkat laris #{b_item.popularity_rank}"
                        f"  </div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

        with col_hyb:
            model_nama = "TF-IDF" if ir_model == "tfidf" else "BM25F"
            st.markdown(f"##### Ranking {model_nama} + Popularitas")
            st.caption(
                f"Bobot relevansi teks {int(round(alpha * 100))}% dan popularitas penjualan "
                f"{int(round(beta * 100))}%."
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
        # 3. KOMPOSISI SKOR RANKING & INSPEKSI INVERTED INDEX
        # ------------------------------------------------------------------
        if results:
            st.markdown("#### Komposisi Skor Ranking")
            res_df = pd.DataFrame([r.to_dict() for r in results])
            res_df["contrib_rel"] = (alpha * res_df["text_relevance"]).round(4)
            res_df["contrib_pop"] = (
                beta * res_df["popularity_score"] * (res_df["coverage_ratio"] ** 1.5)
            ).round(4)

            fig_stack = go.Figure()
            plot_df = res_df.iloc[::-1]
            fig_stack.add_trace(
                go.Bar(
                    y=plot_df["menu_name"],
                    x=plot_df["contrib_rel"],
                    name=f"Relevansi Teks ({int(round(alpha * 100))}%)",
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
                    name=f"Popularitas Penjualan ({int(round(beta * 100))}%)",
                    orientation="h",
                    marker_color=WARNA_AKSEN,
                    text=plot_df["contrib_pop"].map(lambda v: f"{v:.2f}" if v >= 0.05 else ""),
                    textposition="inside",
                )
            )
            fig_stack.update_layout(
                barmode="stack",
                template="plotly_white",
                title=f"Pembagian Skor untuk '{query_text}'",
                xaxis_title="Skor Akhir (0 - 1)",
                yaxis_title="",
                height=max(260, 42 * len(plot_df) + 90),
                margin=dict(l=16, r=30, t=72, b=16),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            fig_stack.update_xaxes(range=[0, 1.05], showgrid=True, gridcolor=WARNA_GRID)
            st.plotly_chart(fig_stack, width="stretch")

            with st.expander("Detail Skor & Indeks Kata (Inverted Index)", expanded=False):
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
                        "matched_terms": "Kata Cocok",
                        "bm25_raw": "BM25F",
                        "tfidf_cosine": "TF-IDF",
                        "text_relevance": "Relevansi",
                        "pop_qty": "Terjual",
                        "popularity_score": "Popularitas",
                        "final_score": "Skor Akhir",
                    }
                )
                st.dataframe(tabel_tampil, width="stretch", hide_index=True)

                st.markdown("**Cuplikan Inverted Index & Nilai IDF:**")
                idx_df = engine.inspect_inverted_index(query_text, use_synonyms=use_synonyms)
                if not idx_df.empty:
                    st.dataframe(idx_df, width="stretch", hide_index=True)
                st.caption(
                    f"Total {engine.n_docs} dokumen menu, {len(engine.vocab)} kata unik di indeks, "
                    f"rata-rata panjang dokumen berbobot = {_fmt_desimal(engine.avg_dl, 2)}."
                )

    st.divider()

    # ------------------------------------------------------------------
    # 4. EVALUASI PENCARIAN (18 KUERI UJI)
    # ------------------------------------------------------------------
    st.markdown(f"#### Evaluasi Pencarian ({len(DEFAULT_BENCHMARK_QUERIES)} Kueri Uji)")
    st.caption(
        "Perbandingan kualitas urutan pencarian memakai metrik Precision@5, Recall@5, MRR, dan NDCG@5 "
        "pada 18 kueri uji (ranking popularitas, kategori, kueri multi-kata, sinonim, dan salah ketik)."
    )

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

    diff_ndcg = float(row_hyb["NDCG@5"] - row_base["NDCG@5"])
    diff_mrr = float(row_hyb["MRR"] - row_base["MRR"])
    diff_prec = float(row_hyb["Precision@5"] - row_base["Precision@5"])
    diff_zero = float(row_hyb["Zero-Result (%)"] - row_base["Zero-Result (%)"])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "NDCG@5",
        f"{row_hyb['NDCG@5']:.4f}",
        delta=f"{diff_ndcg:+.4f} vs abjad",
    )
    k2.metric(
        "MRR",
        f"{row_hyb['MRR']:.4f}",
        delta=f"{diff_mrr:+.4f} vs abjad",
    )
    k3.metric(
        "Precision@5",
        f"{row_hyb['Precision@5']:.4f}",
        delta=f"{diff_prec:+.4f} vs abjad",
    )
    k4.metric(
        "Kueri tanpa hasil",
        f"{row_hyb['Zero-Result (%)']:.1f}%",
        delta=f"{diff_zero:+.1f}% vs abjad",
        delta_color="inverse",
    )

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
        title=f"Perbandingan 4 Metode Pencarian (alpha = {eval_alpha:.2f})",
        color_discrete_sequence=[WARNA_NETRAL, "#78909C", WARNA_BIRU, WARNA_AKSEN],
    )
    fig_eval.update_traces(textposition="outside", textfont_size=11)
    fig_eval.update_layout(
        template="plotly_white",
        yaxis=dict(range=[0, 1.12], showgrid=True, gridcolor=WARNA_GRID, title="Skor (0 - 1)"),
        xaxis_title="",
        height=390,
        margin=dict(l=16, r=16, t=80, b=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, title=""),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_eval, width="stretch")

    with st.expander("Tabel Ringkasan & Perbandingan per Kueri", expanded=False):
        st.markdown("**Rata-rata 18 Kueri Uji:**")
        st.dataframe(
            summary_df.drop(columns=["method_key"]).rename(
                columns={"Zero-Result (%)": "Tanpa Hasil (%)"}
            ),
            width="stretch",
            hide_index=True,
        )

        st.markdown("**Hasil Urutan #1 per Kueri:**")
        tipe_opts = ["Semua tipe uji"] + sorted(detail_df["Tipe Uji"].unique().tolist())
        sel_tipe = st.selectbox("Filter tipe kueri uji", options=tipe_opts, key="ir_eval_filter")
        det_sub = detail_df if sel_tipe == "Semua tipe uji" else detail_df[detail_df["Tipe Uji"] == sel_tipe]
        piv_top1 = det_sub.pivot(
            index=["Kueri", "Tipe Uji"], columns="method_key", values="Top-1 Hasil"
        ).reset_index()
        piv_top1 = piv_top1.rename(
            columns={
                "baseline_substring": "Substring (Abjad)",
                "bm25_only": "BM25F (Teks Saja)",
                "hybrid_tfidf": "TF-IDF + Popularitas",
                "hybrid_bm25": "BM25F + Popularitas",
            }
        )
        st.dataframe(piv_top1, width="stretch", hide_index=True)
