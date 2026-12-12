"""Metadata pengayaan korpus dokumen menu & kamus sinonim Warkop Segoro 401.

Seluruh 30 menu (MNU-001..MNU-030) mengikuti master menu simulasi aktual.
Metadata deskripsi/kata kunci ditambahkan untuk memperkaya representasi
dokumen multi-field pada mesin Information Retrieval tanpa mengubah angka
penjualan, harga, ataupun stok asli.
"""

from __future__ import annotations

import pandas as pd

# Pemetaan kata sinonim / variasi ejaan ke bentuk kanonik (query & document normalization)
SYNONYM_MAP: dict[str, str] = {
    "mie": "mi",
    "indomie": "mi",
    "luwak": "luak",
    "chocolatos": "cokolatos",
    "coklat": "cokelat",
    "choco": "cokelat",
    "kukubima": "kuku",
    "bengbeng": "beng",
    "torabika": "tora",
    "hangat": "panas",
    "anget": "panas",
    "ice": "es",
    "seger": "segar",
    "makan": "makanan",
    "minum": "minuman",
    "rebus": "kuah",
    "telor": "telur",
    "kopinya": "kopi",
    "susunya": "susu",
    "nasinya": "nasi",
    "esteh": "botol",
}

# Ekspansi frasa multi-kata sebelum tokenisasi
PHRASE_REPLACEMENTS: dict[str, str] = {
    "kuku bima": "kuku bima",
    "kukubima": "kuku bima",
    "goodday": "good day",
    "popice": "pop ice",
    "ademsari": "adem sari",
    "segardingin": "segar dingin",
    "bengbeng": "beng beng",
    "extrajoss": "extra joss",
    "ekstra joss": "extra joss",
    "white coffee": "white kopi",
    "white coffe": "white kopi",
    "kopi putih": "white kopi",
}

# Pengayaan kata kunci & deskripsi per menu_id (30 menu aktual Segoro 401)
MENU_ENRICHMENT: dict[str, dict[str, str]] = {
    "MNU-001": {
        "keywords": "kopi putih hangat panas seduh sachet warkop manis creamy coffee",
        "description": "Kopi putih hangat khas warkop dengan rasa manis dan lembut.",
    },
    "MNU-002": {
        "keywords": "kopi hitam tubruk pahit hangat panas klasik warkop coffee",
        "description": "Kopi hitam tubruk Kapal Api seduh panas beraroma kuat.",
    },
    "MNU-003": {
        "keywords": "kopi moka cokelat torabika hangat panas manis warkop coffee",
        "description": "Kopi moka hangat dengan paduan rasa cokelat manis.",
    },
    "MNU-004": {
        "keywords": "kopi susu torabika hangat panas manis creamy warkop coffee",
        "description": "Kopi susu hangat Torabika dengan rasa gurih dan manis.",
    },
    "MNU-005": {
        "keywords": "kopi hitam luwak hangat panas pahit warkop coffee",
        "description": "Kopi hitam panas Luak Hitam dengan cita rasa pekat.",
    },
    "MNU-006": {
        "keywords": "kopi moka cokelat abc hangat panas manis warkop coffee",
        "description": "Kopi ABC Moka hangat dengan sentuhan cokelat.",
    },
    "MNU-007": {
        "keywords": "kopi susu abc hangat panas manis creamy warkop coffee",
        "description": "Kopi ABC Susu seduh hangat yang lembut dan manis.",
    },
    "MNU-008": {
        "keywords": "sereal susu hangat panas sarapan mengenyangkan minuman manis",
        "description": "Minuman sereal susu hangat pengganjal lapar di warkop.",
    },
    "MNU-009": {
        "keywords": "susu jahe hangat panas rempah wedang malam minuman tradisional",
        "description": "Paduan susu dan jahe hangat untuk menghangatkan tubuh.",
    },
    "MNU-010": {
        "keywords": "kopi hitam instan nescafe hangat panas warkop coffee",
        "description": "Kopi instan Nescafe hangat klasik tanpa ampas.",
    },
    "MNU-011": {
        "keywords": "kopi dingin es good day rasa manis segar warkop coffee",
        "description": "Aneka varian kopi Good Day disajikan dingin dengan es.",
    },
    "MNU-012": {
        "keywords": "kopi hitam dingin es americano pahit segar coffee",
        "description": "Kopi hitam Americano dingin menyegarkan tanpa gula berlebih.",
    },
    "MNU-013": {
        "keywords": "cokelat dingin es beng beng manis segar minuman susu",
        "description": "Minuman cokelat Drink Beng-Beng dingin manis dan creamy.",
    },
    "MNU-014": {
        "keywords": "cokelat dingin es chocolatos manis segar minuman",
        "description": "Aneka rasa minuman cokelat Cokolatos dingin.",
    },
    "MNU-015": {
        "keywords": "susu dingin es manis segar putih cokelat minuman kental",
        "description": "Minuman susu kental manis disajikan dingin dengan es batu.",
    },
    "MNU-016": {
        "keywords": "cokelat susu dingin es milo malt manis segar minuman",
        "description": "Minuman cokelat malt Milo dingin yang kaya rasa.",
    },
    "MNU-017": {
        "keywords": "susu dingin es hilo kalsium manis segar minuman",
        "description": "Minuman susu HiLo dingin yang segar dan ringan.",
    },
    "MNU-018": {
        "keywords": "minuman botol dingin es teh air mineral segar kemasan praktis",
        "description": "Pilihan minuman kemasan botol dingin siap minum.",
    },
    "MNU-019": {
        "keywords": "extra joss susu dingin es stamina energi segar minuman warkop",
        "description": "Campuran minuman energi dan susu dingin khas warkop (Josua).",
    },
    "MNU-020": {
        "keywords": "kukubima energi susu dingin es stamina segar minuman",
        "description": "Minuman energi Kuku Bima dicampur susu dingin menyegarkan.",
    },
    "MNU-021": {
        "keywords": "hemaviton jreng energi susu dingin es stamina segar minuman",
        "description": "Minuman energi Hemaviton dipadukan susu dingin favorit pelanggan.",
    },
    "MNU-022": {
        "keywords": "pop ice blender es dingin rasa buah manis segar minuman",
        "description": "Aneka rasa Pop Ice dingin manis dan menyegarkan.",
    },
    "MNU-023": {
        "keywords": "es uyu susu dingin aneka rasa manis segar minuman favorit",
        "description": "Minuman susu dingin aneka rasa (Aneka Uyu) yang populer.",
    },
    "MNU-024": {
        "keywords": "jeruk buah nutrisari es dingin segar vitamin minuman",
        "description": "Aneka minuman buah Nutrisari dingin yang menyegarkan.",
    },
    "MNU-025": {
        "keywords": "segar dingin es adem panas dalam larutan minuman herbal",
        "description": "Minuman penyegar pereda panas dalam disajikan dingin.",
    },
    "MNU-026": {
        "keywords": "adem sari panas dalam dingin es herbal larutan segar minuman",
        "description": "Minuman herbal Adem Sari dingin untuk meredakan panas dalam.",
    },
    "MNU-027": {
        "keywords": "kukubima energi dingin es stamina segar minuman tanpa susu",
        "description": "Minuman energi Kuku Bima dingin menyegarkan.",
    },
    "MNU-028": {
        "keywords": "mie mi goreng indomie telur makanan berat kenyang lapar warkop",
        "description": "Mi instan goreng hangat dengan tambahan telur khas warkop.",
    },
    "MNU-029": {
        "keywords": "mie mi kuah rebus indomie telur makanan hangat kenyang lapar warkop",
        "description": "Mi instan kuah hangat dengan telur, menu makanan paling laris.",
    },
    "MNU-030": {
        "keywords": "nasi sayur lodeh telur tempe makanan berat lauk warteg kenyang lapar",
        "description": "Seporsi nasi hangat dengan sayur lodeh, telur, dan tempe khas Segoro 401.",
    },
}


def build_enriched_menu_corpus(
    df_menu: pd.DataFrame,
    df_trx: pd.DataFrame | None = None,
    df_daily: pd.DataFrame | None = None,
    popularity_mode: str = "active_filter",
) -> pd.DataFrame:
    """Gabungkan master menu, metadata teks IR, dan statistik popularitas transaksi.

    Parameters
    ----------
    df_menu : pd.DataFrame
        Master 30 menu (kolom minimal: menu_id, menu_name, category, unit, unit_price, total_qty).
    df_trx : pd.DataFrame | None
        Data transaksi (opsional, untuk menghitung popularitas sesuai filter tanggal aktif).
    df_daily : pd.DataFrame | None
        Agregasi harian (opsional, untuk menghitung tren 14 hari terakhir).
    popularity_mode : str
        Salah satu dari:
        - "active_filter": gunakan total_qty & transaksi dari `df_trx` (fallback ke master jika None)
        - "recent_14d": gunakan total_qty 14 hari terakhir dari `df_daily` (fallback ke master)
        - "all_time": gunakan total_qty keseluruhan dari master menu (181 hari)
    """
    corpus = df_menu.copy()
    corpus["keywords"] = corpus["menu_id"].map(
        lambda mid: MENU_ENRICHMENT.get(str(mid), {}).get("keywords", "")
    )
    corpus["description"] = corpus["menu_id"].map(
        lambda mid: MENU_ENRICHMENT.get(str(mid), {}).get("description", "")
    )

    # Statistik default dari master menu (181 hari)
    corpus["master_total_qty"] = pd.to_numeric(
        corpus.get("total_qty", 0), errors="coerce"
    ).fillna(0.0)
    corpus["unit_price"] = pd.to_numeric(
        corpus.get("unit_price", 0), errors="coerce"
    ).fillna(0.0)

    # Hitung statistik dari df_trx (filter aktif) jika tersedia
    if df_trx is not None and not df_trx.empty:
        agg_trx = (
            df_trx.groupby("menu_id", as_index=False)
            .agg(
                active_qty=("quantity", "sum"),
                active_trx=("transaction_id", "count")
                if "transaction_id" in df_trx.columns
                else ("quantity", "count"),
                active_omzet=("total_price", "sum")
                if "total_price" in df_trx.columns
                else ("quantity", "sum"),
            )
        )
        corpus = corpus.merge(agg_trx, on="menu_id", how="left")
        corpus["active_qty"] = corpus["active_qty"].fillna(0.0)
        corpus["active_trx"] = corpus["active_trx"].fillna(0).astype(int)
        corpus["active_omzet"] = corpus["active_omzet"].fillna(0.0)
    else:
        corpus["active_qty"] = corpus["master_total_qty"]
        corpus["active_trx"] = (corpus["master_total_qty"] / 1.5).round().astype(int)
        corpus["active_omzet"] = corpus["master_total_qty"] * corpus["unit_price"]

    # Hitung tren 14 hari terakhir dari df_daily jika tersedia
    if df_daily is not None and not df_daily.empty and "qty_sold" in df_daily.columns:
        df_d = df_daily.copy()
        date_col = "date_dt" if "date_dt" in df_d.columns else "date"
        df_d["_dt"] = pd.to_datetime(df_d[date_col], errors="coerce")
        max_dt = df_d["_dt"].max()
        if pd.notna(max_dt):
            cutoff = max_dt - pd.Timedelta(days=13)
            agg_14 = (
                df_d[df_d["_dt"] >= cutoff]
                .groupby("menu_id", as_index=False)["qty_sold"]
                .sum()
                .rename(columns={"qty_sold": "recent_14d_qty"})
            )
            corpus = corpus.merge(agg_14, on="menu_id", how="left")
            corpus["recent_14d_qty"] = corpus["recent_14d_qty"].fillna(0.0)
        else:
            corpus["recent_14d_qty"] = corpus["active_qty"]
    else:
        corpus["recent_14d_qty"] = corpus["active_qty"]

    # Pilih metrik popularitas utama sesuai mode
    if popularity_mode == "recent_14d":
        corpus["pop_qty"] = corpus["recent_14d_qty"]
        corpus["pop_label"] = "Porsi 14 hari terakhir"
    elif popularity_mode == "all_time":
        corpus["pop_qty"] = corpus["master_total_qty"]
        corpus["pop_label"] = "Total porsi (181 hari)"
    else:
        corpus["pop_qty"] = corpus["active_qty"]
        corpus["pop_label"] = "Total porsi (periode aktif)"

    # Urutkan ranking popularitas global (1 = terlaris)
    corpus["popularity_rank"] = (
        corpus["pop_qty"].rank(method="min", ascending=False).astype(int)
    )
    return corpus
