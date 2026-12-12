# Dasbor Analitik & Pencarian Menu - Warung Kopi Segoro 401

Proyek aplikasi Streamlit untuk analitik penjualan, rekomendasi stok, dan pencarian menu berbasis ranking (Information Retrieval) pada studi kasus Warung Kopi Segoro 401 (Surabaya).

Repositori ini merupakan pengembangan dari modul Streamlit [segoro401-data-science](https://github.com/Luth06/segoro401-data-science) dengan penambahan fitur pencarian menu dan pemeringkatan hasil berdasarkan relevansi kata serta tingkat pembelian.

**Tim A26-CS253 (SBY ON TOP) - Capstone Project Asah 2026**
- Data Science: Dian Faradis (`ds296b6y0448`), Muhammad Zulham Nur Zacky (`ds296b6y1289`)
- Full-Stack: Kiel Alfarez Limbong (`fs296b6y0898`), Dhamar Rizky Ananda (`fs296b6y1863`)
- AI Engineer: John Edward Simanjuntak (`ae296b6y0844`), Adyatma Fikri (`ae004b6y0260`)

## Fitur Pencarian & Ranking Menu (Information Retrieval)

Tab `Pencarian & Ranking` di `app.py` memakai modul `ir_engine/` agar pencarian tidak sekadar menyaring potongan teks dan mengurutkan abjad, melainkan menaikkan menu yang relevan sekaligus lebih sering dibeli.

Komponen utama yang dipakai:
- **Indeks kata (Inverted Index)** di `ir_engine/search_engine.py` dan `ir_engine/menu_metadata.py` untuk 30 menu (`MNU-001` sampai `MNU-030`) dengan bobot berbeda untuk nama menu (`3.0`), kategori (`1.4`), dan kata kunci tambahan (`1.0`).
- **Pembobotan teks** menggunakan BM25F (`k1 = 1.5`, `b = 0.75`) dan TF-IDF Cosine sebagai pembanding, ditambah pencocokan awalan kata (prefix), pemetaan sinonim sederhana (`mie` -> `mi`, `chocolatos` -> `cokolatos`, `coklat` -> `cokelat`), serta toleransi salah ketik memakai jarak Damerau-Levenshtein (misalnya `neskafe` tetap menemukan `Nescafe`).
- **Gabungan skor relevansi dan popularitas:**
  ```text
  skor_akhir = alpha * relevansi_teks + (1 - alpha) * popularitas * (cakupan_kata ^ 1.5)
  ```
  Nilai default `alpha = 0.65` (65% relevansi teks, 35% popularitas penjualan) dan bisa diubah langsung lewat slider di tampilan Streamlit.
  Contoh hasilnya:
  - Pencarian `susu` menempatkan `Hemaviton Susu` (2.777 gelas) di urutan pertama, bukan `ABC Susu` (1.515 gelas).
  - Pencarian `mi` menempatkan `Mi Kuah Telur` (2.908 porsi) di atas `Mi Goreng Telur` (2.427 porsi).
  - Pencarian spesifik seperti `mi goreng` atau `susu jahe` tetap menempatkan menu yang dimaksud di urutan pertama.

### Hasil Evaluasi (18 Kueri Uji, K = 5, alpha = 0.65)

Pengujian dijalankan lewat `scripts/evaluate_ir.py` untuk membandingkan pencarian substring urut abjad, BM25F teks saja, TF-IDF + popularitas, dan BM25F + popularitas:

| Metode | Precision@5 | Recall@5 | MRR | NDCG@5 | Tanpa Hasil (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Substring (Abjad A-Z) | 0.3907 | 0.3157 | 0.4074 | 0.4083 | 44.4% |
| BM25F (Teks Saja) | 0.9889 | 0.8916 | 0.8611 | 0.9088 | 0.0% |
| TF-IDF + Popularitas | 0.9704 | 0.8731 | 0.8889 | 0.9254 | 0.0% |
| BM25F + Popularitas | 0.9704 | 0.8731 | 0.9630 | 0.9535 | 0.0% |

## Cara Menjalankan di Lokal

Prasyarat: Python 3.10 atau lebih baru.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/evaluate_ir.py
python -m streamlit run app.py
```

Setelah dijalankan, buka `http://localhost:8501` di browser.

## Catatan Data Simulasi

Data transaksi yang dipakai adalah data simulasi (`data_label = 'simulasi'`) hasil adaptasi *Coffee Shop Sales Dataset* (Kaggle, cabang `store_id = 5`, 181 hari: 1 Januari - 30 Juni 2023) yang dipetakan ke 30 menu Warung Kopi Segoro 401.

Ringkasan isi data:
- 43.411 baris transaksi, 65.558 total porsi/gelas, total omzet Rp427.799.000.
- 30 katalog menu pada 4 kategori (`Minuman Panas`, `Minuman Dingin`, `Mie Instan`, `Nasi Segoro`).
- 5.430 baris agregasi harian (`181 hari x 30 menu`) untuk kebutuhan forecasting 3 hari ke depan.

Batasan yang perlu diperhatikan:
1. Jam transaksi mengikuti dataset sumber (06.00 - 20.59), belum mencerminkan jam operasional malam warkop.
2. Data hanya berisi harga jual dan omzet kotor, belum memuat HPP atau laba bersih.
3. Seluruh angka analitik dan saran restok hanya untuk keperluan demo dan evaluasi sistem, bukan acuan belanja stok riil sebelum memakai data transaksi asli.

## Struktur Folder

```text
segoro401-data-science-PLK/
├── app.py                     # Aplikasi utama Streamlit (4 tab)
├── ir_engine/
│   ├── menu_metadata.py       # Kata kunci, sinonim, dan agregasi popularitas 30 menu
│   ├── search_engine.py       # Inverted index, BM25F, TF-IDF, prefix, dan fuzzy search
│   ├── evaluator.py           # 18 kueri uji dan metrik Precision@K, Recall@K, MRR, NDCG@K
│   └── streamlit_tab.py       # Tampilan tab Pencarian & Ranking di Streamlit
├── tests/
│   └── test_ir_engine.py      # Unit test modul pencarian dan evaluasi (11 kasus uji)
├── data/
│   ├── simulasi_transaksi_warkop_segoro401.csv
│   ├── simulasi_master_menu_warkop_segoro401.csv
│   └── simulasi_agregasi_harian_ae_warkop_segoro401.csv
├── contracts/                 # Skema kontrak data, checksum SHA-256, dan mock respons API
├── integration_kit/           # Skrip seeding SQLite, klien API AE/FS, dan narasi fallback
├── scripts/
│   ├── evaluate_ir.py         # Menjalankan evaluasi IR dari terminal
│   ├── run_pipeline.py        # Pipeline sinkronisasi data dan validasi
│   ├── benchmark_ridge.py     # Benchmark forecasting Ridge (MAE 9.53, RMSE 12.45)
│   ├── export_charts.py       # Ekspor grafik PNG
│   └── validate_mvp.py        # Pengecekan konsistensi data dan endpoint API
├── notebooks/                 # Notebook data wrangling dan EDA
├── docs/                      # Dokumen audit, panduan interpretasi, dan log validasi
├── assets/charts/             # 6 gambar grafik hasil analisis
└── requirements.txt
```

## Validasi Data & Pipeline Tambahan

Untuk menjalankan ulang pengecekan pipeline data science dan benchmark prediksi 3 hari:

```bash
python scripts/run_pipeline.py --verify-only
python scripts/benchmark_ridge.py --verify-contract
```

Hasil benchmark prediksi 3 hari pada 1.020 sampel uji (partisi `test` 25 Mei - 30 Juni 2023):
- Baseline (3 x rata-rata 7 hari): MAE `10.91`, RMSE `14.25`
- Ridge Regression: MAE `9.53`, RMSE `12.45`

## Cuplikan Grafik Analisis

![KPI Kategori](assets/charts/6_1_kpi_kategori.png)
![Top 10 Menu](assets/charts/6_2_top10_menu.png)
![Tren Penjualan](assets/charts/6_3_tren_harian_bulanan.png)
![Weekday vs Weekend](assets/charts/6_4_weekday_vs_weekend.png)
![Jam Sibuk](assets/charts/6_5_jam_sibuk.png)
![Stabilitas CV](assets/charts/6_6_stabilitas_cv_stok.png)
