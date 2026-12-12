# Laporan Pengujian Konsistensi Data & Integrasi MVP (Minggu 3–4)
**Tim A26-CS253 (SBY ON TOP) — Modul Data Science**

## 1. Pengujian Pra-Integrasi Lokal (Selesai)
Divalidasi menggunakan skrip otomatis `python scripts/validate_mvp.py` dan `python scripts/benchmark_ridge.py --verify-contract`:
- [x] **CHK-01 Kelengkapan Artefak & DB:** 3 CSV bersih, 5 JSON kontrak/uji/checksum, dan database SQLite tersedia (9 artefak inti).
- [x] **CHK-02 Rekonsiliasi Database:** 30 menu, 30 log stok awal, 43.411 baris transaksi, 65.558 porsi, total omzet `Rp427.799.000` (0 selisih).
- [x] **CHK-03 Rumus *Smart Stock Advisor* & Sinkronisasi Kontrak:** Seluruh 30 menu menghasilkan saran restok $\ge 0$ unit dengan status lengkap (`KRITIS`, `WASPADA`, `AMAN`) dan kontrak AE + stok FS sinkron.
- [x] **CHK-04 Skenario *Edge-Case* Stok & Spesifikasi `ERR-01`..`04`:** 4/4 skenario batas stok lulus (termasuk stok 0 dan stok melebihi kebutuhan tanpa angka negatif) dan 4 spesifikasi payload invalid siap uji.
- [x] **CHK-05 Narasi *Fallback* Deterministik:** Angka KPI (`Rp427.799.000`, `65.558` porsi), jam dataset simulasi (`06.00–20.59`), dan `disclaimer` cocok 100%.
- [x] **CHK-06 Checksum SHA-256 (LF-Normalized):** 7/7 file dataset & kontrak cocok 100% lintas OS.

---

## 2. Pengujian Integrasi *End-to-End* Lokal (Selesai — `2026-12-08`)
Dijalankan secara bersamaan pada lingkungan lokal (`MySQL 5.7.39 :3306`, `FastAPI AI :8000`, `Backend Express :3000`, `Frontend React Vite :5173`, `Dasbor Streamlit :8501`):

- **Validator Otomatis Endpoint Live (`validate_mvp.py`):** **9/9 LULUS**
  - `LIVE-AE Endpoint (POST /api/v1/recommend) & Schema`: HTTP `200`, 30 menu, `data_label = simulasi`, `schema_ok = True`.
  - `LIVE-AE Uji Input Error (ERR-01..ERR-04)`: 4/4 payload invalid ditolak HTTP `422` oleh `/api/v1/predict`.
  - `LIVE-FS Health Check`: HTTP `200` dari `/api/health` dan `/api/db-health` (`segoro401_db`).
- **Koneksi Live Dasbor Streamlit (`:8501`) → FastAPI AI (`:8000`):** **Lulus** (`0` error konsol/network/Streamlit). KPI default cocok (`Rp427.799.000`, `65.558` porsi, `43.411` transaksi, `181` hari aktif); Tab 4 terhubung live ke `POST http://127.0.0.1:8000/api/v1/recommend` (`11 KRITIS`, `7 WASPADA`, `12 AMAN`, total restok `706` unit, seluruh restok $\ge 0$).

| ID Uji | Skenario Pengujian | Hasil yang Diharapkan | Status (Lokal) | Catatan Hasil Pengujian Lokal (`2026-12-08`) |
| :--- | :--- | :--- | :--- | :--- |
| **INT-01** | Impor data awal & tampilan KPI default | Total 30 menu; omzet awal sama dengan acuan DS (`Rp427.799.000`) & berlabel `simulasi`. | [x] Lulus | 30 menu tampil di `/dashboard`, `/pos`, `/stok`, `/stock-advisor` dengan badge `SIMULASI`. Total `SIM-*` di MySQL terverifikasi tepat `Rp427.799.000` (43.411 transaksi, digeser ke `2026-06-10`..`2026-12-07`). *(Catatan: tab `Bulanan` `/omzet` menampilkan jendela 6 bulan kalender terakhir Jul–Des = `Rp395.483.000` sesuai query `INTERVAL 5 MONTH`.)* |
| **INT-02** | Filter periode tanggal & filter per menu | Grafik tren dan kartu KPI berubah sesuai filter; rentang/pencarian tanpa hasil menampilkan pesan kosong rapi. | [x] Lulus | Filter `Harian`/`Mingguan`/`Bulanan` di `/omzet`, kategori & pencarian kosong di `/pos` (`"Menu tidak ditemukan."`), filter metode di `/riwayat`, filter status risiko di `/stock-advisor`, serta filter kategori di Streamlit (`Mie Instan`: `Rp64.020.000`, `5.335` porsi) seluruhnya berfungsi rapi. |
| **INT-03** | Transaksi baru di Kasir & pemotongan stok | Total/kembalian benar; stok berkurang tepat sejumlah `quantity` saat transaksi tersimpan. | [x] Lulus | Transaksi uji `2× White Kopi` (`MNU-001`, `@Rp5.000`, `Tunai`, bayar `Rp50.000`) tersimpan sebagai `TRX-1796678104064-5E018F` (Total `Rp10.000`, Kembalian `Rp40.000`); stok `White Kopi` berkurang tepat 2 unit (`38 → 36`) di `/pos`, `/stok`, dan MySQL. |
| **INT-04** | Rekap laporan omzet pasca transaksi baru | Omzet harian dan riwayat struk langsung bertambah sesuai transaksi baru. | [x] Lulus | Struk `TRX-1796678104064-5E018F` tampil teratas di `/riwayat`; `Total Historis (harian)` di `/omzet` naik tepat `+Rp10.000` (`Rp21.768.000 → Rp21.778.000`) dengan poin `8 Des: Rp10.000 (Historis)`. |
| **INT-05** | Prediksi 3 hari & *Smart Stock Advisor* (termasuk *fallback* AE mati) | Grafik memisahkan data historis vs prediksi AI; saran restok $\ge 0$ dan tampil *fallback* bila API AE mati. | [x] Lulus | **Live (`:8000` aktif):** `/omzet` memisahkan `Historis` vs `Prediksi`; `/stock-advisor` menampilkan 30 menu (`19 KRITIS`, `11 WASPADA`, `0 AMAN`, total `700` unit, semua $\ge 0$) + kisaran 80%, dasar hitung, narasi otomatis, dan badge simulasi. **AE mati (`:8000` dihentikan):** `/stock-advisor` tetap stabil tanpa HTTP 500 memakai cadangan rata-rata 14 hari (`16 KRITIS`, `14 WASPADA`, `0 AMAN`, `693` unit) dengan catatan *fallback*; `/omzet` tetap menampilkan historis `Rp21.778.000` (`Estimasi Prediksi: Rp0`). |

---

## 3. Verifikasi Pasca Deploy Cloud (Diisi Setelah Deploy Online)
- **URL Aplikasi Web (FS):** `[Isi URL deploy FS]`
- **URL Backend Express (FS):** `[Isi URL deploy Backend FS]`
- **URL REST API Model (AE):** `[Isi URL deploy FastAPI AE]`
- **URL Dasbor Streamlit (DS):** `[Isi URL Streamlit Cloud DS]`
- [ ] Uji ulang *smoke test* `INT-01` s.d. `INT-05` & `validate_mvp.py` pada URL deploy publik.
