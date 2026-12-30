# FINAL AUDIT — Tugas 3 Modern Information Retrieval

Tanggal audit: 30 Desember 2026

## Ringkasan Status

| Komponen | Status | Keterangan |
|---|---|---|
| Validasi 49 label rekomendasi | SELESAI | 49/49 disetujui; tidak ada ketidakpastian tersisa; alasan tercatat per baris |
| Finalisasi CSV label | SELESAI | 49 terisi (23 relevan, 26 tidak relevan); tanpa duplikasi; backup rekomendasi dipertahankan |
| Evaluasi ulang (`run_evaluation.py`) | SELESAI | Dijalankan ulang setelah pelabelan; 176 qrels; semua `avg_unjudged` = 0 |
| Notebook (`Tugas_3_Modern_IR.ipynb`) | SELESAI | Dieksekusi ulang penuh (execution count 1–10); 0 error; memakai hasil evaluasi terbaru |
| README | SELESAI | Sesuai implementasi; parameter BM25/RRF dan status label final terdokumentasi |
| Laporan Tugas 3 PDF | SELESAI | `Laporan_Tugas_3.pdf` 20 halaman; terbukti laporan Tugas 3; metrik aktual; sumber DOCX tersedia |
| Naskah video demo | SELESAI | `NASKAH_VIDEO_DEMO.md` durasi ±6 menit 30 detik; video belum direkam (tugas manual) |
| Klaim hasil sementara | TIDAK ADA | Tidak ada lagi teks "provisional" pada README/notebook; semua metrik final |

## 1. Validasi Label (Tahap 1)

- Seluruh 49 baris pada `index/evaluation_candidates_new_semantic_recommended.csv` diperiksa terhadap judul, isi dokumen, dan kriteria relevansi tiap query.
- Seluruh 49 disetujui (`validation_status = disetujui`) dan dicatat pada `index/evaluation_candidates_new_semantic_validated.csv`.
- Tidak ada label yang ditandai untuk pemeriksaan manual lanjutan; tidak ada informasi artikel yang dikarang.

### Keputusan Kasus Khusus

| Query | Doc | Label | Dasar keputusan |
|---|---|---|---|
| jaringan komputer | D17 | 1 | Artikel membahas kebijakan layanan internet/kuota dan operator; konsisten dengan precedent qrels D92 (biaya internet rumah) yang relevan pada query ini. |
| jaringan komputer | D73 | 1 | Artikel membahas layanan konektivitas/5G dan paket data XLSmart; konsisten dengan qrels D49/D87/D118 tentang layanan 5G pada query ini. |
| kecerdasan buatan | D73 | 0 | Topik utama adalah strategi bisnis paket data XLSmart; AI hanya disebut sebagai faktor pendukung konsumsi kuota dan manfaat tambahan, bukan topik substansial. |
| smartphone | D48 | 0 | Artikel membahas Samsung Galaxy Tab S12 Series yang secara eksplisit disebut tablet, bukan ponsel pintar. |
| media sosial | D50 | 1 | Artikel membahas platform media sosial Facebook dan cara pengguna mengunduh konten video dari platform tersebut. |
| kebocoran data | D56 | 0 | Insiden utama adalah penyusupan/promosi judi online pada situs institusi; kebocoran akun pengelola hanya disebut sebagai dugaan pintu masuk, bukan insiden kebocoran data yang diberitakan. |

## 2. Finalisasi Data (Tahap 2)

- Label diterapkan ke berkas asli `index/evaluation_candidates_new_semantic.csv` (kolom `relevant` dan `judgment_note`).
- Berkas backup dipertahankan: `index/evaluation_candidates_new_semantic_recommended.csv` (rekomendasi awal) dan `index/evaluation_candidates_new_semantic_validated.csv` (hasil validasi).
- Validasi jumlah label: `relevant = 0` sebanyak **26**, `relevant = 1` sebanyak **23**, total **49**.
- Duplikasi pasangan `(query, doc_id)`: **0** pada kandidat baru, **0** pada kandidat lama, **0** pada berkas rekomendasi.
- Tumpang tindih pasangan antara kandidat lama dan kandidat baru: **0**.
- Seluruh kandidat sudah dinilai: tidak ada nilai kosong pada `relevant`; seluruh `judgment_note` terisi.
- Qrels gabungan: 127 pasangan lama (91 relevan) + 49 pasangan baru (23 relevan) = **176 pasangan**, **114 relevan**.

Distribusi label final per query:

| Query | Kandidat baru | Relevan (1) | Tidak relevan (0) |
|---|---:|---:|---:|
| teknologi informasi | 5 | 5 | 0 |
| perkembangan internet | 4 | 0 | 4 |
| kecerdasan buatan | 6 | 5 | 1 |
| data center | 3 | 0 | 3 |
| jaringan komputer | 7 | 3 | 4 |
| keamanan siber | 4 | 4 | 0 |
| smartphone | 6 | 5 | 1 |
| kebocoran data | 7 | 0 | 7 |
| media sosial | 7 | 1 | 6 |
| **Total** | **49** | **23** | **26** |

## 3. Evaluasi Ulang (Tahap 3)

Perintah yang dijalankan: `python src/run_evaluation.py` setelah pelabelan final.

Log kunci:
- Pasangan berlabel asli: 127
- Pasangan berlabel baru: 49
- Pasangan baru belum berlabel: 0
- Total pasangan qrels: 176
- Berkas keluaran ditulis ulang pada 30 Desember 2026 pukul 17:40:27 waktu lokal:
  - `index/t3_evaluation_summary.csv` (8 baris)
  - `index/t3_evaluation_per_query.csv` (80 baris)
  - `index/t3_qualitative_comparison.csv` (40 baris)

### Ringkasan Metrik Aktual

| Metode | K | Precision@K | Recall@K | F1@K | MRR | MAP | Avg unjudged |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF Cosine | 5 | 0,7800 | 0,4115 | 0,4924 | 1,0000 | 0,7823 | 0,0 |
| TF-IDF Cosine | 10 | 0,7400 | 0,6892 | 0,6653 | 1,0000 | 0,7945 | 0,0 |
| BM25 | 5 | 0,7200 | 0,3860 | 0,4566 | 0,9000 | 0,7570 | 0,0 |
| BM25 | 10 | 0,7400 | 0,7126 | 0,6729 | 0,9167 | 0,8030 | 0,0 |
| Semantic Search | 5 | 0,7600 | 0,3783 | 0,4651 | 0,9000 | 0,7543 | 0,0 |
| Semantic Search | 10 | 0,6800 | 0,6353 | 0,6086 | 0,9000 | 0,7272 | 0,0 |
| Hybrid RRF | 5 | 0,8200 | 0,4509 | 0,5280 | 1,0000 | 0,8500 | 0,0 |
| Hybrid RRF | 10 | 0,7100 | 0,6810 | 0,6433 | 1,0000 | 0,8082 | 0,0 |

- Seluruh metrik dihitung ulang dari qrels final; bukan cache atau output lama.
- `avg_unjudged@k` = **0,0** untuk seluruh metode dan K; `num_unjudged` maksimum pada data per query = **0**.
- Berkas kualitatif: 40 baris, 0 dokumen berstatus `unjudged`.

## 4. Notebook (Tahap 4)

- `Tugas_3_Modern_IR.ipynb` dieksekusi ulang penuh dengan nbconvert setelah pelabelan dan setelah pembaruan narasi.
- Execution count code cell berurutan 1–10; tidak ada output bertipe `error`.
- Output sel evaluasi menampilkan: kandidat baru 49, sudah berlabel manual 49, belum berlabel manual 0.
- Tabel ringkasan, tabel per query, tabel kualitatif, dan grafik dibaca dari CSV evaluasi terbaru (bukan diedit manual).
- Narasi keterbatasan telah diperbarui: menyatakan 49 kandidat baru telah dilabeli dan metrik bersifat final; kata "provisional" dan "Tugas 2" tidak ditemukan pada notebook.
- Parameter BM25 (`K1 = 1.5`, `b = 0.75`) dan RRF (`k = 60`) terdokumentasi pada markdown notebook.

## 5. Laporan Tugas 3 (Tahap 5)

- Berkas baru: `Laporan_Tugas_3.pdf` (20 halaman, 512.084 byte) dan sumber `Laporan_Tugas_3.docx`.
- Salinan `Laporan.pdf` telah diganti dengan laporan Tugas 3 yang sama; laporan Tugas 2 lama diarsipkan sebagai `Laporan_Tugas_2.pdf`.
- Verifikasi isi PDF: memuat judul "LAPORAN TUGAS 3", struktur yang diminta (Pendahuluan, Rumusan Masalah, Tujuan, Landasan Teori, Metodologi, Implementasi Sistem, Hasil dan Pembahasan, Perbandingan Empat Metode, Kesimpulan, Daftar Pustaka), serta metrik aktual (mis. 0,7126; 0,8082; 176; 114).
- Tidak ditemukan klaim angka evaluasi Tugas 2 sebagai hasil Tugas 3; tidak ada teks "Tugas 2" di dalam laporan baru.
- Laporan memuat 3 gambar grafik dan tabel-tabel yang dibangkitkan dari CSV evaluasi aktual.

## 6. Video Demo (Tahap 6)

- Naskah tersedia di `NASKAH_VIDEO_DEMO.md`, target durasi 5–7 menit (estimasi ±6 menit 30 detik).
- Naskah mencakup: pengenalan proyek, penjelasan dataset, demonstrasi empat metode, perbandingan hasil, demonstrasi prototipe Streamlit, kesimpulan, ringkasan durasi, dan checklist sebelum upload.
- Status rekaman video aktual: **belum direkam** (tugas manual di luar kode). Naskah siap digunakan untuk merekam.

## 7. Pemeriksaan Teknis (Tahap 7)

- Kompilasi seluruh berkas Python di `src/`: lolos (`compileall`).
- Import modul inti Tugas 3: `preprocessing`, `indexing`, `tfidf_retrieval`, `retrieval_core`, `semantic_search`, `build_eval_pool`, `run_evaluation`, `hybrid_search` — seluruhnya OK.
- `src/run_evaluation.py`: berjalan sukses; menulis ketiga CSV evaluasi.
- Notebook: dieksekusi ulang sukses tanpa error.
- Prototipe Streamlit: smoke test headless pada `src/app.py` menghasilkan endpoint health HTTP 200 `ok`.
- README: sesuai implementasi; memuat perintah instalasi, notebook, Streamlit, evaluasi, parameter BM25/RRF, status label final, serta daftar laporan/demo.
- Konsistensi CSV: label 49/49 terisi, 0 duplikasi, 0 overlap antar pool, ringkasan 8 baris (4 metode × 2 K), per query 80 baris (10 query × 4 metode × 2 K), 0 unjudged.

## 8. Berkas Penting

| Berkas | Keterangan |
|---|---|
| `index/evaluation_candidates_new_semantic.csv` | Kandidat baru dengan label final (49 baris) |
| `index/evaluation_candidates_new_semantic_recommended.csv` | Backup rekomendasi awal |
| `index/evaluation_candidates_new_semantic_validated.csv` | Backup hasil validasi + catatan |
| `index/t3_evaluation_summary.csv` | Ringkasan metrik final |
| `index/t3_evaluation_per_query.csv` | Metrik per query final |
| `index/t3_qualitative_comparison.csv` | Perbandingan kualitatif Top-5 |
| `Tugas_3_Modern_IR.ipynb` | Notebook tereksekusi dengan hasil terbaru |
| `README.md` | Dokumentasi proyek yang diperbarui |
| `Laporan_Tugas_3.pdf` / `Laporan_Tugas_3.docx` | Laporan Tugas 3 final |
| `Laporan.pdf` | Salinan laporan Tugas 3 final |
| `Laporan_Tugas_2.pdf` | Arsip laporan Tugas 2 lama |
| `NASKAH_VIDEO_DEMO.md` | Naskah video demo |
| `FINAL_AUDIT.md` | Dokumen audit ini |

## 9. Catatan Penutup

Seluruh komponen teknis, artefak, label, evaluasi, notebook, README, dan laporan PDF Tugas 3 telah selesai dan konsisten. Satu-satunya pekerjaan manual yang tersisa adalah merekam video demo berdasarkan naskah yang telah disediakan. Tidak ada hasil sementara yang diklaim sebagai hasil final.
