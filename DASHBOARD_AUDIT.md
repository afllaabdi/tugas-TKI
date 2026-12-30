# Audit dan Perbaikan Dashboard

Tanggal audit: 30 Desember 2026

## 1. Ruang Lingkup

Audit dilakukan pada `src/app.py`, `src/data_loader.py`, data koleksi, dan artefak evaluasi. Fokusnya adalah kegunaan dashboard, konsistensi informasi, kemudahan demonstrasi, dan kesiapan penggunaan lokal/deployment.

## 2. Temuan Audit Sebelum Perbaikan

| Area | Temuan | Dampak | Prioritas |
|---|---|---|---|
| Struktur navigasi | Aplikasi hanya menampilkan satu halaman pencarian; belum ada pemisahan pencarian, evaluasi, dan profil dataset. | Pengguna sulit melihat hasil evaluasi dan konteks data dari dashboard. | Tinggi |
| Evaluasi | CSV `t3_evaluation_summary.csv`, `t3_evaluation_per_query.csv`, dan `t3_qualitative_comparison.csv` tersedia, tetapi tidak ditampilkan. | Hasil penelitian tidak dapat dieksplorasi langsung melalui dashboard. | Tinggi |
| Artefak deployment | `bootstrap_artifacts()` hanya meminta berkas wajib; artefak evaluasi termasuk berkas opsional sehingga belum dijamin tersedia di deployment baru. | Dashboard evaluasi dapat gagal/ kosong jika tidak ada mekanisme pengambilan artefak. | Tinggi |
| Pencarian | Tidak ada riwayat pencarian atau ekspor hasil. | Demonstrasi dan dokumentasi hasil pencarian kurang praktis. | Sedang |
| Perbandingan | Pengguna dapat memilih metode A dan B yang sama. | Perbandingan tidak memberi informasi baru. | Sedang |
| Profil data | Jumlah dokumen dan model embedding hanya ditampilkan di sidebar. | Informasi koleksi dan metadata dataset kurang terlihat. | Sedang |
| Tata letak | Input, pilihan metode, dan tombol pencarian berada dalam alur sederhana tanpa pengelompokan tab. | Dashboard terasa seperti form demo, bukan dashboard analisis. | Sedang |
| Konfigurasi Streamlit | `st.set_page_config()` diletakkan setelah deklarasi dekorator cache. | Berpotensi melanggar aturan bahwa konfigurasi halaman harus menjadi pemanggilan Streamlit pertama. | Sedang |
| Dokumentasi | README belum menjelaskan fitur dashboard evaluasi karena fitur tersebut belum tersedia. | Pengguna tidak mendapat gambaran fungsi antarmuka. | Rendah |

## 3. Perbaikan yang Diterapkan

### A. Navigasi tiga tab
- **Pencarian:** antarmuka pencarian dan perbandingan metode.
- **Dashboard Evaluasi:** ringkasan metrik, grafik, rincian per query, dan tabel kualitatif.
- **Dataset:** profil dokumen dan distribusi tanggal crawling.

### B. Pencarian
- Form pencarian dengan pemilihan metode dan Top-K 5, 10, atau 20.
- Perbandingan dua metode secara berdampingan.
- Validasi agar metode A dan B tidak sama.
- Riwayat pencarian selama sesi Streamlit aktif (maksimal 8 query).
- Tombol unduh hasil pencarian dalam format CSV.
- Pesan kosong dan pesan kesalahan yang lebih informatif.
- Cuplikan artikel tetap di-escape sebelum penyorotan kata query.

### C. Dashboard evaluasi
- Membaca ringkasan metrik dari `index/t3_evaluation_summary.csv`.
- Menampilkan jumlah metode dan query evaluasi, serta nilai MAP dan F1@K tertinggi berdasarkan artefak.
- Grafik perbandingan metode berdasarkan metrik yang dipilih.
- Filter query dan nilai K untuk melihat metrik per query.
- Penelusuran contoh hasil retrieval berdasarkan query dan metode, termasuk status relevansi.

### D. Profil dataset
- Menampilkan jumlah dokumen, ketersediaan URL, tanggal crawling, dan dimensi embedding.
- Grafik distribusi tanggal crawling jika metadata tanggal tersedia.
- Filter judul dokumen dan tabel metadata.

### E. Kesiapan artefak
- Aplikasi sekarang meminta berkas opsional dari Hugging Face saat bootstrap, termasuk CSV evaluasi.
- Jika CSV evaluasi tidak tersedia, tab evaluasi menampilkan instruksi pemulihan dan tidak menghentikan fungsi pencarian.
- README diperbarui agar sesuai dengan fitur yang tersedia.

## 4. Pemeriksaan Data yang Digunakan Dashboard

Berdasarkan berkas dalam proyek:
- Dataset: 118 dokumen (`D1`–`D118`).
- Model embedding: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
- Dimensi embedding: 384.
- Artefak ringkasan: 8 baris (4 metode × 2 nilai K).
- Artefak per query: 80 baris (10 query × 4 metode × 2 nilai K).
- Artefak kualitatif: 40 baris.
- Metrik evaluasi yang tersedia: Precision@K, Recall@K, F1@K, MRR, MAP, dan rata-rata hasil yang belum dinilai.

Nilai terbaik yang terlihat pada ringkasan evaluasi saat audit:
- MAP tertinggi: Hybrid RRF pada K=5 (0,8500).
- F1@K tertinggi: BM25 pada K=10 (0,6729).

Angka tersebut ditampilkan sebagai hasil evaluasi yang sudah tersimpan; dashboard tidak mengubah atau mengklaim menghitung ulang hasil penelitian.

## 5. Rekomendasi Fitur Lanjutan

| Fitur | Manfaat | Prioritas |
|---|---|---|
| Filter tanggal crawling | Membatasi pencarian/analisis pada periode tertentu jika metadata tanggal valid. | Tinggi |
| Pencarian lanjutan (AND/OR/frasa) | Memberi kontrol query untuk metode leksikal dan memudahkan eksperimen. | Sedang |
| Explainability skor | Menjelaskan kontribusi term BM25/TF-IDF atau peringkat tiap komponen pada RRF. | Tinggi |
| Detail artikel | Modal/halaman detail yang menampilkan isi artikel, metadata, dan tautan sumber. | Sedang |
| Simpan/ekspor riwayat | Mengunduh histori query untuk dokumentasi pengujian. | Sedang |
| Uji query contoh | Tombol query contoh untuk demonstrasi terarah dan konsisten. | Tinggi |
| Visualisasi irisan relevansi | Grafik jumlah relevan/tidak relevan per query dan metode. | Sedang |
| Monitoring kesehatan indeks | Menampilkan kesesuaian jumlah dokumen, dimensi embedding, dan status artefak. | Tinggi |
| Aksesibilitas | Kontras, label kontrol yang konsisten, navigasi keyboard, dan tampilan mobile. | Sedang |
| Pengaturan threshold skor | Menyaring hasil berdasarkan skor, dengan penjelasan bahwa skor antar-metode tidak langsung sebanding. | Rendah |

## 6. Catatan dan Batasan Audit

- Pemeriksaan sintaks `src/app.py` berhasil menggunakan `py_compile`.
- Lingkungan audit ini tidak memiliki paket Streamlit terpasang, sehingga interaksi UI, rendering grafik, dan smoke test browser tidak dapat dijalankan di sini.
- Karena itu, perbaikan ini merupakan audit kode dan artefak secara statis; perlu uji manual lokal setelah dependensi diinstal.
- File metrik dashboard bergantung pada artefak evaluasi yang tersedia di direktori `index/` atau dapat diunduh dari Hugging Face.
- Riwayat pencarian disimpan di `st.session_state`, sehingga tidak persisten setelah sesi berakhir.
- Dashboard menampilkan metrik evaluasi yang sudah dihitung; proses evaluasi tetap dilakukan melalui `python src/run_evaluation.py`.

## 7. Cara Uji Manual

Jalankan:

```bash
pip install -r requirements.txt
streamlit run src/app.py
```

Periksa:
1. Ketiga tab muncul dan dapat dibuka.
2. Lakukan pencarian dengan keempat metode.
3. Bandingkan dua metode berbeda; pastikan pilihan metode yang sama ditolak.
4. Uji query kosong dan query yang tidak menghasilkan dokumen.
5. Unduh hasil pencarian CSV.
6. Pastikan ringkasan metrik menampilkan 4 metode dan K=5/K=10.
7. Pilih query dan K pada bagian kinerja per query.
8. Buka contoh retrieval kualitatif.
9. Filter judul pada tab Dataset.
10. Uji aplikasi saat file evaluasi tidak ada; pencarian tetap harus bisa dipakai.

## Pembaruan UI modern

Pada revisi lanjutan, `src/app.py` mendapatkan sistem desain visual yang lebih modern: hero banner, KPI cards, sidebar gelap, tab yang konsisten, form dan tabel dengan sudut membulat, tipografi DM Sans/Manrope, serta palet indigo/navy. Perubahan ini berada di lapisan presentasi dan tidak mengubah algoritma retrieval, ranking, atau nilai evaluasi. Prompt desain yang dapat dipakai ulang tersedia di `PROMPT_UI_MODERN.md`.

Validasi teknis yang dilakukan pada revisi ini: `python -m py_compile src/app.py` berhasil. Pengujian interaksi browser/visual belum dijalankan di lingkungan ini.
