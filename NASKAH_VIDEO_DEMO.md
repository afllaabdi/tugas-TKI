# Naskah Video Demo Tugas 3 — Modern Information Retrieval

**Target durasi:** 5–7 menit (estimasi naskah ini ±6 menit 30 detik)  
**Format:** rekaman layar (screen recording) dengan narasi suara  
**Persiapan sebelum merekam:**
- Buka folder proyek di file explorer dan tampilkan struktur folder `data/`, `index/`, `src/`, `README.md`, serta `Tugas_3_Modern_IR.ipynb`.
- Pastikan Jupyter Notebook dan Streamlit sudah berjalan atau siap dijalankan.
- Gunakan ukuran font yang nyaman dibaca (minimal 14–16 pt untuk editor/notebook).
- Rekam dalam resolusi 1080p; pastikan kursor dan menu yang ditunjuk terlihat jelas.
- Tutup notifikasi dan aplikasi lain agar rekaman bersih.

---

## Segmen 1 — Pengenalan Proyek (0:00–0:35)

**Tampilan layar:** Halaman depan folder proyek atau halaman judul laporan.

**Narasi:**
"Selamat datang dalam demonstrasi Tugas 3 mata kuliah Temu Kembali Informasi. Proyek ini membandingkan empat pendekatan Modern Information Retrieval pada koleksi berita teknologi Indonesia: TF-IDF Cosine Similarity, BM25 Okapi, Semantic Search berbasis Sentence Transformers, dan Hybrid Search dengan Reciprocal Rank Fusion atau RRF. Tujuan demonstrasi ini adalah memperlihatkan dataset, keempat metode pencarian, hasil evaluasi kuantitatif, perbandingan hasilnya, serta prototipe antarmuka Streamlit yang telah dibangun."

**Poin yang ditunjukkan:** Struktur folder proyek: `src/`, `index/`, `data/`, notebook, dan laporan.

---

## Segmen 2 — Penjelasan Dataset (0:35–1:15)

**Tampilan layar:** Buka `Tugas_3_Modern_IR.ipynb`, tampilkan sel 2–4 (setup, load dataset) atau jalankan bagian inspeksi dataset.

**Narasi:**
"Dataset yang digunakan adalah 118 artikel berita teknologi Indonesia dari inet.detik.com yang telah masuk tahap prapemrosesan. Setiap dokumen memiliki `doc_id`, judul, URL, konten, dan tanggal crawling. Pada tahap prapemrosesan, teks dibersihkan dari HTML, dinormalisasi, diubah ke huruf kecil, dihapus stopword bahasa Indonesia, lalu di-stemming dengan Sastrawi. Hasilnya adalah kolom `text_preprocessed` yang menjadi dasar indeks leksikal."
"Tampilan notebook menunjukkan jumlah dokumen 118, jumlah kolom delapan, serta tidak ada nilai kosong pada `doc_id`, judul, konten, dan teks terpemrosesan. Dari indeks diperoleh 4.912 term unik, total 41.436 token, dan rata-rata panjang dokumen 351,15 token. Untuk Semantic Search, dibuat embedding 384 dimensi dengan model `paraphrase-multilingual-MiniLM-L12-v2`."

**Jika tidak ingin menjalankan ulang:** tampilkan output sel yang sudah tersimpan, lalu tunjukkan file `data/dataset_preprocessed.csv` dan `index/semantic_meta.json` sekilas.

---

## Segmen 3 — Demonstrasi Empat Metode Pencarian (1:15–2:45)

### 3a. Semantic Search Top-5 (1:15–1:45)

**Tampilan layar:** Sel 8 notebook (`search_semantic("data center", top_k=5)`) dan tabel hasilnya.

**Narasi:**
"Pertama, kita lihat Semantic Search. Query 'data center' diubah menjadi embedding dengan model Sentence Transformers, lalu dibandingkan dengan embedding seluruh dokumen menggunakan cosine similarity. Tabel menampilkan lima dokumen teratas beserta skor kemiripan dan cuplikan artikel. Perhatikan bahwa pendekatan ini tidak bergantung pada kecocokan kata secara persis, melainkan pada kedekatan makna di ruang vektor."

### 3b. Perbandingan Top-5: TF-IDF, BM25, Semantic, Hybrid RRF (1:45–2:45)

**Tampilan layar:** Sel 11 dan 12 notebook (`collect_topk("kecerdasan buatan", k=5)` dan `collect_topk("smartphone", k=5)`).

**Narasi:**
"Bagian ini membandingkan hasil Top-5 keempat metode pada dua query contoh. Untuk query 'kecerdasan buatan', TF-IDF Cosine, BM25, Semantic Search, dan Hybrid RRF masing-masing menampilkan lima dokumen teratas. Terlihat bahwa hasil leksikal dan semantic dapat berbeda: TF-IDF menempatkan D79 di peringkat pertama, BM25 menempatkan D79 lalu D55, Semantic Search menempatkan D21, D23, D35, D4, dan D34, sedangkan Hybrid RRF menggabungkan peringkat BM25 dan Semantic sehingga menempatkan D34, D21, D67, D68, dan D79 di lima peringkat teratas."
"Untuk query 'smartphone', seluruh dokumen pada lima peringkat teratas keempat metode berlabel relevan, meskipun urutannya berbeda. Ini menunjukkan bahwa pada query yang spesifik, keempat pendekatan dapat bekerja baik, tetapi susunan peringkatnya tetap berbeda. Perbedaan susunan inilah yang kemudian diukur secara kuantitatif."

**Catatan:** angka dan daftar dokumen di atas sesuai output aktual notebook setelah pelabelan final. Jika notebook dijalankan ulang, angka dapat tampil dengan format tabel yang sama.

---

## Segmen 4 — Perbandingan Hasil dan Evaluasi (2:45–4:15)

**Tampilan layar:** Sel 14 notebook (tabel ringkasan evaluasi) dan sel 16 (grafik). Bisa juga buka `Laporan_Tugas_3.pdf` bagian Hasil dan Pembahasan.

**Narasi:**
"Evaluasi dilakukan pada sepuluh query uji dengan ground truth hasil pelabelan manual. Total qrels final adalah 176 pasangan query-dokumen, terdiri atas 127 pasangan dari pool awal dan 49 kandidat baru dari Semantic Search dan Hybrid RRF. Dari 49 kandidat baru, 23 dinilai relevan dan 26 tidak relevan. Seluruh kandidat sudah berlabel sehingga rata-rata dokumen belum terlabel atau `avg_unjudged` bernilai nol untuk semua metode."
"Pada K=5, Hybrid RRF memperoleh Precision tertinggi 0,82, F1 tertinggi 0,5280, MAP tertinggi 0,8500, dan MRR 1,0000. TF-IDF Cosine memiliki Recall@5 tertinggi 0,4115. Pada K=10, BM25 memperoleh Recall tertinggi 0,7126 dan F1 tertinggi 0,6729. Hybrid RRF memiliki MAP@10 tertinggi 0,8082 dan MRR 1,0000, sedangkan TF-IDF Cosine dan BM25 sama-sama memperoleh Precision@10 tertinggi 0,74. Semantic Search memiliki Precision@10 0,68 dan MAP@10 0,7272."
"Grafik batang memperlihatkan bahwa tidak ada satu metode yang unggul pada semua metrik. Hybrid RRF kuat pada daftar hasil pendek K=5, BM25 unggul pada recall K=10, TF-IDF memiliki MRR sempurna, sedangkan Semantic Search unggul pada beberapa query tertentu seperti keamanan siber dan jaringan komputer. Perbandingan per query juga menunjukkan kelemahan BM25 pada query 'jaringan komputer' dengan Precision@5 nol, sementara TF-IDF mencapai Precision@10 0,80 pada query tersebut."

**Tampilan tambahan (opsional):** tunjukkan grafik per query Precision@10 di halaman laporan.

---

## Segmen 5 — Demonstrasi Prototipe Streamlit (4:15–5:35)

**Tampilan layar:** Jalankan `streamlit run src/app.py`, buka browser pada alamat lokal yang muncul.

**Narasi:**
"Selanjutnya kita jalankan prototipe Streamlit dengan perintah `streamlit run src/app.py`. Halaman utama menampilkan judul, jumlah dokumen, model embedding, dan konstanta RRF. Di sidebar tersedia pilihan metode: Semantic Search, Hybrid Search RRF, BM25 Okapi, TF-IDF Cosine Similarity, dan Bandingkan Metode."
"Kita coba query 'kecerdasan buatan' dengan metode TF-IDF Cosine. Hasil menampilkan peringkat, judul, `doc_id`, skor cosine, cuplikan artikel dengan sorotan term query, dan tautan ke artikel asli. Sekarang kita ganti ke BM25 Okapi untuk query yang sama; perhatikan skor dan urutan yang ditampilkan berbeda."
"Kemudian kita pilih Hybrid Search RRF dan jalankan query 'perkembangan internet'. Skor yang ditampilkan adalah skor fusi RRF. Terakhir, kita pilih mode Bandingkan Metode, misalnya TF-IDF Cosine sebagai Metode A dan Semantic Search sebagai Metode B, lalu jalankan query 'smartphone'. Dua kolom hasil akan ditampilkan berdampingan sehingga perbedaan peringkat dapat diamati secara langsung."

**Tampilan yang perlu diperlihatkan:**
1. Sidebar dan pilihan metode.
2. Minimal satu hasil untuk TF-IDF atau BM25.
3. Minimal satu hasil Semantic Search atau Hybrid RRF.
4. Mode Bandingkan Metode dengan dua kolom.

---

## Segmen 6 — Kesimpulan dan Penutup (5:35–6:30)

**Tampilan layar:** Kembali ke notebook bagian ringkasan/laporan atau halaman ringkasan.

**Narasi:**
"Kesimpulan dari demonstrasi ini: pipeline Tugas 3 telah berhasil membangun prapemrosesan, indeks terbalik, matriks TF-IDF, embedding semantic, empat metode retrieval, evaluasi, dan prototipe Streamlit. Berdasarkan evaluasi final pada sepuluh query, Hybrid RRF unggul pada Precision@5, F1@5, MAP@5, dan MAP@10, sedangkan BM25 unggul pada Recall@10 dan F1@10. TF-IDF Cosine memiliki MRR sempurna dan Precision@10 yang kompetitif, sementara Semantic Search kompetitif pada beberapa query spesifik."
"Keterbatasan penelitian ini antara lain jumlah dokumen yang terbatas, yaitu 118 artikel, jumlah query yang terbatas, ground truth berbasis pooled candidate, dan penilaian relevansi manual yang dapat dipengaruhi subjektivitas. Pengembangan selanjutnya dapat memperluas koleksi dan query, mencoba model embedding lain, serta melakukan penyetelan parameter BM25 dan strategi reranking. Terima kasih telah menyaksikan demonstrasi Tugas 3 ini."

---

## Ringkasan Durasi

| Segmen | Perkiraan durasi |
|---|---|
| 1. Pengenalan proyek | 35 detik |
| 2. Penjelasan dataset | 40 detik |
| 3. Demonstrasi empat metode | 1 menit 30 detik |
| 4. Perbandingan hasil dan evaluasi | 1 menit 30 detik |
| 5. Demonstrasi prototipe Streamlit | 1 menit 20 detik |
| 6. Kesimpulan dan penutup | 55 detik |
| **Total** | **±6 menit 30 detik** |

## Checklist Sebelum Upload

- [ ] Video berdurasi 5–7 menit.
- [ ] Menampilkan notebook dan prototipe Streamlit.
- [ ] Menyebut dataset 118 dokumen dan empat metode.
- [ ] Menampilkan hasil evaluasi terbaru (Hybrid RRF P@5 0,82; MAP@10 0,8082; BM25 Recall@10 0,7126).
- [ ] Tidak ada angka Tugas 2 yang disebut sebagai hasil Tugas 3.
- [ ] Suara jelas dan layar mudah dibaca.
