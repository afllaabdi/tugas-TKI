# NASKAH VIDEO DEMO TUGAS 3
## Modern Information Retrieval

**Target durasi:** 5–7 menit  
**Format:** Screen recording dengan narasi dua mahasiswa.

### Pembagian peran

- **Mahasiswa A:** Membuka proyek, menjelaskan dataset dan prapemrosesan, mendemonstrasikan TF-IDF dan BM25, serta mencoba pencarian leksikal pada Streamlit.
- **Mahasiswa B:** Menjelaskan Semantic Search dan Hybrid RRF, memaparkan hasil evaluasi, mendemonstrasikan pencarian semantik dan hibrida, serta menutup presentasi.

---

## Segmen 1 — Pengenalan Proyek (0:00–0:35)

**Pembicara:** Mahasiswa A  
**Tampilan:** Halaman judul atau folder proyek.

**Narasi Mahasiswa A:**

"Halo semuanya. Pada video kali ini, kami akan mendemonstrasikan hasil pengerjaan Tugas 3 mata kuliah Temu Kembali Informasi.

Saya [Nama A], bersama rekan saya [Nama B].

Dalam proyek ini, kami mencoba membandingkan empat metode pencarian informasi atau Information Retrieval pada kumpulan berita teknologi Indonesia.

Metode yang kami gunakan adalah TF-IDF Cosine Similarity, BM25 Okapi, Semantic Search menggunakan Sentence Transformers, dan Hybrid Search dengan metode Reciprocal Rank Fusion atau RRF.

Di video ini, kami akan menjelaskan dataset yang digunakan, cara kerja setiap metode, hasil evaluasinya, dan tentunya mencoba langsung dashboard pencarian yang sudah kami buat menggunakan Streamlit."

---

## Segmen 2 — Dataset dan Prapemrosesan (0:35–1:20)

**Pembicara:** Mahasiswa A  
**Tampilan:** Notebook `Tugas_3_Modern_IR.ipynb`.

**Narasi Mahasiswa A:**

"Sebelum masuk ke metode pencarian, kita lihat dulu dataset yang digunakan.

Dataset kami terdiri dari 118 artikel berita teknologi Indonesia yang berasal dari situs inet.detik.com.

Setiap artikel memiliki beberapa informasi, seperti ID dokumen, judul, URL, isi berita, dan tanggal crawling.

Sebelum digunakan, data melalui beberapa tahap prapemrosesan. Mulai dari membersihkan tag HTML, normalisasi teks, mengubah seluruh huruf menjadi huruf kecil, menghapus stopword bahasa Indonesia, sampai melakukan stemming menggunakan library Sastrawi.

Hasil dari proses ini disimpan dalam kolom `text_preprocessed`, yang kemudian digunakan sebagai dasar untuk membangun indeks pencarian."

**Lanjutan narasi:**

"Dari hasil pemeriksaan dataset, terdapat 118 dokumen dengan delapan kolom. Kolom-kolom utama yang digunakan juga tidak memiliki nilai kosong.

Untuk indeks leksikal, kami memperoleh 4.912 term unik dengan total 41.436 token dan rata-rata panjang dokumen sekitar 351 token.

Selain itu, kami juga membuat embedding berdimensi 384 menggunakan model `paraphrase-multilingual-MiniLM-L12-v2` untuk kebutuhan Semantic Search.

Selanjutnya, kita masuk ke metode pencariannya."

---

## Segmen 3 — Demonstrasi Metode Pencarian (1:20–2:55)

**Pembicara:** Mahasiswa A, dilanjutkan Mahasiswa B.  
**Tampilan:** Notebook dan tabel hasil pencarian Top-5.

### 3A. TF-IDF dan BM25 (1:20–2:10)

**Narasi Mahasiswa A:**

"Pertama, kita coba dua metode pencarian berbasis kata, yaitu TF-IDF dan BM25.

Sebagai contoh, kami menggunakan query 'kecerdasan buatan'.

Pada metode TF-IDF Cosine Similarity, sistem akan mengubah query dan dokumen menjadi representasi vektor berdasarkan bobot setiap kata. Setelah itu, sistem menghitung tingkat kemiripannya menggunakan cosine similarity.

Dari hasil pencarian, dokumen D79 berada di peringkat pertama.

Selanjutnya, kita coba menggunakan BM25.

Berbeda dengan TF-IDF, BM25 juga mempertimbangkan frekuensi kemunculan kata, panjang dokumen, dan saturasi frekuensi kata.

Dengan query yang sama, BM25 juga menempatkan D79 di peringkat pertama, tetapi urutan dokumen berikutnya berbeda.

Jadi, meskipun keduanya sama-sama menggunakan pendekatan leksikal, cara masing-masing metode memberikan skor dan mengurutkan dokumen tidak sepenuhnya sama."

### 3B. Semantic Search dan Hybrid RRF (2:10–2:55)

**Narasi Mahasiswa A:**

"Selain dua metode tadi, kami juga menguji Semantic Search dan Hybrid RRF.

Pada Semantic Search, sistem tidak hanya mencari kesamaan kata secara langsung, tetapi juga memperhitungkan kemiripan makna antara query dan isi dokumen.

Untuk query 'kecerdasan buatan', Semantic Search menghasilkan urutan dokumen D21, D23, D35, D4, dan D34.

Sementara itu, Hybrid RRF menggabungkan hasil peringkat dari BM25 dan Semantic Search. Hasilnya adalah D34, D21, D67, D68, dan D79."

**Narasi Mahasiswa B:**

"Kalau kita menggunakan query lain, yaitu 'smartphone', hasilnya juga cukup menarik.

Pada lima hasil teratas, keempat metode sama-sama menampilkan dokumen yang dinilai relevan, meskipun urutan peringkatnya berbeda.

Dari sini kita bisa melihat bahwa setiap metode memiliki cara tersendiri dalam menemukan dan mengurutkan dokumen.

Perbedaan tersebut kemudian kami ukur lebih lanjut melalui proses evaluasi."

---

## Segmen 4 — Hasil dan Evaluasi (2:55–4:25)

**Pembicara:** Mahasiswa B  
**Tampilan:** Tabel evaluasi dan grafik pada notebook atau laporan.

**Narasi Mahasiswa B:**

"Selanjutnya, saya akan menjelaskan hasil evaluasi dari keempat metode yang sudah kami uji.

Evaluasi dilakukan menggunakan sepuluh query pengujian dengan ground truth yang diperoleh melalui proses pelabelan relevansi secara manual.

Secara keseluruhan, terdapat 176 pasangan query dan dokumen dalam qrels final. Jumlah tersebut terdiri dari 127 pasangan dari pool awal dan 49 kandidat tambahan yang diperoleh dari Semantic Search dan Hybrid RRF.

Dari 49 kandidat tambahan tersebut, 23 dinilai relevan dan 26 lainnya tidak relevan. Seluruh kandidat sudah melalui proses penilaian, sehingga tidak ada dokumen yang belum memiliki label relevansi."

**Lanjutan narasi:**

"Kalau kita lihat hasil pada K sama dengan 5, Hybrid RRF mendapatkan Precision tertinggi sebesar 0,82 dan F1 sebesar 0,5280.

Hybrid RRF juga memperoleh MAP tertinggi sebesar 0,8500 dan MRR sebesar 1,0000.

Sementara itu, TF-IDF Cosine memiliki Recall@5 tertinggi, yaitu 0,4115.

Pada K sama dengan 10, hasilnya sedikit berbeda. BM25 memperoleh Recall tertinggi sebesar 0,7126 dan F1 tertinggi sebesar 0,6729.

Untuk MAP@10, Hybrid RRF masih menjadi yang tertinggi dengan nilai 0,8082. Sementara Precision@10 tertinggi diperoleh TF-IDF Cosine dan BM25, yang sama-sama mendapatkan nilai 0,74."

**Lanjutan narasi:**

"Dari hasil tersebut, kita bisa melihat bahwa tidak ada satu metode yang selalu unggul pada semua metrik.

Hybrid RRF menunjukkan performa yang baik ketika jumlah hasil yang ditampilkan lebih sedikit, sedangkan BM25 unggul pada Recall dan F1 untuk K sama dengan 10.

TF-IDF juga menunjukkan hasil yang kompetitif, sementara Semantic Search memiliki performa yang baik pada beberapa query tertentu, seperti keamanan siber dan jaringan komputer.

Jadi, pemilihan metode terbaik juga perlu disesuaikan dengan kebutuhan pencariannya."

---

## Segmen 5 — Demonstrasi Dashboard Streamlit (4:25–6:05)

**Pembicara:** Mahasiswa B dan Mahasiswa A.  
**Tampilan:** Jalankan dashboard Streamlit di browser.

### 5A. Halaman Utama dan Pencarian Leksikal (4:25–5:05)

**Narasi Mahasiswa B:**

"Setelah melihat proses dan hasil evaluasinya, sekarang kita coba langsung prototipe aplikasi yang sudah kami buat menggunakan Streamlit.

Untuk menjalankannya, kita menggunakan perintah `streamlit run src/app.py`.

Pada halaman utama, terdapat dua bagian utama, yaitu Pencarian dan Evaluasi. Di bagian sidebar juga tersedia informasi mengenai model embedding, konstanta RRF, dan sumber artefak yang digunakan.

Di halaman Pencarian, pengguna bisa memilih beberapa metode, yaitu TF-IDF Cosine Similarity, BM25 Okapi, Semantic Search, Hybrid Search RRF, atau membandingkan dua metode sekaligus.

Sekarang kita coba salah satu metode pencariannya."

**Narasi Mahasiswa A:**

"Di sini saya akan mencoba TF-IDF Cosine Similarity dengan memasukkan query 'kecerdasan buatan'.

Setelah menekan tombol Cari Dokumen, sistem akan menampilkan hasil pencarian berdasarkan peringkatnya.

Informasi yang ditampilkan meliputi judul artikel, ID dokumen, skor kemiripan, cuplikan isi artikel, dan tautan menuju artikel aslinya.

Kita juga bisa melihat kata-kata yang sesuai dengan query melalui sorotan pada cuplikan artikel.

Sekarang saya ganti metodenya menjadi BM25 dengan query yang sama. Terlihat bahwa skor dan urutan hasil pencariannya berbeda.

Kalau hasilnya ingin disimpan, kita juga bisa mengunduhnya dalam format CSV."

### 5B. Semantic Search, Hybrid RRF, dan Perbandingan (5:05–6:05)

**Narasi Mahasiswa B:**

"Selanjutnya, kita coba Semantic Search dan Hybrid Search RRF.

Saya pilih Hybrid Search RRF, kemudian memasukkan query 'perkembangan internet'.

Hasil yang ditampilkan merupakan hasil penggabungan peringkat dari BM25 dan Semantic Search menggunakan metode RRF.

Selain memilih satu metode, kita juga menyediakan fitur Bandingkan Metode.

Sebagai contoh, kita pilih TF-IDF Cosine sebagai Metode A dan Semantic Search sebagai Metode B, lalu memasukkan query 'smartphone'.

Setelah dijalankan, kedua metode akan menampilkan hasil pencarian secara berdampingan. Dengan begitu, pengguna bisa lebih mudah melihat perbedaan urutan dan hasil dokumen dari masing-masing metode."

**Lanjutan narasi:**

"Terakhir, kita masuk ke halaman Evaluasi.

Di halaman ini, pengguna dapat melihat ringkasan metrik, grafik perbandingan performa, tabel hasil evaluasi, kinerja setiap query, dan contoh hasil pencarian.

Nilai evaluasi yang ditampilkan di dashboard diambil dari artefak evaluasi yang sudah tersimpan, sehingga antarmuka tidak menghitung ulang hasil evaluasi."

---

## Segmen 6 — Kesimpulan dan Penutup (6:05–6:40)

**Pembicara:** Mahasiswa A, kemudian Mahasiswa B.  
**Tampilan:** Kembali ke halaman ringkasan atau notebook.

**Narasi Mahasiswa A:**

"Jadi, dari seluruh proses yang sudah kami lakukan, kami berhasil membangun sistem temu kembali informasi yang terdiri dari tahap prapemrosesan, pembangunan indeks, empat metode pencarian, evaluasi, sampai implementasi dalam bentuk dashboard Streamlit.

Berdasarkan hasil pengujian, Hybrid RRF unggul pada Precision@5, F1@5, MAP@5, dan MAP@10. Sementara itu, BM25 unggul pada Recall@10 dan F1@10.

TF-IDF Cosine juga menunjukkan hasil yang kompetitif, sedangkan Semantic Search membantu menemukan dokumen berdasarkan kemiripan makna."

**Narasi Mahasiswa B:**

"Namun, proyek ini masih memiliki beberapa keterbatasan, seperti jumlah dokumen yang relatif terbatas, yaitu 118 artikel, jumlah query pengujian yang masih terbatas, serta ground truth yang dibangun berdasarkan pooled candidate dan penilaian relevansi manual.

Untuk pengembangan selanjutnya, koleksi dokumen dan jumlah query bisa diperluas. Selain itu, kita juga dapat mencoba model embedding lain serta melakukan penyetelan parameter BM25 dan strategi reranking.

Demikian demonstrasi proyek Tugas 3 dari kelompok kami. Terima kasih sudah menyaksikan. Sampai jumpa."

---

## Checklist Sebelum Rekaman

- [ ] Durasi video berada di antara 5–7 menit.
- [ ] Kedua mahasiswa mendapatkan bagian narasi.
- [ ] Struktur folder proyek ditampilkan.
- [ ] Dataset 118 artikel dijelaskan.
- [ ] Tahapan prapemrosesan dijelaskan.
- [ ] Keempat metode pencarian didemonstrasikan.
- [ ] Hasil evaluasi ditampilkan.
- [ ] Dashboard Streamlit dijalankan.
- [ ] Fitur Bandingkan Metode diperlihatkan.
- [ ] Hasil pencarian dapat ditampilkan dengan jelas.
- [ ] Tidak ada angka evaluasi yang berbeda dari hasil final notebook.
- [ ] Suara kedua pembicara terdengar jelas.
- [ ] Tampilan layar dapat dibaca dengan nyaman.