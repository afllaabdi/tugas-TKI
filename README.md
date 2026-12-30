# Tugas 3 — Modern Information Retrieval

Proyek pencarian berita teknologi Indonesia (118 dokumen) yang membandingkan TF-IDF Cosine Similarity, BM25 Okapi, Semantic Search berbasis Sentence Transformers, dan Hybrid Search dengan Reciprocal Rank Fusion (RRF).

## 1. Instalasi

Disarankan menggunakan Python 3.12 dan virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Jika Jupyter belum tersedia di environment tersebut, instal juga:

```powershell
pip install jupyter
```

Model embedding default: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

## 2. Membangun Embedding (Opsional)

Artefak embedding sudah tersedia di `index/doc_embeddings.npy` dan `index/semantic_meta.json`. Untuk membangun ulang dari awal:

```powershell
python src/semantic_search.py --build
```

## 3. Menjalankan Notebook

Jalankan Jupyter dari root folder proyek, lalu buka `Tugas_3_Modern_IR.ipynb`:

```powershell
jupyter notebook Tugas_3_Modern_IR.ipynb
```

Atau buka file yang sama melalui VS Code / JupyterLab, lalu pilih **Run All**. Notebook mencakup setup library, inspeksi dataset, Semantic Search Top-5, perbandingan empat metode pada dua query, evaluasi kuantitatif K=5 dan K=10, grafik matplotlib, serta catatan keterbatasan.

## 4. Menjalankan Prototipe Streamlit

```powershell
streamlit run src/app.py
```

Prototipe menyediakan pilihan Semantic Search, Hybrid Search RRF, BM25, TF-IDF Cosine, dan mode Bandingkan Metode (Side-by-Side).

## 5. Evaluasi

```powershell
python src/run_evaluation.py
```

Hasil evaluasi ditulis ke `index/t3_evaluation_summary.csv`, `index/t3_evaluation_per_query.csv`, dan `index/t3_qualitative_comparison.csv`. Seluruh 49 kandidat baru di `index/evaluation_candidates_new_semantic.csv` telah dilabeli manual (23 relevan, 26 tidak relevan), sehingga total qrels menjadi 176 pasangan query-dokumen dan metrik evaluasi bersifat final. Rekomendasi awal dan hasil validasi tersimpan di `index/evaluation_candidates_new_semantic_recommended.csv` dan `index/evaluation_candidates_new_semantic_validated.csv`.

## Parameter

- BM25 Okapi: `K1 = 1.5` dan `b = 0.75` (lihat `src/retrieval_core.py`).
- Hybrid Search RRF: `k = 60` dengan penggabungan ranking BM25 dan Semantic Search.
- Model embedding: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

## Laporan dan Demo

- `Laporan_Tugas_3.pdf` (dan salinan `Laporan.pdf`): laporan final Tugas 3 berdasarkan hasil evaluasi aktual.
- `Laporan_Tugas_3.docx`: berkas sumber laporan yang dapat disunting.
- `NASKAH_VIDEO_DEMO.md`: naskah demonstrasi video berdurasi sekitar 6 menit 30 detik.
- `FINAL_AUDIT.md`: ringkasan audit kesiapan proyek.

## Catatan Arsip

`src/evaluate_metrics.py` adalah arsip prototipe Streamlit Tugas 2. File tersebut tidak digunakan oleh prototipe Tugas 3 dan dipertahankan hanya untuk keperluan arsip. Laporan Tugas 2 sebelumnya disimpan sebagai `Laporan_Tugas_2.pdf`.
