# Tugas 3 — Modern Information Retrieval

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<GITHUB_USER>/<REPO_NAME>/blob/main/Tugas_3_Modern_IR_Portable.ipynb)
[![Dataset on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-modern--ir--berita--teknologi--id-yellow)](https://huggingface.co/datasets/Nizar-186/modern-ir-berita-teknologi-id)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Deploy%20Ready-FF4B4B?logo=streamlit&logoColor=white)](https://share.streamlit.io/)

Proyek pencarian berita teknologi Indonesia (**118 dokumen**, `D1`–`D118`, sumber `inet.detik.com`) yang membandingkan:
- **TF-IDF Cosine Similarity**
- **BM25 Okapi** (`K1 = 1.5`, `b = 0.75`)
- **Semantic Search** (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensi)
- **Hybrid Search (BM25 + Semantic RRF)** (`k = 60`)

## 📦 Dataset & Artefak (Hugging Face Datasets)

Seluruh dataset dan artefak indeks dihosting secara publik di Hugging Face Datasets:

👉 **https://huggingface.co/datasets/Nizar-186/modern-ir-berita-teknologi-id**

Aplikasi Streamlit (`src/app.py`) dan notebook portabel (`Tugas_3_Modern_IR_Portable.ipynb`) akan **otomatis mengunduh** file yang belum tersedia secara lokal menggunakan `src/data_loader.py` (dengan override opsional melalui environment variable `HF_DATASET_REPO`).

## 🚀 Cara 1-Klik Menjalankan Notebook Portabel

Klik tombol **Open In Colab** di atas (ganti `<GITHUB_USER>/<REPO_NAME>` dengan repo GitHub Anda), atau buka **`Tugas_3_Modern_IR_Portable.ipynb`** di:
- **Google Colab**
- **Kaggle Notebooks**
- **Jupyter / VS Code** (Windows, Linux, macOS)

Lalu pilih **Run All**. Notebook akan otomatis:
1. Mendeteksi environment (Colab / Kaggle / Lokal) dan menginstal dependensi (`sentence-transformers`, `huggingface_hub`, `Sastrawi`, `scikit-learn`, `pandas`, `numpy`, `scipy`, `matplotlib`).
2. Mengunduh dataset & artefak indeks dari Hugging Face Hub jika belum ada secara lokal.
3. Menjalankan inspeksi 118 dokumen, Semantic Search Top-5, perbandingan 4 metode, evaluasi K=5 & K=10, serta grafik perbandingan metrik.

## ☁️ Deployment ke Streamlit Community Cloud

1. Push repositori ini ke GitHub (branch `main`).
2. Buka [share.streamlit.io](https://share.streamlit.io/) dan klik **New app**.
3. Pilih:
   - **Repository**: `<GITHUB_USER>/<REPO_NAME>`
   - **Branch**: `main`
   - **Main file path**: `src/app.py`
4. (Opsional) Jika ingin mengarahkan ke repo dataset Hugging Face lain, tambahkan `HF_DATASET_REPO = "username/repo-name"` di menu **Secrets / Environment variables**.
5. Klik **Deploy**.

## 💻 Menjalankan secara Lokal

Disarankan menggunakan Python 3.10–3.12 dan virtual environment:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Menjalankan aplikasi Streamlit:

```bash
streamlit run src/app.py
```

Menjalankan evaluasi:

```bash
python src/run_evaluation.py
```

Mengunggah ulang dataset & artefak ke Hugging Face Datasets (setelah `hf auth login` atau set `HF_TOKEN`):

```bash
python scripts/upload_to_hf.py
```

## 📁 Struktur Proyek

```text
├── .streamlit/
│   └── config.toml                # Konfigurasi tema Light Mode & server Streamlit
├── data/                          # Dataset crawling & preprocessed (juga tersedia di HF)
├── index/                         # Embedding, TF-IDF, inverted index, hasil evaluasi (juga di HF)
├── scripts/
│   └── upload_to_hf.py            # Script upload dataset & artefak ke Hugging Face Hub
├── src/
│   ├── app.py                     # Aplikasi web Streamlit (auto-download dari HF)
│   ├── data_loader.py             # Helper pengunduh otomatis dari Hugging Face Hub
│   ├── preprocessing.py           # Pipeline preprocessing Bahasa Indonesia (Sastrawi)
│   ├── retrieval_core.py          # Implementasi TF-IDF Cosine, BM25 Okapi, Hybrid RRF
│   ├── semantic_search.py         # Embedding & pencarian semantik Sentence Transformers
│   ├── hybrid_search.py           # Wrapper Hybrid Search RRF
│   └── run_evaluation.py          # Evaluasi K=5 & K=10 (Precision, Recall, F1, MRR, MAP)
├── Tugas_3_Modern_IR.ipynb        # Notebook asli Tugas 3
├── Tugas_3_Modern_IR_Portable.ipynb # Notebook portabel (Colab/Kaggle/Lokal, Run All)
└── requirements.txt               # Dependensi Linux/Cloud-compatible
```

## Parameter

- **BM25 Okapi**: `K1 = 1.5`, `b = 0.75`
- **Hybrid Search RRF**: `k = 60` (BM25 + Semantic Search)
- **Model embedding**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensi)

## Evaluasi & Dokumen Pendukung

- Total qrels: **176 pasangan query-dokumen** (127 kandidat klasik + 49 kandidat semantic/hybrid berlabel manual).
- Ringkasan metrik tersimpan di `index/t3_evaluation_summary.csv`, per query di `index/t3_evaluation_per_query.csv`, dan perbandingan kualitatif di `index/t3_qualitative_comparison.csv`.
- Laporan: `Laporan_Tugas_3.pdf` / `Laporan_Tugas_3.docx`.
