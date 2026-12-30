"""Upload dataset and retrieval index artifacts to Hugging Face Datasets.

Usage:
    python scripts/upload_to_hf.py

Authentication:
    Set HF_TOKEN environment variable OR login first via `hf auth login`.
    No token is hardcoded in this script.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
REPO_NAME = "modern-ir-berita-teknologi-id"

FILES_TO_UPLOAD: list[str] = [
    # Raw & preprocessed datasets
    "data/dataset_crawling_ir.csv",
    "data/dataset_preprocessed.csv",
    # Dense semantic embedding artifacts
    "index/doc_embeddings.npy",
    "index/semantic_meta.json",
    # Sparse TF-IDF & BM25 inverted index artifacts
    "index/tfidf_matrix.npz",
    "index/vocabulary.json",
    "index/idf_statistics.csv",
    "index/document_order.json",
    "index/inverted_index.json",
    # Evaluation & qrels artifacts
    "index/evaluation_candidates.csv",
    "index/evaluation_candidates_new_semantic.csv",
    "index/t3_evaluation_per_query.csv",
    "index/t3_evaluation_summary.csv",
    "index/t3_qualitative_comparison.csv",
]


def build_dataset_card(repo_id: str) -> str:
    return f"""---
language:
- id
license: mit
task_categories:
- text-retrieval
- feature-extraction
pretty_name: Modern IR Berita Teknologi Indonesia (inet.detik.com)
size_categories:
- n<1K
tags:
- information-retrieval
- semantic-search
- bm25
- tf-idf
- hybrid-search
- rrf
- indonesian
- sentence-transformers
---

# Modern IR Berita Teknologi Indonesia

Dataset dan artefak indeks untuk proyek **Tugas 3 — Modern Information Retrieval** yang membandingkan:
- **TF-IDF Cosine Similarity**
- **BM25 Okapi** (`K1 = 1.5`, `b = 0.75`)
- **Semantic Search** (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensi)
- **Hybrid Search (BM25 + Semantic RRF)** (`k = 60`)

## Sumber Data

- **Sumber**: Artikel berita teknologi berbahasa Indonesia dari [inet.detik.com](https://inet.detik.com/)
- **Jumlah dokumen**: 118 dokumen (`D1`–`D118`)
- **Bahasa**: Indonesia

## Struktur File

```text
data/
├── dataset_crawling_ir.csv       # Dataset mentah hasil crawling (118 x 5)
└── dataset_preprocessed.csv      # Dataset bersih + stemming Sastrawi (118 x 8)

index/
├── doc_embeddings.npy            # Matriks embedding ternormalisasi (118 x 384, float32)
├── semantic_meta.json            # Metadata model embedding & urutan doc_id
├── tfidf_matrix.npz              # Sparse TF-IDF matrix (scipy CSR)
├── vocabulary.json               # Daftar/mapping vocabulary TF-IDF
├── idf_statistics.csv            # Nilai IDF per term
├── document_order.json           # Urutan doc_id sesuai baris tfidf_matrix
├── inverted_index.json           # Inverted index & panjang dokumen untuk BM25
├── evaluation_candidates.csv     # Pool kandidat qrels klasik (127 pasangan)
├── evaluation_candidates_new_semantic.csv  # Kandidat baru semantic/hybrid (49 pasangan)
├── t3_evaluation_per_query.csv   # Hasil evaluasi per query (K=5 & K=10)
├── t3_evaluation_summary.csv     # Ringkasan metrik evaluasi (P, R, F1, MRR, MAP)
└── t3_qualitative_comparison.csv # Perbandingan kualitatif antar metode
```

## Skema Kolom Dataset

### `data/dataset_crawling_ir.csv` (118 baris, 5 kolom)
- `doc_id`: ID unik dokumen (`D1`–`D118`)
- `title`: Judul artikel berita
- `url`: Tautan sumber artikel `inet.detik.com`
- `content`: Isi teks artikel mentah
- `crawl_date`: Tanggal crawling data

### `data/dataset_preprocessed.csv` (118 baris, 8 kolom)
Memuat seluruh kolom di atas ditambah:
- `title_preprocessed`: Judul setelah case folding, stopword removal, dan stemming Sastrawi
- `content_preprocessed`: Konten setelah preprocessing Sastrawi
- `text_preprocessed`: Gabungan teks terproses untuk indexing leksikal

## Model Embedding

- **Model**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Dimensi**: `384` (L2-normalized, `float32`)
- **Input teks**: `title + '. ' + content` (teks natural, tanpa stemming)

## Cara Mengunduh dengan Python

```python
from huggingface_hub import hf_hub_download, snapshot_download

# Unduh seluruh file dataset & indeks
local_dir = snapshot_download(
    repo_id="{repo_id}",
    repo_type="dataset",
    local_dir=".",
)

# Atau unduh satu file spesifik
csv_path = hf_hub_download(
    repo_id="{repo_id}",
    filename="data/dataset_preprocessed.csv",
    repo_type="dataset",
)
```

## Evaluasi

Total qrels: **176 pasangan query-dokumen** (127 klasik + 49 semantic/hybrid berlabel manual).
Metrik yang dilaporkan: Precision@K, Recall@K, F1@K, MRR, dan MAP pada `K=5` dan `K=10`.
"""


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)

    try:
        user_info = api.whoami()
    except Exception as error:
        print(
            "ERROR: Belum login ke Hugging Face. "
            "Set HF_TOKEN atau jalankan `hf auth login` terlebih dahulu.\n"
            f"Detail: {error}",
            file=sys.stderr,
        )
        sys.exit(1)

    username = user_info["name"]
    repo_id = os.environ.get("HF_DATASET_REPO") or f"{username}/{REPO_NAME}"

    print(f"Authenticated as: {username}")
    print(f"Target dataset repo: {repo_id}")

    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=False,
        exist_ok=True,
    )
    print(f"Repo ready: https://huggingface.co/datasets/{repo_id}")

    missing = [rel for rel in FILES_TO_UPLOAD if not (ROOT / rel).exists()]
    if missing:
        raise FileNotFoundError(
            f"File berikut tidak ditemukan secara lokal: {missing}"
        )

    for rel_path in FILES_TO_UPLOAD:
        local_file = ROOT / rel_path
        print(f"Uploading {rel_path} ({local_file.stat().st_size:,} bytes)...")
        api.upload_file(
            path_or_fileobj=str(local_file),
            path_in_repo=rel_path,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Upload {rel_path}",
        )

    # Upload Dataset Card README.md
    card_content = build_dataset_card(repo_id)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".md", encoding="utf-8", delete=False
    ) as tmp:
        tmp.write(card_content)
        tmp_path = Path(tmp.name)

    try:
        print("Uploading Dataset Card README.md...")
        api.upload_file(
            path_or_fileobj=str(tmp_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Add Dataset Card README.md",
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    print(f"\nDONE! Dataset published at: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()
