"""
Cosine Similarity Retrieval
Mesin pencari sederhana menggunakan TF-IDF dan Cosine Similarity.
"""

import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, save_npz, load_npz
from sklearn.metrics.pairwise import cosine_similarity

# Menggunakan preprocessing yang sama dengan dokumen
from preprocessing import preprocess_text


# ============================================================
# 1. KONFIGURASI
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "data" / "dataset_preprocessed.csv"

INDEX_PATH = ROOT / "index" / "inverted_index.json"
TFIDF_PATH = ROOT / "index" / "tfidf_matrix.npz"
VOCAB_PATH = ROOT / "index" / "vocabulary.json"
DOC_ORDER_PATH = ROOT / "index" / "document_order.json"

OUTPUT_PATH = ROOT / "index" / "cosine_results.csv"


# ============================================================
# 2. MEMUAT DATA
# ============================================================

def load_data():

    print("=" * 60)
    print("MEMUAT DATA RETRIEVAL")
    print("=" * 60)

    # Memuat dataset
    df = pd.read_csv(DATASET_PATH)

    # Memuat inverted index
    with open(INDEX_PATH, "r", encoding="utf-8") as file:
        index_data = json.load(file)

    inverted_index = index_data["inverted_index"]

    # Memuat TF-IDF matrix
    tfidf_matrix = load_npz(TFIDF_PATH)

    # Memuat vocabulary
    with open(VOCAB_PATH, "r", encoding="utf-8") as file:
        vocabulary_data = json.load(file)

    # Mengambil urutan vocabulary
    if isinstance(vocabulary_data, list):
        vocabulary = vocabulary_data

    elif isinstance(vocabulary_data, dict):

        if "vocabulary" in vocabulary_data:
            vocabulary = vocabulary_data["vocabulary"]

        elif all(
            isinstance(value, int)
            for value in vocabulary_data.values()
        ):
            vocabulary = sorted(
                vocabulary_data,
                key=vocabulary_data.get
            )

        else:
            raise ValueError(
                "Format vocabulary.json tidak dikenali."
            )

    else:
        raise ValueError(
            "Format vocabulary.json tidak valid."
        )

    # Memuat urutan dokumen
    with open(DOC_ORDER_PATH, "r", encoding="utf-8") as file:
        document_order = json.load(file)

    if isinstance(document_order, dict):
        document_order = (
            document_order.get("document_order")
            or document_order.get("documents")
        )

    if not isinstance(document_order, list):
        raise ValueError(
            "Format document_order.json tidak dikenali."
        )

    # Membuat mapping term ke indeks
    vocabulary = [str(term) for term in vocabulary]

    term_to_index = {
        term: index
        for index, term in enumerate(vocabulary)
    }

    # Menghitung IDF berdasarkan inverted index
    total_documents = len(document_order)

    idf = {}

    for term, postings in inverted_index.items():

        df_term = len(postings)

        if df_term > 0:
            idf[term] = np.log(
                total_documents / df_term
            )

    # Validasi dimensi matrix
    if tfidf_matrix.shape != (
        len(document_order),
        len(vocabulary)
    ):
        raise ValueError(
            "Dimensi TF-IDF matrix tidak sesuai dengan "
            "urutan dokumen dan vocabulary."
        )

    # Validasi dataset
    if "doc_id" not in df.columns:
        raise ValueError(
            "Kolom doc_id tidak ditemukan pada dataset."
        )

    if "title" not in df.columns:
        raise ValueError(
            "Kolom title tidak ditemukan pada dataset."
        )

    if "url" not in df.columns:
        raise ValueError(
            "Kolom url tidak ditemukan pada dataset."
        )

    # Membuat mapping dokumen
    df = df.set_index("doc_id")

    print(f"Jumlah dokumen : {len(document_order)}")
    print(f"Jumlah term    : {len(vocabulary):,}")
    print(f"Dimensi matrix : {tfidf_matrix.shape}")

    return (
        df,
        tfidf_matrix,
        term_to_index,
        idf,
        document_order
    )


# ============================================================
# 3. MEMBUAT QUERY VECTOR
# ============================================================

def create_query_vector(
    query,
    term_to_index,
    idf,
    total_terms
):

    # Preprocessing menggunakan pipeline yang sama
    # dengan preprocessing dokumen
    processed_query = preprocess_text(query)

    tokens = processed_query.split()

    # Menghitung frekuensi term pada query
    term_counts = Counter(tokens)

    rows = []
    cols = []
    values = []

    for term, tf in term_counts.items():

        if term not in term_to_index:
            continue

        if term not in idf:
            continue

        term_index = term_to_index[term]

        # TF-IDF query
        weight = tf * idf[term]

        rows.append(0)
        cols.append(term_index)
        values.append(weight)

    # Membentuk sparse query vector
    query_vector = csr_matrix(
        (
            values,
            (rows, cols)
        ),
        shape=(1, total_terms)
    )

    return query_vector, processed_query


# ============================================================
# 4. COSINE SIMILARITY DAN RANKING
# ============================================================

def rank_documents(
    query,
    df,
    tfidf_matrix,
    term_to_index,
    idf,
    document_order,
    top_k=10
):

    query_vector, processed_query = create_query_vector(
        query,
        term_to_index,
        idf,
        tfidf_matrix.shape[1]
    )

    print("\n" + "=" * 60)
    print("HASIL PENCARIAN")
    print("=" * 60)

    print(f"Query asli        : {query}")
    print(f"Query preprocessing: {processed_query}")

    # Memeriksa query kosong
    if query_vector.nnz == 0:

        print("\nTidak ditemukan term yang cocok dalam vocabulary.")

        return pd.DataFrame()

    # Menghitung cosine similarity
    similarities = cosine_similarity(
        query_vector,
        tfidf_matrix
    ).flatten()

    # Membuat dataframe hasil
    results = []

    for index, score in enumerate(similarities):

        if score <= 0:
            continue

        doc_id = document_order[index]

        if doc_id not in df.index:
            continue

        document = df.loc[doc_id]

        # Mengantisipasi doc_id duplikat
        if isinstance(document, pd.DataFrame):
            document = document.iloc[0]

        results.append({
            "doc_id": doc_id,
            "title": document["title"],
            "url": document["url"],
            "similarity": float(score)
        })

    # Mengurutkan berdasarkan similarity tertinggi
    results = sorted(
        results,
        key=lambda item: item["similarity"],
        reverse=True
    )

    # Mengambil top K
    results = results[:top_k]

    result_df = pd.DataFrame(results)

    print(f"\nJumlah hasil: {len(result_df)}")

    if result_df.empty:

        print("\nTidak ada dokumen yang relevan.")

        return result_df

    # Menampilkan hasil pencarian
    for rank, result in enumerate(
        results,
        start=1
    ):

        print("\n" + "-" * 60)

        print(f"Ranking : {rank}")
        print(f"Doc ID  : {result['doc_id']}")
        print(f"Judul   : {result['title']}")

        print(
            f"Similarity: {result['similarity']:.6f}"
        )

        print(f"URL     : {result['url']}")

    # Menyimpan hasil
    result_df.insert(
        0,
        "query",
        query
    )

    result_df.insert(
        1,
        "query_preprocessed",
        processed_query
    )

    return result_df


# ============================================================
# 5. MENYIMPAN HASIL PENCARIAN
# ============================================================

def save_results(results):

    if results.empty:
        return

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Menambahkan hasil ke CSV agar riwayat query tersimpan
    if OUTPUT_PATH.exists():

        old_results = pd.read_csv(OUTPUT_PATH)

        combined_results = pd.concat(
            [old_results, results],
            ignore_index=True
        )

    else:
        combined_results = results

    combined_results.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nHasil disimpan: {OUTPUT_PATH}")


# ============================================================
# 6. MESIN PENCARI INTERAKTIF
# ============================================================

def main():

    (
        df,
        tfidf_matrix,
        term_to_index,
        idf,
        document_order
    ) = load_data()

    print("\n" + "=" * 60)
    print("MESIN PENCARI SEDERHANA")
    print("=" * 60)

    print("Masukkan kata kunci pencarian.")
    print("Ketik 'exit' untuk keluar.\n")

    while True:

        query = input("\nMasukkan query: ").strip()

        # Keluar dari program
        if query.lower() == "exit":

            print("\nMesin pencari dihentikan.")
            break

        # Validasi query kosong
        if not query:

            print("Query tidak boleh kosong.")
            continue

        try:

            results = rank_documents(
                query=query,
                df=df,
                tfidf_matrix=tfidf_matrix,
                term_to_index=term_to_index,
                idf=idf,
                document_order=document_order,
                top_k=10
            )

            # Menyimpan hasil pencarian
            save_results(results)

        except Exception as error:

            print("\nTerjadi kesalahan:")
            print(error)


# ============================================================
# 7. PROGRAM UTAMA
# ============================================================

if __name__ == "__main__":
    main()