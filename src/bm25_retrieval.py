import sys
import json
import math
import pandas as pd

from pathlib import Path
from collections import Counter
from datetime import datetime

# ============================================================
# KONFIGURASI PATH
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "data" / "dataset_preprocessed.csv"
INDEX_PATH = ROOT / "index" / "inverted_index.json"
OUTPUT_PATH = ROOT / "index" / "bm25_results.csv"

# Import preprocessing yang sama dengan dataset
sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocessing import preprocess_text


# ============================================================
# PARAMETER BM25
# ============================================================

K1 = 1.5
B = 0.75
TOP_K = 10


# ============================================================
# MEMUAT DATA
# ============================================================

print("=" * 60)
print("MEMUAT DATA BM25")
print("=" * 60)

# Memuat dataset
df = pd.read_csv(DATASET_PATH)

# Memuat inverted index
with open(INDEX_PATH, "r", encoding="utf-8") as file:
    index_data = json.load(file)

inverted_index = index_data["inverted_index"]
document_lengths = index_data["document_lengths"]

# Informasi koleksi dokumen
N = index_data["metadata"]["total_documents"]
avgdl = index_data["metadata"]["average_document_length"]

# Mengubah metadata dokumen menjadi dictionary
documents = {}

for _, row in df.iterrows():
    doc_id = str(row["doc_id"])

    documents[doc_id] = {
        "title": row["title"],
        "url": row["url"]
    }

print(f"Jumlah dokumen : {N}")
print(f"Jumlah term    : {len(inverted_index):,}")
print(f"Average length : {avgdl:.2f}")
print(f"Parameter k1   : {K1}")
print(f"Parameter b    : {B}")


# ============================================================
# FUNGSI BM25
# ============================================================

def calculate_idf(df_term):
    """
    Menghitung IDF menggunakan rumus BM25.
    """

    return math.log(
        1 + (N - df_term + 0.5) / (df_term + 0.5)
    )


def calculate_bm25(query_terms):
    """
    Menghitung skor BM25 setiap dokumen berdasarkan query.
    """

    scores = Counter()

    # Menghindari perhitungan term yang sama berulang kali
    unique_terms = set(query_terms)

    for term in unique_terms:

        # Jika term tidak ditemukan dalam index
        if term not in inverted_index:
            continue

        postings = inverted_index[term]

        # Document Frequency
        df_term = len(postings)

        # IDF
        idf = calculate_idf(df_term)

        # Menghitung skor setiap dokumen
        for posting in postings:

            doc_id = str(posting["doc_id"])
            tf = posting["tf"]

            # Panjang dokumen
            dl = document_lengths.get(doc_id, 0)

            # Komponen normalisasi panjang dokumen
            denominator = (
                tf + K1 * (
                    1 - B + B * (dl / avgdl)
                )
            )

            # Skor BM25
            score = idf * (
                (tf * (K1 + 1)) / denominator
            )

            scores[doc_id] += score

    return scores


# ============================================================
# FUNGSI PENCARIAN
# ============================================================

def search_bm25(query, top_k=TOP_K):

    # Preprocessing query menggunakan pipeline yang sama
    processed_query = preprocess_text(query)

    query_terms = processed_query.split()

    print("\n" + "=" * 60)
    print("HASIL PENCARIAN BM25")
    print("=" * 60)

    print(f"Query asli        : {query}")
    print(f"Query preprocessing: {processed_query}")

    if not query_terms:
        print("\nQuery tidak menghasilkan term setelah preprocessing.")
        return

    # Menghitung skor BM25
    scores = calculate_bm25(query_terms)

    if not scores:
        print("\nTidak ditemukan dokumen yang relevan.")
        return

    # Mengurutkan skor dari tertinggi
    ranked_results = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )[:top_k]

    print(f"\nJumlah hasil: {len(ranked_results)}")

    results_for_csv = []

    for rank, (doc_id, score) in enumerate(
        ranked_results, start=1
    ):

        doc = documents.get(doc_id)

        if doc is None:
            continue

        print("\n" + "-" * 60)
        print(f"Ranking : {rank}")
        print(f"Doc ID  : {doc_id}")
        print(f"Judul   : {doc['title']}")
        print(f"BM25 Score: {score:.6f}")
        print(f"URL     : {doc['url']}")

        results_for_csv.append({
            "query": query,
            "processed_query": processed_query,
            "rank": rank,
            "doc_id": doc_id,
            "title": doc["title"],
            "bm25_score": score,
            "url": doc["url"]
        })

    # Menyimpan hasil pencarian
    if results_for_csv:

        result_df = pd.DataFrame(results_for_csv)

        result_df.to_csv(
            OUTPUT_PATH,
            mode="a",
            header=not OUTPUT_PATH.exists(),
            index=False,
            encoding="utf-8-sig"
        )

        print("\nHasil disimpan:", OUTPUT_PATH)


# ============================================================
# MESIN PENCARI BM25
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("MESIN PENCARI SEDERHANA - BM25")
    print("=" * 60)

    print("Masukkan kata kunci pencarian.")
    print("Ketik 'exit' untuk keluar.")

    while True:

        query = input("\nMasukkan query: ").strip()

        if query.lower() == "exit":
            print("\nMesin pencari BM25 dihentikan.")
            break

        if not query:
            print("Query tidak boleh kosong.")
            continue

        search_bm25(query)


if __name__ == "__main__":
    main()