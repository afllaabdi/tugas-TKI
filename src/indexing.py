"""
Inverted Index untuk Tugas 2 Information Retrieval.

Input:
    data/dataset_preprocessed.csv

Output:
    index/inverted_index.json
    index/term_statistics.csv

Komponen:
    1. Inverted Index
    2. Postings List
    3. Term Frequency (TF)
    4. Document Frequency (DF)
"""

from pathlib import Path
from collections import defaultdict, Counter
import json

import pandas as pd
from tqdm import tqdm


# ============================================================
# 1. KONFIGURASI
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "dataset_preprocessed.csv"

INDEX_DIR = ROOT / "index"

OUTPUT_JSON = INDEX_DIR / "inverted_index.json"

OUTPUT_CSV = INDEX_DIR / "term_statistics.csv"


# ============================================================
# 2. MEMBANGUN INVERTED INDEX
# ============================================================

def build_inverted_index(df):

    inverted_index = defaultdict(list)

    document_lengths = {}

    total_documents = len(df)

    print("\nMembangun Inverted Index...")

    for _, row in tqdm(
        df.iterrows(),
        total=total_documents,
        desc="Indexing dokumen"
    ):

        doc_id = str(row["doc_id"])

        text = str(row["text_preprocessed"])

        # Memisahkan teks menjadi token.
        tokens = text.split()

        # Menghitung panjang dokumen berdasarkan jumlah token.
        document_lengths[doc_id] = len(tokens)

        # Menghitung TF setiap term dalam dokumen.
        term_counts = Counter(tokens)

        # Memasukkan term ke postings list.
        for term, tf in term_counts.items():

            inverted_index[term].append({
                "doc_id": doc_id,
                "tf": tf
            })

    return dict(inverted_index), document_lengths


# ============================================================
# 3. MENGHITUNG STATISTIK TERM
# ============================================================

def calculate_term_statistics(inverted_index):

    statistics = []

    for term, postings in inverted_index.items():

        # Document Frequency.
        df = len(postings)

        # Total Term Frequency.
        total_tf = sum(
            posting["tf"]
            for posting in postings
        )

        statistics.append({
            "term": term,
            "df": df,
            "total_tf": total_tf
        })

    statistics_df = pd.DataFrame(statistics)

    statistics_df = statistics_df.sort_values(
        by=["df", "total_tf"],
        ascending=[False, False]
    ).reset_index(drop=True)

    return statistics_df


# ============================================================
# 4. MENYIMPAN INVERTED INDEX
# ============================================================

def save_inverted_index(
    inverted_index,
    document_lengths,
    total_documents
):

    INDEX_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Rata-rata panjang dokumen.
    avg_doc_length = (
        sum(document_lengths.values()) / total_documents
        if total_documents > 0
        else 0
    )

    index_data = {

        "metadata": {
            "total_documents": total_documents,
            "total_terms": len(inverted_index),
            "average_document_length": avg_doc_length
        },

        "document_lengths": document_lengths,

        "inverted_index": inverted_index
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            index_data,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"\nInverted Index disimpan: {OUTPUT_JSON}")


# ============================================================
# 5. MENAMPILKAN CONTOH INDEX
# ============================================================

def display_index_examples(
    inverted_index,
    statistics_df
):

    print("\n========================================")
    print("       CONTOH INVERTED INDEX")
    print("========================================")

    example_terms = [
        "teknologi",
        "data",
        "internet",
        "jaringan",
        "ai"
    ]

    for term in example_terms:

        if term in inverted_index:

            postings = inverted_index[term]

            print(f"\nTerm: {term}")

            print("Postings List:")

            print([
                posting["doc_id"]
                for posting in postings
            ])

            print("Detail TF:")

            for posting in postings[:5]:

                print(
                    f"  {posting['doc_id']} "
                    f"-> TF: {posting['tf']}"
                )

            print(f"DF: {len(postings)}")

        else:

            print(f"\nTerm '{term}' tidak ditemukan.")

    print("\n========================================")
    print("       TOP 10 TERM BERDASARKAN DF")
    print("========================================")

    print(
        statistics_df.head(10).to_string(index=False)
    )


# ============================================================
# 6. MAIN PROGRAM
# ============================================================

def main():

    print("\n========================================")
    print("       PEMBANGUNAN INVERTED INDEX")
    print("========================================")

    # Memeriksa dataset.
    if not INPUT.exists():

        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {INPUT}"
        )

    # Membaca dataset hasil preprocessing.
    df = pd.read_csv(INPUT)

    required_columns = [
        "doc_id",
        "text_preprocessed"
    ]

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"Kolom {column} tidak ditemukan."
            )

    # Menghapus dokumen tanpa ID atau teks.
    df = df.dropna(
        subset=required_columns
    ).copy()

    df["doc_id"] = df["doc_id"].astype(str)

    df["text_preprocessed"] = (
        df["text_preprocessed"].fillna("").astype(str)
    )

    df = df[
        (df["doc_id"] != "") &
        (df["text_preprocessed"].str.strip() != "")
    ].copy()

    total_documents = len(df)

    # Membangun index.
    inverted_index, document_lengths = (
        build_inverted_index(df)
    )

    # Menghitung statistik term.
    statistics_df = calculate_term_statistics(
        inverted_index
    )

    # Menyimpan JSON.
    save_inverted_index(
        inverted_index,
        document_lengths,
        total_documents
    )

    # Menyimpan statistik CSV.
    statistics_df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    # Menampilkan hasil.
    print("\n========================================")
    print("             HASIL INDEXING")
    print("========================================")

    print(f"Total dokumen       : {total_documents}")

    print(f"Total vocabulary    : {len(inverted_index)}")

    print(f"Total postings      : {sum(len(p) for p in inverted_index.values())}")

    print(
        f"Rata-rata panjang dokumen: "
        f"{sum(document_lengths.values()) / total_documents:.2f}"
        if total_documents > 0
        else "Rata-rata panjang dokumen: 0"
    )

    print(f"\nFile JSON : {OUTPUT_JSON}")

    print(f"File CSV  : {OUTPUT_CSV}")

    # Menampilkan contoh.
    display_index_examples(
        inverted_index,
        statistics_df
    )

    print("\n========================================")
    print("       INVERTED INDEX BERHASIL")
    print("========================================")


if __name__ == "__main__":

    main()
