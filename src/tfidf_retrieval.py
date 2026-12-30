import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz


# =========================================================
# 1. KONFIGURASI PATH
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "data" / "dataset_preprocessed.csv"
INVERTED_INDEX_PATH = BASE_DIR / "index" / "inverted_index.json"

OUTPUT_DIR = BASE_DIR / "index"

TFIDF_MATRIX_PATH = OUTPUT_DIR / "tfidf_matrix.npz"
VOCABULARY_PATH = OUTPUT_DIR / "vocabulary.json"
IDF_STATS_PATH = OUTPUT_DIR / "idf_statistics.csv"
DOCUMENT_ORDER_PATH = OUTPUT_DIR / "document_order.json"


# =========================================================
# 2. MEMUAT DATASET DAN INVERTED INDEX
# =========================================================

def load_data():

    print("=" * 60)
    print("MEMUAT DATASET DAN INVERTED INDEX")
    print("=" * 60)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATASET_PATH}"
        )

    if not INVERTED_INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Inverted index tidak ditemukan: {INVERTED_INDEX_PATH}"
        )

    # Membaca dataset
    df = pd.read_csv(DATASET_PATH)

    # Membaca file inverted index
    with open(INVERTED_INDEX_PATH, "r", encoding="utf-8") as file:
        index_data = json.load(file)

    # Validasi kolom dataset
    required_columns = {
        "doc_id",
        "text_preprocessed"
    }

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Dataset harus memiliki kolom: {required_columns}"
        )

    # Normalisasi tipe data
    df["doc_id"] = df["doc_id"].astype(str)

    df["text_preprocessed"] = (
        df["text_preprocessed"]
        .fillna("")
        .astype(str)
    )

    # Mengambil metadata
    metadata = index_data["metadata"]

    # BAGIAN PENTING:
    # Nama key yang benar adalah "inverted_index"
    inverted_index = index_data["inverted_index"]

    # Validasi jumlah dokumen
    total_documents_index = metadata["total_documents"]

    if len(df) != total_documents_index:
        raise ValueError(
            f"Jumlah dokumen berbeda!\n"
            f"Dataset: {len(df)}\n"
            f"Inverted Index: {total_documents_index}"
        )

    # Validasi doc_id
    if df["doc_id"].duplicated().any():
        raise ValueError(
            "Ditemukan doc_id duplikat pada dataset."
        )

    print(f"Jumlah dokumen dataset : {len(df):,}")
    print(f"Jumlah term index      : {len(inverted_index):,}")

    return df, inverted_index


# =========================================================
# 3. MEMBANGUN VOCABULARY
# =========================================================

def build_vocabulary(inverted_index):

    print("\n" + "=" * 60)
    print("MEMBANGUN VOCABULARY")
    print("=" * 60)

    vocabulary = sorted(inverted_index.keys())

    term_to_index = {
        term: index
        for index, term in enumerate(vocabulary)
    }

    print(f"Jumlah vocabulary: {len(vocabulary):,}")

    return vocabulary, term_to_index


# =========================================================
# 4. MENGHITUNG IDF
# =========================================================

def calculate_idf(inverted_index, total_documents):

    print("\n" + "=" * 60)
    print("MENGHITUNG IDF")
    print("=" * 60)

    if total_documents <= 0:
        raise ValueError(
            "Jumlah dokumen harus lebih dari 0."
        )

    idf_scores = {}
    statistics = []

    for term, postings in inverted_index.items():

        # Document Frequency
        df = len(postings)

        if df == 0:
            continue

        # Inverse Document Frequency
        # IDF = ln(N / DF)
        idf = math.log(total_documents / df)

        idf_scores[term] = idf

        statistics.append({
            "term": term,
            "df": df,
            "idf": idf
        })

    # Membuat DataFrame statistik
    idf_df = pd.DataFrame(statistics)

    idf_df = idf_df.sort_values(
        by="idf",
        ascending=False
    )

    # Menyimpan statistik IDF
    idf_df.to_csv(
        IDF_STATS_PATH,
        index=False
    )

    print(f"Jumlah IDF dihitung: {len(idf_scores):,}")
    print(f"Statistik IDF disimpan: {IDF_STATS_PATH}")

    return idf_scores


# =========================================================
# 5. MEMBANGUN MATRIKS TF-IDF
# =========================================================

def build_tfidf_matrix(
    df,
    inverted_index,
    term_to_index,
    idf_scores
):

    print("\n" + "=" * 60)
    print("MEMBANGUN MATRIKS TF-IDF")
    print("=" * 60)

    total_documents = len(df)
    total_terms = len(term_to_index)

    # Pemetaan doc_id ke indeks baris
    doc_id_to_row = {
        doc_id: row
        for row, doc_id in enumerate(df["doc_id"])
    }

    rows = []
    cols = []
    values = []

    # Iterasi setiap term
    for term, postings in inverted_index.items():

        if term not in term_to_index:
            continue

        term_index = term_to_index[term]

        # Mengambil nilai IDF
        idf = idf_scores.get(term, 0)

        # Iterasi posting dokumen
        for posting in postings:

            doc_id = str(posting["doc_id"])
            tf = int(posting["tf"])

            if doc_id not in doc_id_to_row:
                raise ValueError(
                    f"Doc ID {doc_id} tidak ditemukan dalam dataset."
                )

            row_index = doc_id_to_row[doc_id]

            # TF-IDF = TF * IDF
            tfidf = tf * idf

            if tfidf != 0:

                rows.append(row_index)
                cols.append(term_index)
                values.append(tfidf)

    # Membuat sparse matrix
    matrix = csr_matrix(
        (
            values,
            (rows, cols)
        ),
        shape=(
            total_documents,
            total_terms
        ),
        dtype=np.float64
    )

    # Menyimpan matriks
    save_npz(
        TFIDF_MATRIX_PATH,
        matrix
    )

    print(f"Ukuran matriks       : {matrix.shape}")
    print(f"Jumlah nilai non-zero: {matrix.nnz:,}")
    print(f"Matriks disimpan     : {TFIDF_MATRIX_PATH}")

    return matrix


# =========================================================
# 6. MENYIMPAN VOCABULARY DAN URUTAN DOKUMEN
# =========================================================

def save_metadata(vocabulary, df):

    print("\n" + "=" * 60)
    print("MENYIMPAN METADATA")
    print("=" * 60)

    # Menyimpan vocabulary
    with open(
        VOCABULARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            vocabulary,
            file,
            ensure_ascii=False,
            indent=4
        )

    # Menyimpan urutan dokumen
    document_order = df["doc_id"].tolist()

    with open(
        DOCUMENT_ORDER_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            document_order,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"Vocabulary disimpan: {VOCABULARY_PATH}")
    print(f"Urutan dokumen disimpan: {DOCUMENT_ORDER_PATH}")


# =========================================================
# 7. MENAMPILKAN CONTOH PERHITUNGAN TF-IDF
# =========================================================

def display_vector_example(
    df,
    matrix,
    term_to_index,
    idf_scores
):

    print("\n" + "=" * 60)
    print("CONTOH PERHITUNGAN TF-IDF")
    print("=" * 60)

    example_terms = [
        "teknologi",
        "data",
        "internet"
    ]

    for term in example_terms:

        if term not in term_to_index:

            print(f"\nTerm '{term}' tidak ditemukan.")
            continue

        term_index = term_to_index[term]

        idf = idf_scores[term]

        print(f"\nTerm: {term}")
        print(f"IDF : {idf:.6f}")

        # Mengambil bobot TF-IDF term
        term_column = matrix[:, term_index].toarray().flatten()

        # Mencari dokumen yang memiliki bobot
        nonzero_rows = np.where(term_column > 0)[0]

        if len(nonzero_rows) == 0:

            print(
                "Tidak ada dokumen dengan bobot TF-IDF positif."
            )
            continue

        # Menampilkan maksimal 5 dokumen
        for row_index in nonzero_rows[:5]:

            doc_id = df.iloc[row_index]["doc_id"]

            tfidf = term_column[row_index]

            print(
                f"Doc ID: {doc_id} | "
                f"TF-IDF: {tfidf:.6f}"
            )


# =========================================================
# 8. MAIN PROGRAM
# =========================================================

def main():

    # Membuat folder output
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 1. Memuat dataset dan inverted index
    df, inverted_index = load_data()

    # 2. Membangun vocabulary
    vocabulary, term_to_index = build_vocabulary(
        inverted_index
    )

    # 3. Menghitung IDF
    idf_scores = calculate_idf(
        inverted_index,
        len(df)
    )

    # 4. Membangun matriks TF-IDF
    matrix = build_tfidf_matrix(
        df,
        inverted_index,
        term_to_index,
        idf_scores
    )

    # 5. Menyimpan metadata
    save_metadata(
        vocabulary,
        df
    )

    # 6. Menampilkan contoh perhitungan
    display_vector_example(
        df,
        matrix,
        term_to_index,
        idf_scores
    )

    # 7. Ringkasan hasil
    print("\n" + "=" * 60)
    print("PROSES TF-IDF SELESAI")
    print("=" * 60)

    print(f"Total dokumen : {matrix.shape[0]:,}")
    print(f"Total term    : {matrix.shape[1]:,}")
    print(f"Total bobot   : {matrix.nnz:,}")

    print("\nFile yang dihasilkan:")
    print("- tfidf_matrix.npz")
    print("- vocabulary.json")
    print("- idf_statistics.csv")
    print("- document_order.json")

    print("\nTAHAP 3 BERHASIL DISELESAIKAN!")


# =========================================================
# 9. EKSEKUSI PROGRAM
# =========================================================

if __name__ == "__main__":
    main()