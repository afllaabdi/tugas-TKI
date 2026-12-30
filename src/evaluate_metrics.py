
import sys
import json
import math
import re
import html
import pandas as pd
import streamlit as st

from pathlib import Path
from collections import Counter
from scipy.sparse import csr_matrix, load_npz
from sklearn.preprocessing import normalize

# ============================================================
# 1. KONFIGURASI
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from preprocessing import preprocess_text

DATASET_PATH = ROOT / "data" / "dataset_preprocessed.csv"
INDEX_PATH = ROOT / "index" / "inverted_index.json"
MATRIX_PATH = ROOT / "index" / "tfidf_matrix.npz"
VOCAB_PATH = ROOT / "index" / "vocabulary.json"
ORDER_PATH = ROOT / "index" / "document_order.json"

# Parameter BM25
K1 = 1.5
B = 0.75

# ============================================================
# 2. KONFIGURASI HALAMAN STREAMLIT
# ============================================================

st.set_page_config(
    page_title="Mesin Pencari Berita Teknologi",
    page_icon="🔎",
    layout="wide"
)

# ============================================================
# 3. MEMUAT DATASET DAN INDEX
# ============================================================

@st.cache_resource
def load_data():

    # Memuat dataset
    df = pd.read_csv(DATASET_PATH)

    # Memuat inverted index
    with open(INDEX_PATH, "r", encoding="utf-8") as f:
        index_data = json.load(f)

    # Memuat vocabulary
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        vocabulary = json.load(f)

    # Memuat urutan dokumen
    with open(ORDER_PATH, "r", encoding="utf-8") as f:
        document_order = json.load(f)

    # Memuat matriks TF-IDF
    matrix = load_npz(MATRIX_PATH)

    return df, index_data, vocabulary, document_order, matrix


try:
    df, index_data, vocabulary, document_order, matrix = load_data()

except FileNotFoundError as error:
    st.error(f"File sistem tidak ditemukan: {error}")
    st.stop()

except Exception as error:
    st.error(f"Gagal memuat data: {error}")
    st.stop()


# Mengambil inverted index
inverted_index = index_data["inverted_index"]

# Mengambil panjang dokumen
document_lengths = index_data["document_lengths"]

# Statistik koleksi
N = index_data["metadata"]["total_documents"]
avgdl = index_data["metadata"]["average_document_length"]

# ============================================================
# 4. MENYESUAIKAN FORMAT VOCABULARY
# ============================================================

if isinstance(vocabulary, list):

    vocab_map = {
        term: i
        for i, term in enumerate(vocabulary)
    }

else:
    vocab_map = vocabulary


# ============================================================
# 5. MENYESUAIKAN FORMAT DOCUMENT ORDER
# ============================================================

if isinstance(document_order, dict):

    doc_ids = list(document_order.values())

else:

    doc_ids = document_order

doc_ids = [str(doc_id) for doc_id in doc_ids]


# ============================================================
# 6. MENYIAPKAN DATA DOKUMEN
# ============================================================

documents = {}

for _, row in df.iterrows():

    doc_id = str(row["doc_id"])

    content = row.get("content", "")

    if pd.isna(content):
        content = ""

    documents[doc_id] = {
        "title": str(row["title"]),
        "url": str(row["url"]),
        "content": str(content)
    }


# ============================================================
# 7. MEMBUAT SNIPPET DOKUMEN
# ============================================================

def create_snippet(content, query, max_length=240):
    """
    Membuat cuplikan isi artikel berdasarkan kata query.

    Jika kata query ditemukan:
        Cuplikan diambil dari sekitar posisi kata tersebut.

    Jika tidak ditemukan:
        Cuplikan diambil dari awal artikel.
    """

    if not content or not str(content).strip():

        return "Cuplikan artikel tidak tersedia."

    # Mengubah content menjadi string
    content = html.unescape(str(content))

    # Menghilangkan tag HTML
    content = re.sub(r"<[^>]+>", " ", content)

    # Merapikan spasi
    content = re.sub(r"\s+", " ", content).strip()

    content_lower = content.lower()

    # Mengambil kata dari query asli
    query_words = re.findall(
        r"\b[\w]+\b",
        query.lower()
    )

    # Mencoba menggunakan hasil preprocessing query
    processed_words = preprocess_text(query).split()

    # Menggabungkan kata asli dan kata hasil stemming
    search_words = list(dict.fromkeys(
        query_words + processed_words
    ))

    position = -1

    # Mencari kata query di dalam artikel
    for word in search_words:

        if len(word) < 2:
            continue

        position = content_lower.find(word)

        if position != -1:
            break

    # Menentukan posisi awal snippet
    if position == -1:

        start = 0

    else:

        start = max(0, position - 80)

    # Menentukan posisi akhir snippet
    end = min(
        len(content),
        start + max_length
    )

    snippet = content[start:end].strip()

    # Memberikan tanda jika teks terpotong
    if start > 0:
        snippet = "..." + snippet

    if end < len(content):
        snippet += "..."

    return snippet


# ============================================================
# 8. COSINE SIMILARITY
# ============================================================

def search_cosine(query):

    # Preprocessing query
    terms = preprocess_text(query).split()

    if not terms:
        return []

    # Menghitung TF query
    query_tf = Counter(terms)

    # Membuat vektor query
    query_vector = [0.0] * len(vocab_map)

    for term, tf in query_tf.items():

        if term not in vocab_map:
            continue

        # Mengambil DF
        df_term = len(
            inverted_index.get(term, [])
        )

        if df_term == 0:
            continue

        # Menghitung IDF
        idf = math.log(N / df_term)

        # Mengambil posisi term
        idx = int(vocab_map[term])

        # Menghitung bobot TF-IDF query
        query_vector[idx] = tf * idf

    # Mengubah query menjadi sparse matrix
    query_sparse = csr_matrix([query_vector])

    if query_sparse.nnz == 0:
        return []

    # Normalisasi vektor dokumen dan query
    normalized_docs = normalize(matrix)

    normalized_query = normalize(query_sparse)

    # Menghitung cosine similarity
    scores = (
        normalized_docs @ normalized_query.T
    ).toarray().ravel()

    results = []

    for idx, score in enumerate(scores):

        if score <= 0:
            continue

        if idx >= len(doc_ids):
            continue

        doc_id = doc_ids[idx]

        if doc_id not in documents:
            continue

        results.append({

            "doc_id": doc_id,

            "title": documents[doc_id]["title"],

            "url": documents[doc_id]["url"],

            "content": documents[doc_id]["content"],

            "snippet": create_snippet(
                documents[doc_id]["content"],
                query
            ),

            "score": float(score)

        })

    # Ranking dari skor terbesar
    results = sorted(
        results,
        key=lambda x: x["score"],
        reverse=True
    )

    return results


# ============================================================
# 9. BM25
# ============================================================

def search_bm25(query):

    # Preprocessing query
    terms = preprocess_text(query).split()

    if not terms:
        return []

    scores = Counter()

    # Menghitung kontribusi setiap term
    for term in set(terms):

        if term not in inverted_index:
            continue

        postings = inverted_index[term]

        # Document Frequency
        df_term = len(postings)

        # IDF BM25
        idf = math.log(
            1 + (N - df_term + 0.5) / (df_term + 0.5)
        )

        # Menghitung skor setiap dokumen
        for posting in postings:

            doc_id = str(posting["doc_id"])

            tf = posting["tf"]

            # Panjang dokumen
            dl = document_lengths.get(doc_id, 0)

            # Normalisasi panjang dokumen
            denominator = tf + K1 * (
                1 - B + B * (dl / avgdl)
            )

            # Formula BM25
            score = idf * (
                (tf * (K1 + 1)) / denominator
            )

            scores[doc_id] += score

    results = []

    for doc_id, score in scores.items():

        if doc_id not in documents:
            continue

        results.append({

            "doc_id": doc_id,

            "title": documents[doc_id]["title"],

            "url": documents[doc_id]["url"],

            "content": documents[doc_id]["content"],

            "snippet": create_snippet(
                documents[doc_id]["content"],
                query
            ),

            "score": float(score)

        })

    # Ranking dari skor terbesar
    results = sorted(
        results,
        key=lambda x: x["score"],
        reverse=True
    )

    return results


# ============================================================
# 10. TAMPILAN UTAMA
# ============================================================

st.title("🔎 Mesin Pencari Berita Teknologi")

st.write(
    "Sistem pencarian dokumen menggunakan metode "
    "TF-IDF Cosine Similarity dan BM25."
)

st.caption(
    f"Koleksi: {N:,} dokumen | "
    f"Vocabulary: {len(inverted_index):,} term"
)

st.divider()


# ============================================================
# 11. INPUT QUERY
# ============================================================

query = st.text_input(
    "Masukkan kata kunci pencarian",
    placeholder="Contoh: perkembangan internet"
)


# ============================================================
# 12. PILIH METODE DAN TOP-K
# ============================================================

col1, col2 = st.columns([2, 1])

with col1:

    method = st.selectbox(
        "Metode pencarian",
        [
            "Cosine Similarity",
            "BM25"
        ]
    )

with col2:

    top_k = st.selectbox(
        "Jumlah hasil",
        [5, 10],
        index=1
    )


# ============================================================
# 13. PROSES PENCARIAN
# ============================================================

if st.button("Cari Dokumen", type="primary"):

    if not query.strip():

        st.warning(
            "Masukkan kata kunci terlebih dahulu."
        )

    else:

        # Preprocessing query
        processed_query = preprocess_text(query)

        st.subheader("Hasil Pencarian")

        st.write(
            f"**Query asli:** {query}"
        )

        st.write(
            f"**Preprocessing:** {processed_query}"
        )

        # Memilih metode retrieval
        if method == "Cosine Similarity":

            results = search_cosine(query)

        else:

            results = search_bm25(query)

        # Mengambil Top-K
        results = results[:top_k]

        # ====================================================
        # 14. JIKA HASIL TIDAK DITEMUKAN
        # ====================================================

        if not results:

            st.warning(
                "Tidak ditemukan dokumen yang relevan. "
                "Coba gunakan kata kunci lain."
            )

        else:

            st.success(
                f"Ditemukan {len(results)} dokumen."
            )

            # =================================================
            # 15. MENAMPILKAN HASIL PENCARIAN
            # =================================================

            for rank, result in enumerate(
                results,
                start=1
            ):

                with st.container(border=True):

                    # Peringkat dan judul
                    st.markdown(
                        f"### {rank}. {result['title']}"
                    )

                    # Informasi dokumen dan skor
                    st.caption(
                        f"Doc ID: {result['doc_id']} | "
                        f"{method}: {result['score']:.6f}"
                    )

                    # Snippet isi artikel
                    st.markdown("**Cuplikan artikel:**")

                    st.write(
                        result["snippet"]
                    )

                    # URL artikel
                    if (
                        result["url"].startswith("http://")
                        or result["url"].startswith("https://")
                    ):

                        st.markdown(
                            f"[Buka artikel]({result['url']})"
                        )

                    else:

                        st.caption(
                            "URL artikel tidak tersedia."
                        )


# ============================================================
# 16. FOOTER
# ============================================================

st.divider()

st.caption(
    "Information Retrieval System | "
    "TF-IDF, Cosine Similarity, dan BM25"
)

st.caption(
    f"Parameter BM25: k1 = {K1} | b = {B}"
)
