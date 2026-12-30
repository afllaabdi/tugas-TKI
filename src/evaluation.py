
import sys
import json
import math
import pandas as pd

from pathlib import Path
from collections import Counter
from scipy.sparse import csr_matrix, load_npz
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing import preprocess_text

# ============================================================
# KONFIGURASI
# ============================================================

DATASET_PATH = ROOT / "data" / "dataset_preprocessed.csv"
INDEX_PATH = ROOT / "index" / "inverted_index.json"
MATRIX_PATH = ROOT / "index" / "tfidf_matrix.npz"
VOCAB_PATH = ROOT / "index" / "vocabulary.json"
ORDER_PATH = ROOT / "index" / "document_order.json"

OUTPUT_PATH = ROOT / "index" / "evaluation_candidates.csv"

K1 = 1.5
B = 0.75
TOP_K = 10

QUERIES = [
    "teknologi informasi",
    "perkembangan internet",
    "kecerdasan buatan",
    "data center",
    "jaringan komputer",
    "keamanan siber",
    "smartphone",
    "Telkomsel 5G",
    "kebocoran data",
    "media sosial"
]

# ============================================================
# MEMUAT DATA
# ============================================================

print("=" * 60)
print("MEMUAT DATA EVALUASI")
print("=" * 60)

df = pd.read_csv(DATASET_PATH)

with open(INDEX_PATH, "r", encoding="utf-8") as f:
    index_data = json.load(f)

with open(VOCAB_PATH, "r", encoding="utf-8") as f:
    vocabulary = json.load(f)

with open(ORDER_PATH, "r", encoding="utf-8") as f:
    document_order = json.load(f)

matrix = load_npz(MATRIX_PATH)

inverted_index = index_data["inverted_index"]
document_lengths = index_data["document_lengths"]

N = index_data["metadata"]["total_documents"]
avgdl = index_data["metadata"]["average_document_length"]

# Vocabulary: term -> index
if isinstance(vocabulary, list):
    vocab_map = {term: i for i, term in enumerate(vocabulary)}
else:
    vocab_map = vocabulary

# Menentukan urutan dokumen sesuai baris matrix
if isinstance(document_order, list):
    doc_ids = [str(x) for x in document_order]

elif isinstance(document_order, dict):
    if all(isinstance(v, int) for v in document_order.values()):
        doc_ids = [
            str(k) for k, v in
            sorted(document_order.items(), key=lambda x: x[1])
        ]
    elif all(str(k).isdigit() for k in document_order.keys()):
        doc_ids = [
            str(v) for k, v in
            sorted(document_order.items(), key=lambda x: int(x[0]))
        ]
    else:
        doc_ids = [str(v) for v in document_order.values()]

else:
    raise ValueError("Format document_order tidak dikenali.")

if matrix.shape[0] != len(doc_ids):
    raise ValueError(
        f"Jumlah baris matrix ({matrix.shape[0]}) "
        f"tidak sama dengan jumlah doc_id ({len(doc_ids)})."
    )

documents = {}

for _, row in df.iterrows():
    doc_id = str(row["doc_id"])

    documents[doc_id] = {
        "title": row["title"],
        "url": row["url"],
        "content": str(row.get("content", ""))
    }

normalized_matrix = normalize(matrix)

print(f"Jumlah dokumen : {N}")
print(f"Jumlah term    : {len(inverted_index):,}")
print(f"Jumlah query   : {len(QUERIES)}")

# ============================================================
# COSINE SIMILARITY
# ============================================================

def search_cosine(query):

    terms = preprocess_text(query).split()

    if not terms:
        return {}

    query_tf = Counter(terms)
    query_vector = [0.0] * len(vocab_map)

    for term, tf in query_tf.items():

        if term not in vocab_map:
            continue

        df_term = len(inverted_index.get(term, []))

        if df_term == 0:
            continue

        idf = math.log(N / df_term)
        idx = int(vocab_map[term])

        query_vector[idx] = tf * idf

    query_sparse = csr_matrix([query_vector])

    if query_sparse.nnz == 0:
        return {}

    normalized_query = normalize(query_sparse)

    scores = (
        normalized_matrix @ normalized_query.T
    ).toarray().ravel()

    ranked = {}

    order = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    rank = 0

    for idx in order:

        if scores[idx] <= 0:
            continue

        doc_id = doc_ids[idx]

        rank += 1
        ranked[doc_id] = {
            "rank": rank,
            "score": float(scores[idx])
        }

        if rank >= TOP_K:
            break

    return ranked


# ============================================================
# BM25
# ============================================================

def search_bm25(query):

    terms = set(preprocess_text(query).split())

    if not terms:
        return {}

    scores = Counter()

    for term in terms:

        if term not in inverted_index:
            continue

        postings = inverted_index[term]
        df_term = len(postings)

        idf = math.log(
            1 + (N - df_term + 0.5) / (df_term + 0.5)
        )

        for posting in postings:

            doc_id = str(posting["doc_id"])
            tf = posting["tf"]
            dl = document_lengths.get(doc_id, 0)

            denominator = tf + K1 * (
                1 - B + B * (dl / avgdl)
            )

            score = idf * (
                tf * (K1 + 1) / denominator
            )

            scores[doc_id] += score

    ranked = {}

    sorted_scores = scores.most_common(TOP_K)

    for rank, (doc_id, score) in enumerate(
        sorted_scores, start=1
    ):
        ranked[doc_id] = {
            "rank": rank,
            "score": float(score)
        }

    return ranked


# ============================================================
# MEMBUAT KANDIDAT EVALUASI
# ============================================================

all_rows = []

print("\n" + "=" * 60)
print("MENGHASILKAN KANDIDAT EVALUASI")
print("=" * 60)

for number, query in enumerate(QUERIES, start=1):

    print(f"\n[{number}/10] Query: {query}")

    cosine_results = search_cosine(query)
    bm25_results = search_bm25(query)

    candidate_ids = set(cosine_results) | set(bm25_results)

    processed_query = preprocess_text(query)

    for doc_id in candidate_ids:

        doc = documents.get(doc_id)

        if doc is None:
            continue

        cosine = cosine_results.get(doc_id, {})
        bm25 = bm25_results.get(doc_id, {})

        all_rows.append({
            "query": query,
            "processed_query": processed_query,
            "doc_id": doc_id,
            "title": doc["title"],
            "content": doc["content"],
            "url": doc["url"],
            "cosine_rank": cosine.get("rank", ""),
            "cosine_score": cosine.get("score", ""),
            "bm25_rank": bm25.get("rank", ""),
            "bm25_score": bm25.get("score", ""),
            "relevant": "",
            "judgment_note": ""
        })

    print(f"Kandidat Cosine : {len(cosine_results)}")
    print(f"Kandidat BM25   : {len(bm25_results)}")
    print(f"Gabungan        : {len(candidate_ids)}")

# ============================================================
# SIMPAN FILE
# ============================================================

result_df = pd.DataFrame(all_rows)

result_df = result_df.sort_values(
    ["query", "cosine_rank", "bm25_rank"],
    na_position="last"
)

result_df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("KANDIDAT EVALUASI BERHASIL DIBUAT")
print("=" * 60)

print(f"Total baris kandidat: {len(result_df)}")
print(f"File: {OUTPUT_PATH}")

print("\nIsi kolom relevant:")
print("1 = Dokumen relevan")
print("0 = Dokumen tidak relevan")
print("Isi penilaian secara manual sebelum menghitung metrik.")
