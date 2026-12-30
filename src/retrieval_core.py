from __future__ import annotations

import html
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import preprocess_text

DATASET_PATH = ROOT / "data" / "dataset_preprocessed.csv"
INVERTED_INDEX_PATH = ROOT / "index" / "inverted_index.json"
TFIDF_MATRIX_PATH = ROOT / "index" / "tfidf_matrix.npz"
VOCABULARY_PATH = ROOT / "index" / "vocabulary.json"
IDF_STATISTICS_PATH = ROOT / "index" / "idf_statistics.csv"
DOCUMENT_ORDER_PATH = ROOT / "index" / "document_order.json"

K1 = 1.5
B = 0.75
DEFAULT_TOP_K = 10


@dataclass(frozen=True)
class RetrievalResources:
    documents: dict[str, dict[str, str]]
    tfidf_matrix: Any
    vocab_map: dict[str, int]
    idf_scores: dict[str, float]
    doc_ids: list[str]
    inverted_index: dict[str, list[dict[str, Any]]]
    document_lengths: dict[str, int]
    total_documents: int
    avgdl: float


@lru_cache(maxsize=1)
def load_documents() -> dict[str, dict[str, str]]:
    df = pd.read_csv(DATASET_PATH)

    required_columns = {"doc_id", "title", "url", "content"}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {sorted(missing)}")

    documents: dict[str, dict[str, str]] = {}
    for _, row in df.iterrows():
        doc_id = str(row["doc_id"])
        content = row["content"]
        if pd.isna(content):
            content = ""
        documents[doc_id] = {
            "title": str(row["title"]),
            "url": str(row["url"]),
            "content": str(content),
        }

    return documents


def create_snippet(content: Any, query: str, max_length: int = 240) -> str:
    if content is None or not str(content).strip():
        return "Cuplikan artikel tidak tersedia."

    text = html.unescape(str(content))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text_lower = text.lower()

    original_words = re.findall(r"\b[\w]+\b", str(query).lower())
    processed_words = preprocess_text(str(query)).split()
    search_words = list(dict.fromkeys(original_words + processed_words))

    position = -1
    for word in search_words:
        if len(word) < 2:
            continue
        position = text_lower.find(word)
        if position != -1:
            break

    start = 0 if position == -1 else max(0, position - 80)
    end = min(len(text), start + max_length)
    snippet = text[start:end].strip()

    if start > 0:
        snippet = "..." + snippet
    if end < len(text):
        snippet += "..."

    return snippet


def _load_vocabulary_map() -> dict[str, int]:
    with open(VOCABULARY_PATH, "r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    if isinstance(vocabulary, list):
        return {str(term): index for index, term in enumerate(vocabulary)}

    if isinstance(vocabulary, dict):
        if "vocabulary" in vocabulary:
            return {
                str(term): index
                for index, term in enumerate(vocabulary["vocabulary"])
            }
        return {str(term): int(index) for term, index in vocabulary.items()}

    raise ValueError("Format vocabulary.json tidak valid.")


def _load_idf_scores() -> dict[str, float]:
    idf_df = pd.read_csv(IDF_STATISTICS_PATH)
    required_columns = {"term", "idf"}
    missing = required_columns.difference(idf_df.columns)
    if missing:
        raise ValueError(
            f"Kolom idf_statistics.csv tidak lengkap: {sorted(missing)}"
        )

    return {
        str(term): float(score)
        for term, score in zip(idf_df["term"], idf_df["idf"])
    }


def _load_document_order() -> list[str]:
    with open(DOCUMENT_ORDER_PATH, "r", encoding="utf-8") as file:
        document_order = json.load(file)

    if isinstance(document_order, dict):
        document_order = (
            document_order.get("document_order")
            or document_order.get("documents")
        )

    if not isinstance(document_order, list):
        raise ValueError("Format document_order.json tidak dikenali.")

    return [str(doc_id) for doc_id in document_order]


@lru_cache(maxsize=1)
def load_resources() -> RetrievalResources:
    documents = load_documents()
    tfidf_matrix = load_npz(TFIDF_MATRIX_PATH)
    vocab_map = _load_vocabulary_map()
    idf_scores = _load_idf_scores()
    doc_ids = _load_document_order()

    if tfidf_matrix.shape != (len(doc_ids), len(vocab_map)):
        raise ValueError(
            "Dimensi tfidf_matrix.npz tidak sesuai dengan "
            "document_order.json dan vocabulary.json."
        )

    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError("Ditemukan doc_id duplikat pada document_order.json.")

    with open(INVERTED_INDEX_PATH, "r", encoding="utf-8") as file:
        index_data = json.load(file)

    metadata = index_data["metadata"]
    total_documents = int(metadata["total_documents"])
    avgdl = float(metadata["average_document_length"])

    if total_documents != len(doc_ids):
        raise ValueError(
            "Jumlah dokumen pada inverted_index.json tidak sesuai "
            "dengan document_order.json."
        )

    return RetrievalResources(
        documents=documents,
        tfidf_matrix=tfidf_matrix,
        vocab_map=vocab_map,
        idf_scores=idf_scores,
        doc_ids=doc_ids,
        inverted_index=index_data["inverted_index"],
        document_lengths={
            str(doc_id): int(length)
            for doc_id, length in index_data["document_lengths"].items()
        },
        total_documents=total_documents,
        avgdl=avgdl,
    )


def _format_result(
    rank: int,
    doc_id: str,
    score: float,
    query: str,
    documents: dict[str, dict[str, str]],
) -> dict[str, Any] | None:
    document = documents.get(doc_id)
    if document is None:
        return None

    return {
        "rank": rank,
        "doc_id": doc_id,
        "title": document["title"],
        "url": document["url"],
        "score": float(score),
        "snippet": create_snippet(document["content"], query),
    }


def search_tfidf_cosine(
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    if not query or not str(query).strip() or top_k <= 0:
        return []

    query = str(query)
    resources = load_resources()
    processed_query = preprocess_text(query)
    terms = processed_query.split()

    if not terms:
        return []

    query_tf = Counter(terms)
    total_terms = resources.tfidf_matrix.shape[1]
    columns: list[int] = []
    values: list[float] = []

    for term, tf in query_tf.items():
        term_index = resources.vocab_map.get(term)
        if term_index is None:
            continue

        idf = resources.idf_scores.get(term)
        if idf is None:
            continue

        weight = float(tf * idf)
        if weight != 0.0:
            columns.append(int(term_index))
            values.append(weight)

    if not columns:
        return []

    query_vector = csr_matrix(
        (values, ([0] * len(columns), columns)),
        shape=(1, total_terms),
        dtype=np.float64,
    )

    similarities = cosine_similarity(
        query_vector,
        resources.tfidf_matrix,
    ).ravel()

    ranked = [
        (resources.doc_ids[index], float(score))
        for index, score in enumerate(similarities)
        if score > 0
    ]
    ranked.sort(key=lambda item: item[1], reverse=True)

    results: list[dict[str, Any]] = []
    for doc_id, score in ranked[:top_k]:
        result = _format_result(
            rank=len(results) + 1,
            doc_id=doc_id,
            score=score,
            query=query,
            documents=resources.documents,
        )
        if result is not None:
            results.append(result)

    return results


def search_bm25(
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    if not query or not str(query).strip() or top_k <= 0:
        return []

    query = str(query)
    resources = load_resources()
    processed_query = preprocess_text(query)
    terms = set(processed_query.split())

    if not terms:
        return []

    scores: Counter[str] = Counter()

    for term in terms:
        postings = resources.inverted_index.get(term)
        if not postings:
            continue

        df_term = len(postings)
        idf = math.log(
            1 + (resources.total_documents - df_term + 0.5) / (df_term + 0.5)
        )

        for posting in postings:
            doc_id = str(posting["doc_id"])
            tf = posting["tf"]
            dl = resources.document_lengths.get(doc_id, 0)

            denominator = tf + K1 * (
                1 - B + B * (dl / resources.avgdl)
            )
            score = idf * ((tf * (K1 + 1)) / denominator)
            scores[doc_id] += score

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )[:top_k]

    results: list[dict[str, Any]] = []
    for doc_id, score in ranked:
        result = _format_result(
            rank=len(results) + 1,
            doc_id=doc_id,
            score=score,
            query=query,
            documents=resources.documents,
        )
        if result is not None:
            results.append(result)

    return results


def search_hybrid_rrf(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    if not query or not str(query).strip() or top_k <= 0:
        return []
    if rrf_k < 0:
        raise ValueError("rrf_k harus bernilai >= 0.")

    from src.semantic_search import search_semantic

    bm25_results = search_bm25(query, top_k=top_k)
    semantic_results = search_semantic(query, top_k=top_k)

    if not bm25_results and not semantic_results:
        return []

    fused_scores: dict[str, float] = {}
    metadata: dict[str, dict[str, Any]] = {}
    component_ranks: dict[str, dict[str, int]] = {}

    for method_name, results in (
        ("bm25", bm25_results),
        ("semantic", semantic_results),
    ):
        for rank, result in enumerate(results, start=1):
            doc_id = str(result["doc_id"])
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + (
                1.0 / (rrf_k + rank)
            )
            metadata.setdefault(doc_id, result)
            component_ranks.setdefault(doc_id, {})[method_name] = rank

    ranked_doc_ids = sorted(
        fused_scores,
        key=lambda doc_id: (-fused_scores[doc_id], doc_id),
    )[:top_k]

    hybrid_results: list[dict[str, Any]] = []
    for doc_id in ranked_doc_ids:
        source = metadata[doc_id]
        ranks = component_ranks.get(doc_id, {})
        hybrid_results.append(
            {
                "rank": len(hybrid_results) + 1,
                "doc_id": doc_id,
                "title": source["title"],
                "url": source["url"],
                "score": float(fused_scores[doc_id]),
                "snippet": source["snippet"],
                "bm25_rank": ranks.get("bm25"),
                "semantic_rank": ranks.get("semantic"),
            }
        )

    return hybrid_results
