from __future__ import annotations

import argparse
import json
import re
import sys
from functools import lru_cache
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval_core import create_snippet, load_documents

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DOC_EMBEDDINGS_PATH = ROOT / "index" / "doc_embeddings.npy"
SEMANTIC_META_PATH = ROOT / "index" / "semantic_meta.json"


def _get_sentence_transformers() -> Any:
    try:
        import sentence_transformers
    except ImportError as error:
        raise ImportError(
            "sentence-transformers belum terpasang. "
            "Jalankan: pip install -r requirements.txt"
        ) from error
    return sentence_transformers


def _sentence_transformers_version() -> str:
    try:
        return importlib_metadata.version("sentence-transformers")
    except importlib_metadata.PackageNotFoundError:
        module = _get_sentence_transformers()
        return str(getattr(module, "__version__", "unknown"))


@lru_cache(maxsize=2)
def load_model(model_name: str = DEFAULT_MODEL) -> Any:
    sentence_transformers = _get_sentence_transformers()
    return sentence_transformers.SentenceTransformer(model_name)


def build_document_text(title: str, content: str) -> str:
    text = f"{title}. {content}"
    return re.sub(r"\s+", " ", text).strip()


def _clean_query(query: str) -> str:
    return re.sub(r"\s+", " ", str(query)).strip()


def build_embeddings(
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 32,
) -> dict[str, Any]:
    documents = load_documents()
    doc_ids = list(documents.keys())
    texts = [
        build_document_text(document["title"], document["content"])
        for document in documents.values()
    ]

    model = load_model(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2 or embeddings.shape[0] != len(doc_ids):
        raise ValueError(
            "Bentuk embedding tidak sesuai dengan jumlah dokumen."
        )

    DOC_EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(DOC_EMBEDDINGS_PATH, embeddings)

    meta = {
        "model_name": model_name,
        "dimension": int(embeddings.shape[1]),
        "doc_ids": doc_ids,
        "sentence_transformers_version": _sentence_transformers_version(),
        "num_documents": len(doc_ids),
        "embedding_file": "index/doc_embeddings.npy",
        "text_template": "title + '. ' + content",
        "normalized": True,
    }

    with open(SEMANTIC_META_PATH, "w", encoding="utf-8") as file:
        json.dump(meta, file, ensure_ascii=False, indent=2)

    _load_semantic_artifacts.cache_clear()
    return meta


@lru_cache(maxsize=1)
def _load_semantic_artifacts() -> tuple[np.ndarray, list[str], dict[str, Any]]:
    if not DOC_EMBEDDINGS_PATH.exists() or not SEMANTIC_META_PATH.exists():
        raise FileNotFoundError(
            "Artefak embedding belum tersedia. "
            "Jalankan: python src/semantic_search.py --build"
        )

    embeddings = np.load(DOC_EMBEDDINGS_PATH)
    with open(SEMANTIC_META_PATH, "r", encoding="utf-8") as file:
        meta = json.load(file)

    doc_ids = [str(doc_id) for doc_id in meta.get("doc_ids", [])]

    if embeddings.ndim != 2 or embeddings.shape[0] != len(doc_ids):
        raise ValueError(
            "Jumlah baris embedding tidak sesuai dengan metadata doc_ids."
        )

    if int(meta.get("dimension", -1)) != int(embeddings.shape[1]):
        raise ValueError(
            "Dimensi embedding tidak sesuai dengan metadata."
        )

    documents = load_documents()
    missing_documents = [doc_id for doc_id in doc_ids if doc_id not in documents]
    if missing_documents:
        raise ValueError(
            f"doc_id pada metadata tidak ditemukan di dataset: {missing_documents[:5]}"
        )

    return embeddings, doc_ids, meta


def search_semantic(
    query: str,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    if query is None or not str(query).strip() or top_k <= 0:
        return []

    clean_query = _clean_query(query)
    embeddings, doc_ids, meta = _load_semantic_artifacts()
    model = load_model(str(meta["model_name"]))

    query_embedding = model.encode(
        [clean_query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    query_embedding = np.asarray(query_embedding, dtype=np.float32)

    scores = cosine_similarity(query_embedding, embeddings).ravel()
    ordered_indices = sorted(
        range(len(scores)),
        key=lambda index: float(scores[index]),
        reverse=True,
    )[:top_k]

    documents = load_documents()
    results: list[dict[str, Any]] = []

    for index in ordered_indices:
        doc_id = doc_ids[index]
        document = documents.get(doc_id)
        if document is None:
            continue

        results.append(
            {
                "rank": len(results) + 1,
                "doc_id": doc_id,
                "title": document["title"],
                "url": document["url"],
                "score": float(scores[index]),
                "snippet": create_snippet(document["content"], clean_query),
            }
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build dan jalankan semantic search berbasis Sentence Transformers."
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Encode ulang seluruh dokumen dan simpan artefak embedding.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Nama model Sentence Transformers.",
    )
    parser.add_argument(
        "--query",
        action="append",
        default=None,
        help="Query pencarian; dapat diulang untuk beberapa query.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Jumlah hasil teratas yang ditampilkan.",
    )
    args = parser.parse_args()

    artifacts_missing = not (
        DOC_EMBEDDINGS_PATH.exists() and SEMANTIC_META_PATH.exists()
    )

    if args.build or artifacts_missing:
        meta = build_embeddings(model_name=args.model)
        print(
            f"Embedding tersimpan: {meta['num_documents']} dokumen, "
            f"dimensi {meta['dimension']}, model {meta['model_name']}"
        )
    else:
        _, _, meta = _load_semantic_artifacts()
        print(
            f"Embedding dimuat: {len(meta['doc_ids'])} dokumen, "
            f"dimensi {meta['dimension']}, model {meta['model_name']}"
        )

    if args.query:
        for query in args.query:
            results = search_semantic(query, top_k=args.top_k)
            print(f"\nQuery: {query}")
            print(f"Hasil: {len(results)}")
            for result in results:
                print(
                    f"{result['rank']}. {result['doc_id']} | "
                    f"{result['score']:.4f} | {result['title']}"
                )
                print(f"   {result['snippet']}")


if __name__ == "__main__":
    main()
