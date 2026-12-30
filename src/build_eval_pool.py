from __future__ import annotations

import ast
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval_core import (
    load_documents,
    search_bm25,
    search_hybrid_rrf,
    search_tfidf_cosine,
)
from src.semantic_search import search_semantic

EVALUATION_SCRIPT = ROOT / "src" / "evaluation.py"
EXISTING_CANDIDATES_PATH = ROOT / "index" / "evaluation_candidates.csv"
NEW_CANDIDATES_PATH = ROOT / "index" / "evaluation_candidates_new_semantic.csv"

TOP_K = 10
RRF_K = 60

NEW_COLUMNS = [
    "query",
    "doc_id",
    "title",
    "content",
    "url",
    "semantic_rank",
    "semantic_score",
    "hybrid_rank",
    "hybrid_score",
    "source",
    "relevant",
    "judgment_note",
]


def load_queries(path: Path = EVALUATION_SCRIPT) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "QUERIES":
                return [str(query) for query in ast.literal_eval(node.value)]
    raise ValueError(f"Variabel QUERIES tidak ditemukan di {path}")


def _pair_set(df: pd.DataFrame) -> set[tuple[str, str]]:
    return {
        (str(query), str(doc_id))
        for query, doc_id in zip(df["query"], df["doc_id"])
    }


def _existing_label_map(path: Path) -> dict[tuple[str, str], dict[str, object]]:
    if not path.exists():
        return {}

    df = pd.read_csv(path)
    labels: dict[tuple[str, str], dict[str, object]] = {}
    for _, row in df.iterrows():
        key = (str(row.get("query", "")), str(row.get("doc_id", "")))
        relevant = row.get("relevant", "")
        note = row.get("judgment_note", "")
        labels[key] = {
            "relevant": "" if pd.isna(relevant) else relevant,
            "judgment_note": "" if pd.isna(note) else note,
        }
    return labels


def main() -> None:
    queries = load_queries()
    existing_df = pd.read_csv(EXISTING_CANDIDATES_PATH)
    original_pairs = _pair_set(existing_df)
    documents = load_documents()
    existing_labels = _existing_label_map(NEW_CANDIDATES_PATH)

    new_rows: dict[tuple[str, str], dict[str, object]] = {}
    semantic_total = 0
    hybrid_total = 0
    semantic_new = 0
    hybrid_new = 0
    baseline_missing = 0

    for query in queries:
        cosine_results = search_tfidf_cosine(query, top_k=TOP_K)
        bm25_results = search_bm25(query, top_k=TOP_K)
        semantic_results = search_semantic(query, top_k=TOP_K)
        hybrid_results = search_hybrid_rrf(query, top_k=TOP_K, rrf_k=RRF_K)

        cosine_pairs = {(query, str(result["doc_id"])) for result in cosine_results}
        bm25_pairs = {(query, str(result["doc_id"])) for result in bm25_results}
        baseline_missing += len((cosine_pairs | bm25_pairs) - original_pairs)

        semantic_map = {
            str(result["doc_id"]): result for result in semantic_results
        }
        hybrid_map = {
            str(result["doc_id"]): result for result in hybrid_results
        }

        semantic_pairs = {(query, doc_id) for doc_id in semantic_map}
        hybrid_pairs = {(query, doc_id) for doc_id in hybrid_map}

        semantic_total += len(semantic_pairs)
        hybrid_total += len(hybrid_pairs)

        new_semantic_pairs = semantic_pairs - original_pairs
        new_hybrid_pairs = hybrid_pairs - original_pairs
        semantic_new += len(new_semantic_pairs)
        hybrid_new += len(new_hybrid_pairs)

        for key in sorted(new_semantic_pairs | new_hybrid_pairs):
            _, doc_id = key
            document = documents[doc_id]
            semantic_result = semantic_map.get(doc_id)
            hybrid_result = hybrid_map.get(doc_id)
            sources = []
            if semantic_result is not None:
                sources.append("Semantic Search")
            if hybrid_result is not None:
                sources.append("Hybrid RRF")

            new_rows[key] = {
                "query": query,
                "doc_id": doc_id,
                "title": document["title"],
                "content": document["content"],
                "url": document["url"],
                "semantic_rank": (
                    semantic_result["rank"] if semantic_result is not None else ""
                ),
                "semantic_score": (
                    semantic_result["score"] if semantic_result is not None else ""
                ),
                "hybrid_rank": (
                    hybrid_result["rank"] if hybrid_result is not None else ""
                ),
                "hybrid_score": (
                    hybrid_result["score"] if hybrid_result is not None else ""
                ),
                "source": "; ".join(sources),
                "relevant": "",
                "judgment_note": "",
            }

        print(
            f"{query:22} | semantic_new={len(new_semantic_pairs):2} "
            f"| hybrid_new={len(new_hybrid_pairs):2} "
            f"| combined_new={len(new_semantic_pairs | new_hybrid_pairs):2}"
        )

    for key, labels in existing_labels.items():
        if key in new_rows:
            new_rows[key]["relevant"] = labels["relevant"]
            new_rows[key]["judgment_note"] = labels["judgment_note"]

    output_df = pd.DataFrame(list(new_rows.values()), columns=NEW_COLUMNS)
    if output_df.empty:
        print("\nTidak ada kandidat baru dari Semantic Search atau Hybrid RRF.")
    else:
        output_df.to_csv(
            NEW_CANDIDATES_PATH,
            index=False,
            encoding="utf-8-sig",
        )

    print("\nRINGKASAN POOLED CANDIDATES")
    print(f"Pasangan pada evaluation_candidates.csv : {len(original_pairs)}")
    print(f"Kandidat Semantic Search               : {semantic_total}")
    print(f"Kandidat Hybrid RRF                    : {hybrid_total}")
    print(f"Kandidat Semantic baru                 : {semantic_new}")
    print(f"Kandidat Hybrid baru                   : {hybrid_new}")
    print(f"Pasangan baru gabungan                 : {len(output_df)}")
    print(
        "Dokumen unik pada pasangan baru        : "
        f"{output_df['doc_id'].nunique() if not output_df.empty else 0}"
    )
    print(f"Kandidat baseline hilang dari pool lama: {baseline_missing}")
    print(f"Output baru                            : {NEW_CANDIDATES_PATH}")
    print("Kolom relevant dan judgment_note dibiarkan kosong untuk pelabelan manual.")


if __name__ == "__main__":
    main()
