from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval_core import (
    search_bm25,
    search_hybrid_rrf,
    search_tfidf_cosine,
)
from src.semantic_search import search_semantic

EVALUATION_SCRIPT = ROOT / "src" / "evaluation.py"
ORIGINAL_CANDIDATES_PATH = ROOT / "index" / "evaluation_candidates.csv"
NEW_CANDIDATES_PATH = ROOT / "index" / "evaluation_candidates_new_semantic.csv"

PER_QUERY_OUTPUT_PATH = ROOT / "index" / "t3_evaluation_per_query.csv"
SUMMARY_OUTPUT_PATH = ROOT / "index" / "t3_evaluation_summary.csv"
QUALITATIVE_OUTPUT_PATH = ROOT / "index" / "t3_qualitative_comparison.csv"

METHODS = [
    "TF-IDF Cosine",
    "BM25",
    "Semantic Search",
    "Hybrid RRF",
]
KS = [5, 10]
RETRIEVAL_K = 10
RRF_K = 60
QUALITATIVE_QUERIES = ["kecerdasan buatan", "smartphone"]


def load_queries(path: Path = EVALUATION_SCRIPT) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "QUERIES":
                return [str(query) for query in ast.literal_eval(node.value)]
    raise ValueError(f"Variabel QUERIES tidak ditemukan di {path}")


def _load_labeled_pairs(
    path: Path,
    qrels: dict[tuple[str, str], int],
) -> tuple[int, int]:
    if not path.exists():
        return 0, 0

    df = pd.read_csv(path)
    if "query" not in df.columns or "doc_id" not in df.columns:
        raise ValueError(f"Kolom query/doc_id tidak ditemukan di {path}")

    relevant = pd.to_numeric(
        df.get("relevant", pd.Series(index=df.index, dtype=float)),
        errors="coerce",
    )

    labeled = 0
    unlabeled = 0
    for query, doc_id, rel in zip(df["query"], df["doc_id"], relevant):
        if pd.isna(rel):
            unlabeled += 1
            continue

        rel_value = int(rel)
        if rel_value not in (0, 1):
            raise ValueError(
                f"Nilai relevant harus 0/1: ({query}, {doc_id}) = {rel}"
            )

        key = (str(query), str(doc_id))
        if key in qrels and qrels[key] != rel_value:
            raise ValueError(
                f"Label konflik untuk pasangan {key}: "
                f"{qrels[key]} vs {rel_value}"
            )
        qrels[key] = rel_value
        labeled += 1

    return labeled, unlabeled


def load_qrels() -> tuple[dict[tuple[str, str], int], dict[str, int], int]:
    qrels: dict[tuple[str, str], int] = {}
    original_labeled, _ = _load_labeled_pairs(ORIGINAL_CANDIDATES_PATH, qrels)
    new_labeled, new_unlabeled = _load_labeled_pairs(
        NEW_CANDIDATES_PATH,
        qrels,
    )
    stats = {
        "original_labeled": original_labeled,
        "new_labeled": new_labeled,
        "new_unlabeled": new_unlabeled,
        "total_labeled": len(qrels),
    }
    return qrels, stats, new_unlabeled


def retrieve_all(query: str) -> dict[str, list[dict[str, Any]]]:
    return {
        "TF-IDF Cosine": search_tfidf_cosine(query, top_k=RETRIEVAL_K),
        "BM25": search_bm25(query, top_k=RETRIEVAL_K),
        "Semantic Search": search_semantic(query, top_k=RETRIEVAL_K),
        "Hybrid RRF": search_hybrid_rrf(
            query,
            top_k=RETRIEVAL_K,
            rrf_k=RRF_K,
        ),
    }


def compute_metrics_at_k(
    doc_ids: list[str],
    query: str,
    qrels: dict[tuple[str, str], int],
    k: int,
    total_relevant: int,
) -> dict[str, Any]:
    top_doc_ids = doc_ids[:k]
    relevances: list[int] = []
    unjudged = 0

    for doc_id in top_doc_ids:
        key = (query, str(doc_id))
        if key in qrels:
            relevances.append(qrels[key])
        else:
            relevances.append(0)
            unjudged += 1

    hits = sum(relevances)
    precision = hits / k if k > 0 else 0.0
    recall = hits / total_relevant if total_relevant > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    reciprocal_rank = 0.0
    for rank, relevance in enumerate(relevances, start=1):
        if relevance == 1:
            reciprocal_rank = 1.0 / rank
            break

    ap_denominator = min(total_relevant, k)
    if ap_denominator > 0:
        running_hits = 0
        precision_sum = 0.0
        for rank, relevance in enumerate(relevances, start=1):
            if relevance == 1:
                running_hits += 1
                precision_sum += running_hits / rank
        average_precision = precision_sum / ap_denominator
    else:
        average_precision = 0.0

    return {
        "num_retrieved": len(top_doc_ids),
        "num_unjudged": unjudged,
        "total_relevant": total_relevant,
        "relevant_retrieved": hits,
        "precision@k": precision,
        "recall@k": recall,
        "f1@k": f1,
        "mrr@k": reciprocal_rank,
        "map@k": average_precision,
    }


def build_qualitative_rows(
    selected_queries: list[str],
    all_rankings: dict[str, dict[str, list[dict[str, Any]]]],
    qrels: dict[tuple[str, str], int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for query in selected_queries:
        method_rankings = all_rankings[query]
        for method in METHODS:
            for rank, result in enumerate(method_rankings[method][:5], start=1):
                doc_id = str(result["doc_id"])
                key = (query, doc_id)
                if key in qrels:
                    judged_relevant: Any = qrels[key]
                    judgment_status = (
                        "relevant" if qrels[key] == 1 else "not_relevant"
                    )
                else:
                    judged_relevant = ""
                    judgment_status = "unjudged"

                rows.append(
                    {
                        "query": query,
                        "method": method,
                        "rank": rank,
                        "doc_id": doc_id,
                        "title": result["title"],
                        "score": float(result["score"]),
                        "url": result["url"],
                        "snippet": result["snippet"],
                        "judged_relevant": judged_relevant,
                        "judgment_status": judgment_status,
                    }
                )
    return rows


def main() -> None:
    queries = load_queries()
    qrels, label_stats, new_unlabeled = load_qrels()

    total_relevant_by_query = {
        query: sum(
            1
            for (q, _), relevance in qrels.items()
            if q == query and relevance == 1
        )
        for query in queries
    }

    print("MEMUAT QRELS")
    print(f"Pasangan berlabel asli          : {label_stats['original_labeled']}")
    print(f"Pasangan berlabel baru         : {label_stats['new_labeled']}")
    print(f"Pasangan baru belum berlabel   : {label_stats['new_unlabeled']}")
    print(f"Total pasangan qrels           : {label_stats['total_labeled']}")
    if new_unlabeled > 0:
        print(
            "PERHATIAN: kandidat baru yang belum berlabel dianggap "
            "non-relevan (0) pada evaluasi ini."
        )

    per_query_rows: list[dict[str, Any]] = []
    all_rankings: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for query in queries:
        rankings = retrieve_all(query)
        all_rankings[query] = rankings
        total_relevant = total_relevant_by_query.get(query, 0)

        for method in METHODS:
            doc_ids = [str(result["doc_id"]) for result in rankings[method]]
            for k in KS:
                metrics = compute_metrics_at_k(
                    doc_ids=doc_ids,
                    query=query,
                    qrels=qrels,
                    k=k,
                    total_relevant=total_relevant,
                )
                per_query_rows.append(
                    {
                        "query": query,
                        "method": method,
                        "k": k,
                        **metrics,
                    }
                )

    per_query_df = pd.DataFrame(per_query_rows)
    query_order = {query: index for index, query in enumerate(queries)}
    method_order = {method: index for index, method in enumerate(METHODS)}
    per_query_df["_query_order"] = per_query_df["query"].map(query_order)
    per_query_df["_method_order"] = per_query_df["method"].map(method_order)
    per_query_df = (
        per_query_df.sort_values(["_query_order", "_method_order", "k"])
        .drop(columns=["_query_order", "_method_order"])
        .reset_index(drop=True)
    )
    per_query_df.to_csv(
        PER_QUERY_OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    summary_df = (
        per_query_df.groupby(["method", "k"], as_index=False)
        .agg(
            {
                "precision@k": "mean",
                "recall@k": "mean",
                "f1@k": "mean",
                "mrr@k": "mean",
                "map@k": "mean",
                "num_unjudged": "mean",
                "query": "nunique",
            }
        )
        .rename(
            columns={
                "mrr@k": "mrr",
                "map@k": "map",
                "num_unjudged": "avg_unjudged@k",
                "query": "num_queries",
            }
        )
    )
    summary_df["_method_order"] = summary_df["method"].map(method_order)
    summary_df = (
        summary_df.sort_values(["_method_order", "k"])
        .drop(columns=["_method_order"])
        .reset_index(drop=True)
    )
    summary_df.to_csv(
        SUMMARY_OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    selected_queries = [
        query for query in QUALITATIVE_QUERIES if query in all_rankings
    ]
    for query in queries:
        if len(selected_queries) >= 2:
            break
        if query not in selected_queries:
            selected_queries.append(query)

    qualitative_rows = build_qualitative_rows(
        selected_queries=selected_queries,
        all_rankings=all_rankings,
        qrels=qrels,
    )
    qualitative_df = pd.DataFrame(qualitative_rows)
    qualitative_df.to_csv(
        QUALITATIVE_OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nEVALUASI TERSIMPAN")
    print(f"Per query : {PER_QUERY_OUTPUT_PATH} ({len(per_query_df)} baris)")
    print(f"Ringkasan : {SUMMARY_OUTPUT_PATH} ({len(summary_df)} baris)")
    print(
        "Kualitatif: "
        f"{QUALITATIVE_OUTPUT_PATH} ({len(qualitative_df)} baris, "
        f"query={selected_queries})"
    )
    print("\nRINGKASAN METRIK")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
