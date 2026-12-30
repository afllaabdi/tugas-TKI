from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import ensure_data_and_index, get_hf_dataset_repo
from src.hybrid_search import search_hybrid_rrf
from src.retrieval_core import (
    load_documents,
    search_bm25,
    search_tfidf_cosine,
)
from src.semantic_search import (
    DEFAULT_MODEL,
    SEMANTIC_META_PATH,
    search_semantic,
)

RRF_K = 60

SEMANTIC_LABEL = "Semantic Search (Embedding)"
HYBRID_LABEL = "Hybrid Search (BM25 + Semantic RRF)"
BM25_LABEL = "BM25 Okapi"
TFIDF_LABEL = "TF-IDF Cosine Similarity"
COMPARE_LABEL = "Bandingkan Metode (Side-by-Side)"

SINGLE_METHODS = [
    SEMANTIC_LABEL,
    HYBRID_LABEL,
    BM25_LABEL,
    TFIDF_LABEL,
]
METHOD_OPTIONS = SINGLE_METHODS + [COMPARE_LABEL]

SCORE_LABELS = {
    SEMANTIC_LABEL: "Cosine similarity",
    HYBRID_LABEL: "Skor RRF",
    BM25_LABEL: "Skor BM25",
    TFIDF_LABEL: "Cosine similarity",
}


@st.cache_resource(show_spinner="Menyiapkan dataset dan indeks dari Hugging Face Hub...")
def bootstrap_artifacts() -> str:
    """Ensure local dataset and index files exist; download from HF if missing."""
    repo_id = get_hf_dataset_repo()
    ensure_data_and_index(repo_id=repo_id, include_optional=False)
    return repo_id


@st.cache_data(show_spinner=False)
def load_semantic_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "model_name": DEFAULT_MODEL,
        "dimension": None,
        "sentence_transformers_version": None,
    }
    if SEMANTIC_META_PATH.exists():
        try:
            with open(SEMANTIC_META_PATH, "r", encoding="utf-8") as file:
                metadata = json.load(file)
            info.update(
                {
                    key: metadata.get(key)
                    for key in info
                    if metadata.get(key) is not None
                }
            )
        except (OSError, json.JSONDecodeError):
            pass
    return info


@st.cache_data(show_spinner=False)
def load_documents_cached() -> dict[str, dict[str, str]]:
    return load_documents()


def run_search(method: str, query: str, top_k: int) -> list[dict[str, Any]]:
    if method == SEMANTIC_LABEL:
        return search_semantic(query, top_k=top_k)
    if method == HYBRID_LABEL:
        return search_hybrid_rrf(query, top_k=top_k, rrf_k=RRF_K)
    if method == BM25_LABEL:
        return search_bm25(query, top_k=top_k)
    if method == TFIDF_LABEL:
        return search_tfidf_cosine(query, top_k=top_k)
    raise ValueError(f"Metode tidak dikenal: {method}")


def highlight_snippet(snippet: str, query: str) -> str:
    escaped = html.escape(str(snippet))
    terms = sorted(
        {
            term
            for term in re.findall(r"[\w-]+", str(query).lower())
            if len(term) >= 2
        },
        key=len,
        reverse=True,
    )
    if not terms:
        return escaped

    pattern = re.compile(
        "|".join(
            f"(?<!\\w){re.escape(term)}(?!\\w)"
            for term in terms
        ),
        re.IGNORECASE,
    )
    return pattern.sub(
        lambda match: (
            '<mark style="background-color:#ffe08a;color:#111;'
            'padding:0 2px;border-radius:3px;">'
            f"{match.group(0)}</mark>"
        ),
        escaped,
    )


def render_results(
    method: str,
    results: list[dict[str, Any]],
    query: str,
) -> None:
    if not results:
        st.warning("Tidak ditemukan dokumen yang relevan.")
        return

    st.success(f"Ditemukan {len(results)} dokumen.")
    score_label = SCORE_LABELS.get(method, "Skor")
    score_format = ".6f" if method == HYBRID_LABEL else ".4f"

    for result in results:
        with st.container(border=True):
            st.markdown(f"#### {result['rank']}. {result['title']}")
            st.caption(
                f"Doc ID: {result['doc_id']} | "
                f"{score_label}: {result['score']:{score_format}}"
            )
            st.markdown("**Cuplikan artikel:**")
            highlighted = highlight_snippet(
                result.get("snippet", ""),
                query,
            )
            st.markdown(
                f'<div style="line-height:1.6;">{highlighted}</div>',
                unsafe_allow_html=True,
            )

            url = str(result.get("url", ""))
            if url.startswith(("http://", "https://")):
                st.markdown(f"[Buka artikel]({url})")
            else:
                st.caption("URL artikel tidak tersedia.")


st.set_page_config(
    page_title="Mesin Pencari Berita Teknologi",
    page_icon="🔎",
    layout="wide",
)

try:
    active_hf_repo = bootstrap_artifacts()
    documents = load_documents_cached()
except Exception as error:
    st.error(f"Gagal menyiapkan dataset/indeks: {error}")
    st.stop()

semantic_info = load_semantic_info()
num_documents = len(documents)
model_name = str(semantic_info["model_name"])

with st.sidebar:
    st.header("Pengaturan Pencarian")
    method = st.selectbox(
        "Metode pencarian",
        METHOD_OPTIONS,
        index=0,
    )
    top_k = st.selectbox(
        "Jumlah hasil (Top-K)",
        [5, 10],
        index=0,
    )

    compare_a = None
    compare_b = None
    if method == COMPARE_LABEL:
        st.markdown("**Pilih metode yang dibandingkan**")
        compare_a = st.selectbox(
            "Metode A",
            SINGLE_METHODS,
            index=3,
            key="compare_a",
        )
        compare_b = st.selectbox(
            "Metode B",
            SINGLE_METHODS,
            index=0,
            key="compare_b",
        )
        if compare_a == compare_b:
            st.caption("Metode A dan B sama; pilih metode berbeda untuk perbandingan.")

    st.divider()
    st.header("Informasi Sistem")
    st.metric("Jumlah dokumen", f"{num_documents}")
    st.markdown("**Model embedding**")
    st.write(f"`{model_name}`")
    if semantic_info.get("dimension"):
        st.caption(f"Dimensi vektor: {semantic_info['dimension']}")
    if semantic_info.get("sentence_transformers_version"):
        st.caption(
            "Versi sentence-transformers: "
            f"{semantic_info['sentence_transformers_version']}"
        )
    st.caption(f"Hybrid RRF: k = {RRF_K} (BM25 + Semantic Search)")
    st.caption(
        f"Dataset HF: [`{active_hf_repo}`]"
        f"(https://huggingface.co/datasets/{active_hf_repo})"
    )

st.title("🔎 Mesin Pencari Berita Teknologi")
st.write(
    "Prototipe Tugas 3: TF-IDF Cosine Similarity, BM25 Okapi, "
    "Semantic Search berbasis Sentence Transformers, dan Hybrid RRF."
)
st.caption(
    f"Koleksi: {num_documents:,} dokumen | Metode aktif: {method}"
)
st.divider()

query = st.text_input(
    "Masukkan query pencarian",
    placeholder="Contoh: perkembangan internet",
)

if st.button("Cari Dokumen", type="primary"):
    if not query.strip():
        st.warning("Masukkan kata kunci terlebih dahulu.")
    elif method == COMPARE_LABEL:
        with st.spinner("Mencari dengan kedua metode..."):
            try:
                results_a = run_search(compare_a, query, top_k)
                results_b = run_search(compare_b, query, top_k)
            except Exception as error:
                st.error(f"Gagal melakukan pencarian: {error}")
            else:
                st.subheader("Perbandingan Metode")
                st.write(f"**Query:** {query}")
                col_a, col_b = st.columns(2, gap="large")
                with col_a:
                    st.markdown(f"### {compare_a}")
                    render_results(compare_a, results_a, query)
                with col_b:
                    st.markdown(f"### {compare_b}")
                    render_results(compare_b, results_b, query)
    else:
        with st.spinner("Mencari dokumen..."):
            try:
                results = run_search(method, query, top_k)
            except Exception as error:
                st.error(f"Gagal melakukan pencarian: {error}")
            else:
                st.subheader("Hasil Pencarian")
                st.write(f"**Query:** {query}")
                render_results(method, results, query)

st.divider()
st.caption(
    f"Model embedding: `{model_name}` | "
    f"Koleksi: {num_documents} dokumen | RRF k = {RRF_K}"
)
st.caption(
    "Information Retrieval System | TF-IDF Cosine, BM25, "
    "Semantic Search, Hybrid RRF"
)
