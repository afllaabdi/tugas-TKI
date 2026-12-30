from __future__ import annotations

import html
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import ensure_data_and_index, get_hf_dataset_repo
from src.hybrid_search import search_hybrid_rrf
from src.retrieval_core import load_documents, search_bm25, search_tfidf_cosine
from src.semantic_search import (
    DEFAULT_MODEL,
    SEMANTIC_META_PATH,
    search_semantic,
)

st.set_page_config(
    page_title="Mesin Pencari Berita Teknologi",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

RRF_K = 60

# -----------------------------------------------------------------------------
# Visual system: modern, responsive dashboard styling (presentation only).
# Retrieval algorithms, ranking, and evaluation data remain unchanged.
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
      :root {
        --ink: #0f172a; --text: #334155; --muted: #526175;
        --line: #dfe6f0; --line-strong: #c7d2e2;
        --surface: #ffffff; --canvas: #f5f7fb; --surface-soft: #eef2f9;
        --brand: #4338ca; --brand-strong: #3730a3; --brand-soft: #eef2ff;
        --accent: #0f766e; --accent-soft: #e6f7f4;
      }
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp {
        background:
          radial-gradient(900px 380px at 8% -8%, #e3e9ff 0, transparent 65%),
          radial-gradient(720px 320px at 100% 0%, #e2f5f1 0, transparent 60%),
          var(--canvas);
        color: var(--text);
      }
      [data-testid="stHeader"] { background: rgba(245,247,251,.86); backdrop-filter: blur(8px); }
      .block-container { max-width: 1400px; padding-top: 1.5rem; padding-bottom: 3rem; }
      h1, h2, h3, h4 { font-family: 'Manrope', sans-serif !important; color: var(--ink); letter-spacing: -.03em; }
      h1 { font-weight: 800 !important; }
      h2, h3 { font-weight: 750 !important; }
      h4 { font-weight: 700 !important; }
      [data-testid="stCaptionContainer"], .stCaption { color: var(--muted) !important; }
      [data-testid="stMarkdownContainer"] a { color: var(--brand-strong); font-weight: 600; text-decoration: underline; text-underline-offset: 2px; }
      [data-testid="stMarkdownContainer"] a:hover { color: var(--brand); }
      [data-testid="stMarkdownContainer"] code { background: var(--brand-soft); color: var(--brand-strong); border-radius: 6px; font-weight: 600; }
      hr { border-color: var(--line) !important; }

      /* Sidebar: dark navy dengan kontras teks yang konsisten */
      [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b162c 0%, #10213f 100%);
        border-right: 1px solid rgba(255,255,255,.08);
      }
      [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
      [data-testid="stSidebar"] h3, [data-testid="stSidebar"] h4,
      [data-testid="stSidebar"] strong,
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #f1f5f9 !important; }
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
      [data-testid="stSidebar"] .stCaption,
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] a { color: #b6c5dc !important; }
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] a {
        color: #93c5fd !important; text-decoration: underline; font-weight: 600;
      }
      [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.14) !important; }
      [data-testid="stSidebar"] [data-testid="stMetric"] {
        background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14);
        box-shadow: none; margin-bottom: .25rem;
      }
      [data-testid="stSidebar"] [data-testid="stMetricLabel"] p { color: #c7d3e6 !important; }
      [data-testid="stSidebar"] [data-testid="stMetricValue"] { color: #ffffff !important; }
      [data-testid="stSidebar"] .stButton > button {
        width: 100%; background: rgba(255,255,255,.08); color: #f1f5f9;
        border: 1px solid rgba(255,255,255,.22);
      }
      [data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(255,255,255,.16); border-color: rgba(255,255,255,.4);
        color: #ffffff; transform: none;
      }
      [data-testid="stSidebar"] .stButton > button p { color: inherit !important; }

      /* Tabs */
      [data-testid="stTabs"] [data-baseweb="tab-list"],
      [data-testid="stTabs"] [role="tablist"] { gap: 8px; border-bottom: 1px solid var(--line); }
      [data-testid="stTabs"] button[data-baseweb="tab"],
      [data-testid="stTabs"] button[role="tab"] {
        border-radius: 12px 12px 0 0; padding: .75rem 1.1rem;
        font-weight: 700; color: var(--muted);
      }
      [data-testid="stTabs"] button[data-baseweb="tab"] p,
      [data-testid="stTabs"] button[role="tab"] p { color: inherit !important; font-weight: 700; }
      [data-testid="stTabs"] button[aria-selected="true"] {
        color: var(--brand-strong) !important; background: var(--brand-soft);
      }
      [data-testid="stTabs"] [data-baseweb="tab-highlight"] { background: var(--brand) !important; }

      /* KPI & cards */
      [data-testid="stMetric"] {
        background: var(--surface); border: 1px solid var(--line); border-radius: 16px;
        padding: 15px 17px; box-shadow: 0 6px 18px rgba(15,23,42,.05);
      }
      [data-testid="stMetricLabel"] p { color: var(--muted) !important; font-weight: 600; }
      [data-testid="stMetricValue"] { color: var(--ink); font-family: 'Manrope', sans-serif; font-weight: 800; }
      [data-testid="stForm"] {
        background: var(--surface); border: 1px solid var(--line); border-radius: 18px;
        padding: 1.15rem 1.25rem .85rem; box-shadow: 0 12px 30px rgba(15,23,42,.055);
      }
      [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 14px; border-color: var(--line); background: var(--surface);
      }
      [data-testid="stExpander"] details {
        border: 1px solid var(--line); border-radius: 14px; background: var(--surface);
      }
      [data-testid="stDataFrame"] {
        border: 1px solid var(--line); border-radius: 12px; overflow: hidden; background: var(--surface);
      }
      [data-testid="stAlert"] { border-radius: 12px; }

      /* Form controls: teks selalu gelap di atas latar putih */
      label p, [data-testid="stWidgetLabel"] p { color: var(--ink) !important; font-weight: 600; }
      [data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div {
        background: var(--surface) !important; border-radius: 10px !important;
        border-color: var(--line-strong) !important;
      }
      [data-baseweb="input"] input, [data-baseweb="textarea"] textarea {
        color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important;
      }
      [data-baseweb="input"] input::placeholder, [data-baseweb="textarea"] textarea::placeholder {
        color: #64748b !important; opacity: 1;
      }
      [data-baseweb="select"] span { color: var(--ink) !important; }
      [data-baseweb="select"] svg { fill: var(--muted); }
      [data-baseweb="input"]:focus-within, [data-baseweb="textarea"]:focus-within,
      [data-baseweb="select"] > div:focus-within {
        border-color: var(--brand) !important; box-shadow: 0 0 0 3px rgba(67,56,202,.14);
      }
      [data-baseweb="popover"] [role="listbox"] { background: var(--surface) !important; }
      [data-baseweb="popover"] [role="option"] { color: var(--ink) !important; }
      [data-baseweb="popover"] [role="option"]:hover,
      [data-baseweb="popover"] [aria-selected="true"] { background: var(--brand-soft) !important; color: var(--brand-strong) !important; }
      [data-testid="stSidebar"] label p { color: #e2e8f0 !important; }

      /* Buttons */
      button p { color: inherit !important; }
      .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
        border-radius: 10px; font-weight: 700; border: 1px solid var(--line-strong);
        background: var(--surface); color: var(--ink); transition: all .18s ease;
        box-shadow: none;
      }
      .stButton > button:hover, .stDownloadButton > button:hover,
      [data-testid="stFormSubmitButton"] > button:hover {
        border-color: var(--brand); color: var(--brand-strong);
        background: var(--brand-soft); transform: translateY(-1px);
      }
      [data-testid="stFormSubmitButton"] > button[kind="primary"],
      .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #4f46e5, #3730a3);
        color: #ffffff; border: 0; box-shadow: 0 8px 18px rgba(67,56,202,.25);
      }
      [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover,
      .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #4338ca, #312e81); color: #ffffff;
      }
      [data-testid="stFormSubmitButton"] > button[kind="primary"] p,
      .stButton > button[kind="primary"] p { color: #ffffff !important; }
      button:focus-visible, a:focus-visible { outline: 3px solid rgba(67,56,202,.4); outline-offset: 2px; }

      /* Hero & section headings */
      .hero-panel {
        position: relative; overflow: hidden; padding: 30px 34px; margin: 0 0 22px;
        border-radius: 22px; color: #ffffff;
        background: linear-gradient(118deg, #0b1630 0%, #1e3a8a 55%, #4338ca 100%);
        box-shadow: 0 18px 40px rgba(23,37,84,.22);
      }
      .hero-panel:after {
        content: ''; position: absolute; width: 320px; height: 320px; right: -90px; top: -160px;
        border: 1px solid rgba(255,255,255,.18); border-radius: 50%;
        box-shadow: 0 0 0 38px rgba(255,255,255,.05), 0 0 0 82px rgba(255,255,255,.035);
      }
      .hero-kicker {
        display: inline-block; padding: 5px 11px; border: 1px solid rgba(255,255,255,.32);
        border-radius: 30px; color: #e0e7ff; background: rgba(255,255,255,.08);
        font-size: .74rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
      }
      .hero-title {
        margin: 13px 0 8px; color: #ffffff !important;
        font: 800 clamp(1.65rem,3vw,2.4rem)/1.15 'Manrope', sans-serif; letter-spacing: -.04em;
      }
      .hero-subtitle {
        max-width: 780px; margin: 0; color: #e0e7ff !important; font-size: 1rem; line-height: 1.65;
      }
      .section-heading {
        display: flex; align-items: center; gap: .6rem;
        margin: 1.1rem 0 .3rem; font: 750 1.2rem 'Manrope', sans-serif; color: var(--ink);
      }
      .section-heading:before {
        content: ''; width: 4px; height: 1.15em; border-radius: 99px;
        background: linear-gradient(180deg, #4f46e5, #0f766e);
      }
      .section-subtitle { margin: 0 0 1rem; color: var(--muted); font-size: .93rem; }
      .tiny-pill {
        display: inline-block; padding: 4px 10px; border-radius: 20px;
        background: var(--brand-soft); color: var(--brand-strong); font-size: .75rem; font-weight: 700;
      }
      @media (max-width: 720px) {
        .block-container { padding: 1rem .8rem 2rem; }
        .hero-panel { padding: 22px 20px; border-radius: 18px; }
        .section-heading { font-size: 1.08rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)

SEMANTIC_LABEL = "Semantic Search"
HYBRID_LABEL = "Hybrid Search (BM25 + Semantic RRF)"
BM25_LABEL = "BM25 Okapi"
TFIDF_LABEL = "TF-IDF Cosine Similarity"
COMPARE_LABEL = "Bandingkan Metode"

SINGLE_METHODS = [
    TFIDF_LABEL,
    BM25_LABEL,
    SEMANTIC_LABEL,
    HYBRID_LABEL,
]
METHOD_OPTIONS = SINGLE_METHODS + [COMPARE_LABEL]

SCORE_LABELS = {
    SEMANTIC_LABEL: "Cosine similarity",
    HYBRID_LABEL: "Skor RRF",
    BM25_LABEL: "Skor BM25",
    TFIDF_LABEL: "Cosine similarity",
}
METRIC_LABELS = {
    "precision@k": "Precision@K",
    "recall@k": "Recall@K",
    "f1@k": "F1@K",
    "mrr": "MRR",
    "map": "MAP",
}


@st.cache_resource(show_spinner="Menyiapkan dataset dan indeks dari Hugging Face Hub...")
def bootstrap_artifacts() -> str:
    """Ensure dataset, retrieval indexes, and evaluation artifacts are available."""
    repo_id = get_hf_dataset_repo()
    # Evaluation CSVs are optional in the loader, but required by the dashboard.
    ensure_data_and_index(
        repo_id=repo_id,
        include_optional=True,
    )
    return repo_id


@st.cache_data(show_spinner=False)
def load_semantic_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "model_name": DEFAULT_MODEL,
        "dimension": None,
        "sentence_transformers_version": None,
        "num_documents": None,
    }
    if SEMANTIC_META_PATH.exists():
        try:
            with open(SEMANTIC_META_PATH, "r", encoding="utf-8") as file:
                metadata = json.load(file)
            for key in info:
                if metadata.get(key) is not None:
                    info[key] = metadata[key]
        except (OSError, json.JSONDecodeError):
            pass
    return info


@st.cache_data(show_spinner=False)
def load_evaluation_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_path = ROOT / "index" / "t3_evaluation_summary.csv"
    per_query_path = ROOT / "index" / "t3_evaluation_per_query.csv"
    qualitative_path = ROOT / "index" / "t3_qualitative_comparison.csv"

    def read_optional(path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        return pd.read_csv(path)

    return (
        read_optional(summary_path),
        read_optional(per_query_path),
        read_optional(qualitative_path),
    )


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
        "|".join(rf"(?<!\w){re.escape(term)}(?!\w)" for term in terms),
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
    show_download: bool = False,
    download_key: str = "results",
) -> None:
    if not results:
        st.info("Tidak ditemukan dokumen dengan skor di atas nol untuk query ini.")
        return

    st.success(f"Ditemukan {len(results)} dokumen.")
    score_label = SCORE_LABELS.get(method, "Skor")
    score_format = ".6f" if method == HYBRID_LABEL else ".4f"

    if show_download:
        export_df = pd.DataFrame(results)
        csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️ Unduh hasil pencarian (CSV)",
            data=csv_bytes,
            file_name="hasil_pencarian_berita_teknologi.csv",
            mime="text/csv",
            key=f"download_{download_key}",
        )

    for result in results:
        with st.container(border=True):
            st.markdown(f"#### {result['rank']}. {result['title']}")
            st.caption(
                f"Dokumen: {result['doc_id']}  ·  "
                f"{score_label}: {result['score']:{score_format}}"
            )
            highlighted = highlight_snippet(result.get("snippet", ""), query)
            st.markdown("**Cuplikan artikel**")
            st.markdown(
                f'<div style="line-height:1.65;">{highlighted}</div>',
                unsafe_allow_html=True,
            )
            url = str(result.get("url", ""))
            if url.startswith(("http://", "https://")):
                st.markdown(f"[Baca artikel sumber]({url})")


def render_search_tab() -> None:
    st.markdown('<div class="section-heading">Mulai pencarian</div><p class="section-subtitle">Masukkan topik atau pertanyaan, lalu pilih pendekatan retrieval yang ingin digunakan.</p>', unsafe_allow_html=True)
    st.caption(
        "Cari berita teknologi berbahasa Indonesia menggunakan pendekatan "
        "leksikal, probabilistik, semantik, atau gabungan."
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        method = st.selectbox("Metode pencarian", METHOD_OPTIONS)
    with c2:
        top_k = st.selectbox("Jumlah hasil", [5, 10, 20], index=1)

    compare_a = compare_b = None
    if method == COMPARE_LABEL:
        c3, c4 = st.columns(2)
        with c3:
            compare_a = st.selectbox(
                "Metode A", SINGLE_METHODS, index=0, key="search_compare_a"
            )
        with c4:
            compare_b = st.selectbox(
                "Metode B", SINGLE_METHODS, index=3, key="search_compare_b"
            )

    with st.form("search_form", clear_on_submit=False):
        query = st.text_input(
            "Kata kunci atau pertanyaan",
            placeholder="Contoh: perkembangan jaringan 5G di Indonesia",
        )
        submitted = st.form_submit_button("🔎 Cari dokumen", type="primary")

    if submitted:
        if not query.strip():
            st.warning("Masukkan kata kunci terlebih dahulu.")
            return
        if method == COMPARE_LABEL and compare_a == compare_b:
            st.warning("Pilih dua metode yang berbeda untuk dibandingkan.")
            return

        try:
            with st.spinner("Sedang mencari dokumen..."):
                if method == COMPARE_LABEL:
                    results_a = run_search(compare_a, query, top_k)
                    results_b = run_search(compare_b, query, top_k)
                    st.session_state["last_search"] = {
                        "query": query,
                        "method": method,
                        "top_k": top_k,
                        "results": {
                            compare_a: results_a,
                            compare_b: results_b,
                        },
                    }
                else:
                    results = run_search(method, query, top_k)
                    st.session_state["last_search"] = {
                        "query": query,
                        "method": method,
                        "top_k": top_k,
                        "results": results,
                    }

                history = st.session_state.setdefault("search_history", [])
                history.insert(
                    0,
                    {
                        "query": query,
                        "method": method,
                        "time": datetime.now().strftime("%H:%M:%S"),
                    },
                )
                st.session_state["search_history"] = history[:8]
        except Exception as error:
            st.error(f"Pencarian gagal dijalankan: {error}")
            return

    last_search = st.session_state.get("last_search")
    if last_search:
        st.divider()
        st.markdown(f"### Hasil untuk: “{last_search['query']}”")
        if last_search["method"] == COMPARE_LABEL:
            result_sets = last_search["results"]
            col_a, col_b = st.columns(2, gap="large")
            for column, method_name in zip((col_a, col_b), result_sets):
                with column:
                    st.markdown(f"#### {method_name}")
                    render_results(
                        method_name,
                        result_sets[method_name],
                        last_search["query"],
                        show_download=True,
                        download_key=f"{method_name}_{last_search['query']}",
                    )
        else:
            render_results(
                last_search["method"],
                last_search["results"],
                last_search["query"],
                show_download=True,
                download_key=f"{last_search['method']}_{last_search['query']}",
            )

    history = st.session_state.get("search_history", [])
    if history:
        with st.expander("Riwayat pencarian pada sesi ini"):
            st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
            if st.button("Hapus riwayat sesi"):
                st.session_state["search_history"] = []
                st.rerun()


def render_evaluation_tab(summary: pd.DataFrame, per_query: pd.DataFrame,
                          qualitative: pd.DataFrame) -> None:
    st.markdown('<div class="section-heading">Performa sistem</div><p class="section-subtitle">Bandingkan kualitas hasil retrieval berdasarkan metrik evaluasi yang tersimpan.</p>', unsafe_allow_html=True)
    st.caption(
        "Metrik berikut dibaca dari hasil evaluasi qrels yang tersimpan di "
        "index/t3_evaluation_*.csv."
    )
    if summary.empty:
        st.warning(
            "File evaluasi belum tersedia. Pastikan artefak evaluasi ikut "
            "diunggah ke Hugging Face atau jalankan `python src/run_evaluation.py`."
        )
        return

    metric_columns = [
        column for column in ["precision@k", "recall@k", "f1@k", "mrr", "map"]
        if column in summary.columns
    ]
    methods_count = summary["method"].nunique() if "method" in summary else 0
    query_count = (
        int(per_query["query"].nunique())
        if not per_query.empty and "query" in per_query
        else int(summary["num_queries"].max())
        if "num_queries" in summary
        else 0
    )
    best_map_row = (
        summary.sort_values("map", ascending=False).iloc[0]
        if "map" in summary.columns
        else None
    )
    best_f1_row = (
        summary.sort_values("f1@k", ascending=False).iloc[0]
        if "f1@k" in summary.columns
        else None
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Metode dievaluasi", methods_count)
    m2.metric("Query evaluasi", query_count)
    m3.metric(
        "MAP tertinggi",
        f"{best_map_row['map']:.3f}" if best_map_row is not None else "—",
        f"{best_map_row['method']} · K={int(best_map_row['k'])}"
        if best_map_row is not None else None,
    )
    m4.metric(
        "F1@K tertinggi",
        f"{best_f1_row['f1@k']:.3f}" if best_f1_row is not None else "—",
        f"{best_f1_row['method']} · K={int(best_f1_row['k'])}"
        if best_f1_row is not None else None,
    )

    st.markdown("#### Perbandingan performa")
    available_metrics = [m for m in metric_columns if m in METRIC_LABELS]
    selected_metric = st.selectbox(
        "Metrik yang ditampilkan",
        available_metrics,
        format_func=lambda value: METRIC_LABELS[value],
    )
    chart_data = summary.pivot(
        index="method", columns="k", values=selected_metric
    ).sort_index()
    st.bar_chart(chart_data, use_container_width=True)
    st.dataframe(
        summary.sort_values(["k", selected_metric], ascending=[True, False])
        .rename(columns=METRIC_LABELS)
        .style.format(
            {
                "Precision@K": "{:.3f}",
                "Recall@K": "{:.3f}",
                "F1@K": "{:.3f}",
                "MRR": "{:.3f}",
                "MAP": "{:.3f}",
                "avg_unjudged@k": "{:.3f}",
            },
            na_rep="—",
        ),
        use_container_width=True,
        hide_index=True,
    )

    if not per_query.empty:
        st.markdown("#### Kinerja per query")
        query_options = sorted(per_query["query"].dropna().unique().tolist())
        selected_query = st.selectbox(
            "Pilih query untuk dianalisis", query_options
        )
        selected_k = st.selectbox(
            "Nilai K", sorted(per_query["k"].unique().tolist()), key="query_k"
        )
        query_view = per_query[
            (per_query["query"] == selected_query)
            & (per_query["k"] == selected_k)
        ].copy()
        st.dataframe(
            query_view[
                [
                    "method", "num_retrieved", "total_relevant",
                    "relevant_retrieved", "precision@k", "recall@k",
                    "f1@k", "mrr@k", "map@k",
                ]
            ].rename(
                columns={
                    "method": "Metode",
                    "num_retrieved": "Hasil diambil",
                    "total_relevant": "Total relevan",
                    "relevant_retrieved": "Relevan ditemukan",
                    "precision@k": "Precision@K",
                    "recall@k": "Recall@K",
                    "f1@k": "F1@K",
                    "mrr@k": "MRR@K",
                    "map@k": "MAP@K",
                }
            ).style.format(
                {
                    "Precision@K": "{:.3f}",
                    "Recall@K": "{:.3f}",
                    "F1@K": "{:.3f}",
                    "MRR@K": "{:.3f}",
                    "MAP@K": "{:.3f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    if not qualitative.empty:
        with st.expander("Lihat contoh hasil retrieval dan penilaian relevansi"):
            q_options = sorted(qualitative["query"].dropna().unique().tolist())
            q_selected = st.selectbox(
                "Query contoh", q_options, key="qual_query"
            )
            m_options = sorted(
                qualitative.loc[
                    qualitative["query"] == q_selected, "method"
                ].dropna().unique().tolist()
            )
            m_selected = st.selectbox(
                "Metode", m_options, key="qual_method"
            )
            sample = qualitative[
                (qualitative["query"] == q_selected)
                & (qualitative["method"] == m_selected)
            ].sort_values("rank")
            display_cols = [
                col for col in [
                    "rank", "doc_id", "title", "score",
                    "judged_relevant", "judgment_status",
                ] if col in sample.columns
            ]
            st.dataframe(
                sample[display_cols],
                use_container_width=True,
                hide_index=True,
            )


try:
    active_hf_repo = bootstrap_artifacts()
    documents = load_documents_cached()
    semantic_info = load_semantic_info()
    eval_summary, eval_per_query, eval_qualitative = load_evaluation_data()
except Exception as error:
    st.error(f"Gagal menyiapkan dataset/indeks: {error}")
    st.info(
        "Periksa koneksi internet untuk pengunduhan artefak Hugging Face, "
        "atau pastikan file data/ dan index/ tersedia secara lokal."
    )
    st.stop()

with st.sidebar:
    st.title("🔎 Pencarian Berita")
    st.caption("Modern Information Retrieval · Tugas 3")
    st.markdown("**Model embedding**")
    st.caption(str(semantic_info.get("model_name", DEFAULT_MODEL)))
    if semantic_info.get("dimension"):
        st.caption(f"Dimensi vektor: {semantic_info['dimension']}")
    st.caption(f"Hybrid RRF: k = {RRF_K}")
    st.divider()
    st.markdown("**Sumber artefak**")
    st.markdown(
        f"[Hugging Face Dataset](https://huggingface.co/datasets/{active_hf_repo})"
    )
    if st.button("Bersihkan cache aplikasi"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

st.markdown(
    """
    <section class="hero-panel">
      <span class="hero-kicker">Modern Information Retrieval · Tugas 3</span>
      <div class="hero-title">Temukan insight dari berita teknologi Indonesia.</div>
      <p class="hero-subtitle">Satu ruang kerja untuk menelusuri artikel, membandingkan empat pendekatan pencarian, dan mengevaluasi kualitas retrieval secara terukur.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

tab_search, tab_eval = st.tabs(["🔍  Pencarian", "📊  Evaluasi"])

with tab_search:
    render_search_tab()

with tab_eval:
    render_evaluation_tab(eval_summary, eval_per_query, eval_qualitative)

st.divider()
st.caption(
    "Metode: TF-IDF Cosine Similarity · BM25 Okapi · Semantic Search · "
    "Hybrid RRF | Evaluasi: Precision, Recall, F1, MRR, MAP"
)
