"""Automatic dataset and index artifact loader with Hugging Face Hub fallback.

Checks whether required dataset/index files exist locally relative to the
project root. If any file is missing (e.g., on Streamlit Community Cloud,
Google Colab, or Kaggle), it automatically downloads them from the public
Hugging Face dataset repository into ``data/`` and ``index/``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_HF_DATASET_REPO = "Nizar-186/modern-ir-berita-teknologi-id"

REQUIRED_FILES: tuple[str, ...] = (
    "data/dataset_preprocessed.csv",
    "index/doc_embeddings.npy",
    "index/semantic_meta.json",
    "index/tfidf_matrix.npz",
    "index/vocabulary.json",
    "index/idf_statistics.csv",
    "index/document_order.json",
    "index/inverted_index.json",
)

OPTIONAL_FILES: tuple[str, ...] = (
    "data/dataset_crawling_ir.csv",
    "index/evaluation_candidates.csv",
    "index/evaluation_candidates_new_semantic.csv",
    "index/t3_evaluation_per_query.csv",
    "index/t3_evaluation_summary.csv",
    "index/t3_qualitative_comparison.csv",
)


def get_hf_dataset_repo(repo_id: str | None = None) -> str:
    """Return the Hugging Face dataset repository ID."""
    return (
        repo_id
        or os.environ.get("HF_DATASET_REPO")
        or DEFAULT_HF_DATASET_REPO
    )


def ensure_file(
    rel_path: str,
    repo_id: str | None = None,
    base_dir: Path | None = None,
) -> Path:
    """Ensure a single project file exists locally, downloading from HF if missing."""
    root = Path(base_dir) if base_dir is not None else ROOT
    local_path = root / rel_path
    if local_path.exists() and local_path.stat().st_size > 0:
        return local_path

    from huggingface_hub import hf_hub_download

    target_repo = get_hf_dataset_repo(repo_id)
    token = os.environ.get("HF_TOKEN")

    local_path.parent.mkdir(parents=True, exist_ok=True)
    downloaded_path = hf_hub_download(
        repo_id=target_repo,
        filename=rel_path,
        repo_type="dataset",
        local_dir=str(root),
        token=token,
    )
    return Path(downloaded_path)


def ensure_files(
    rel_paths: Iterable[str],
    repo_id: str | None = None,
    base_dir: Path | None = None,
) -> dict[str, Path]:
    """Ensure multiple files exist locally, downloading only missing ones."""
    resolved: dict[str, Path] = {}
    for rel_path in rel_paths:
        resolved[rel_path] = ensure_file(
            rel_path,
            repo_id=repo_id,
            base_dir=base_dir,
        )
    return resolved


def ensure_data_and_index(
    repo_id: str | None = None,
    include_optional: bool = False,
    base_dir: Path | None = None,
) -> dict[str, Path]:
    """Ensure dataset and retrieval index artifacts are available locally.

    Parameters
    ----------
    repo_id:
        Optional override for Hugging Face dataset repository ID.
        Defaults to env var ``HF_DATASET_REPO`` or ``DEFAULT_HF_DATASET_REPO``.
    include_optional:
        If True, also ensure raw dataset and evaluation CSV artifacts exist.
    base_dir:
        Optional project root override (defaults to parent of ``src/``).
    """
    files = list(REQUIRED_FILES)
    if include_optional:
        files.extend(OPTIONAL_FILES)
    return ensure_files(files, repo_id=repo_id, base_dir=base_dir)


if __name__ == "__main__":
    target = get_hf_dataset_repo()
    print(f"Checking local artifacts (HF fallback: {target})...")
    paths = ensure_data_and_index(include_optional=True)
    for rel, full in paths.items():
        print(f"  OK: {rel} -> {full.stat().st_size:,} bytes")
