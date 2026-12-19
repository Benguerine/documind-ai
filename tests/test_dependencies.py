"""A3: minimum versions of libraries whose keyword arguments the code relies on."""

from __future__ import annotations

import inspect
import tomllib
from importlib.metadata import version
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

# package -> (minimum, why)
REQUIRED = {
    "sentence-transformers": ("4.0.1", "CrossEncoder(model_kwargs=), predict(activation_fn=)"),
    "llama-index-retrievers-bm25": ("0.5.2", "BM25Retriever skip_stemming"),
    "llama-index-llms-ollama": ("0.6.2", "Ollama(thinking=)"),
    "transformers": ("4.51", "Qwen3-Embedding architecture"),
    "llama-index-core": ("0.14.0", "MockLLM/MockEmbedding/insert_nodes API used"),
    "chromadb": ("1.0.0", "existing chroma_db written by chromadb 1.x"),
    "pymupdf": ("1.24.3", "`import pymupdf`"),
    "pdfplumber": ("0.11.0", "find_tables()"),
    "PyStemmer": ("2.2.0", "French stemmer for BM25"),
}


def _declared() -> dict[str, Requirement]:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    reqs = [Requirement(r) for r in data["project"]["dependencies"]]
    return {r.name.lower(): r for r in reqs}


@pytest.mark.parametrize("name", sorted(REQUIRED))
def test_pyproject_pins_minimum_version(name):
    minimum, why = REQUIRED[name]
    req = _declared().get(name.lower())
    assert req is not None, f"{name} missing from pyproject ({why})"
    # every version allowed by the specifier must be >= minimum
    floors = [Version(s.version) for s in req.specifier if s.operator in (">=", "==", "~=")]
    assert floors and max(floors) >= Version(minimum), f"{name} must be >= {minimum} ({why})"


@pytest.mark.parametrize("name", sorted(REQUIRED))
def test_installed_version_satisfies_pyproject(name):
    req = _declared()[name.lower()]
    assert req.specifier.contains(version(name), prereleases=True)


def test_no_streamlit_or_unused_packages():
    declared = _declared()
    for gone in ("streamlit", "pypdf", "docx2txt", "requests"):
        assert gone not in declared


def test_installed_apis_accept_the_keywords_we_pass():
    from llama_index.llms.ollama import Ollama
    from llama_index.retrievers.bm25 import BM25Retriever
    from sentence_transformers import CrossEncoder

    assert {"thinking", "keep_alive", "context_window"} <= set(Ollama.model_fields)
    bm25_params = inspect.signature(BM25Retriever.from_defaults).parameters
    assert {"stemmer", "skip_stemming", "language", "token_pattern"} <= set(bm25_params)
    assert "model_kwargs" in inspect.signature(CrossEncoder.__init__).parameters
    assert "activation_fn" in inspect.signature(CrossEncoder.predict).parameters
