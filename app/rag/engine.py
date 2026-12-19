"""LlamaIndex wiring: embedding model, Ollama LLM, ChromaDB index, BM25 index, reranker."""

from __future__ import annotations

import gc
from collections.abc import Iterable, Sequence
from pathlib import Path
from threading import Lock
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from llama_index.core import Settings as LlamaSettings
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import BaseNode, MetadataMode, TextNode
from llama_index.core.vector_stores.utils import metadata_dict_to_node
from llama_index.vector_stores.chroma import ChromaVectorStore

from app.config import get_settings
from app.config.logging import logger

# _lock guards the cached index / Chroma client / BM25. It is never held while a
# model loads, so a slow reranker download cannot block questions or uploads.
_lock = Lock()
_reranker_lock = Lock()
_gpu_embed_lock = Lock()  # one temporary GPU embedder at a time
_index: VectorStoreIndex | None = None
_chroma_client: Any = None
_bm25 = None  # cached BM25Retriever, rebuilt lazily after each ingestion
_bm25_generation = 0  # bumped by invalidate_bm25(): a build started earlier is not cached
_reranker = None
_embedder_on_gpu = False  # set by configure_llama_index(): the shared embedder lives on CUDA

# bm25s tokens: words of 2+ characters, plus single digits so "semestre 3" keeps its "3".
BM25_TOKEN_PATTERN = r"(?u)\b\w\w+\b|\b\d\b"


# --------------------------------------------------------------------------- models


def _make_embed_model(device: str, fp16: bool):
    """The embedder used for questions and, as a temporary GPU copy, for uploads.
    One factory so both always share model name, max_length and instructions."""
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    settings = get_settings()
    extra: dict[str, Any] = {}
    if fp16:
        import torch

        extra["model_kwargs"] = {"torch_dtype": torch.float16}  # halves VRAM
    return HuggingFaceEmbedding(
        model_name=settings.embedding_model,
        device=device,
        max_length=settings.embedding_max_length,
        query_instruction=settings.embedding_query_instruction or None,
        embed_batch_size=16,
        **extra,
    )


def configure_llama_index() -> None:
    from llama_index.llms.ollama import Ollama

    global _embedder_on_gpu
    settings = get_settings()
    device = settings.embedding_device
    if device.startswith("cuda") and not _cuda_available():
        logger.warning("EMBEDDING_DEVICE={} but CUDA is not available: using the CPU", device)
        device = "cpu"
    _embedder_on_gpu = device.startswith("cuda")
    logger.info("Embedding model: {} on {}", settings.embedding_model, device)
    LlamaSettings.embed_model = _make_embed_model(device, fp16=device.startswith("cuda"))

    logger.info("Ollama LLM: {} (num_ctx={})", settings.ollama_model, settings.llm_context_window)
    LlamaSettings.llm = Ollama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        request_timeout=settings.ollama_request_timeout,
        # num_ctx must cover: system prompt + context budget + history + answer.
        context_window=settings.llm_context_window,
        temperature=0.1,
        thinking=False,  # no hidden reasoning tokens: faster, and nothing to strip
        keep_alive="30m",
        additional_kwargs={"num_predict": settings.llm_max_output_tokens, "top_p": 0.9},
    )
    LlamaSettings.context_window = settings.llm_context_window
    LlamaSettings.num_output = settings.llm_max_output_tokens


# --------------------------------------------------------------------------- upload embedding


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001 - CPU-only torch build
        return False


def unload_ollama_model() -> None:
    """Ask Ollama to free the LLM's VRAM now (keep_alive 0). Errors are only logged:
    Ollama may be stopped, and the upload must still work."""
    import httpx

    settings = get_settings()
    try:
        httpx.post(
            f"{settings.ollama_base_url}/api/generate",
            json={"model": settings.ollama_model, "keep_alive": 0},
            timeout=10.0,
        )
        logger.info("Asked Ollama to unload {} before GPU embedding", settings.ollama_model)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not ask Ollama to unload the LLM: {}", exc)


def _load_gpu_embedder():
    return _make_embed_model("cuda", fp16=True)


def _free_gpu_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _embed_on_gpu(texts: list[str]) -> list[list[float]]:
    """Embed with a temporary fp16 copy of the embedder on CUDA, then free it.
    LlamaSettings.embed_model is never touched: questions keep using it concurrently."""
    if not _cuda_available():
        raise RuntimeError("CUDA is not available")
    with _gpu_embed_lock:
        unload_ollama_model()
        model = _load_gpu_embedder()
        try:
            return model.get_text_embedding_batch(texts)
        finally:
            del model
            _free_gpu_memory()


def embed_nodes_for_ingestion(nodes: Sequence[BaseNode]) -> None:
    """Set node.embedding on every node. VectorStoreIndex.insert_nodes() then skips
    them (llama_index.core.indices.utils.embed_nodes only embeds nodes whose
    embedding is None), so the shared CPU model is not used for the upload."""
    if not nodes:
        return
    texts = [n.get_content(metadata_mode=MetadataMode.EMBED) for n in nodes]
    vectors: list[list[float]] | None = None
    if _embedder_on_gpu:
        # The shared embedder already lives on the GPU next to the LLM: use it as is,
        # no temporary copy and no LLM unload (the next question stays warm).
        vectors = LlamaSettings.embed_model.get_text_embedding_batch(texts)
        logger.info("Embedded {} chunks with the resident GPU embedder", len(texts))
    elif get_settings().ingest_on_gpu:
        try:
            vectors = _embed_on_gpu(texts)
            logger.info("Embedded {} chunks on the GPU", len(texts))
        except Exception as exc:  # noqa: BLE001 - CUDA OOM, no CUDA, download error...
            logger.warning("GPU embedding failed, using the CPU model: {}", exc)
            _free_gpu_memory()
    if vectors is None:
        vectors = LlamaSettings.embed_model.get_text_embedding_batch(texts)
    for node, vector in zip(nodes, vectors, strict=True):
        node.embedding = vector


# --------------------------------------------------------------------------- Chroma


def _get_chroma_client():
    global _chroma_client
    with _lock:
        if _chroma_client is None:
            _chroma_client = chromadb.PersistentClient(
                path=str(get_settings().chroma_path),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        return _chroma_client


def _collection():
    settings = get_settings()
    # cosine space: scores are interpretable and match how the embedders were trained
    return _get_chroma_client().get_or_create_collection(
        settings.chroma_collection_name, metadata={"hnsw:space": "cosine"}
    )


def get_vector_store() -> ChromaVectorStore:
    return ChromaVectorStore(chroma_collection=_collection())


def get_index() -> VectorStoreIndex:
    global _index
    if _index is not None:
        return _index
    vector_store = get_vector_store()
    with _lock:
        if _index is None:
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            _index = VectorStoreIndex.from_vector_store(
                vector_store=vector_store, storage_context=storage_context
            )
            logger.info("Loaded VectorStoreIndex from ChromaDB")
        return _index


def reset_index_cache() -> None:
    """Forget every cached object (used by tests and after changing settings)."""
    global _index, _chroma_client, _bm25
    with _lock:
        _index = None
        _chroma_client = None
        _bm25 = None


def collection_count() -> int:
    return _collection().count()


def file_chunk_ids(file_name: str) -> list[str]:
    """Ids of every chunk of a file currently in Chroma."""
    return list(_collection().get(where={"file_name": file_name}, include=[]).get("ids", []))


def delete_chunk_ids(ids: Iterable[str]) -> int:
    ids = list(ids)
    if ids:
        _collection().delete(ids=ids)
    return len(ids)


def all_nodes(where: dict | None = None) -> list[TextNode]:
    """Rebuild nodes straight from Chroma. Chroma is the single source of truth:
    the LlamaIndex docstore is empty when Chroma stores the text."""
    res = _collection().get(where=where, include=["documents", "metadatas"])
    nodes: list[TextNode] = []
    for node_id, text, meta in zip(res["ids"], res["documents"], res["metadatas"], strict=True):
        try:
            node = metadata_dict_to_node(meta, text=text)
        except Exception:  # noqa: BLE001 - legacy rows without _node_content
            node = TextNode(id_=node_id, text=text or "", metadata=meta or {})
        node.id_ = node_id
        nodes.append(node)
    return nodes


# --------------------------------------------------------------------------- BM25


def build_bm25(nodes: list[TextNode]):
    """Multilingual BM25: French Snowball stemming (corpus and query, so "matières"
    matches "Matière"); Arabic tokens pass through the French stemmer unchanged.
    No stopword list: IDF already down-weights function words in all three languages."""
    import Stemmer
    from llama_index.retrievers.bm25 import BM25Retriever

    return BM25Retriever.from_defaults(
        nodes=nodes,
        similarity_top_k=get_settings().retrieval_candidates,
        stemmer=Stemmer.Stemmer("french"),
        skip_stemming=False,
        language=[],  # bm25s stopwords: none
        token_pattern=BM25_TOKEN_PATTERN,
    )


def get_bm25():
    """Cached BM25 retriever over all chunks (None if the index is empty)."""
    global _bm25
    with _lock:
        cached, generation = _bm25, _bm25_generation
    if cached is not None:
        return cached
    nodes = all_nodes()
    if not nodes:
        return None
    retriever = build_bm25(nodes)
    with _lock:
        if generation == _bm25_generation:
            _bm25 = retriever
    logger.info("Built BM25 index over {} chunks", len(nodes))
    return retriever


def invalidate_bm25() -> None:
    global _bm25, _bm25_generation
    with _lock:
        _bm25 = None
        _bm25_generation += 1


# --------------------------------------------------------------------------- reranker


def _load_reranker():
    from sentence_transformers import CrossEncoder

    settings = get_settings()
    kwargs: dict[str, Any] = {}
    if settings.reranker_device.startswith("cuda"):
        import torch

        kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
    return CrossEncoder(
        settings.reranker_model,
        device=settings.reranker_device,
        max_length=settings.reranker_max_length,
        **kwargs,
    )


def get_reranker():
    """Multilingual cross-encoder, loaded once (about 2.3 GB downloaded on first use).
    Uses its own lock so the download never blocks get_index()/get_bm25()."""
    global _reranker
    settings = get_settings()
    if not settings.use_reranking:
        return None
    if _reranker is not None:
        return _reranker
    with _reranker_lock:
        if _reranker is None:
            _reranker = _load_reranker()
            logger.info(
                "Loaded reranker {} on {}", settings.reranker_model, settings.reranker_device
            )
        return _reranker


def uploaded_documents_dir() -> Path:
    return get_settings().upload_path
