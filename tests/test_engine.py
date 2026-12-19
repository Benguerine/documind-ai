"""Engine: GPU embedding for uploads (A2), reranker lock (A4), Chroma settings (B7)."""

from __future__ import annotations

import threading
import time

import pytest
from llama_index.core import MockEmbedding
from llama_index.core import Settings as LlamaSettings
from llama_index.core.schema import TextNode

from app.config import get_settings
from app.rag import engine


class FakeGpuEmbedder:
    def __init__(self, calls: list[str]):
        self.calls = calls

    def get_text_embedding_batch(self, texts, **_):
        self.calls.append("embed")
        return [[1.0] * 8 for _ in texts]


@pytest.fixture
def gpu_on(monkeypatch):
    monkeypatch.setenv("INGEST_ON_GPU", "true")
    get_settings.cache_clear()
    monkeypatch.setattr(engine, "_cuda_available", lambda: True)


class SpyEmbedding(MockEmbedding):
    """MockEmbedding that records each batch (pydantic models can't be monkeypatched)."""

    def get_text_embedding_batch(self, texts, **kw):
        _CPU_CALLS.append(len(texts))
        return super().get_text_embedding_batch(texts, **kw)


_CPU_CALLS: list[int] = []


@pytest.fixture
def cpu_spy():
    """Records whether the shared (question-time) embedder is used."""
    _CPU_CALLS.clear()
    LlamaSettings.embed_model = SpyEmbedding(embed_dim=8)
    return _CPU_CALLS


def _nodes(n: int = 3) -> list[TextNode]:
    return [TextNode(id_=f"n{i}", text=f"passage {i}") for i in range(n)]


def test_gpu_upload_uses_a_temporary_copy_after_unloading_the_llm(gpu_on, cpu_spy, monkeypatch):
    calls: list[str] = []
    shared = LlamaSettings.embed_model
    monkeypatch.setattr(engine, "unload_ollama_model", lambda: calls.append("unload"))
    monkeypatch.setattr(
        engine, "_load_gpu_embedder", lambda: calls.append("load") or FakeGpuEmbedder(calls)
    )
    monkeypatch.setattr(engine, "_free_gpu_memory", lambda: calls.append("free"))

    nodes = _nodes()
    engine.embed_nodes_for_ingestion(nodes)

    assert calls == ["unload", "load", "embed", "free"]
    assert all(n.embedding == [1.0] * 8 for n in nodes)
    assert LlamaSettings.embed_model is shared  # never swapped or moved
    assert cpu_spy == []


def test_gpu_error_falls_back_to_the_cpu_model(gpu_on, cpu_spy, monkeypatch):
    monkeypatch.setattr(engine, "unload_ollama_model", lambda: None)

    def oom():
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(engine, "_load_gpu_embedder", oom)
    nodes = _nodes()
    engine.embed_nodes_for_ingestion(nodes)
    assert cpu_spy == [3]
    assert all(n.embedding is not None for n in nodes)


def test_no_cuda_falls_back_without_unloading_the_llm(gpu_on, cpu_spy, monkeypatch):
    monkeypatch.setattr(engine, "_cuda_available", lambda: False)
    unloaded = []
    monkeypatch.setattr(engine, "unload_ollama_model", lambda: unloaded.append(1))
    engine.embed_nodes_for_ingestion(_nodes())
    assert unloaded == [] and cpu_spy == [3]


def test_resident_gpu_embedder_is_used_without_unloading_the_llm(gpu_on, cpu_spy, monkeypatch):
    """EMBEDDING_DEVICE=cuda: uploads reuse the shared embedder, the LLM stays loaded."""
    monkeypatch.setattr(engine, "_embedder_on_gpu", True)
    monkeypatch.setattr(engine, "unload_ollama_model", lambda: pytest.fail("LLM unloaded"))
    monkeypatch.setattr(engine, "_load_gpu_embedder", lambda: pytest.fail("temporary copy"))
    nodes = _nodes()
    engine.embed_nodes_for_ingestion(nodes)
    assert cpu_spy == [3]  # the shared embedder (spied) did the work
    assert all(n.embedding is not None for n in nodes)


def test_cuda_embedding_device_falls_back_to_cpu_without_cuda(monkeypatch):
    monkeypatch.setenv("EMBEDDING_DEVICE", "cuda")
    get_settings.cache_clear()
    monkeypatch.setattr(engine, "_cuda_available", lambda: False)
    seen = []
    monkeypatch.setattr(
        engine, "_make_embed_model", lambda device, fp16: seen.append((device, fp16))
    )
    # restore the global LlamaIndex models after the test
    monkeypatch.setattr(LlamaSettings, "_llm", LlamaSettings._llm)
    monkeypatch.setattr(LlamaSettings, "_embed_model", LlamaSettings._embed_model)
    try:
        engine.configure_llama_index()
    finally:
        engine._embedder_on_gpu = False
    assert seen == [("cpu", False)]


def test_ingest_on_gpu_false_uses_cpu_only(cpu_spy, monkeypatch):
    assert get_settings().ingest_on_gpu is False  # set by conftest
    monkeypatch.setattr(engine, "_load_gpu_embedder", lambda: pytest.fail("GPU used"))
    engine.embed_nodes_for_ingestion(_nodes(2))
    assert cpu_spy == [2]


def test_unload_ollama_model_sends_keep_alive_0(monkeypatch):
    import httpx

    sent = {}
    monkeypatch.setattr(httpx, "post", lambda url, json, timeout: sent.update(url=url, json=json))
    engine.unload_ollama_model()
    s = get_settings()
    assert sent == {
        "url": f"{s.ollama_base_url}/api/generate",
        "json": {"model": s.ollama_model, "keep_alive": 0},
    }


def test_unload_ollama_model_ignores_a_stopped_ollama(monkeypatch):
    import httpx

    def refuse(*_a, **_k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", refuse)
    engine.unload_ollama_model()  # must not raise


def test_gpu_copy_has_the_same_model_settings(monkeypatch):
    """The temporary copy must embed exactly like the CPU model (same name/length/prompts)."""
    seen = []
    monkeypatch.setattr(
        engine, "_make_embed_model", lambda device, fp16: seen.append((device, fp16))
    )
    engine._load_gpu_embedder()
    assert seen == [("cuda", True)]


# ---------------------------------------------------------------- A4


def test_slow_reranker_load_does_not_block_get_index(monkeypatch):
    monkeypatch.setenv("USE_RERANKING", "true")
    get_settings.cache_clear()
    loading, release = threading.Event(), threading.Event()

    def slow_load():
        loading.set()
        release.wait(5)
        return object()

    monkeypatch.setattr(engine, "_load_reranker", slow_load)
    engine._collection()  # warm up Chroma so only lock waiting is measured
    t = threading.Thread(target=engine.get_reranker)
    t.start()
    try:
        assert loading.wait(2)
        start = time.perf_counter()
        engine.get_index()
        engine.invalidate_bm25()
        assert time.perf_counter() - start < 0.5
    finally:
        release.set()
        t.join(5)
    assert engine.get_reranker() is not None


# ---------------------------------------------------------------- B7


def test_chroma_client_has_telemetry_disabled():
    assert engine._get_chroma_client().get_settings().anonymized_telemetry is False
