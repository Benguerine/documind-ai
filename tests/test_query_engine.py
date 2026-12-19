"""Retrieval and answering: BM25 stemming (B4), relevance gate (B5), routing and sources (B6)."""

from __future__ import annotations

from llama_index.core import Settings as LlamaSettings
from llama_index.core.base.llms.types import ChatMessage, ChatResponse, CompletionResponse
from llama_index.core.llms import MockLLM
from llama_index.core.schema import NodeWithScore, TextNode

from app.rag import engine, ingestion, query_engine
from app.rag.query_engine import Intent, classify_intent

CHAT_CALLS: list[list[ChatMessage]] = []
COMPLETE_CALLS: list[str] = []
SCRIPT = {"answer": "", "rewrite": ""}


class ScriptedLLM(MockLLM):
    """MockLLM whose chat() answer and complete() rewrite come from SCRIPT."""

    def chat(self, messages, **kwargs):
        CHAT_CALLS.append(list(messages))
        return ChatResponse(message=ChatMessage(role="assistant", content=SCRIPT["answer"]))

    def complete(self, prompt, formatted=False, **kwargs):
        COMPLETE_CALLS.append(prompt)
        return CompletionResponse(text=SCRIPT["rewrite"])


class FakeReranker:
    def __init__(self, scores):
        self.scores = scores
        self.kwargs = {}

    def predict(self, pairs, **kwargs):
        self.kwargs = kwargs
        return self.scores[: len(pairs)]


def _use_llm(answer: str = "", rewrite: str = "") -> None:
    CHAT_CALLS.clear()
    COMPLETE_CALLS.clear()
    SCRIPT.update(answer=answer, rewrite=rewrite)
    LlamaSettings.llm = ScriptedLLM()


def _candidates(*texts: str) -> list[NodeWithScore]:
    return [
        NodeWithScore(
            node=TextNode(id_=f"c{i}", text=t, metadata={"file_name": "cat.pdf", "page_label": i}),
            score=0.0,
        )
        for i, t in enumerate(texts, 1)
    ]


def _setup(monkeypatch, scores, texts, answer="", use_reranker=True):
    reranker = FakeReranker(scores)
    monkeypatch.setattr(query_engine, "get_reranker", lambda: reranker if use_reranker else None)
    monkeypatch.setattr(query_engine, "hybrid_retrieve", lambda q, index: _candidates(*texts))
    _use_llm(answer)
    return reranker


# ---------------------------------------------------------------- B4 BM25


def _ingest_md(write_file, name: str, text: str) -> None:
    ingestion.ingest_file(write_file(name, text))


def test_bm25_matches_plural_query_to_singular_text(write_file):
    _ingest_md(
        write_file,
        "cat.md",
        "# Semestre 3\n\nMatière : Compilation, coefficient 4.\n\n"
        "# Vie étudiante\n\nLa bibliothèque ouvre à huit heures.",
    )
    hits = engine.get_bm25().retrieve("matières")
    assert hits and hits[0].score > 0
    assert "Matière" in hits[0].node.get_content()


def test_bm25_keeps_single_digits(write_file):
    _ingest_md(
        write_file,
        "cat.md",
        "# Programme\n\nModules du semestre 3 : Compilation.\n\n"
        "# Suite\n\nModules du semestre 4 : Génie logiciel.",
    )
    hits = engine.get_bm25().retrieve("modules semestre 4")
    assert "Génie logiciel" in hits[0].node.get_content()


def test_bm25_keeps_arabic_tokens(write_file):
    text = "# الفصل\n\nمقياس الشبكات في السداسي الثالث.\n\n# Autre\n\nTexte."
    _ingest_md(write_file, "ar.md", text)
    hits = engine.get_bm25().retrieve("الشبكات")
    assert hits[0].score > 0 and "الشبكات" in hits[0].node.get_content()


def test_bm25_is_invalidated_after_upload(write_file):
    _ingest_md(write_file, "a.md", "# A\n\nPremier document.")
    first = engine.get_bm25()
    _ingest_md(write_file, "b.md", "# B\n\nSecond document sur la compilation.")
    assert engine.get_bm25() is not first


def test_hybrid_retrieve_finds_stemmed_match(write_file):
    _ingest_md(
        write_file, "cat.md", "# Semestre 3\n\nMatière : Compilation.\n\n# Autre\n\nRien à voir."
    )
    hits = query_engine.hybrid_retrieve("matières", engine.get_index())
    assert "Matière" in hits[0].node.get_content()


# ---------------------------------------------------------------- B5 gate


def test_gate_refuses_without_llm_when_best_score_is_below_threshold(monkeypatch):
    _setup(monkeypatch, [0.05, 0.02], ["Texte A", "Texte B"], answer="should not be used")
    result = query_engine.query("Quel est le coefficient de Compilation ?", index=object())
    assert result.answer == query_engine._NOT_FOUND["fr"]
    assert result.sources == []
    assert CHAT_CALLS == []


def test_gate_keeps_low_scoring_passages_when_the_best_one_passes(monkeypatch):
    """List questions: each table chunk scores low; filtering them all starved the LLM."""
    _setup(
        monkeypatch,
        [0.9, 0.04, 0.03],
        ["Matière: Compilation", "Matière: Réseaux", "Matière: Anglais"],
        answer="- Compilation [1]\n- Réseaux [2]\n- Anglais [3]",
    )
    result = query_engine.query("Liste les matières du semestre 3", index=object())
    context = CHAT_CALLS[0][1].content
    assert all(m in context for m in ("Compilation", "Réseaux", "Anglais"))
    assert len(result.sources) == 3


def test_default_threshold_is_0_1():
    from app.config.settings import Settings

    assert Settings.model_fields["rerank_threshold"].default == 0.1


def test_rerank_asks_for_probabilities_with_a_sigmoid(monkeypatch):
    import torch

    reranker = _setup(monkeypatch, [0.7, 0.2], ["a", "b"])
    hits = query_engine.rerank("q", _candidates("a", "b"), top_n=2)
    assert isinstance(reranker.kwargs["activation_fn"], torch.nn.Sigmoid)
    assert [h.score for h in hits] == [0.7, 0.2]


# ---------------------------------------------------------------- B6 routing / sources


def test_intent_routing():
    assert classify_intent("Liste les matières du semestre 3") is Intent.LIST
    assert classify_intent("Quel est le coefficient de Compilation ?") is Intent.LOOKUP
    assert classify_intent("ما هو برنامج مادة الشبكات ؟") is Intent.SECTION
    assert classify_intent("Bonjour") is Intent.GENERAL


def test_sources_are_only_the_cited_passages(monkeypatch):
    _setup(monkeypatch, [0.9, 0.8, 0.7], ["A", "B", "C"], answer="La réponse est B [2].")
    result = query_engine.query("Quel est le coefficient de B ?", index=object())
    assert [s.text_snippet for s in result.sources] == ["B"]


def test_answer_without_citation_has_no_sources(monkeypatch):
    _setup(monkeypatch, [0.9, 0.8], ["A", "B"], answer="Une réponse sans citation.")
    result = query_engine.query("Quel est le coefficient de B ?", index=object())
    assert result.sources == []


def test_refusal_in_another_language_has_no_sources(monkeypatch):
    _setup(monkeypatch, [0.9], ["A"], answer=query_engine._NOT_FOUND["en"])
    result = query_engine.query("Quel est le coefficient de B ?", index=object())
    assert result.sources == []


def test_answer_language_is_requested_in_the_question_language(monkeypatch):
    _setup(monkeypatch, [0.9], ["A"], answer="ok [1]")
    query_engine.query("ما هو معامل مادة الشبكات ؟", index=object())
    assert query_engine._NOT_FOUND["ar"] in CHAT_CALLS[0][0].content


def test_follow_up_is_rewritten_with_the_last_3_turns(monkeypatch):
    _setup(monkeypatch, [0.9], ["A"], answer="ok [1]")
    SCRIPT["rewrite"] = "Quels sont les crédits de Réseaux ?"
    history = []
    for i in range(5):
        history += [("user", f"question {i}"), ("assistant", f"réponse {i}")]
    result = query_engine.query("Et ses crédits ?", history=history, index=object())
    prompt = COMPLETE_CALLS[0]
    assert "question 2" in prompt and "réponse 4" in prompt
    assert "question 1" not in prompt
    assert result.debug["standalone_question"] == "Quels sont les crédits de Réseaux ?"
