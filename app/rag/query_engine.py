"""Query pipeline:

  history-aware rewrite -> intent routing -> hybrid retrieval (dense + BM25, RRF)
  -> cross-encoder rerank -> relevance gate -> section expansion
  -> grounded, cited, same-language answer.

Replaces RetrieverQueryEngine so every step is explicit and debuggable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum

from llama_index.core import Settings as LlamaSettings
from llama_index.core import VectorStoreIndex
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle

from app.config import get_settings
from app.config.logging import logger
from app.rag.engine import all_nodes, get_bm25, get_index, get_reranker

# types


@dataclass(slots=True)
class SourceChunk:
    document_name: str
    page_number: int | str | None
    text_snippet: str
    score: float | None


@dataclass(slots=True)
class RagAnswer:
    answer: str
    sources: list[SourceChunk]
    debug: dict = field(default_factory=dict)


class Intent(StrEnum):
    LOOKUP = "lookup"  # one precise value: "coefficient of Compilation?"
    LIST = "list"  # enumerate: "list the modules of semester 3"
    SECTION = "section"  # long content: "syllabus / programme of Compilation"
    GENERAL = "general"


@dataclass(frozen=True, slots=True)
class IntentPlan:
    top_n: int
    expand_section: bool
    length_rule: str


PLANS: dict[Intent, IntentPlan] = {
    Intent.LOOKUP: IntentPlan(4, False, "Answer in one or two sentences."),
    Intent.LIST: IntentPlan(
        8,
        False,
        "Return a complete bulleted list of every matching item found in the excerpts. "
        "Do not stop early.",
    ),
    Intent.SECTION: IntentPlan(
        4,
        True,
        "Give a complete, structured answer (headings or bullets) covering every chapter or item "
        "present in the relevant excerpts. Do not summarise away items.",
    ),
    Intent.GENERAL: IntentPlan(6, False, "Answer concisely, in at most one short paragraph."),
}

_LIST_PAT = re.compile(
    r"\b(list|liste[rz]?|enumer|énumér|quels sont|quelles sont|all the|tous les|toutes les|"
    r"which (courses|modules|subjects))|ما هي|قائمة|اذكر",
    re.IGNORECASE,
)
_SECTION_PAT = re.compile(
    r"\b(syllabus|programme|program|contenu|content|chapitres?|chapters?|objectifs?|objectives?|"
    r"r[ée]sum|summar|d[ée]tail|d[ée]cri|describe|explain|expliqu)|محتوى|ملخص|برنامج|أهداف",
    re.IGNORECASE,
)
_LOOKUP_PAT = re.compile(
    r"\b(coeff|cr[ée]dits?|combien|how many|how much|volume horaire|dur[ée]e|date|note|"
    r"quel est le|quelle est la|what is the)|كم|معامل|رصيد",
    re.IGNORECASE,
)


def classify_intent(question: str) -> Intent:
    """Cheap, deterministic routing. Order matters: LIST > SECTION > LOOKUP."""
    if _LIST_PAT.search(question):
        return Intent.LIST
    if _SECTION_PAT.search(question):
        return Intent.SECTION
    if _LOOKUP_PAT.search(question):
        return Intent.LOOKUP
    return Intent.GENERAL


# language helpers

_ARABIC = re.compile(r"[\u0600-\u06FF]")
_FRENCH_HINTS = re.compile(
    r"\b(le|la|les|des|du|est|quel|quelle|quels|quelles|pour|dans|une|combien|cours)\b", re.I
)
_NOT_FOUND = {
    "ar": "لا تحتوي المستندات المرفوعة على معلومات حول هذا الموضوع.",
    "fr": "Les documents importés ne contiennent pas d'information à ce sujet.",
    "en": "The uploaded documents do not contain information about this.",
}


_CITATION = re.compile(r"\[(\d+)\]")


def is_refusal(answer: str) -> bool:
    """The model may refuse in another language than the question's."""
    head = answer.strip().strip('"')
    return any(head.startswith(msg[:25]) for msg in _NOT_FOUND.values())


def detect_lang(text: str) -> str:
    if _ARABIC.search(text):
        return "ar"
    if _FRENCH_HINTS.search(text):
        return "fr"
    return "en"


#  prompts

SYSTEM_PROMPT = "\n".join(
    [
        "You answer questions using ONLY the numbered excerpts provided from the user's "
        "documents.",
        "Rules:",
        "1. Every factual statement must come from the excerpts. Cite the excerpt number in "
        "brackets after it, e.g. [2].",
        "2. Table rows: use only the row whose name matches the item in the question. Never "
        "take a value from a neighbouring or similarly named row.",
        '3. If the excerpts do not contain the answer, reply exactly: "{not_found}" and '
        "nothing else.",
        "4. If the excerpts answer only part of the question, answer that part and state what "
        "is missing.",
        "5. Reply in the same language as the question.",
        "6. {length_rule}",
    ]
)

USER_PROMPT = """Excerpts:
{context}

Question: {question}"""

CONDENSE_PROMPT = """Rewrite the follow-up question so it can be understood without the
conversation. Keep the same language. Resolve pronouns and references ("it", "ce module",
"its credits") using the conversation. Output only the rewritten question.

Conversation:
{history}

Follow-up question: {question}
Standalone question:"""


# retrieval


def condense_question(question: str, history: list[tuple[str, str]]) -> str:
    """Make follow-ups self-contained; the original pipeline ignored chat history entirely."""
    if not history:
        return question
    last = history[-2 * get_settings().history_turns :]  # the last N question/answer turns
    turns = "\n".join(f"{role}: {content[:500]}" for role, content in last)
    try:
        out = LlamaSettings.llm.complete(CONDENSE_PROMPT.format(history=turns, question=question))
        rewritten = str(out).strip().strip('"').splitlines()[0].strip()
        return rewritten if 3 < len(rewritten) < 400 else question
    except Exception as exc:  # noqa: BLE001
        logger.warning("Question condensation failed, using raw question: {}", exc)
        return question


def _rrf(result_lists: list[list[NodeWithScore]], k: int = 60) -> list[NodeWithScore]:
    """Reciprocal-rank fusion; robust to the incompatible score scales of BM25 and cosine."""
    fused: dict[str, tuple[float, NodeWithScore]] = {}
    for results in result_lists:
        for rank, nws in enumerate(results):
            nid = nws.node.node_id
            prev = fused.get(nid, (0.0, nws))[0]
            fused[nid] = (prev + 1.0 / (k + rank + 1), nws)
    ranked = sorted(fused.values(), key=lambda t: t[0], reverse=True)
    return [NodeWithScore(node=n.node, score=s) for s, n in ranked]


def hybrid_retrieve(question: str, index: VectorStoreIndex) -> list[NodeWithScore]:
    settings = get_settings()
    qb = QueryBundle(question)
    dense = index.as_retriever(similarity_top_k=settings.retrieval_candidates).retrieve(qb)
    lists = [dense]
    if settings.use_hybrid_search:
        bm25 = get_bm25()
        if bm25 is not None:
            # score 0 = no query term in the chunk: noise for the fusion
            lists.append([h for h in bm25.retrieve(qb) if (h.score or 0) > 0])
    return _rrf(lists)


def rerank(question: str, candidates: list[NodeWithScore], top_n: int) -> list[NodeWithScore]:
    model = get_reranker()
    if model is None or not candidates:
        return candidates[:top_n]
    import torch

    pairs = [(question, c.node.get_content(metadata_mode=MetadataMode.EMBED)) for c in candidates]
    # Probabilities by construction: sentence-transformers >= 4 names this argument
    # activation_fn (activation_fct before); no guessing whether scores are logits.
    raw = model.predict(
        pairs, batch_size=8, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False
    )
    scores = [float(s) for s in raw]
    for c, s in zip(candidates, scores, strict=True):
        c.score = s
    return sorted(candidates, key=lambda c: c.score or 0.0, reverse=True)[:top_n]


def expand_sections(hits: list[NodeWithScore], budget_tokens: int) -> list[NodeWithScore]:
    """For long-content questions, return the whole section of the best hits in order.
    Fixes 'syllabus returned incomplete': top-k only ever saw 2-3 of its chunks."""
    out: list[NodeWithScore] = []
    used: set[str] = set()
    tokens = 0
    for hit in hits[:2]:
        sid = hit.node.metadata.get("section_id")
        if not sid:
            continue
        section = sorted(
            all_nodes({"section_id": sid}), key=lambda n: n.metadata.get("chunk_index", 0)
        )
        for n in section:
            if n.node_id in used or n.metadata.get("chunk_type") == "table":
                continue
            cost = len(n.get_content()) // 3
            if tokens + cost > budget_tokens:
                break
            used.add(n.node_id)
            tokens += cost
            out.append(NodeWithScore(node=n, score=hit.score))
    # keep any other strong hits that are not part of the expanded sections
    for h in hits:
        if h.node.node_id not in used and tokens + len(h.node.get_content()) // 3 <= budget_tokens:
            used.add(h.node.node_id)
            tokens += len(h.node.get_content()) // 3
            out.append(h)
    return out or hits


def _format_context(nodes: list[NodeWithScore]) -> str:
    parts = []
    for i, n in enumerate(nodes, start=1):
        m = n.node.metadata
        where = f"{m.get('file_name', '?')}, p.{m.get('page_label', '?')}"
        if m.get("section_path"):
            where += f" — {m['section_path']}"
        parts.append(f"[{i}] ({where})\n{n.node.get_content()}")
    return "\n\n".join(parts)


def _trim_to_budget(nodes: list[NodeWithScore], budget_tokens: int) -> list[NodeWithScore]:
    kept, tokens = [], 0
    for n in nodes:
        cost = (
            len(n.node.get_content()) // 3
        )  # ~3 chars/token is safe for FR/AR with Qwen tokenizers
        if kept and tokens + cost > budget_tokens:
            break
        kept.append(n)
        tokens += cost
    return kept


# main entry


def query(
    question: str,
    history: list[tuple[str, str]] | None = None,
    index: VectorStoreIndex | None = None,
) -> RagAnswer:
    settings = get_settings()
    index = index or get_index()
    lang = detect_lang(question)
    not_found = _NOT_FOUND[lang]

    standalone = condense_question(question, history or [])
    # Route on the user's own words first; the rewrite only helps when they are ambiguous.
    intent = classify_intent(question)
    if intent is Intent.GENERAL:
        intent = classify_intent(standalone)
    plan = PLANS[intent]

    candidates = hybrid_retrieve(standalone, index)
    hits = rerank(standalone, candidates, top_n=plan.top_n)

    debug = {
        "standalone_question": standalone,
        "intent": intent.value,
        "candidates": len(candidates),
        "top_scores": [round(h.score or 0, 3) for h in hits],
    }

    # Relevance gate: refuse without calling the LLM only when even the BEST passage is
    # below the threshold. Filtering every passage instead starved list questions, whose
    # individual table chunks each score low.
    best = (hits[0].score or 0.0) if hits else 0.0
    if not hits or (get_reranker() is not None and best < settings.rerank_threshold):
        logger.info(
            "relevance gate: refused (best={:.3f} < threshold={}) {}",
            best,
            settings.rerank_threshold,
            debug,
        )
        return RagAnswer(answer=not_found, sources=[], debug=debug)

    if plan.expand_section:
        hits = expand_sections(hits, settings.context_token_budget)
    hits = _trim_to_budget(hits, settings.context_token_budget)

    messages = [
        ChatMessage(
            role=MessageRole.SYSTEM,
            content=SYSTEM_PROMPT.format(not_found=not_found, length_rule=plan.length_rule),
        ),
        ChatMessage(
            role=MessageRole.USER,
            content=USER_PROMPT.format(context=_format_context(hits), question=standalone),
        ),
    ]
    answer = str(LlamaSettings.llm.chat(messages).message.content or "").strip()

    # Sources = only the excerpts the model actually cited; none for a refusal.
    if is_refusal(answer):
        cited_nodes: list[NodeWithScore] = []
    else:
        cited = {int(x) for x in _CITATION.findall(answer)}
        cited_nodes = [h for i, h in enumerate(hits, 1) if i in cited]

    sources = [
        SourceChunk(
            document_name=h.node.metadata.get("file_name", "unknown"),
            page_number=h.node.metadata.get("page_label"),
            text_snippet=h.node.get_content()[:400].strip(),
            score=h.score,
        )
        for h in cited_nodes
    ]
    debug["context_chunks"] = len(hits)
    logger.info("RAG debug: {}", debug)
    return RagAnswer(answer=answer, sources=sources, debug=debug)
