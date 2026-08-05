"""Query engine assembly: retrieval (vector or hybrid BM25+vector) and response synthesis."""

from __future__ import annotations

from dataclasses import dataclass

from llama_index.core import PromptTemplate, VectorStoreIndex
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever

from app.config import get_settings
from app.config.logging import logger
from app.rag.engine import get_index

QA_PROMPT = PromptTemplate(
    "Context information is below.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Given the context information and not prior knowledge, answer the question. "
    "The context may contain a table with multiple rows for different items — "
    "read carefully and use ONLY the row that exactly matches the specific name, "
    "term, or entity mentioned in the question. Do not use values from a "
    "neighboring or similarly-named row. "
    "If the context does not contain enough information to answer precisely, "
    "respond exactly with: 'The uploaded documents do not contain information about this.' "
    "Do not speculate, infer, or substitute values from adjacent items.\n\n"
    "IMPORTANT — response format:\n"
    "- Give ONLY the final answer, as a short, direct sentence or two.\n"
    "- Do NOT quote, restate, copy, or paraphrase the raw context, table rows, "
    "or column headers in your answer.\n"
    "- Do NOT explain how you found the answer or reference 'the context', "
    "'the table', or 'page 4' in your response.\n"
    "- Write as if you already knew the answer and are simply telling the user.\n\n"
    "Question: {query_str}\n"
    "Answer: "
)


@dataclass(slots=True)
class SourceChunk:
    document_name: str
    page_number: int | None
    text_snippet: str
    score: float | None


@dataclass(slots=True)
class RagAnswer:
    answer: str
    sources: list[SourceChunk]


def _build_retriever(index: VectorStoreIndex):
    """Build a vector retriever, or a fused BM25+vector retriever if hybrid search is enabled."""
    settings = get_settings()
    vector_retriever = index.as_retriever(similarity_top_k=settings.top_k)

    if not settings.use_hybrid_search:
        return vector_retriever

    try:
        from llama_index.retrievers.bm25 import BM25Retriever

        docstore = index.docstore
        if len(docstore.docs) == 0:
            return vector_retriever

        bm25_retriever = BM25Retriever.from_defaults(
            docstore=docstore, similarity_top_k=settings.top_k
        )
        return QueryFusionRetriever(
            [vector_retriever, bm25_retriever],
            similarity_top_k=settings.top_k,
            num_queries=1,  # disable LLM query rewriting/expansion by default
            mode="reciprocal_rerank",
            use_async=False,
        )
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.warning("Falling back to vector-only retrieval: {}", exc)
        return vector_retriever


def build_query_engine(index: VectorStoreIndex | None = None) -> RetrieverQueryEngine:
    """Construct a query engine with the configured retrieval strategy and a
    strict prompt that avoids blending values from neighboring table rows."""
    target_index = index or get_index()
    retriever = _build_retriever(target_index)
    return RetrieverQueryEngine.from_args(
        retriever=retriever,
        text_qa_template=QA_PROMPT,
    )


def query(question: str, index: VectorStoreIndex | None = None) -> RagAnswer:
    """Run a RAG query end-to-end and return the answer with source attribution."""
    engine = build_query_engine(index)
    response = engine.query(question)

    sources: list[SourceChunk] = []
    for node_with_score in response.source_nodes:
        metadata = node_with_score.node.metadata or {}
        sources.append(
            SourceChunk(
                document_name=metadata.get("file_name", "unknown"),
                page_number=metadata.get("page_label") or metadata.get("page_number"),
                text_snippet=node_with_score.node.get_content()[:400].strip(),
                score=node_with_score.score,
            )
        )

    return RagAnswer(answer=str(response), sources=sources)