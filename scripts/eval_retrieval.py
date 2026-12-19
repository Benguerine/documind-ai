"""Retrieval evaluation:

Usage (from the project folder, backend stopped or not - it only reads the index):
    python scripts\eval_retrieval.py eval\questions.jsonl [--answers]

Each JSONL line:
    {"question": "Quel est le coefficient de Compilation ?",
     "expected_text": "Coeff.: 4",          # substring that must appear in a retrieved chunk
     "expected_page": 12}                   # optional
    {"question": "Quel est le prix du parking ?", "unanswerable": true}

Reports hit@1/@3/@k and MRR after reranking, the reranker score distribution for
answerable vs. unanswerable questions (to pick RERANK_THRESHOLD), and optionally
the generated answers.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the project folder

from app.config import get_settings  # noqa: E402
from app.config.logging import configure_logging  # noqa: E402
from app.rag.engine import configure_llama_index, get_index  # noqa: E402
from app.rag.query_engine import (  # noqa: E402
    PLANS,
    classify_intent,
    hybrid_retrieve,
    query,
    rerank,
)


def _match(hit, case: dict) -> bool:
    text = hit.node.get_content()
    ok = (
        case.get("expected_text", "").lower() in text.lower() if case.get("expected_text") else True
    )
    if "expected_page" in case:
        m = hit.node.metadata
        lo, hi = (
            int(m.get("page_start", m.get("page_label", 0))),
            int(m.get("page_end", m.get("page_label", 0))),
        )
        ok = ok and lo <= int(case["expected_page"]) <= hi
    return ok


def main(path: str, show_answers: bool) -> None:
    configure_logging()
    configure_llama_index()
    index = get_index()
    settings = get_settings()
    cases = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    ranks, pos_scores, neg_scores = [], [], []
    for case in cases:
        q = case["question"]
        plan = PLANS[classify_intent(q)]
        hits = rerank(q, hybrid_retrieve(q, index), top_n=max(plan.top_n, 10))
        top = hits[0].score if hits else 0.0
        if case.get("unanswerable"):
            neg_scores.append(top or 0.0)
            print(f"[NEG] top={top:.3f}  {q}")
            continue
        pos_scores.append(top or 0.0)
        rank = next((i for i, h in enumerate(hits, 1) if _match(h, case)), None)
        ranks.append(rank)
        print(f"[{'HIT' if rank else 'MISS'} @{rank}] top={top:.3f}  {q}")
        if show_answers:
            print("    ->", query(q).answer.replace("\n", " ")[:300])

    if ranks:
        n = len(ranks)
        for k in (1, 3, 10):
            print(f"hit@{k}: {sum(1 for r in ranks if r and r <= k) / n:.2%}")
        print(f"MRR: {sum(1 / r for r in ranks if r) / n:.3f}")
    if pos_scores and neg_scores:
        pos_med, neg_med = statistics.median(pos_scores), statistics.median(neg_scores)
        print(f"top score answerable   median={pos_med:.3f} min={min(pos_scores):.3f}")
        print(f"top score unanswerable median={neg_med:.3f} max={max(neg_scores):.3f}")
        print(
            f"current RERANK_THRESHOLD={settings.rerank_threshold} "
            "-> put it between the two distributions"
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], "--answers" in sys.argv)
