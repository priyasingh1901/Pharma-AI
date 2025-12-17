from typing import Any, Dict
from ..models import InternalOut
from ..utils.mock_generator import context_from_params, load_internal


def run(params: Dict[str, Any], query: str = "") -> InternalOut:
    ctx = context_from_params(params)
    payload, metrics = load_internal(ctx, query)
    hits = payload.get("hits", [])
    return InternalOut(
        key_takeaways=payload.get("key_takeaways", []),
        pdf_citations=hits,
        hits=hits,
        documents=hits,
        charts=payload.get("charts", []),
        summary=payload.get("summary", ""),
        avg_relevance=float(payload.get("avg_relevance", 0.0)),
        query=payload.get("query", query),
        source=payload.get("source", "internal_pdf"),
        metrics=metrics,
    )
