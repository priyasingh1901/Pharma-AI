from typing import Any, Dict
from ..models import WebIntelOut
from ..utils.mock_generator import context_from_params, load_web


def run(params: Dict[str, Any], query: str = "") -> WebIntelOut:
    ctx = context_from_params(params)
    payload, metrics = load_web(ctx, query)
    hits = payload.get("hits", [])
    return WebIntelOut(
        hyperlinked_summary=payload.get("hyperlinked_summary", ""),
        hits=hits,
        sources=hits,
        charts=payload.get("charts", []),
        summary=payload.get("summary", ""),
        avg_credibility=float(payload.get("avg_credibility", 0.0)),
        query=payload.get("query", query),
        source=payload.get("source", "web_stub"),
        metrics=metrics,
    )
