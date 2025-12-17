# backend/app/agents/iqvia.py
from __future__ import annotations
from ..models import IQVIAOut
from ..utils.mock_generator import context_from_params, load_market

def run(params) -> IQVIAOut:
    ctx = context_from_params(params)
    payload, metrics = load_market(ctx)
    return IQVIAOut(
        market_table=payload["market_table"],
        competition_notes=payload["competition_notes"],
        charts=payload["charts"],
        summary=payload.get("summary", ""),
        source=payload.get("source", "csv_mock"),
        metrics=metrics,
    )
