# backend/app/agents/patent.py
from __future__ import annotations
from ..models import PatentOut
from ..utils.mock_generator import context_from_params, load_patents

def run(params) -> PatentOut:
    ctx = context_from_params(params)
    payload, metrics = load_patents(ctx)
    return PatentOut(
        patent_table=payload["patent_table"],
        fto_risk_summary=payload["fto_risk_summary"],
        heatmap=payload.get("heatmap"),
        charts=payload.get("charts", []),
        summary=payload.get("summary", ""),
        source=payload.get("source", "csv_mock"),
        patents=payload.get("patents", payload.get("patent_table", [])),
        fto_risk=payload.get("fto_risk"),
        metrics=metrics,
    )
