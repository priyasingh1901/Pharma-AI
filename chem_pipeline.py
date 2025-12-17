# backend/app/graph/chem_pipeline.py
from __future__ import annotations

from typing import Dict, Any, List, TypedDict

from langgraph.graph import StateGraph, START, END

from ..agents import chem


class ChemState(TypedDict, total=False):
    session_id: str
    query: str
    params: Dict[str, Any]
    intent: Dict[str, Any]
    chemistry: Dict[str, Any]
    decision: Dict[str, Any]
    reports: Dict[str, Any]
    status: str
    reasons: List[str]


def node_start(s: ChemState) -> ChemState:
    return {
        "session_id": s.get("session_id", ""),
        "query": s.get("query", ""),
        "intent": s.get("intent", {}),
        "params": s.get("params", {}) or {},
        "status": "ok",
        "reasons": [],
    }


def node_generate(s: ChemState) -> ChemState:
    payload = chem.run(s.get("params", {}), s.get("query", ""), s.get("intent", {})).model_dump()
    candidates = payload.get("candidates", [])

    lines = [payload.get("summary", ""), "", "### Methodology", payload.get("methodology", "")]
    if payload.get("evidence_summary"):
        lines.extend(["", "### Evidence Stack", payload.get("evidence_summary", "")])

    if candidates:
        lines.extend(["", "### Candidate Rationales"])
        for entry in candidates:
            rationale = entry.get("rationale") or "Rationale unavailable"
            lines.append(f"- **{entry.get('name')}**: {rationale}")

    chemistry_md = "\n".join(line for line in lines if line is not None)
    return {
        "chemistry": payload,
        "status": payload.get("status", "ok"),
        "reports": {"chemistry_md": chemistry_md},
    }


def node_decision(s: ChemState) -> ChemState:
    chemistry = s.get("chemistry", {}) or {}
    candidates = chemistry.get("candidates", [])
    if not candidates:
        return {"decision": {"ranked": []}, "status": "warning", "reasons": ["No molecule candidates generated."]}

    ranked = []
    for c in candidates:
        ranked.append({
            "idea": c.get("name"),
            "score": round((c.get("score") or c.get("binding_score", 0.0)) * 100, 2),
            "smiles": c.get("smiles"),
            "novelty": c.get("novelty"),
            "binding_score": c.get("binding_score"),
            "synthetic_accessibility": (c.get("synthesis") or {}).get("synthetic_accessibility"),
            "rationale": c.get("rationale"),
            "evidence": c.get("evidence"),
        })
    ranked.sort(key=lambda x: x["score"], reverse=True)

    lead = ranked[0]
    second = ranked[1] if len(ranked) > 1 else lead
    third = ranked[2] if len(ranked) > 2 else second

    narratives = [
        f"Candidate {lead['idea']} leads with binding score {lead['binding_score']} and novelty {lead['novelty']}.",
        f"Backup option {second['idea']} offers synthesis accessibility {second.get('synthetic_accessibility')} for rapid iteration.",
        f"Maintain a validation path for {third['idea']} focusing on ADMET refinement before wet-lab assays.",
    ]

    decision_payload = {
        "ranked": ranked,
        "narratives": narratives,
        "charts": chemistry.get("charts", {}),
        "rationale": f"{chemistry.get('summary', '')} Methodology: {chemistry.get('methodology', '')} Evidence: {chemistry.get('evidence_summary', '')}",
        "source_scores": {"chemistry": 0.9},
        "methodology": chemistry.get("methodology"),
        "evidence_summary": chemistry.get("evidence_summary"),
    }
    return {"decision": decision_payload, "status": s.get("status", "ok")}


def build_chemical_graph():
    g = StateGraph(ChemState)
    g.add_node("start_node", node_start)
    g.add_node("generate_node", node_generate)
    g.add_node("decision_node", node_decision)

    g.add_edge(START, "start_node")
    g.add_edge("start_node", "generate_node")
    g.add_edge("generate_node", "decision_node")
    g.add_edge("decision_node", END)

    return g.compile()


chemical_app = build_chemical_graph()

__all__ = ["build_chemical_graph", "chemical_app", "ChemState"]
