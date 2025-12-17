# backend/app/graph/pipeline.py
from __future__ import annotations

from typing import Any, Dict, Optional

from .strategic_pipeline import build_strategic_graph
from ..io.report import ReportAssembler

try:
    from .chem_pipeline import build_chemical_graph
except Exception:  # pragma: no cover - chem pipeline may not exist during boot
    build_chemical_graph = None  # type: ignore[assignment]


class RoutingGraph:
    """
    Thin wrapper that routes an initial state to the strategic and/or chemistry
    LangGraph pipelines based on the detected intent category. It mirrors the
    `.invoke` interface of a compiled LangGraph graph so existing FastAPI routes
    can continue to call `graph_app.invoke(init_state)` unchanged.
    """

    def __init__(self) -> None:
        self._strategic_graph = build_strategic_graph()
        self._chem_graph = build_chemical_graph() if build_chemical_graph else None
        self._assembler = ReportAssembler()

    def invoke(self, init_state: Dict[str, Any]) -> Dict[str, Any]:
        intent_payload = init_state.get("intent") or {}
        category = str(intent_payload.get("category", "strategic")).lower()

        if category not in {"strategic", "chemical", "hybrid"}:
            category = "strategic"

        strategic_state: Optional[Dict[str, Any]] = None
        chem_state: Optional[Dict[str, Any]] = None

        if category in {"strategic", "hybrid"}:
            strategic_state = self._strategic_graph.invoke(init_state)

        if category in {"chemical", "hybrid"} and self._chem_graph:
            chem_state = self._chem_graph.invoke(init_state)

        return self._merge_states(init_state, strategic_state, chem_state)

    def _merge_states(
        self,
        init_state: Dict[str, Any],
        strategic_state: Optional[Dict[str, Any]],
        chem_state: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Combine the outputs from the strategic and chemistry pipelines into a single
        response payload. For now, if only one branch ran we return it directly;
        future steps will add richer decision merging and reporting.
        """
        if strategic_state and chem_state:
            strategic_decision = dict(strategic_state.get("decision") or {})
            chemical_decision = chem_state.get("decision") or {}

            merged = {**strategic_state}
            merged["chemistry"] = chem_state.get("chemistry", chem_state)
            merged["chemistry_decision"] = chemical_decision
            merged["strategic"] = {
                "iqvia": strategic_state.get("iqvia"),
                "exim": strategic_state.get("exim"),
                "patent": strategic_state.get("patent"),
                "trials": strategic_state.get("trials"),
                "internal": strategic_state.get("internal"),
                "web": strategic_state.get("web"),
                "decision": strategic_decision,
            }
            merged["status"] = chem_state.get("status", strategic_state.get("status"))
            merged["reasons"] = [
                *(strategic_state.get("reasons") or []),
                *(chem_state.get("reasons") or []),
            ]

            decision_payload = dict(strategic_decision)
            decision_payload["hybrid_breakdown"] = {
                "strategic": strategic_decision,
                "chemical": chemical_decision,
            }
            merged["decision"] = decision_payload

            merged["reports"] = self._assembler.assemble(strategic_state, chem_state)
            return merged

        if chem_state:
            result = dict(chem_state)
            result["chemistry"] = chem_state.get("chemistry", {})
            result["chemistry_decision"] = chem_state.get("decision")
            result["reports"] = self._assembler.assemble(None, chem_state)
            return result
        if strategic_state:
            strategic_copy = dict(strategic_state)
            strategic_copy["reports"] = self._assembler.assemble(strategic_state, None)
            return strategic_copy
        return {}


app = RoutingGraph()

__all__ = ["app", "RoutingGraph"]
