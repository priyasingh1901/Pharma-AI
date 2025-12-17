# backend/app/graph/strategic_pipeline.py
from __future__ import annotations
import os
import re
from typing import TypedDict, Dict, Any, List
from langgraph.graph import StateGraph, START, END

from ..mem.sql_memory import get_last_intent, set_last_intent
from ..agents import iqvia, exim, patent, trials, internal_insights, webintel, decision
from ..io.report import UnifiedReportingAgent
from ..utils.mock_generator import compute_source_scores

# ---------------- Config ----------------
STRICT_MODE = os.getenv("STRICT_MODE", "true").lower() in {"1", "true", "yes"}
MIN_TABLE_ROWS = int(os.getenv("MIN_TABLE_ROWS", "3"))
MIN_EVIDENCE_HITS = int(os.getenv("MIN_EVIDENCE_HITS", "3"))

# ------------- Shared State -------------
class StrategicState(TypedDict, total=False):
    session_id: str
    query: str
    params: Dict[str, Any]
    intent: Dict[str, Any]
    memory: Dict[str, Any]
    iqvia: Dict[str, Any]
    exim: Dict[str, Any]
    patent: Dict[str, Any]
    trials: Dict[str, Any]
    internal: Dict[str, Any]
    web: Dict[str, Any]
    decision: Dict[str, Any]
    reports: Dict[str, Any]
    status: str
    reasons: List[str]

# ---------- Utilities ----------
def _len_safe(x: Any) -> int:
    try:
        return len(x)
    except Exception:
        return 0

def _has_table_rows(agent_out: Dict[str, Any], key: str, min_rows: int = MIN_TABLE_ROWS) -> bool:
    tbl = agent_out.get(key)
    if tbl is None:
        return False
    if hasattr(tbl, "shape"):  # pandas DataFrame
        try:
            return int(tbl.shape[0]) >= min_rows
        except Exception:
            pass
    if isinstance(tbl, list):
        return len(tbl) >= min_rows
    if isinstance(tbl, dict):
        try:
            return max((_len_safe(v) for v in tbl.values()), default=0) >= min_rows
        except Exception:
            return False
    return False

def _collect_provenance(s: StrategicState) -> List[str]:
    """Gather provenance from internal hits OR markdown links in web summary."""
    prov: List[str] = []

    # Internal (RAG) sources
    for src in (s.get("internal", {}) or {}).get("hits", []):
        title = src.get("title") or src.get("doc_id") or "internal_pdf"
        prov.append(f"Internal: {title}")

    # Web sources: prefer explicit hits, else parse markdown links
    web_block = s.get("web", {}) or {}
    hits = web_block.get("hits", [])
    if hits:
        for src in hits:
            url = src.get("url") or src.get("source") or "web"
            prov.append(f"Web: {url}")
    else:
        md = web_block.get("hyperlinked_summary") or ""
        for m in re.finditer(r"\((https?://[^\s)]+)\)", md):
            prov.append(f"Web: {m.group(1)}")

    # Deduplicate preserving order, limit size
    seen = set()
    dedup = []
    for p in prov:
        if p not in seen:
            seen.add(p)
            dedup.append(p)
    return dedup[:20]

def _quality_gate(s: StrategicState) -> Dict[str, Any]:
    reasons: List[str] = []

    iqvia_ok  = _has_table_rows(s.get("iqvia",  {}), "market_table",         MIN_TABLE_ROWS)
    exim_ok   = _has_table_rows(s.get("exim",   {}), "import_export_table",  MIN_TABLE_ROWS)
    pat_ok    = _has_table_rows(s.get("patent", {}), "patent_table",         MIN_TABLE_ROWS)
    trl_ok    = _has_table_rows(s.get("trials", {}), "trials_table",         MIN_TABLE_ROWS)

    internal_hits = _len_safe((s.get("internal", {}) or {}).get("hits", []))
    web_hits      = _len_safe((s.get("web", {}) or {}).get("hits", []))

    if not iqvia_ok:  reasons.append("Insufficient market data (IQVIA).")
    if not exim_ok:   reasons.append("Insufficient EXIM trade data.")
    if not pat_ok:    reasons.append("Insufficient patent landscape data.")
    if not trl_ok:    reasons.append("Insufficient clinical trials data.")
    if internal_hits < MIN_EVIDENCE_HITS:
        reasons.append(f"Too few internal evidence hits (< {MIN_EVIDENCE_HITS}).")
    if web_hits < MIN_EVIDENCE_HITS:
        reasons.append(f"Too few web evidence hits (< {MIN_EVIDENCE_HITS}).")

    ok = all([iqvia_ok, exim_ok, pat_ok, trl_ok]) and internal_hits >= MIN_EVIDENCE_HITS and web_hits >= MIN_EVIDENCE_HITS
    return {"ok": ok, "reasons": reasons}

# --------- Pipeline Nodes ---------
def node_start(s: StrategicState) -> StrategicState:
    last_intent = get_last_intent(s["session_id"]) if s.get("session_id") else None
    params = s.get("params", {}) or {}
    return {
        "session_id": s.get("session_id", ""),
        "query": s.get("query", ""),
        "intent": s.get("intent", {}),
        "memory": {"last_intent": last_intent},
        "params": {
            "indication": params.get("indication", ""),
            "geo": params.get("geo", "US"),
            "population": params.get("population", ""),
            "goal": params.get("goal", ""),
        },
    }

def node_iqvia(s: StrategicState) -> StrategicState:
    return {"iqvia": iqvia.run(s["params"]).model_dump()}

def node_exim(s: StrategicState) -> StrategicState:
    return {"exim": exim.run(s["params"]).model_dump()}

def node_patent(s: StrategicState) -> StrategicState:
    return {"patent": patent.run(s["params"]).model_dump()}

def node_trials(s: StrategicState) -> StrategicState:
    return {"trials": trials.run(s["params"]).model_dump()}

def node_internal(s: StrategicState) -> StrategicState:
    return {"internal": internal_insights.run(s["params"], s.get("query", "")).model_dump()}

def node_web(s: StrategicState) -> StrategicState:
    return {"web": webintel.run(s["params"], s.get("query", "")).model_dump()}

def node_decision(s: StrategicState) -> StrategicState:
    """Assemble decision output using ensemble scoring and potential fast-path overrides."""
    params = s.get("params", {}) or {}
    csv_metrics = {
        "market": (s.get("iqvia", {}) or {}).get("metrics", {}),
        "trade": (s.get("exim", {}) or {}).get("metrics", {}),
        "patent": (s.get("patent", {}) or {}).get("metrics", {}),
        "trials": (s.get("trials", {}) or {}).get("metrics", {}),
    }
    internal_metrics = (s.get("internal", {}) or {}).get("metrics", {})
    web_metrics = (s.get("web", {}) or {}).get("metrics", {})
    channel_scores = compute_source_scores(csv_metrics, internal_metrics, web_metrics)

    decision_out, status, overrides = decision.decide(
        s.get("query", ""),
        params,
        s.get("memory", {}),
        channel_scores,
        s.get("iqvia", {}) or {},
        s.get("exim", {}) or {},
        s.get("patent", {}) or {},
        s.get("trials", {}) or {},
        s.get("internal", {}) or {},
        s.get("web", {}) or {},
    )

    if s.get("session_id"):
        set_last_intent(s["session_id"], params.get("indication") or s.get("query", "")[:200])

    gate = _quality_gate(s)
    reasons = [] if status == "ok" else gate["reasons"]

    result: Dict[str, Any] = {"decision": decision_out.model_dump(), "status": status, "reasons": reasons}
    for key, value in overrides.items():
        result[key] = value
    return result

def node_report(s: StrategicState) -> StrategicState:
    agent = UnifiedReportingAgent(title="Strategic Intelligence Overview")
    query_info = {
        "query": s.get("query", ""),
        "indication": (s.get("params", {}) or {}).get("indication", ""),
        "geography": (s.get("params", {}) or {}).get("geo", ""),
    }
    modules = {
        "iqvia": s.get("iqvia"),
        "exim": s.get("exim"),
        "patents": s.get("patent"),
        "trials": s.get("trials"),
        "web": s.get("web"),
        "decision": s.get("decision"),
    }
    compiled = agent.compile(query_info, modules, pdf_path="artifacts/report.pdf", excel_path="artifacts/annexure.xlsx")
    sections = compiled.get("sections", [])

    status = s.get("status", "ok")
    reasons = s.get("reasons", [])
    prov = _collect_provenance(s)

    decision_block: List[str] = []
    decision_payload = s.get("decision", {}) or {}
    ranked = decision_payload.get("ranked") or []
    if ranked:
        lead = ranked[0]
        decision_block.append(f"**Top Opportunity:** {lead.get('idea', 'N/A')} (Score {lead.get('score', 'n/a')})")
        rationale = lead.get("rationale") or decision_payload.get("rationale")
        if rationale:
            decision_block.append(f"**Why it matters:** {rationale}")
        narratives = (decision_payload.get("narratives") or [])[:3]
        if narratives:
            decision_block.append("**Strategy Paths:**\n- " + "\n- ".join(narratives))
    else:
        decision_block.append("No ranked strategic recommendations available.")

    if reasons:
        decision_block.append("**Evidence Checks:** " + "; ".join(reasons))
    if prov:
        decision_block.append("**Provenance:**\n- " + "\n- ".join(prov))

    section_md: List[str] = []
    for section in sections:
        narrative = (section.get("narrative") or "").strip()
        title = section.get("title", "")
        if narrative:
            section_md.append(f"### {title}\n{narrative}")

    memory_note = s.get("memory", {}).get("last_intent")
    if memory_note:
        decision_block.append(f"**Memory Context:** {memory_note}")

    summary_md_parts: List[str] = ["## Decision Snapshot", "\n\n".join(decision_block)]
    if section_md:
        summary_md_parts.append("\n\n".join(section_md))
    summary_md = "\n\n".join(part for part in summary_md_parts if part.strip())

    reports_payload = {
        "pdf": compiled.get("pdf"),
        "xlsx": compiled.get("excel"),
        "summary_md": summary_md,
    }
    return {"reports": reports_payload, "status": status, "reasons": reasons}

# ------------- Graph Build -------------
def build_strategic_graph():
    g = StateGraph(StrategicState)

    g.add_node("start_node",   node_start)
    g.add_node("iqvia_node",   node_iqvia)
    g.add_node("exim_node",    node_exim)
    g.add_node("patent_node",  node_patent)
    g.add_node("trials_node",  node_trials)
    g.add_node("internal_node",node_internal)
    g.add_node("web_node",     node_web)
    g.add_node("decision_node",node_decision)
    g.add_node("report_node",  node_report)

    g.add_edge(START, "start_node")
    for n in ["iqvia_node", "exim_node", "patent_node", "trials_node", "internal_node", "web_node"]:
        g.add_edge("start_node", n)
        g.add_edge(n, "decision_node")
    g.add_edge("decision_node", "report_node")
    g.add_edge("report_node", END)

    return g.compile()

strategic_app = build_strategic_graph()
