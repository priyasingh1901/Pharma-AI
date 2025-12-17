# backend/app/api.py
from dataclasses import asdict
from fastapi import FastAPI, Form, Header, HTTPException, Request, Depends
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import List

from .graph.pipeline import app as graph_app
from .graph import strategic_pipeline as sp
from .graph import chem_pipeline as cp
from .graph.intent import parse_intent
from .mem.report_cache import compute_intent_hash, fetch_report, upsert_report
from .security import audit_log, check_api_key, rate_limit, sanitize_payload, validate_output

api = FastAPI(title="Pharma LangGraph Orchestrator")

# Add CORS middleware
api.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://ui:8501", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@api.get("/health")
def health():
    return {"status": "ok"}

def _run_strategic(init_state):
    """Deterministic, fast-path execution of the strategic pipeline."""
    state = sp.node_start(init_state)
    state.update(sp.node_iqvia(state))
    state.update(sp.node_exim(state))
    state.update(sp.node_patent(state))
    state.update(sp.node_trials(state))
    state.update(sp.node_internal(state))
    state.update(sp.node_web(state))
    state.update(sp.node_decision(state))
    state.update(sp.node_report(state))
    return state


def _run_chem(init_state):
    """Lightweight chemistry path without LangGraph overhead."""
    state = cp.node_start(init_state)
    state.update(cp.node_generate(state))
    state.update(cp.node_decision(state))
    return state


def _invoke_graph(init_state):
    """
    Tiny helper so we can instrument in one place. We deliberately bypass the
    LangGraph scheduler (which can be slow on constrained hosts) and execute the
    nodes directly, then reuse the routing merge logic to keep responses identical.
    """
    intent_payload = init_state.get("intent") or {}
    category = str(intent_payload.get("category", "strategic")).lower()

    strategic_state = None
    chem_state = None
    if category in {"strategic", "hybrid"}:
        strategic_state = _run_strategic(init_state)
    if category in {"chemical", "hybrid"}:
        chem_state = _run_chem(init_state)
    return graph_app._merge_states(init_state, strategic_state, chem_state)


def _parse_csv_field(raw: str) -> List[str]:
    if not raw:
        return []
    return [segment.strip() for segment in raw.replace(";", ",").split(",") if segment.strip()]

def _auth(
    request: Request,
    x_api_key: str | None = Header(default=None, convert_underscores=True),
) -> None:
    try:
        identifier = request.client.host if request.client else "anonymous"
        rate_limit(identifier)
        check_api_key(x_api_key)
    except PermissionError as exc:  # pragma: no cover - runtime guard
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@api.post("/run")
def run(
    request: Request,
    auth: None = Depends(_auth),
    session_id: str = Form("demo-session"),
    query: str = Form(...),
    indication: str = Form(""),
    geography: str = Form("US"),
    focus: str = Form("auto"),
    targets: str = Form(""),
    modalities: str = Form(""),
    pathways: str = Form(""),
    chemistry_notes: str = Form(""),
    patient_age: str = Form(""),
    patient_gender: str = Form(""),
    patient_allergies: str = Form(""),
    patient_symptoms: str = Form(""),
    patient_comorbidities: str = Form(""),
    patient_medications: str = Form(""),
    patient_symptom_notes: str = Form(""),
):
    payload = {
        "session_id": session_id,
        "query": query,
        "indication": indication,
        "geography": geography,
        "focus": focus,
        "targets": targets,
        "modalities": modalities,
        "pathways": pathways,
        "chemistry_notes": chemistry_notes,
        "patient_age": patient_age,
        "patient_gender": patient_gender,
        "patient_allergies": patient_allergies,
        "patient_symptoms": patient_symptoms,
        "patient_comorbidities": patient_comorbidities,
        "patient_medications": patient_medications,
        "patient_symptom_notes": patient_symptom_notes,
    }
    payload = sanitize_payload(payload)

    intent = parse_intent(payload["query"], fallback_indication=payload["indication"], fallback_geo=payload["geography"])

    requested_focus = (payload["focus"] or "auto").strip().lower()
    valid_focus = {"strategic", "chemical", "hybrid"}
    if requested_focus not in valid_focus:
        # default: run both pipelines when available
        requested_focus = "hybrid"

    if requested_focus in valid_focus:
        intent.category = requested_focus
        if requested_focus == "chemical" and not intent.is_medical:
            intent.is_medical = True
            intent.reason = "Chemical pipeline forced via UI."

    if not intent.is_medical:
        out = {
            "status": "error",
            "message": "Only medical or biopharma queries are supported.",
            "reason": intent.reason,
        }
        return JSONResponse(out, status_code=400)

    entities = intent.entities
    form_indication = (payload["indication"] or "").strip()
    extracted_indication = form_indication or (entities.disease or "").strip()
    extracted_geo = (payload["geography"] or entities.geo or "US").strip() or "US"

    chemistry_targets = _parse_csv_field(payload["targets"])
    chemistry_modalities = _parse_csv_field(payload["modalities"])
    chemistry_pathways = _parse_csv_field(payload["pathways"])
    chemistry_notes_list = _parse_csv_field(payload["chemistry_notes"])
    allergy_list = _parse_csv_field(payload["patient_allergies"])
    symptom_list = _parse_csv_field(payload["patient_symptoms"])
    comorbidity_list = _parse_csv_field(payload["patient_comorbidities"])
    medication_list = _parse_csv_field(payload["patient_medications"])

    if payload["patient_symptom_notes"] and payload["patient_symptom_notes"] not in symptom_list:
        symptom_list.append(payload["patient_symptom_notes"].strip())

    if not entities.disease and extracted_indication:
        entities.disease = extracted_indication

    safe_query = payload["query"]
    init_state = {
        "session_id": session_id,
        "query": safe_query,
        "intent": asdict(intent),
        "params": {
            "indication": extracted_indication,
            "geo": extracted_geo,
            "population": (entities.population or "").strip(),
            "goal": (entities.goal or "").strip(),
            "targets": chemistry_targets,
            "modalities": chemistry_modalities,
            "pathways": chemistry_pathways,
            "chemistry_notes": chemistry_notes_list,
            "patient_age": patient_age,
            "patient_gender": patient_gender,
            "patient_allergies": allergy_list,
            "patient_symptoms": symptom_list,
            "patient_comorbidities": comorbidity_list,
            "patient_medications": medication_list,
            "patient_symptom_notes": patient_symptom_notes,
        },
    }
    if requested_focus in {"strategic", "chemical", "hybrid"}:
        init_state["params"]["focus"] = requested_focus
    intent_hash = compute_intent_hash(safe_query, init_state["params"], init_state["intent"])
    init_state["intent_hash"] = intent_hash

    cached = fetch_report(intent_hash)

    try:
        audit_log("run_called", {"session": session_id, "intent_hash": intent_hash})
        final_state = _invoke_graph(init_state)
        patent_payload = final_state.get("patent", {}) or {}
        if patent_payload.get("patent_table") and "patents" not in patent_payload:
            patent_payload["patents"] = patent_payload.get("patent_table", [])
        if "fto_risk" not in patent_payload and patent_payload.get("patents"):
            risk_counts = {}
            for row in patent_payload["patents"]:
                flag = row.get("risk_flag") or row.get("risk_level")
                if flag:
                    risk_counts[flag] = risk_counts.get(flag, 0) + 1
            if risk_counts:
                patent_payload["fto_risk"] = max(risk_counts.items(), key=lambda x: x[1])[0]

        trials_payload = final_state.get("trials", {}) or {}
        if trials_payload.get("trials_table") and "trials" not in trials_payload:
            trials_payload["trials"] = trials_payload.get("trials_table", [])
        if "by_phase" not in trials_payload and trials_payload.get("trials"):
            phase_counts = {}
            for row in trials_payload["trials"]:
                phase = row.get("phase", "Unknown")
                phase_counts[phase] = phase_counts.get(phase, 0) + 1
            trials_payload["by_phase"] = phase_counts

        decision_payload = final_state.get("decision", {}) or {}
        if decision_payload.get("scoring") is None and decision_payload.get("ranked"):
            decision_payload["scoring"] = [
                {
                    "candidate": row.get("idea"),
                    "score": row.get("score"),
                }
                for row in decision_payload.get("ranked", [])
            ]

        reports_payload = final_state.get("reports", {}) or {}
        if reports_payload:
            upsert_report(intent_hash, safe_query, init_state["params"], reports_payload)

        out = {
            "query": safe_query,
            "indication": extracted_indication,
            "geography": extracted_geo,
            "focus": init_state["params"].get("focus"),
            "decision": decision_payload,
            "reports": final_state.get("reports", {}),
            "memory": final_state.get("memory", {}),
            "status": final_state.get("status"),
            "reasons": final_state.get("reasons", []),
            # Include all agent outputs for UI tabs
            "iqvia": final_state.get("iqvia", {}),
            "exim": final_state.get("exim", {}),
            "patents": patent_payload,
            "patent": patent_payload,
            "trials": trials_payload,
            "internal": final_state.get("internal", {}),
            "web": final_state.get("web", {}),
            "chemistry": final_state.get("chemistry", {}),
            "chemistry_decision": final_state.get("chemistry_decision", {}),
            "cache": {
                "intent_hash": intent_hash,
                "hit": cached is not None,
                "cached_report": cached,
            },
        }
        audit_log("run_success", {"session": session_id, "intent_hash": intent_hash})
        return JSONResponse(validate_output(out))
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        audit_log("run_error", {"error": str(e), "trace": tb[:500]})
        # Always return JSON so curl/jq shows something
        return JSONResponse({"error": str(e), "trace": tb}, status_code=500)

@api.get("/download/pdf")
def pdf(auth: None = Depends(_auth)):
    return FileResponse("artifacts/report.pdf", media_type="application/pdf", filename="report.pdf")

@api.get("/download/xlsx")
def xlsx(auth: None = Depends(_auth)):
    return FileResponse(
        "artifacts/annexure.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename="annexure.xlsx",
    )
