# backend/app/agents/trials.py
from datetime import datetime
import logging

import requests
from ..models import TrialsOut
from ..utils.mock_generator import context_from_params, load_trials

API_URL = "https://clinicaltrials.gov/api/query/study_fields"
CURRENT_YEAR = datetime.utcnow().year
logger = logging.getLogger(__name__)


def run(params) -> TrialsOut:
    """Provide trial intelligence using CSV data with API enrichment fallback."""
    ctx = context_from_params(params)
    payload, metrics = load_trials(ctx)
    rows = [dict(row) for row in payload.get("trials_table", [])]

    fetched_rows = []
    try:
        resp = requests.get(
            API_URL,
            params={
                "expr": ctx.disease_label,
                "fields": "NCTId,Phase,OverallStatus,LocationCountry,StartDate",
                "min_rnk": 1,
                "max_rnk": 10,
                "fmt": "json",
            },
            timeout=12,
        )
        resp.raise_for_status()
        fetched = resp.json().get("StudyFieldsResponse", {}).get("StudyFields", []) or []
        for entry in fetched:
            nct = (entry.get("NCTId") or [""])[0]
            if not nct:
                continue
            phase = (entry.get("Phase") or ["Unknown Phase"])[0]
            status = (entry.get("OverallStatus") or ["Unknown"])[0]
            start = (entry.get("StartDate") or [""])[0]
            try:
                start_year = int(start[:4])
            except Exception:  # noqa: BLE001
                start_year = CURRENT_YEAR - 1
            fetched_rows.append({
                "nct_id": nct,
                "phase": phase,
                "status": status,
                "condition": ctx.disease_label or "General Condition",
                "size": rows[0]["size"] if rows else 150,
                "sponsor": f"{ctx.geo_label} Sponsor",
                "start_year": start_year,
            })
    except Exception as exc:  # noqa: BLE001
        logger.debug("ClinicalTrials.gov enrichment unavailable: %s", exc)

    for idx, entry in enumerate(fetched_rows):
        if idx < len(rows):
            rows[idx].update(entry)

    summary = payload.get("summary", "")
    return TrialsOut(
        trials_table=rows,
        phase_summary=payload.get("phase_summary", summary),
        charts=payload.get("charts", []),
        summary=summary,
        source=payload.get("source", "csv_mock"),
        trials=rows,
        by_phase=payload.get("by_phase", {}),
        metrics=metrics,
    )
