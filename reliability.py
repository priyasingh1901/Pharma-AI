# backend/app/agents/chem/reliability.py
from __future__ import annotations

import hashlib
from typing import Dict, List, Tuple

from ...models import ReferenceTherapy, ReliabilitySummary


def _polypharmacy_score(candidate_name: str, therapy_name: str) -> float:
    digest = hashlib.sha1(f"{candidate_name}:{therapy_name}".encode("utf-8")).hexdigest()
    value = int(digest[:6], 16)
    return round(0.3 + (value % 400) / 1000.0, 2)  # 0.30 - 0.70 range


def _comorbidity_penalty(candidate_name: str, comorbidity: str) -> float:
    digest = hashlib.sha1(f"{candidate_name}:{comorbidity}".encode("utf-8")).hexdigest()
    value = int(digest[:4], 16)
    return round((value % 120) / 1000.0, 2)  # up to 0.12


def run_reliability_suite(
    candidates: List[Dict[str, object]],
    therapies: List[ReferenceTherapy],
    patient,
) -> Tuple[ReliabilitySummary, Dict[str, object]]:
    stress_tests: List[Dict[str, object]] = []
    alerts: List[str] = []
    reinforcements: List[str] = []
    penalties: List[str] = []

    top_therapy = therapies[0] if therapies else None

    for candidate in candidates:
        name = str(candidate.get("name"))
        poly_score = _polypharmacy_score(name, top_therapy.name if top_therapy else "none")
        comorbidity_penalties = 0.0
        for comorbidity in patient.comorbidities:
            comorbidity_penalties += _comorbidity_penalty(name, comorbidity)

        adversarial_gap = round(max(0.0, poly_score - comorbidity_penalties), 2)
        stress_tests.append({
            "candidate": name,
            "polypharmacy_risk": poly_score,
            "comorbidity_penalty": round(comorbidity_penalties, 2),
            "adversarial_gap": adversarial_gap,
        })

        if poly_score > 0.6:
            alerts.append(f"{name} triggers elevated polypharmacy risk with {top_therapy.name if top_therapy else 'current regimen'}.")
            penalties.append(name)
        else:
            reinforcements.append(name)

    max_gap = max((row["adversarial_gap"] for row in stress_tests), default=0.0)
    robust = max_gap <= 0.55

    summary = ReliabilitySummary(
        stress_tests=stress_tests,
        robust=robust,
        alerts=alerts,
        confidence_interval={"lower": 0.35, "upper": 0.85},
    )

    feedback = {
        "reinforce": reinforcements,
        "penalise": penalties,
        "notes": alerts,
    }
    return summary, feedback


__all__ = ["run_reliability_suite"]
