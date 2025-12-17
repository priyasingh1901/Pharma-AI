# backend/app/agents/chem/symptom_parser.py
from __future__ import annotations

import re
from typing import Any, Dict, List, Set

from ...models import PatientContext, SymptomProfile


CRITICAL_KEYWORDS = {
    "hepatic": "critical",
    "cirrhosis": "critical",
    "hepatorenal": "critical",
    "jaundice": "high",
    "bilirubin": "high",
    "encephalopathy": "critical",
    "ascites": "high",
    "transaminase": "moderate",
    "liver": "high",
}

SEVERITY_FALLBACK = {
    "fatigue": "moderate",
    "nausea": "moderate",
    "vomiting": "high",
    "rash": "moderate",
    "anaphylaxis": "critical",
    "urticaria": "high",
    "pruritus": "moderate",
}


def _extract_symptoms_from_text(text: str) -> List[str]:
    if not text:
        return []
    text = text.lower()
    hits: Set[str] = set()
    for keyword in {**CRITICAL_KEYWORDS, **SEVERITY_FALLBACK}:
        if keyword in text:
            hits.add(keyword)
    pattern = re.compile(r"(?:symptom|presenting with|has)\s+([a-z ,\-]+)")
    for match in pattern.finditer(text):
        fragment = match.group(1)
        for token in re.split(r"[,\-]", fragment):
            token = token.strip()
            if token:
                hits.add(token)
    return sorted(hits)


def parse_symptom_profile(
    query: str,
    params: Dict[str, Any],
    patient: PatientContext,
) -> SymptomProfile:
    params = params or {}
    query_lower = (query or "").lower()

    parsed_symptoms = set(_extract_symptoms_from_text(query_lower))
    parsed_symptoms.update(symptom.lower() for symptom in patient.symptoms)

    supplemental = params.get("patient_symptom_notes")
    parsed_symptoms.update(symptom.lower() for symptom in _extract_symptoms_from_text(str(supplemental)))

    severity_map: Dict[str, str] = {}
    critical_flags: List[str] = []

    for symptom in parsed_symptoms:
        severity = CRITICAL_KEYWORDS.get(symptom)
        if not severity:
            severity = SEVERITY_FALLBACK.get(symptom, "informational")
        severity_map[symptom] = severity
        if severity in {"critical", "high"}:
            critical_flags.append(symptom)

    hepatic_involvement = any(
        term in parsed_symptoms for term in ("hepatic", "jaundice", "bilirubin", "cirrhosis", "encephalopathy")
    )

    if hepatic_involvement:
        critical_flags.append("hepatic_involvement")

    extracted = {
        "age": patient.age,
        "gender": patient.gender,
        "age_bucket": patient.age_bucket,
        "symptom_count": len(parsed_symptoms),
    }

    return SymptomProfile(
        primary_symptoms=sorted(parsed_symptoms),
        critical_flags=sorted(set(critical_flags)),
        severity_map=severity_map,
        hepatic_involvement=hepatic_involvement or patient.hepatic_involvement,
        extracted=extracted,
    )


__all__ = ["parse_symptom_profile"]
