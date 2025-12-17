# backend/app/agents/chem/input_validation.py
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from ...models import PatientContext
from .terminology import normalise_many_drugs


AGE_PATTERN = re.compile(r"(\d{1,3})\s*(?:yo|yrs?|years?)?", re.IGNORECASE)
GENDER_NORMALISATION = {
    "m": "male",
    "f": "female",
    "male": "male",
    "female": "female",
    "man": "male",
    "woman": "female",
    "non-binary": "non-binary",
    "nb": "non-binary",
    "other": "other",
}
HEPATIC_KEYWORDS = {
    "hepatic",
    "liver",
    "cholestasis",
    "bilirubin",
    "cirrhosis",
    "fatty liver",
    "steatosis",
}


def _parse_age(raw: Any) -> Tuple[int | None, str | None, List[str]]:
    alerts: List[str] = []
    if raw is None:
        return None, None, alerts
    if isinstance(raw, (int, float)):
        age_int = int(raw)
    else:
        match = AGE_PATTERN.search(str(raw))
        if not match:
            return None, None, alerts
        age_int = int(match.group(1))

    if age_int < 0 or age_int > 120:
        alerts.append(f"Age value {age_int} outside expected clinical range.")
        return None, None, alerts

    bucket = "adult"
    if age_int < 12:
        bucket = "pediatric"
    elif age_int >= 65:
        bucket = "geriatric"

    return age_int, bucket, alerts


def _parse_gender(raw: Any) -> Tuple[str | None, List[str]]:
    alerts: List[str] = []
    if raw is None:
        return None, alerts
    normalized = str(raw).strip().lower()
    if normalized in GENDER_NORMALISATION:
        return GENDER_NORMALISATION[normalized], alerts
    for key, value in GENDER_NORMALISATION.items():
        if key in normalized:
            alerts.append(f"Gender '{raw}' normalised to '{value}'.")
            return value, alerts
    alerts.append(f"Unrecognised gender value '{raw}'.")
    return None, alerts


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        parts = [segment.strip() for segment in value.replace(";", ",").split(",")]
        return [segment for segment in parts if segment]
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value)]


def _has_hepatic_signals(*values: List[str]) -> bool:
    for group in values:
        for item in group or []:
            item_lower = item.lower()
            if any(keyword in item_lower for keyword in HEPATIC_KEYWORDS):
                return True
    return False


def validate_patient_payload(params: Dict[str, Any], entities: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalise and validate patient-centric inputs before the chemistry pipeline runs.
    Returns a dict with the PatientContext and any validation alerts.
    """
    params = params or {}
    entities = entities or {}

    age_input = params.get("patient_age") or entities.get("age")
    age, age_bucket, age_alerts = _parse_age(age_input)

    gender_input = params.get("patient_gender") or entities.get("gender")
    gender, gender_alerts = _parse_gender(gender_input)

    allergies = _as_list(params.get("patient_allergies") or entities.get("allergies"))
    comorbidities = _as_list(params.get("patient_comorbidities") or entities.get("comorbidities"))
    symptoms = _as_list(params.get("patient_symptoms") or entities.get("symptoms"))
    medications = _as_list(params.get("patient_medications") or entities.get("medications"))

    hepatic_flag = _has_hepatic_signals(symptoms, comorbidities)
    harmonised: Dict[str, Any] = {}
    alerts = [*age_alerts, *gender_alerts]

    if not symptoms and params.get("query_symptoms"):
        symptoms = _as_list(params.get("query_symptoms"))

    if not hepatic_flag:
        hepatic_flag = _has_hepatic_signals(medications)

    if hepatic_flag:
        harmonised["hepatic_involvement"] = True
    if allergies:
        harmonised["allergy_set"] = [allergy.lower() for allergy in allergies]

    if medications:
        normalised_meds = normalise_many_drugs(medications, threshold=0.6)
        harmonised["medications_normalised"] = {
            key: term.__dict__ for key, term in normalised_meds.items()
        }
        if not hepatic_flag:
            hepatic_flag = any(
                _has_hepatic_signals([term.canonical])
                for term in normalised_meds.values()
            )

    patient = PatientContext(
        age=age,
        gender=gender,
        age_bucket=age_bucket,
        allergies=allergies,
        symptoms=symptoms,
        hepatic_involvement=hepatic_flag,
        comorbidities=comorbidities,
        medications=medications,
        alerts=alerts.copy(),
        harmonised=harmonised,
    )
    return {"patient": patient, "alerts": alerts}


__all__ = ["validate_patient_payload"]
