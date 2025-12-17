# backend/app/agents/chem/internal_dataset.py
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List


DATA_FILE = Path(__file__).resolve().parents[4] / "data" / "chem_agent_data.csv"


def _as_list(value: str | None) -> List[str]:
    if not value:
        return []
    parts = [segment.strip() for segment in value.replace(";", ",").split(",")]
    return [segment for segment in parts if segment]


@lru_cache(maxsize=1)
def _load_dataset() -> List[Dict[str, str]]:
    if not DATA_FILE.exists():
        return []
    with DATA_FILE.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return [dict(row) for row in reader]


def find_supporting_cases(
    disease: str,
    allergies: Iterable[str],
    comorbidities: Iterable[str],
) -> List[Dict[str, object]]:
    disease_lower = (disease or "").lower()
    allergy_set = {item.lower() for item in allergies or []}
    comorbidity_set = {item.lower() for item in comorbidities or []}

    matches: List[Dict[str, object]] = []
    for row in _load_dataset():
        diagnosis = row.get("Diagnosis", "")
        medical_history = row.get("Medical_History", "")
        row_allergies = _as_list(row.get("Allergies"))
        row_comorbidities = _as_list(row.get("Medical_History"))

        score = 0.0
        summary_hits: List[str] = []

        if disease_lower and disease_lower in diagnosis.lower():
            score += 0.45
            summary_hits.append(f"Diagnosis matched ({diagnosis}).")

        overlap_allergies = allergy_set.intersection({item.lower() for item in row_allergies})
        if overlap_allergies:
            score += 0.2
            summary_hits.append(f"Shared allergies: {', '.join(overlap_allergies)}.")

        for comorbidity in comorbidity_set:
            if comorbidity and comorbidity in medical_history.lower():
                score += 0.15
                summary_hits.append(f"Relevant history: {medical_history}.")
                break

        genetics = _as_list(row.get("Genetic_Makeup"))
        metabolism = row.get("Metabolism_Profile")
        response = row.get("Treatment_Response_Score")
        outcome = row.get("Outcome")

        if genetics:
            summary_hits.append(f"Genetics: {', '.join(genetics)}.")
        if metabolism:
            summary_hits.append(f"Metabolism profile {metabolism.lower()}.")
        if outcome:
            summary_hits.append(f"Outcome noted as {outcome.lower()}.")

        if score <= 0:
            continue

        matches.append({
            "patient_id": row.get("Patient_ID"),
            "diagnosis": diagnosis,
            "overlap_score": round(min(score, 1.0), 2),
            "summary": " ".join(summary_hits),
            "prescriptions": _as_list(row.get("Past_Prescriptions")),
            "response_score": float(response) if response else None,
            "country": row.get("Country"),
            "age": row.get("Age"),
            "gender": row.get("Gender"),
        })

    matches.sort(key=lambda entry: entry["overlap_score"], reverse=True)
    return matches[:5]


__all__ = ["find_supporting_cases"]
