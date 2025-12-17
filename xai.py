# backend/app/agents/chem/xai.py
from __future__ import annotations

from typing import Dict, List, Tuple

from ...models import DockingResult, PatientContext, SymptomProfile


def _confidence_components(
    candidate: Dict[str, object],
    docking: List[DockingResult],
    patient: PatientContext,
) -> Tuple[float, Dict[str, float]]:
    binding = float(candidate.get("binding_score", 0.0))
    novelty = float(candidate.get("novelty", 0.0))
    admet = candidate.get("admet") or {}
    toxicity = 1.0 - float(admet.get("Toxicity", 0.5))

    hepatic_penalty = 0.0
    for result in docking:
        if result.toxicity_risk == "high":
            hepatic_penalty += 0.1
        elif result.toxicity_risk == "moderate":
            hepatic_penalty += 0.05
    if patient.hepatic_involvement:
        hepatic_penalty *= 1.1

    base = 0.45 * binding + 0.25 * novelty + 0.3 * toxicity
    confidence = max(0.0, min(1.0, base - hepatic_penalty))
    return confidence, {
        "binding": round(binding, 3),
        "novelty": round(novelty, 3),
        "toxicity_inverse": round(toxicity, 3),
        "hepatic_penalty": round(hepatic_penalty, 3),
    }


def build_explanations(
    candidates: List[Dict[str, object]],
    docking_map: Dict[str, List[DockingResult]],
    patient: PatientContext,
    symptom_profile: SymptomProfile,
) -> Dict[str, object]:
    explanations: Dict[str, Dict[str, object]] = {}
    confidence_scores: Dict[str, float] = {}

    for candidate in candidates:
        name = str(candidate.get("name"))
        docking = docking_map.get(name, [])
        confidence, components = _confidence_components(candidate, docking, patient)
        confidence_scores[name] = confidence

        dominant_docking = [
            {
                "protein": row.protein,
                "binding_affinity": row.binding_affinity,
                "toxicity_risk": row.toxicity_risk,
            }
            for row in docking[:2]
        ]
        rationale_parts = [
            f"Binding score {components['binding']:.2f}",
            f"Novelty {components['novelty']:.2f}",
            f"Inverse toxicity {components['toxicity_inverse']:.2f}",
        ]
        if components["hepatic_penalty"] > 0:
            rationale_parts.append(f"Hepatic penalty {components['hepatic_penalty']:.2f}")

        explanations[name] = {
            "confidence": round(confidence, 2),
            "drivers": components,
            "dominant_docking": dominant_docking,
            "symptom_alignment": [
                symptom
                for symptom in symptom_profile.primary_symptoms
                if symptom in (candidate.get("pathways") or [])
            ],
            "narrative": "; ".join(rationale_parts),
        }

    overall_confidence = 0.0
    if confidence_scores:
        overall_confidence = sum(confidence_scores.values()) / len(confidence_scores)

    return {
        "per_candidate": explanations,
        "portfolio_confidence": round(overall_confidence, 2),
        "patient_factors": {
            "hepatic_involvement": patient.hepatic_involvement,
            "symptom_load": len(symptom_profile.primary_symptoms),
        },
    }


__all__ = ["build_explanations"]
