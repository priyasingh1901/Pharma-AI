# backend/app/agents/chem/drug_filter.py
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

from ...models import PatientContext, ReferenceTherapy, SymptomProfile


# curated mini knowledge base; in production this would be hydrated from DrugBank/RxNorm/etc.
REFERENCE_THERAPIES: List[Dict[str, object]] = [
    {
        "name": "Ursodiol",
        "indications": {"cholestatic liver disease", "hepatitis", "primary biliary cholangitis"},
        "targets": {"FXR", "Bile acid transporters"},
        "drugbank_id": "DB01586",
        "rxnorm": "114876",
        "modality": "small molecule",
        "hepatotoxic": False,
        "allergens": set(),
        "notes": "Improves bile flow and reduces bilirubin.",
    },
    {
        "name": "N-acetylcysteine",
        "indications": {"acetaminophen overdose", "hepatic support", "acute liver failure"},
        "targets": {"Glutathione pathway"},
        "drugbank_id": "DB06151",
        "rxnorm": "202563",
        "modality": "small molecule",
        "hepatotoxic": False,
        "allergens": set(),
        "notes": "Antioxidant replenisher; standard hepatic support therapy.",
    },
    {
        "name": "Obeticholic acid",
        "indications": {"primary biliary cholangitis"},
        "targets": {"FXR"},
        "drugbank_id": "DB09006",
        "rxnorm": "1595455",
        "modality": "small molecule",
        "hepatotoxic": False,
        "allergens": set(),
        "notes": "FXR agonist aiding bile flow; monitor pruritus.",
    },
    {
        "name": "Peanut oil suspension",
        "indications": {"nutritional supplementation"},
        "targets": set(),
        "drugbank_id": "DB11025",
        "rxnorm": "123456",
        "modality": "lipid",
        "hepatotoxic": False,
        "allergens": {"peanut"},
        "notes": "Contains peanut derivatives; exclude for peanut allergy.",
    },
    {
        "name": "Isoniazid",
        "indications": {"tuberculosis"},
        "targets": {"InhA"},
        "drugbank_id": "DB00951",
        "rxnorm": "197980",
        "modality": "small molecule",
        "hepatotoxic": True,
        "allergens": set(),
        "notes": "Known hepatotoxicity risk; avoid for hepatic compromise.",
    },
]


def _match_score(
    disease: str,
    targets: Sequence[str],
    record: Dict[str, object],
) -> float:
    disease = (disease or "").lower()
    target_hits = 0.0
    record_targets = {str(item).lower() for item in record.get("targets", set())}
    for target in targets:
        if target.lower() in record_targets:
            target_hits += 0.3
    if disease and any(disease in indication for indication in record.get("indications", set())):
        target_hits += 0.4
    return min(1.0, round(0.3 + target_hits, 2))


def _should_exclude(record: Dict[str, object], patient: PatientContext) -> Tuple[bool, List[str]]:
    reasons: List[str] = []

    if record.get("hepatotoxic") and patient.hepatic_involvement:
        reasons.append("Known hepatotoxicity with existing liver involvement.")

    allergens = record.get("allergens") or set()
    if patient.allergies and isinstance(allergens, Iterable):
        allergy_set = {allergy.lower() for allergy in patient.allergies}
        if any(allergen in allergy_set for allergen in allergens):
            reasons.append("Contains patient allergen (e.g., peanut derivative).")

    return bool(reasons), reasons


def recommend_reference_therapies(
    patient: PatientContext,
    symptom_profile: SymptomProfile,
    disease: str,
    targets: Sequence[str],
    modalities: Sequence[str],
) -> Dict[str, object]:
    recommendations: List[ReferenceTherapy] = []
    exclusions: List[Dict[str, object]] = []

    for record in REFERENCE_THERAPIES:
        exclude, reasons = _should_exclude(record, patient)
        base_payload = ReferenceTherapy(
            name=str(record["name"]),
            source="curated_drugbank_snapshot",
            identifiers={"drugbank": record.get("drugbank_id"), "rxnorm": record.get("rxnorm")},
            match_score=_match_score(disease, targets, record),
            rationale=str(record.get("notes", "")),
            exclusion_reasons=reasons,
            safety={
                "hepatotoxic": bool(record.get("hepatotoxic")),
                "allergens": list(record.get("allergens") or []),
                "modality": record.get("modality"),
            },
        )

        if exclude:
            exclusions.append({"therapy": base_payload.name, "reasons": reasons})
            continue

        if modalities and record.get("modality") not in set(modalities):
            continue

        recommendations.append(base_payload)

    recommendations.sort(key=lambda therapy: therapy.match_score, reverse=True)

    alerts = [f"Excluded {item['therapy']}: {', '.join(item['reasons'])}" for item in exclusions]
    if symptom_profile.hepatic_involvement:
        alerts.append("Hepatic involvement flagged; hepatotoxic therapies suppressed.")

    return {"therapies": recommendations, "alerts": alerts, "exclusions": exclusions}


__all__ = ["recommend_reference_therapies", "REFERENCE_THERAPIES"]
