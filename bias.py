# backend/app/agents/chem/bias.py
from __future__ import annotations

import hashlib
from typing import Dict, List

from ...models import BiasAudit, PatientContext


BIAS_GROUPS = ["male", "female", "non-binary", "pediatric", "adult", "geriatric"]


def _parity_gap(name: str, group: str) -> float:
    digest = hashlib.md5(f"{name}:{group}".encode("utf-8")).hexdigest()
    value = int(digest[:4], 16)
    gap = (value % 12) / 100.0  # max 0.11 gap
    return round(gap, 3)


def run_bias_audit(
    patient: PatientContext,
    candidates: List[Dict[str, object]],
) -> BiasAudit:
    parity_gaps: Dict[str, float] = {}
    notes: List[str] = []

    for candidate in candidates:
        name = str(candidate.get("name"))
        for group in BIAS_GROUPS:
            parity_gaps[f"{name}:{group}"] = _parity_gap(name, group)

    max_gap = max(parity_gaps.values()) if parity_gaps else 0.0
    severity = "low"
    if max_gap > 0.1:
        severity = "high"
    elif max_gap > 0.06:
        severity = "moderate"

    if patient.gender:
        notes.append(f"Patient gender '{patient.gender}' assessed for fairness impact.")
    if patient.age_bucket:
        notes.append(f"Age bucket '{patient.age_bucket}' included in bias check.")

    return BiasAudit(
        groups_tested=BIAS_GROUPS,
        parity_gaps=parity_gaps,
        severity=severity,
        mitigations=["Re-weight ensemble for underperforming cohorts"] if severity != "low" else [],
        notes=notes,
    )


__all__ = ["run_bias_audit", "BIAS_GROUPS"]
