from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Tuple

from ...models import DockingResult, ReferenceTherapy

try:  # pragma: no cover - optional dependency
    from rdkit import Chem  # type: ignore
    from rdkit.Chem import Crippen, rdMolDescriptors, Descriptors  # type: ignore
except Exception:  # pragma: no cover
    Chem = None  # type: ignore
    Crippen = None  # type: ignore
    rdMolDescriptors = None  # type: ignore
    Descriptors = None  # type: ignore


LIVER_PROTEIN_PANEL = [
    ("CYP3A4", "cytochrome_p450"),
    ("CYP2C9", "cytochrome_p450"),
    ("UGT1A1", "phase_ii_conjugation"),
    ("SLCO1B1", "bilirubin_transporter"),
    ("ABCC2", "bile_salt_export"),
]


def _pseudo_binding_energy(smiles: str, protein: str) -> float:
    digest = hashlib.sha256(f"{smiles}:{protein}".encode("utf-8")).hexdigest()
    value = int(digest[:6], 16)  # deterministic 24-bit chunk
    scaled = -6.0 - (value % 600) / 100.0  # range [-6.0, -12.0)
    return round(scaled, 2)


def _rdkit_binding_features(smiles: str) -> Optional[Dict[str, float]]:
    if Chem is None or Crippen is None or rdMolDescriptors is None or Descriptors is None:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mol = Chem.RemoveHs(mol)
        return {
            "logp": float(Crippen.MolLogP(mol)),
            "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
            "mw": float(Descriptors.MolWt(mol)),
            "rot": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        }
    except Exception:
        return None


def _adjust_binding_energy(smiles: str, base_energy: float) -> Tuple[float, float, Optional[Dict[str, float]]]:
    features = _rdkit_binding_features(smiles)
    if not features:
        return base_energy, 0.45, None

    logp = features["logp"]
    mw = features["mw"]
    tpsa = features["tpsa"]
    rot = features["rot"]

    adjustment = 0.0
    if logp > 2.5:
        adjustment -= (logp - 2.5) * 0.35
    else:
        adjustment += (2.5 - logp) * 0.15

    if mw > 400:
        adjustment -= (mw - 400.0) / 400.0
    else:
        adjustment += (400.0 - mw) / 800.0

    if tpsa > 90:
        adjustment += (tpsa - 90.0) / 500.0
    else:
        adjustment -= (90.0 - tpsa) / 600.0

    if rot > 5:
        adjustment += (rot - 5.0) / 22.0

    adjusted = round(base_energy + adjustment, 2)
    confidence = 0.8
    return adjusted, confidence, features


def _risk_label(binding_energy: float, hepatic_focus: bool, features: Optional[Dict[str, float]] = None) -> str:
    if binding_energy <= -10.0:
        return "high"
    if binding_energy <= -8.5:
        return "moderate" if hepatic_focus else "favourable"
    risk = "favourable"
    if hepatic_focus and features:
        if features["logp"] > 4.5 or features["mw"] > 550:
            risk = "moderate"
        if features["tpsa"] < 40 or features["rot"] > 10:
            risk = "moderate"
    return risk


def dock_candidates(
    molecules: List[Dict[str, object]],
    hepatic_focus: bool = True,
) -> Dict[str, object]:
    results: Dict[str, List[DockingResult]] = {}
    alerts: List[str] = []

    for molecule in molecules:
        name = str(molecule.get("name"))
        smiles = str(molecule.get("smiles") or name)
        docking_rows: List[DockingResult] = []
        toxicity_hits = 0

        for protein, target_class in LIVER_PROTEIN_PANEL:
            base_binding = _pseudo_binding_energy(smiles, protein)
            binding, confidence, features = _adjust_binding_energy(smiles, base_binding)
            risk = _risk_label(binding, hepatic_focus, features)
            if hepatic_focus and risk == "high":
                toxicity_hits += 1
            docking_rows.append(DockingResult(
                protein=protein,
                target_class=target_class,
                binding_affinity=binding,
                toxicity_risk=risk,
                confidence=confidence,
                notes="Rule-based docking surrogate with RDKit descriptors" if features else "Hashed docking surrogate",
            ))

        if toxicity_hits:
            alerts.append(f"{name}: {toxicity_hits} strong hepatic binding events detected.")
        results[name] = docking_rows

    return {"results": results, "alerts": alerts, "panel": [protein for protein, _ in LIVER_PROTEIN_PANEL]}


def dock_reference_therapies(therapies: List[ReferenceTherapy]) -> Dict[str, object]:
    molecules = [{"name": therapy.name, "smiles": therapy.identifiers.get("drugbank") or therapy.name} for therapy in therapies]
    return dock_candidates(molecules, hepatic_focus=True)


__all__ = ["dock_candidates", "dock_reference_therapies", "LIVER_PROTEIN_PANEL"]
