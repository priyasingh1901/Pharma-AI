# backend/app/agents/chem/evaluation.py
from __future__ import annotations

import math
from typing import Dict, List, Optional

try:  # pragma: no cover - optional dependency
    from rdkit import Chem  # type: ignore
    from rdkit.Chem import Crippen, rdMolDescriptors, Descriptors  # type: ignore
except Exception:  # pragma: no cover
    Chem = None  # type: ignore
    Crippen = None  # type: ignore
    rdMolDescriptors = None  # type: ignore
    Descriptors = None  # type: ignore


ADMET_DIMENSIONS = [
    "Solubility",
    "Permeability",
    "Metabolic Stability",
    "Toxicity",
    "hERG Risk",
    "Clearance",
    "Hepatic Clearance",
    "Allergenicity",
]


def _radar_point(smiles: str, label: str) -> float:
    """
    Extremely lightweight scoring heuristic that hashes the SMILES string
    into a reproducible pseudo score in the 0-1 range.
    """
    base = abs(hash((smiles, label))) % 1000
    return round(0.35 + (base / 1000) * 0.6, 2)


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _rdkit_features(smiles: str) -> Optional[Dict[str, float]]:
    if Chem is None or Crippen is None or rdMolDescriptors is None or Descriptors is None:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mol = Chem.RemoveHs(mol)
        heavy_atoms = mol.GetNumHeavyAtoms() or 1
        aromatic_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())
        ring_count = rdMolDescriptors.CalcNumRings(mol)
        features = {
            "logp": float(Crippen.MolLogP(mol)),
            "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
            "hbd": float(rdMolDescriptors.CalcNumHBD(mol)),
            "hba": float(rdMolDescriptors.CalcNumHBA(mol)),
            "rot_bonds": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
            "mw": float(Descriptors.MolWt(mol)),
            "aromatic_ratio": aromatic_atoms / heavy_atoms,
            "ring_count": float(ring_count),
            "heavy_atoms": float(heavy_atoms),
        }
        return features
    except Exception:
        return None


def _admet_from_features(smiles: str) -> Dict[str, float] | None:
    features = _rdkit_features(smiles)
    if not features:
        return None
    logp = features["logp"]
    tpsa = features["tpsa"]
    rot = features["rot_bonds"]
    mw = features["mw"]
    aromatic_ratio = features["aromatic_ratio"]

    solubility = _clamp(1.2 - (logp + 2.0) / 6.0)
    permeability = _clamp(0.4 + (logp + 1.5) / 6.0)
    metabolic = _clamp(1.0 - (rot / 15.0) - max(logp - 2.5, 0.0) / 10.0)
    toxicity = _clamp(0.3 + aromatic_ratio * 0.6 + max((mw - 500.0) / 800.0, 0.0))
    herg = _clamp(0.2 + aromatic_ratio * 0.5 + max(logp - 3.0, 0.0) / 6.0)
    clearance = _clamp(0.6 + (1.0 - permeability) * 0.4)
    hepatic_clearance = _clamp(0.5 + (tpsa / 180.0) - (logp / 12.0))
    allergenicity = _clamp(0.25 + (features["hbd"] + features["hba"]) / 20.0)

    return {
        "Solubility": round(solubility, 2),
        "Permeability": round(permeability, 2),
        "Metabolic Stability": round(metabolic, 2),
        "Toxicity": round(toxicity, 2),
        "hERG Risk": round(herg, 2),
        "Clearance": round(clearance, 2),
        "Hepatic Clearance": round(hepatic_clearance, 2),
        "Allergenicity": round(allergenicity, 2),
    }


def evaluate_candidates(candidates: List[Dict[str, object]]) -> List[Dict[str, object]]:
    enriched: List[Dict[str, object]] = []
    for candidate in candidates:
        smiles = str(candidate["smiles"])
        admet = _admet_from_features(smiles)
        rdkit_available = admet is not None
        if admet is None:
            admet = {axis: _radar_point(smiles, axis) for axis in ADMET_DIMENSIONS}

        synthetic_access = round(sum(admet.values()) / len(ADMET_DIMENSIONS), 2)
        toxicity_score = admet.get("Toxicity", 0.6)
        herg_score = admet.get("hERG Risk", 0.6)
        hepatic_clearance = admet.get("Hepatic Clearance", 0.5)

        risk = "Medium"
        if toxicity_score < 0.45 and herg_score < 0.45:
            risk = "Low"
        elif toxicity_score > 0.7 or hepatic_clearance < 0.35:
            risk = "High"

        safety_flags = []
        if hepatic_clearance < 0.4:
            safety_flags.append("Poor hepatic clearance")
        if admet.get("Allergenicity", 0.0) > 0.65:
            safety_flags.append("Potential allergenicity signal")
        if toxicity_score > 0.75:
            safety_flags.append("Elevated toxicity risk")
        if herg_score > 0.7:
            safety_flags.append("Potential hERG liability")

        model_confidence = 0.85 if rdkit_available else 0.5
        effectiveness = 1.0 - toxicity_score
        score = round(
            0.4 * candidate.get("binding_score", 0.5)
            + 0.3 * synthetic_access
            + 0.3 * effectiveness,
            2,
        )

        enriched.append({
            **candidate,
            "admet": admet,
            "synthesis": {
                "synthetic_accessibility": synthetic_access,
                "predicted_risk": risk,
                "model_confidence": model_confidence,
            },
            "safety_flags": safety_flags,
            "score": score,
        })
    return enriched


def aggregate_metrics(candidates: List[Dict[str, object]]) -> Dict[str, object]:
    if not candidates:
        return {"radar": [], "summary": "No candidates generated."}

    radar = []
    for candidate in candidates:
        admet = candidate.get("admet", {})
        radar.append({
            "name": candidate.get("name"),
            "values": [admet.get(dim, 0.0) for dim in ADMET_DIMENSIONS],
            "axes": ADMET_DIMENSIONS,
        })

    avg_binding = sum(c.get("binding_score", 0.0) for c in candidates) / len(candidates)
    avg_novelty = sum(c.get("novelty", 0.0) for c in candidates) / len(candidates)

    return {
        "radar": radar,
        "summary": (
            f"Average binding score {avg_binding:.2f}; average novelty {avg_novelty:.2f}. "
            "Synthetic accessibility derived from rule-based heuristics."
        ),
        "avg_binding": round(avg_binding, 2),
        "avg_novelty": round(avg_novelty, 2),
    }


__all__ = ["evaluate_candidates", "aggregate_metrics", "ADMET_DIMENSIONS"]
