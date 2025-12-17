# backend/app/agents/chem/visuals.py
from __future__ import annotations

import base64
import io
from typing import Dict, List


try:  # pragma: no cover
    from rdkit import Chem  # type: ignore
    from rdkit.Chem import Draw  # type: ignore
    from rdkit.Chem import AllChem  # type: ignore
except Exception:  # pragma: no cover
    Chem = None  # type: ignore
    Draw = None  # type: ignore
    AllChem = None  # type: ignore


def _render_rdkit_png(smiles: str) -> str | None:
    if Chem is None or Draw is None:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        drawer = Draw.MolDraw2DCairo(300, 300)
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        png_bytes = drawer.GetDrawingText()
        return base64.b64encode(png_bytes).decode("ascii")
    except Exception:
        return None


def _rdkit_3d_coordinates(smiles: str) -> Dict[str, object] | None:
    if Chem is None or AllChem is None:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, randomSeed=42)
        AllChem.UFFOptimizeMolecule(mol, maxIters=50)
        conf = mol.GetConformer()
        atoms = []
        for atom in mol.GetAtoms():
            pos = conf.GetAtomPosition(atom.GetIdx())
            atoms.append({
                "element": atom.GetSymbol(),
                "x": round(pos.x, 3),
                "y": round(pos.y, 3),
                "z": round(pos.z, 3),
            })
        return {"atoms": atoms, "format": "cartesian"}
    except Exception:
        return None


def build_visuals(candidates: List[Dict[str, object]]) -> List[Dict[str, object]]:
    visuals: List[Dict[str, object]] = []
    for candidate in candidates:
        smiles = str(candidate.get("smiles", ""))
        canonical_smiles = smiles.replace(" ", "")
        png_b64 = _render_rdkit_png(canonical_smiles) or _render_rdkit_png(smiles)
        coords_3d = _rdkit_3d_coordinates(canonical_smiles) or _rdkit_3d_coordinates(smiles)
        note = "Generated via RDKit" if png_b64 else "RDKit depiction unavailable; verify SMILES syntax."
        if png_b64 and coords_3d:
            note = "2D/3D depictions generated via RDKit."

        visuals.append({
            "name": candidate.get("name"),
            "smiles": smiles,
            "depiction_png": png_b64,
            "depiction_svg": None,  # placeholder; RDKit SVG wiring can be added later
            "structure_3d": coords_3d,
            "notes": note,
        })
    return visuals


__all__ = ["build_visuals"]
