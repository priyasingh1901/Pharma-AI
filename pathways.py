# backend/app/agents/chem/pathways.py
from __future__ import annotations

from typing import Dict, List, Sequence

from ...models import SymptomProfile


PATHWAY_KB: Dict[str, Dict[str, object]] = {
    "fxr": {
        "pathways": ["Bile Acid Metabolism", "Liver X Receptor Activation"],
        "phenotypes": ["cholestasis", "bilirubin_elevation"],
        "notes": "FXR agonism improves bile flow and reduces hepatic inflammation.",
    },
    "cyp3a4": {
        "pathways": ["Xenobiotic Metabolism", "Drug Clearance"],
        "phenotypes": ["drug-drug interactions"],
        "notes": "CYP3A4 modulation alters clearance of many drugs; monitor polypharmacy.",
    },
    "ugt1a1": {
        "pathways": ["Bilirubin Conjugation"],
        "phenotypes": ["hyperbilirubinemia"],
        "notes": "UGT1A1 supports bilirubin clearance; critical for jaundice patients.",
    },
    "slco1b1": {
        "pathways": ["Bile Acid Transport", "Hepatic Uptake"],
        "phenotypes": ["bilirubin_transport"],
        "notes": "SLCO1B1 moves bilirubin into hepatocytes; mutations drive toxicity.",
    },
    "tnf-alpha": {
        "pathways": ["Inflammation", "NF-kB Signalling"],
        "phenotypes": ["chronic inflammation"],
        "notes": "Targeting TNF-alpha can reduce systemic inflammation load.",
    },
}


def map_pathways(
    targets: Sequence[str],
    symptom_profile: SymptomProfile,
    disease: str,
) -> Dict[str, object]:
    mappings: List[Dict[str, object]] = []
    alerts: List[str] = []
    graph_nodes: List[Dict[str, object]] = []
    graph_edges: List[Dict[str, object]] = []
    seen_nodes: Dict[str, Dict[str, object]] = {}

    normalized_targets = [target.lower() for target in targets]
    for target in normalized_targets:
        record = PATHWAY_KB.get(target)
        if not record:
            continue
        phenotype_overlap = set(record.get("phenotypes", [])) & set(symptom_profile.primary_symptoms)
        mappings.append({
            "target": target,
            "pathways": record.get("pathways", []),
            "phenotype_overlap": list(phenotype_overlap),
            "notes": record.get("notes"),
        })
        if "bilirubin_elevation" in record.get("phenotypes", []) and symptom_profile.hepatic_involvement:
            alerts.append(f"Ensure {target} modulation aligns with bilirubin management goals.")

        target_id = f"target:{target}"
        if target_id not in seen_nodes:
            seen_nodes[target_id] = {"id": target_id, "label": target, "type": "target"}
        for pathway in record.get("pathways", []):
            pathway_id = f"pathway:{pathway.lower()}"
            if pathway_id not in seen_nodes:
                seen_nodes[pathway_id] = {"id": pathway_id, "label": pathway, "type": "pathway"}
            graph_edges.append({
                "source": target_id,
                "target": pathway_id,
            })
        for phenotype in record.get("phenotypes", []):
            phenotype_id = f"phenotype:{phenotype.lower()}"
            if phenotype_id not in seen_nodes:
                seen_nodes[phenotype_id] = {"id": phenotype_id, "label": phenotype, "type": "phenotype"}
            for pathway in record.get("pathways", []):
                pathway_id = f"pathway:{pathway.lower()}"
                graph_edges.append({
                    "source": pathway_id,
                    "target": phenotype_id,
                })

    if not mappings and normalized_targets:
        alerts.append("No pathway records matched the provided targets; fallback to generic inflammatory pathways.")
        mappings.append({
            "target": "inflammation_core",
            "pathways": ["Inflammatory Response"],
            "phenotype_overlap": [],
            "notes": "Default inflammation mapping applied.",
        })
        inflammation_id = "pathway:inflammatory response"
        seen_nodes["target:inflammation_core"] = {
            "id": "target:inflammation_core",
            "label": "inflammation_core",
            "type": "target",
        }
        seen_nodes[inflammation_id] = {
            "id": inflammation_id,
            "label": "Inflammatory Response",
            "type": "pathway",
        }
        graph_edges.append({
            "source": "target:inflammation_core",
            "target": inflammation_id,
        })

    graph_nodes = list(seen_nodes.values())

    return {
        "mappings": mappings,
        "alerts": alerts,
        "disease": disease,
        "graph": {
            "nodes": graph_nodes,
            "edges": graph_edges,
        },
    }


__all__ = ["map_pathways", "PATHWAY_KB"]
